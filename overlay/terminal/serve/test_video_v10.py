"""V10 performance policy, bounded pipeline, framed worker and opt-in GPU gates."""
import dataclasses
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from contextlib import closing

from serve import test_video_v3 as v3, test_video_v4 as v4
from serve.video_contract import VideoError, VideoSelection, VideoLimits, plan_selection
from serve.video_cuda import CudaVideoConfig, CudaWorkerPool, iter_cuda_embeddings, READY
from serve.video_decoder import FFmpegVideoDecoder
from serve.video_cache import BudgetLRU
from serve.video_performance import VideoPerformance, NvdecConfig, prefetch_frames
from serve.video_runtime import NativeVideoRuntime

G,W,H,M,OUT=v3.G,v3.W,v3.H,v3.M,v3.OUT
FAKE=r'''
import sys,struct,os,time
from pathlib import Path
model=Path(sys.argv[1]); mode=model.stem; w,h,cap=int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[5]); out=12
assert sys.argv[6]=='video-v10'
with open(str(model)+'.starts','a') as f:f.write(f'{os.getpid()} {w} {h} {cap}\n')
if mode=='hang-ready':time.sleep(60)
write=sys.stdout.buffer.write; flush=sys.stdout.buffer.flush; read=sys.stdin.buffer.read
write(struct.pack('<4sIIIIIQ',b'SVC4' if mode=='badmagic' else b'SVCX',16,2,w//32,h//32,out,4096));flush()
dirty=False
while True:
    op=read(4)
    if not op:break
    if op==b'DONE':
        if mode=='hang-barrier':time.sleep(60)
        if not dirty:sys.exit(2)
        write(b'FAIL' if mode=='badbarrier' else b'DONE');flush();dirty=False;continue
    if op!=b'PAIR':sys.exit(3)
    a,b=read(w*h*3),read(w*h*3)
    if len(a)!=w*h*3 or len(b)!=w*h*3:sys.exit(4)
    write(struct.pack('<f',a[0]*100.+b[0])*(w//32*h//32*out));flush();dirty=True
if dirty or mode=='badexit':sys.exit(5)
'''

class Policy(unittest.TestCase):
    def test_config_validation(self):
        self.assertEqual(VideoPerformance.from_config(False),VideoPerformance())
        for bad in ({'unknown':1},{'decode_backend':'auto'},{'rgb8':1},{'reuse_worker':True},
                    {'prefetch_frames':17},{'prefetch_mib':0},{'extra_hw_frames':-1},{'dynamic_vram':1}):
            with self.subTest(bad=bad),self.assertRaises(VideoError):VideoPerformance.from_config(bad)
        self.assertEqual(VideoPerformance(prefetch_frames=4,prefetch_mib=1).depth(64,32),4)
        self.assertEqual(VideoPerformance(prefetch_frames=16,prefetch_mib=1).depth(1920,1088),0)
        self.assertEqual(VideoPerformance(prefetch_frames=16,prefetch_mib=6).depth(1024,1024),1)

    def test_dynamic_and_strict_vram_admission(self):
        p=VideoPerformance(dynamic_vram=True,min_encoder_mib=512,nvdec_reserve_mib=1024)
        self.assertEqual(p.encoder_cap(3000,4096,512),2488)
        self.assertEqual(p.encoder_cap(3000,4096,512,decoding=True),1464)
        self.assertEqual(p.encoder_cap(8192,4096,512,decoding=True),4096)
        for free in (None,True,1000,2047):
            with self.subTest(free=free),self.assertRaisesRegex(VideoError,'video_limit'):
                p.encoder_cap(free,4096,512,decoding=True)
        with self.assertRaisesRegex(VideoError,'video_limit'):VideoPerformance().encoder_cap(3000,4096,512)

    def test_nvdec_filter_and_policy(self):
        p=NvdecConfig(2,4)
        self.assertEqual(p.input_args(),['-hwaccel','cuda','-hwaccel_device','2','-hwaccel_output_format','cuda','-extra_hw_frames','4','-noautorotate'])
        self.assertEqual(p.post_select(90),'hwdownload,format=nv12,format=yuv420p,transpose=cclock,')
        self.assertEqual(p.post_select(-90),'hwdownload,format=nv12,format=yuv420p,transpose=clock,')

class Pipeline(unittest.TestCase):
    def test_bounded_overlap_and_order(self):
        events=[]; ready=threading.Event(); tid=threading.get_ident()
        def source(c):
            try:
                for i in range(12):
                    c.check(); events.append(i)
                    if i==3:ready.set()
                    yield i
            finally:events.append(('closed',threading.get_ident()!=tid))
        with closing(prefetch_frames(source,None,2)) as it:
            self.assertEqual(next(it),0)
            self.assertTrue(ready.wait(2))
            time.sleep(.05)
            # Consumer holds one, queue holds two, producer may hold one more.
            self.assertEqual(events,[0,1,2,3])
            self.assertEqual(list(it),list(range(1,12)))
        self.assertEqual(events[-1],('closed',True))

    def test_error_after_last_frame_and_early_close(self):
        closed=[]
        def source(c):
            try:
                yield 1;raise VideoError('video_decode_failed','late EOF error')
            finally:closed.append(True)
        it=prefetch_frames(source,None,1);self.assertEqual(next(it),1)
        with self.assertRaisesRegex(VideoError,'video_decode_failed'):next(it)
        self.assertEqual(closed,[True])
        def many(c):
            try:
                while True:c.check();yield 1
            finally:closed.append(True)
        it=prefetch_frames(many,None,1);next(it);it.close();self.assertEqual(closed,[True,True])
        self.assertFalse(any(t.name=='strata-video-prefetch' for t in threading.enumerate()))

    def test_cancel_while_producer_waits(self):
        ev=threading.Event(); closed=threading.Event()
        def source(c):
            try:
                yield 1
                while not c.is_set():time.sleep(.01)
                c.check()
            finally:closed.set()
        it=prefetch_frames(source,ev,1);next(it);ev.set()
        with self.assertRaisesRegex(VideoError,'video_cancelled'):next(it)
        self.assertTrue(closed.is_set())

class FramedWorker(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.worker=self.root/'worker';self.worker.write_text('#!'+sys.executable+'\n'+FAKE);self.worker.chmod(0o755)
    def cfg(self,mode='ok',**kw):
        return dataclasses.replace(CudaVideoConfig(self.worker,self.root/(mode+'.gguf'),G,OUT,0,1024,timeout_s=3,rgb8=True),**kw)
    def encode(self,cfg,pool=None,n=4,**kw):
        return list(iter_cuda_embeddings(iter(map(v3.sample,range(n))),v3.plan(n),M,cfg,pool=pool,**kw))
    def test_reuse_barrier_and_cap(self):
        cfg=self.cfg(); calls=[]
        with CudaWorkerPool(cfg) as pool:
            a=self.encode(cfg,pool,before_worker=lambda:(calls.append(1) or 768));pid=pool.worker.proc.pid
            b=self.encode(cfg,pool,n=3,before_worker=lambda:self.fail('second load'))
            self.assertEqual(pool.worker.proc.pid,pid);self.assertEqual((pool.starts,pool.reuses),(1,1))
            self.assertEqual(a[0].rows_f32le,b[0].rows_f32le)
            self.assertEqual(struct.unpack_from('<f',b[-1].rows_f32le)[0],202.)
            self.assertTrue(b[-1].padded)
            child=pool.worker
        self.assertIsNone(pool.worker);self.assertEqual(child.proc.returncode,0);self.assertEqual(calls,[1])
        self.assertEqual(Path(str(cfg.mmproj)+'.starts').read_text().split()[-1],'768')
    def test_shape_switch_reaps_old_before_new(self):
        cfg=self.cfg()
        with CudaWorkerPool(cfg) as pool:
            self.encode(cfg,pool);old=pool.worker
            pool.prepare_shape((32,64))
            self.assertIsNone(pool.worker);self.assertEqual(old.proc.returncode,0)
            self.encode(cfg,pool);self.assertEqual(pool.starts,2)
    def test_bad_barrier_and_exit(self):
        for mode in ('badmagic','badbarrier','badexit'):
            with self.subTest(mode=mode),self.assertRaisesRegex(VideoError,'video_encode_failed'):
                self.encode(self.cfg(mode))
        cfg=self.cfg('badbarrier')
        with CudaWorkerPool(cfg) as pool:
            with self.assertRaisesRegex(VideoError,'video_encode_failed'):self.encode(cfg,pool)
            self.assertIsNone(pool.worker)
    def test_early_close_aborts_borrowed_worker(self):
        cfg=self.cfg()
        with CudaWorkerPool(cfg) as pool:
            it=iter_cuda_embeddings(iter(map(v3.sample,range(4))),v3.plan(4),M,cfg,pool=pool)
            next(it);child=pool.worker;it.close();self.assertIsNone(pool.worker);self.assertIsNotNone(child.proc.returncode)
    def test_timeout_barrier(self):
        cfg=self.cfg('hang-barrier',timeout_s=1)
        with self.assertRaisesRegex(VideoError,'video_timeout'):self.encode(cfg)
    def test_memo_hit_no_process(self):
        cfg=self.cfg()
        class Memo:
            def get(self,pair):return bytes(2*OUT*4)
            def put(self,*a):raise AssertionError('unexpected miss')
        with CudaWorkerPool(cfg) as pool:
            self.encode(cfg,pool,memo=Memo(),before_worker=lambda:self.fail('cache hit launched GPU'))
            self.assertEqual(pool.starts,0)
    def test_legacy_cap_override(self):
        # V4 stays SVC4, even when a dynamic cap is supplied.
        self.worker.write_text('#!'+sys.executable+'\n'+v4.FAKE)
        cfg=self.cfg(rgb8=False)
        self.assertEqual(len(self.encode(cfg,before_worker=lambda:256)),2)

WIRE=os.getenv('STRATA_VIDEO_V10_WIRE_PROBE')
@unittest.skipUnless(WIRE,'build host C++ V10 framed-wire probe')
class HostWire(unittest.TestCase):
    def test_actual_cpp_stream_and_invalid_records(self):
        a,b=v3.sample(1).rgb,v3.sample(2).rgb
        pair=b'PAIR'+a+b; row=struct.pack('<f',102.)*(2*OUT)
        r=subprocess.run([WIRE],input=pair+b'DONE'+pair+pair+b'DONE',capture_output=True,timeout=5)
        self.assertEqual((r.returncode,r.stdout),(0,row+b'DONE'+row+row+b'DONE'))
        for raw in (b'PA',b'NOPE',b'DONE',pair,pair[:-1],pair+b'DONE'+b'DONE'):
            with self.subTest(raw=len(raw)):
                self.assertNotEqual(subprocess.run([WIRE],input=raw,capture_output=True,timeout=5).returncode,0)

@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg required')
class DecoderPerformance(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.clip=self.root/'clip.mp4'
        subprocess.run(['ffmpeg','-v','error','-y','-f','lavfi','-i','testsrc2=size=160x96:rate=10:duration=1.2',
                        '-vf',"select='not(mod(n,3))+eq(n,1)'",'-fps_mode','passthrough','-c:v','libx264','-pix_fmt','yuv420p','-threads','2',str(self.clip)],check=True,timeout=20)
        self.d=FFmpegVideoDecoder(G,cache=BudgetLRU(2<<20,64));self.addCleanup(self.d.close)
        self.a=self.d.stage_local(self.clip); self.p=plan_selection(VideoSelection(0,900000,10,1,W,H),self.a.metadata,G,VideoLimits())
    def test_actual_vfr_pipeline_matches_serial(self):
        plain=list(self.d.decode(self.a,self.p));self.d.cache.clear()
        piped=list(prefetch_frames(lambda c:self.d.decode(self.a,self.p,cancel=c),None,4))
        self.assertEqual(piped,plain);self.assertFalse(self.d._busy)
    def test_nvdec_provenance_isolated_and_strict_args(self):
        info=self.d.info(self.a);self.assertEqual(info.pixel_format,'yuv420p');self.assertTrue(info.constant_pixel_format)
        cpu=self.d.sample_refs(self.a,self.p);list(self.d.decode(self.a,self.p));hits=self.d.cache.hits
        seen=[]
        class FailedChild:
            def __init__(self,argv,**kw):seen.append(argv)
            def __enter__(self):return self
            def __exit__(self,*a):pass
            def event(self):return None
        with self.d.hardware_selection(NvdecConfig(0)):
            self.assertNotEqual(cpu,self.d.sample_refs(self.a,self.p))
            with patch('serve.video_decoder.Child',FailedChild),self.assertRaisesRegex(VideoError,'video_decode_failed'):
                list(self.d.decode(self.a,self.p))
        self.assertIsNone(self.d._nvdec);self.assertEqual(self.d.cache.hits,hits)
        self.assertEqual(self.d.sample_refs(self.a,self.p),cpu)
        self.assertTrue(seen)
        for cmd in seen:
            self.assertIn('-hwaccel_output_format',cmd);self.assertIn('cuda',cmd);self.assertIn('fd:',cmd)
            vf=cmd[cmd.index('-vf')+1];self.assertLess(vf.index('select='),vf.index('hwdownload'))
            self.assertIn('format=nv12,format=yuv420p',vf)
        for bad in (dataclasses.replace(info,pixel_format='yuv420p10le'),dataclasses.replace(info,codec='ffv1'),dataclasses.replace(info,constant_pixel_format=False)):
            with self.assertRaisesRegex(VideoError,'video_unsupported'):NvdecConfig(0).validate_stream(bad)
    def test_rotation_transform_matches_ffmpeg(self):
        rot=self.root/'rot.mp4';subprocess.run(['ffmpeg','-v','error','-y','-display_rotation','90','-i',str(self.clip),'-c','copy',str(rot)],check=True,timeout=10)
        auto=subprocess.check_output(['ffmpeg','-v','error','-i',str(rot),'-frames:v','1','-pix_fmt','rgb24','-f','rawvideo','pipe:1'],timeout=10)
        explicit=subprocess.check_output(['ffmpeg','-v','error','-noautorotate','-i',str(rot),'-vf','transpose=cclock','-frames:v','1','-pix_fmt','rgb24','-f','rawvideo','pipe:1'],timeout=10)
        self.assertEqual(auto,explicit)

@unittest.skipUnless(v4.CUDA_BIN and v3.np is not None,'requires compiled CUDA worker and real NVIDIA GPU')
class HardwareV10(unittest.TestCase):
    def test_rgb8_matches_legacy_and_reuses_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            for kind in (0,1,2):
                model=Path(tmp)/f't{kind}.gguf';v3.make_model(model,kind)
                cfg=CudaVideoConfig(Path(v4.CUDA_BIN).resolve(),model,G,OUT,v4.CUDA_DEVICE,512,timeout_s=120)
                # Nonconstant input to catch channel/patch order mistakes.
                rng=v3.np.random.default_rng(22); frames=[dataclasses.replace(v3.sample(i),rgb=rng.integers(0,256,W*H*3,dtype=v3.np.uint8).tobytes()) for i in range(4)]
                def run(c,pool=None):return list(iter_cuda_embeddings(iter(frames),v3.plan(4),M,c,pool=pool))
                expected=run(cfg);fast=dataclasses.replace(cfg,rgb8=True)
                with CudaWorkerPool(fast) as pool:
                    actual=run(fast,pool);again=run(fast,pool);self.assertEqual((pool.starts,pool.reuses),(1,1))
                    for a,b,c in zip(expected,actual,again):
                        aa=v3.np.frombuffer(a.rows_f32le,'<f4');bb=v3.np.frombuffer(b.rows_f32le,'<f4')
                        v3.np.testing.assert_allclose(aa,bb,rtol=.001,atol=.0001)
                        self.assertEqual(b.rows_f32le,c.rows_f32le)
    def test_nvdec_vfr_roi_rotation_and_prefetch(self):
        from serve.video_analysis import Region
        with tempfile.TemporaryDirectory() as tmp:
            clip=Path(tmp)/'vfr.mp4';rot=Path(tmp)/'rot.mp4'
            subprocess.run(['ffmpeg','-v','error','-y','-f','lavfi','-i','testsrc2=size=160x96:rate=10:duration=2','-vf',"select='not(mod(n,3))+eq(n,1)'",'-fps_mode','passthrough','-c:v','libx264','-pix_fmt','yuv420p',str(clip)],check=True,timeout=20)
            subprocess.run(['ffmpeg','-v','error','-y','-display_rotation','90','-i',str(clip),'-c','copy',str(rot)],check=True,timeout=20)
            with FFmpegVideoDecoder(G) as d:
                for path in (clip,rot):
                    a=d.stage_local(path);p=plan_selection(VideoSelection(0,1500000,10,1,W,H),a.metadata,G,VideoLimits())
                    for region in (None,Region(1000,1000,8000,8000)):
                        cpu=list(d.decode(a,p,region=region))
                        with d.hardware_selection(NvdecConfig(v4.CUDA_DEVICE)):
                            gpu=list(prefetch_frames(lambda c:d.decode(a,p,cancel=c,region=region),None,4))
                        self.assertEqual([f.stamp for f in gpu],[f.stamp for f in cpu])
                        for x,y in zip(cpu,gpu):
                            diff=v3.np.abs(v3.np.frombuffer(x.rgb,v3.np.uint8).astype('int16')-v3.np.frombuffer(y.rgb,v3.np.uint8).astype('int16'))
                            self.assertLessEqual(int(diff.max()),3);self.assertLessEqual(float(diff.mean()),.5)


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg required')
class RuntimePerformance(unittest.TestCase):
    def setUp(self):
        from serve import frontend as FE
        from serve.test_video_v6 import QwenFixtureTokenizer,CaptureEngine,TEMPLATE
        from serve.server import Service
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.media=self.root/'media';self.media.mkdir()
        subprocess.run(['ffmpeg','-v','error','-y','-f','lavfi','-i','testsrc2=size=64x32:rate=10:duration=1','-c:v','ffv1',str(self.media/'a.mkv')],check=True,timeout=10)
        shutil.copyfile(self.media/'a.mkv',self.media/'b.mkv')
        self.worker=self.root/'worker';self.worker.write_text('#!'+sys.executable+'\n'+FAKE);self.worker.chmod(0o755)
        self.tok=QwenFixtureTokenizer();self.engine=CaptureEngine(self.tok)
        self.svc=Service(self.engine,self.tok,FE.ChatTemplate(TEMPLATE),model_name='v10-fixture');self.svc.set_family('qwen4')
        self.addCleanup(FE.use_family,None);self.addCleanup(self.svc.drop_embeddings)
        self.svc.free_vram_mib=lambda:3000
        self.svc.gpu_index=0
    def setup_runtime(self,mode='ok'):
        model=self.root/(mode+'.gguf');model.write_bytes(b'fixture')
        cfg=CudaVideoConfig(self.worker,model,G,OUT,0,4096,timeout_s=20)
        rt=NativeVideoRuntime(self.media,cfg,overview_long_edge=64,output_reserve=64,cache=False,
            performance=VideoPerformance(rgb8=True,reuse_worker=True,prefetch_frames=4,dynamic_vram=True))
        self.svc.native_video_runtime=rt;return rt,model
    def prepare(self):
        from serve import frontend as FE
        from serve.test_video_v6 import video
        req={'messages':[{'role':'user','content':[{'type':'text','text':'Compare both clips.'},video('a.mkv'),video('b.mkv')]}],
            'max_tokens':32,'chat_template_kwargs':{'enable_thinking':False}}
        m,t,k=FE.openai_to_messages(req,allow_video=True);cancel=threading.Event()
        # Simulate the same GPU index as the fake service and fake encoder.
        # The real process environment and child workers keep the host's mask.
        from types import SimpleNamespace
        simulated_os = SimpleNamespace(**vars(os))
        simulated_os.environ = dict(os.environ, CUDA_VISIBLE_DEVICES='0')
        with patch('serve.video_runtime.os', simulated_os):
            ids,thinking,n=self.svc.prepare(m,t,k,32,req=req,cancel=cancel)
        return ids,thinking,t,n,cancel
    def test_service_prefetch_reuse_release_before_generation(self):
        rt,model=self.setup_runtime()
        ids,thinking,t,n,cancel=self.prepare()
        request=self.svc.embeddings.video;self.assertIsNone(request.cuda_pool)
        launches=Path(str(model)+'.starts').read_text().splitlines();self.assertEqual(len(launches),1)
        self.assertEqual(launches[0].split()[-1],'2488')
        self.assertEqual(request.performance_stats['worker_starts'],1)
        self.assertEqual(request.performance_stats['worker_reuses'],1)
        self.assertEqual(request.performance_stats['prefetched_selections'],2)
        list(self.svc.run(ids,thinking,t,n,{},cancel));self.assertFalse(rt.manager._active)
        self.assertEqual(self.engine.calls[-1][2],[b'SVE5']*10)
    def test_failed_final_worker_exit_does_not_publish_prefill(self):
        rt,model=self.setup_runtime('badexit')
        with self.assertRaisesRegex(VideoError,'video_encode_failed'):self.prepare()
        self.assertFalse(rt.manager._active);self.assertFalse(self.engine.calls)
        self.assertIsNone(getattr(self.svc.embeddings,'video',None))
    def test_empty_cuda_mask_is_rejected(self):
        rt,_=self.setup_runtime()
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=''):
            with self.assertRaisesRegex(VideoError,'CUDA device mapping'):
                rt._gpu_room(self.svc)
    def test_cpu_rejects_gpu_policy(self):
        from serve.video_cpu import CpuVideoConfig
        model=self.root/'x.gguf';model.write_bytes(b'fixture')
        with self.assertRaisesRegex(VideoError,'invalid_video_parameter'):
            NativeVideoRuntime(self.media,CpuVideoConfig(self.worker,model,G,OUT),performance={'decode_backend':'nvdec'})
