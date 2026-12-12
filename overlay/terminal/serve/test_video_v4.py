"""V4 tests: actual CPU-only bridge/IO fixtures + opt-in actual CUDA parity.

The fake worker tests are protocol/lifecycle tests, never GPU numerical tests.
Set STRATA_VIDEO_CUDA_TEST_BIN to the compiled CUDA worker for hardware gates.
"""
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

from serve.test_video_v3 import G, W, H, M, plan, sample, OUT, make_model, oracle, np
from serve.video_contract import DecodedFrame, VideoError, VideoLimits, VideoSelection, plan_selection
from serve.video_cuda import CudaVideoConfig, iter_cuda_embeddings, READY
from serve.video_ffmpeg_io import Cancellation, Child

# Bounded real subprocess, no fake CUDA computation represented as GPU work.
FAKE = r'''
import os, struct, sys, time
from pathlib import Path
mode=Path(sys.argv[1]).stem
w,h=int(sys.argv[2]),int(sys.argv[3]); nx,ny=w//32,h//32; out=12
if mode=='early': sys.exit(7)
if mode=='hang-ready': time.sleep(60)
used=1048577 if mode=='overbudget' else 4096
header=struct.pack('<4sIIIIIQ',b'XXXX' if mode=='magic' else b'SVC4',16,2,nx+1 if mode=='shape' else nx,ny,out,used)
sys.stdout.buffer.write(header); sys.stdout.buffer.flush()
if mode=='hang-write': time.sleep(60)
if mode=='stderr': print('library diagnostic /private/mmproj',file=sys.stderr,flush=True)
size=w*h*3
while True:
    a=sys.stdin.buffer.read(size)
    if not a: break
    b=sys.stdin.buffer.read(size)
    if len(a)!=size or len(b)!=size: sys.exit(9)
    if mode=='hang-read': time.sleep(60)
    values=struct.pack('<f',float(a[0])*100+float(b[0]))*(nx*ny*out)
    sys.stdout.buffer.write(values[:-1] if mode=='short' else values); sys.stdout.buffer.flush()
    if mode=='short': sys.exit(0)
if mode=='extra': sys.stdout.buffer.write(b'X'); sys.stdout.buffer.flush()
if mode=='final-error': sys.exit(3)
'''

@unittest.skipUnless(os.name=='posix','protocol fixture uses POSIX executable script')
class Bridge(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.worker=self.root/'fake-cuda'
        self.worker.write_text('#!'+sys.executable+'\n'+FAKE)
        self.worker.chmod(0o755)
    def cfg(self, mode='ok', **kwargs):
        return dataclasses.replace(CudaVideoConfig(self.worker,self.root/(mode+'.gguf'),G,OUT,0,1,timeout_s=3),**kwargs)
    def stream(self,n,closed=None):
        try:
            yield from map(sample,range(n))
        finally:
            if closed is not None: closed.append(True)
    def test_multi_pair_order_padding_and_metadata(self):
        result=list(iter_cuda_embeddings(self.stream(5),plan(5),M,self.cfg()))
        self.assertEqual(len(result),3)
        self.assertEqual([x.index for x in result],[0,1,2])
        self.assertEqual([x.padded for x in result],[False,False,True])
        self.assertEqual([x.first_stamp.ordinal for x in result],[0,2,4])
        self.assertEqual([x.second_stamp.ordinal for x in result],[1,3,4])
        self.assertEqual([x.second_target_us for x in result],[100000,300000,None])
        self.assertEqual([struct.unpack_from('<f',x.rows_f32le)[0] for x in result],[1.,203.,404.])
        self.assertEqual(sum(x.visual_tokens for x in result),plan(5).visual_tokens_estimate)
        self.assertTrue(all(x.grid_hw==(1,2) and x.device_bytes==4096 and len(x.rows_f32le)==2*OUT*4 for x in result))
    def test_bad_handshake_and_worker_status(self):
        for mode,code in [('magic','video_encode_failed'),('shape','video_encode_failed'),('overbudget','video_limit'),
                          ('early','video_encode_failed'),('short','video_encode_failed'),('extra','video_encode_failed'),('final-error','video_encode_failed')]:
            with self.subTest(mode=mode),self.assertRaisesRegex(VideoError,code) as exc:
                list(iter_cuda_embeddings(self.stream(2),plan(2),M,self.cfg(mode)))
            self.assertNotIn(str(self.root),str(exc.exception))
    def test_stderr_diagnostic_is_not_decoder_error(self):
        result=list(iter_cuda_embeddings(self.stream(2),plan(2),M,self.cfg('stderr')))
        self.assertEqual(len(result),1)
    def test_bad_plan_or_slice_byte_budget_before_launch(self):
        configs=[(dataclasses.replace(plan(2),visual_tokens_estimate=99),self.cfg()),
                 (dataclasses.replace(plan(2),rgb_bytes=0),self.cfg()),
                 (plan(2),self.cfg(max_slice_embedding_bytes=4))]
        for p,c in configs:
            with self.subTest(p=p),self.assertRaisesRegex(VideoError,'invalid_video_parameter|video_limit'):
                list(iter_cuda_embeddings(self.stream(2),p,M,c))
    def test_decoder_short_extra_and_early_close(self):
        for n in (1,3):
            closed=[]
            with self.subTest(n=n),self.assertRaisesRegex(VideoError,'invalid_video_frame'):
                list(iter_cuda_embeddings(self.stream(n,closed),plan(2),M,self.cfg()))
            self.assertEqual(closed,[True])
        closed=[]; it=iter_cuda_embeddings(self.stream(4,closed),plan(4),M,self.cfg())
        next(it); it.close(); self.assertEqual(closed,[True])
    def test_failed_eof_is_not_success_after_last_slice(self):
        for mode in ('final-error','extra'):
            it=iter_cuda_embeddings(self.stream(2),plan(2),M,self.cfg(mode))
            self.assertEqual(next(it).index,0)
            with self.assertRaisesRegex(VideoError,'video_encode_failed'): next(it)
    def large_input(self):
        w,h=640,352
        meta=dataclasses.replace(M,width=w,height=h)
        sel=VideoSelection(0,200_000,10,1,w,h)
        pl=plan_selection(sel,meta,G,VideoLimits())
        frames=(DecodedFrame(sample(i).stamp,w,h,bytes([i])*w*h*3) for i in range(2))
        return frames,pl,meta
    def test_deadline_ready_read_write(self):
        # Larger than pipe capacity so hang-write exercises the watchdog
        # while the parent is actually blocked in write().
        for mode in ('hang-ready','hang-read','hang-write'):
            with self.subTest(mode=mode):
                start=time.monotonic()
                with self.assertRaisesRegex(VideoError,'video_timeout'):
                    args=self.large_input() if mode=='hang-write' else (self.stream(2),plan(2),M)
                    list(iter_cuda_embeddings(*args,self.cfg(mode,timeout_s=1)))
                self.assertLess(time.monotonic()-start,5)
    def test_cancel_during_blocked_write(self):
        cancel=threading.Event()
        timer=threading.Timer(.25,cancel.set); timer.start()
        try:
            with self.assertRaisesRegex(VideoError,'video_cancelled'):
                list(iter_cuda_embeddings(*self.large_input(),self.cfg('hang-write'),cancel))
        finally:
            timer.cancel(); timer.join()
    def test_paused_consumer_watchdog_reaps_worker(self):
        cancel=threading.Event()
        with Child([str(self.worker),str(self.root/'ok.gguf'),str(W),str(H),'0','1','video'],
                   cancel=Cancellation(cancel),deadline=time.monotonic()+10,encoder=True) as child:
            child.read_exact(READY.size); child.write_exact(sample(0).rgb); child.write_exact(sample(1).rgb)
            child.read_exact(2*OUT*4); cancel.set()
            self.assertIsNotNone(child.proc.wait(timeout=3))
        self.assertTrue(child.proc.stdin.closed)
        self.assertTrue(all(not t.is_alive() for t in child.threads))
    def test_cancel_before_start_and_missing_worker(self):
        event=threading.Event(); event.set()
        with self.assertRaisesRegex(VideoError,'video_cancelled'):
            list(iter_cuda_embeddings(self.stream(2),plan(2),M,self.cfg(),event))
        with self.assertRaisesRegex(VideoError,'video_dependency_missing'):
            list(iter_cuda_embeddings(self.stream(2),plan(2),M,self.cfg(worker=self.root/'missing')))
    def test_invalid_config(self):
        for kwargs in ({'device':-1},{'vram_mib':0},{'out_dim':True},{'worker':Path('relative')},{'timeout_s':0}):
            with self.subTest(kwargs=kwargs),self.assertRaisesRegex(VideoError,'invalid_video_parameter'):
                self.cfg(**kwargs)

CUDA_BIN=os.getenv('STRATA_VIDEO_CUDA_TEST_BIN')
CUDA_DEVICE=int(os.getenv('STRATA_VIDEO_CUDA_DEVICE','0'))

@unittest.skipUnless(CUDA_BIN and np is not None,'actual CUDA worker and NumPy required')
class HardwareCUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(); cls.addClassCleanup(cls.tmp.cleanup)
        cls.root=Path(cls.tmp.name); cls.models={}
        for kind in (0,1,30):
            p=cls.root/f'model{kind}.gguf'; cls.models[kind]=(p,make_model(p,kind))
        cls.one=cls.root/'one.gguf'; make_model(cls.one,0,1)
        cls.a,cls.b,cls.c=np.random.default_rng(25).integers(0,256,(3,H,W,3),dtype=np.uint8)
    def run_tower(self,p,raw,mode='video',w=W,h=H,mib=512,ok=True,device=CUDA_DEVICE):
        env=dict(os.environ)
        # Reset diagnostic overrides that alter existing GPU numerics.
        for name in ('STRATA_VIT_REF_ROUND','STRATA_VIT_BF16_AS_F16','STRATA_VIT_ROWS','STRATA_VIT_SCORES','STRATA_VIT_SCORES_LARGE','STRATA_VIT_NPAD','STRATA_VIT_QALIGN'):
            env.pop(name,None)
        r=subprocess.run([CUDA_BIN,str(p),str(w),str(h),str(device),str(mib),mode],input=raw,capture_output=True,env=env,timeout=120)
        if not ok:
            self.assertNotEqual(r.returncode,0); return r
        self.assertEqual(r.returncode,0,r.stderr.decode(errors='replace'))
        magic,patch,merge,nx,ny,out,used=READY.unpack_from(r.stdout)
        self.assertEqual((magic,patch,merge,nx,ny,out),(b'SVC4',16,2,w//32,h//32,OUT))
        self.assertTrue(0<used<=mib*1024**2)
        return np.frombuffer(r.stdout[READY.size:],'<f4').reshape(-1,h//32,w//32,OUT),used
    def compare(self,a,b):
        a=np.asarray(a).reshape(-1,OUT).astype('float64'); b=np.asarray(b).reshape(-1,OUT).astype('float64')
        self.assertEqual(a.shape,b.shape); self.assertTrue(np.isfinite(a).all())
        # GPU's established mixed precision ViT rounds matrices/QKV/attention;
        # compare whole vectors, not CPU FP32 bit patterns.
        np.testing.assert_allclose(a,b,rtol=.04,atol=.015)
        cosine=(a*b).sum(-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1))
        self.assertGreater(float(cosine.min()),.999)
    def test_order_and_precision(self):
        pairs=[(self.a,self.b),(self.b,self.a),(self.c,self.c)]
        raw=b''.join(a.tobytes()+b.tobytes() for a,b in pairs)
        for kind,(p,t) in self.models.items():
            with self.subTest(kind=kind):
                actual,_=self.run_tower(p,raw)
                expected=np.stack([oracle(t,a,b) for a,b in pairs])
                self.compare(actual,expected)
                self.assertGreater(float(np.max(np.abs(actual[0]-actual[1]))),.02)
    def test_identical_frame_and_legacy_image_math(self):
        for kind,(p,_) in self.models.items():
            with self.subTest(kind=kind):
                pair,_=self.run_tower(p,self.a.tobytes()*2)
                still,_=self.run_tower(p,self.a.tobytes(),'image')
                self.compare(pair,still)
    def test_fixed_shape_long_stream_and_no_cross_pair_state(self):
        p,t=self.models[1]
        raw=self.a.tobytes()+self.b.tobytes(); single,mem=self.run_tower(p,raw)
        many,mem2=self.run_tower(p,raw*32)
        self.assertEqual(mem,mem2); self.assertEqual(len(many),32)
        self.compare(many,np.repeat(single,32,axis=0))
    def test_bad_inputs_memory_and_device(self):
        p,_=self.models[0]
        for model,raw,w,h,mib,device in [(self.one,b'',W,H,512,CUDA_DEVICE),(p,b'',W+1,H,512,CUDA_DEVICE),
              (p,b'',1920,1088,1,CUDA_DEVICE),(p,b'',W,H,512,1023),(p,b'abc',W,H,512,CUDA_DEVICE),
              (p,self.a.tobytes(),W,H,512,CUDA_DEVICE)]:
            with self.subTest(model=model.name,w=w,h=h,mib=mib,device=device,raw=len(raw)):
                result=self.run_tower(model,raw,w=w,h=h,mib=mib,device=device,ok=False)
                self.assertLessEqual(len(result.stdout),READY.size)
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg required')
    def test_vfr_decoder_to_actual_cuda(self):
        from serve.video_decoder import FFmpegVideoDecoder
        from serve.video_pairs import iter_video_pairs
        clip=self.root/'vfr.mkv'
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','lavfi','-i','testsrc2=size=64x32:rate=10:duration=1',
                        '-vf',"select='not(mod(n,3))+eq(n,1)'",'-fps_mode','passthrough','-c:v','ffv1',str(clip)],check=True,timeout=20)
        p,t=self.models[1]
        config=CudaVideoConfig(Path(CUDA_BIN).resolve(),p,G,OUT,CUDA_DEVICE,512,timeout_s=120)
        with FFmpegVideoDecoder(G) as d:
            asset=d.stage_local(clip); selection=VideoSelection(0,900_000,10,1,W,H)
            pl=plan_selection(selection,asset.metadata,G,VideoLimits())
            pairs=list(iter_video_pairs(d.decode(asset,pl),pl,asset.metadata))
            result=list(iter_cuda_embeddings(d.decode(asset,pl),pl,asset.metadata,config))
            self.assertEqual(len(result),len(pairs)); self.assertTrue(result[-1].padded)
            self.assertEqual(sum(s.visual_tokens for s in result),pl.visual_tokens_estimate)
            for s,pair in zip(result,pairs):
                self.assertEqual((s.first_stamp,s.second_stamp),(pair.first.stamp,pair.second.stamp))
                expected=oracle(t,np.frombuffer(pair.first.rgb,np.uint8).reshape(H,W,3),np.frombuffer(pair.second.rgb,np.uint8).reshape(H,W,3))
                self.compare(np.frombuffer(s.rows_f32le,'<f4'),expected)
