"""V5 host integration gates. No real LLM/GPU inference is represented here."""
from dataclasses import replace
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from serve.test_video_v3 import G,W,H,M,plan,sample,OUT,make_model,oracle,np,BIN
from serve.video_contract import VideoError,VideoSelection,VideoLimits,plan_selection
from serve.video_pairs import VideoEmbeddingSlice,iter_video_pairs
from serve.video_cpu import CpuVideoConfig,iter_cpu_embeddings
from serve.video_prefill import (VISION_START as S,VISION_END as E,IMAGE_PAD as I,VIDEO_PAD as V,
    HEADER,stage_video_prefill,compose_prefill,prepared_image,iter_native_generation,timestamp_text)

PROBE=os.getenv('STRATA_VIDEO_V5_PROBE')
def enc(s): return list(s.encode('ascii'))  # deterministic fixture, not Qwen tokenizer

def slices(count=3):
    p=plan(count); ny,nx=p.grid_thw[1:]
    for x in iter_video_pairs(iter(map(sample,range(count))),p,M):
        data=struct.pack('<f',1.+x.index)*(ny*nx*OUT)
        yield VideoEmbeddingSlice(x.index,x.first.stamp,x.second.stamp,x.first_target_us,x.second_target_us,
                                  x.padded,(ny,nx),OUT,0,data)

def record(magic,nx,ny,d=OUT,value=1.):
    return HEADER.pack(magic,nx*ny,nx,ny,d)+struct.pack('<f',value)*(nx*ny*d)

MOD=[20000003,20000023,20000033,20000047,20000059,20000063,20000069,20000077,20000081,20000093,20000107,20000147,20000153,20000159,20000161,20000171]
MULT=[23703573157769,20109073645365,8052911324071]

def oracle_ple(ids,i):
    # Independent reference, modulo uint64, predecessor stop on EOS.
    a=ids[i]; p=[ids[j] if j>=0 else 248044 for j in (i-1,i-2)]
    if p[0]==248044: p[1]=248044
    mask=(1<<64)-1
    h2=((a*MULT[0])&mask)^((p[0]*MULT[1])&mask)
    h3=h2^((p[1]*MULT[2])&mask)
    return [((h2 if j<8 else h3)%m)+sum(MOD[:j]) for j,m in enumerate(MOD)]

class Stage(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
    def stage(self,**kw): return stage_video_prefill(slices(),plan(3),M,self.root,enc,out_dim=OUT,**kw)
    def image(self):
        p=self.root/'image.sve';p.write_bytes(record(b'SVE1',1,3));return prepared_image(p,out_dim=OUT)
    def test_exact_timestamp_layout_and_padding(self):
        v=self.stage(); self.assertEqual(v.ids,tuple(enc('<0.1 seconds>'))+(S,V,V,E)+tuple(enc('<0.2 seconds>'))+(S,V,V,E))
        self.assertEqual(v.records,2);self.assertEqual(v.visual_tokens,4)
        self.assertEqual(v.path.read_bytes(),record(b'SVE5',2,1)+record(b'SVE5',2,1,value=2))
        self.assertEqual(v.path.stat().st_mode&0o777,0o600)
        a,b=sample(1).stamp,sample(2).stamp
        self.assertEqual(timestamp_text(a,b,'start'),'<0.1 seconds>')
    def test_mixed_order_exact_budget(self):
        a=self.image();v=self.stage();base=[17,S,I,E,21,S,V,E,88];expect=(17,)+a.ids+(21,)+v.ids+(88,)
        for order,items,want in [(base,[a,v],expect),([17,S,V,E,21,S,I,E,88],[v,a],(17,)+v.ids+(21,)+a.ids+(88,))]:
            with self.subTest(order=order):
                p=compose_prefill(order,items,self.root,max_context=len(want)+8+10,max_new=10)
                self.assertEqual(p.ids,want);self.assertEqual(p.path.read_bytes(),b''.join(x.path.read_bytes() for x in items))
                self.assertEqual((p.records,p.video_records,p.visual_tokens),(3,2,7));p.unlink()
                with self.assertRaises(VideoError): compose_prefill(order,items,self.root,max_context=len(want)+17,max_new=10)
    def test_bad_slice_transactional(self):
        xs=list(slices());base=set(self.root.iterdir())
        for bad in ([xs[0]],xs[::-1],xs+[xs[1]],[replace(xs[0],grid_hw=(2,1)),xs[1]],
                    [xs[0],replace(xs[1],padded=False)], [replace(xs[0],rows_f32le=b'x'),xs[1]],
                    [replace(xs[0],first_target_us=1),xs[1]]):
            with self.subTest(length=len(bad)),self.assertRaises(VideoError):
                stage_video_prefill(iter(bad),plan(3),M,self.root,enc,out_dim=OUT)
            self.assertEqual(set(self.root.iterdir()),base)
    def test_failure_after_last_yield(self):
        def stream():
            yield from slices();raise VideoError('video_encode_failed','EOF check failed')
        with self.assertRaises(VideoError):stage_video_prefill(stream(),plan(3),M,self.root,enc,out_dim=OUT)
        self.assertEqual(list(self.root.iterdir()),[])
    def test_cancellation_closes_worker(self):
        event=threading.Event(); closed=[]
        def stream():
            try:
                for x in slices():
                    yield x;event.set()
            finally:closed.append(True)
        with self.assertRaises(VideoError):stage_video_prefill(stream(),plan(3),M,self.root,enc,out_dim=OUT,cancel=event)
        self.assertEqual(closed,[True]);self.assertEqual(list(self.root.iterdir()),[])
    def test_budget_and_bad_timestamp_tokenizer(self):
        for kwargs in ({'max_bytes':4},{'max_tokens':10},{'max_tokens':25}):
            with self.subTest(kwargs=kwargs),self.assertRaises(VideoError):self.stage(**kwargs)
        for tokenizer in (lambda s:[],lambda s:[V],lambda s:[248044],lambda s:[248320],lambda s:[True]):
            with self.subTest(tokenizer=tokenizer),self.assertRaises(VideoError):
                stage_video_prefill(slices(),plan(3),M,self.root,tokenizer,out_dim=OUT)
        self.assertEqual(list(self.root.iterdir()),[])
    def test_bad_prompt_or_file(self):
        v=self.stage();a=self.image(); before=set(self.root.iterdir())
        for ids,items in [([17,V,18],[v]),([S,V,E],[a]),([S,V,E],[]),([S,V,E],[v,v]),([S,V,E],[v,None]),([S,I,E],[a]),([S,V,E,E],[v])]:
            with self.subTest(ids=ids,items=len(items)),self.assertRaises(VideoError):compose_prefill(ids,items,self.root,max_context=1024,max_new=16)
            self.assertEqual(set(self.root.iterdir()),before)
        v.path.write_bytes(b'bad')
        with self.assertRaises(VideoError):compose_prefill([S,V,E],[v],self.root,max_context=1024,max_new=16)
        self.assertEqual(set(self.root.iterdir()),before)
    def test_private_generator(self):
        v=self.stage();p=compose_prefill([S,V,E],[v],self.root,max_context=1024,max_new=16)
        calls=[]
        class Engine:
            native_video_records_v5=True;batch=0;max_context=1024
            def generate(self,ids,max_new,sampling,cancel,embeddings=None):
                calls.append((ids,max_new,embeddings));yield 73;yield None;yield 74
        e=Engine();event=threading.Event()
        self.assertEqual(list(iter_native_generation(e,p,16,{},event)),[73,None,74]);self.assertEqual(calls,[(p.ids,16,str(p.path))])
        for capable,batch,ctx in [(False,0,1024),(True,1,1024),(True,0,16)]:
            e.native_video_records_v5=capable;e.batch=batch;e.max_context=ctx
            with self.subTest(capable=capable,batch=batch,ctx=ctx),self.assertRaises(VideoError):list(iter_native_generation(e,p,16,{},event))
        self.assertEqual(len(calls),1)
    @unittest.skipUnless(os.name=='posix','POSIX subprocess fixture')
    def test_existing_strata_engine_pipe(self):
        from serve.server import StrataEngine
        v=self.stage();p=compose_prefill([S,V,E],[v],self.root,max_context=1024,max_new=16)
        engine_path=self.root/'fixture-engine.py'; log=self.root/'wire.log'
        engine_path.write_text('#!'+sys.executable+'\n'+"""import sys
from pathlib import Path
print('READY 1024 stop native_video_records_v5',flush=True)
for line in sys.stdin:
    if line.startswith('QUIT'): break
    if line.startswith('GENI '):
        Path(sys.argv[-1]).write_text(line)
        print('T 73\\nDONE 1 1 0 1 stop',flush=True)
""")
        engine_path.chmod(0o700)
        e=StrataEngine(str(engine_path),[str(log)])
        try:
            self.assertTrue(e.native_video_records_v5)
            self.assertEqual(list(iter_native_generation(e,p,16,{},threading.Event())),[73])
            wire=log.read_text().split();self.assertEqual(wire[:3],['GENI','16',str(p.path)])
            self.assertEqual(wire[3],','.join(map(str,p.ids)))
        finally:e.close()
    @unittest.skipUnless(BIN and np is not None,'CPU worker and NumPy required')
    def test_actual_cpu_encoder_to_typed_records(self):
        path=self.root/'mmproj.gguf';weights=make_model(path,0)
        config=CpuVideoConfig(Path(BIN).resolve(),path,G,OUT,threads=2)
        frames=list(map(sample,range(3)))
        p=stage_video_prefill(iter_cpu_embeddings(iter(frames),plan(3),M,config),plan(3),M,self.root,enc,out_dim=OUT)
        data=p.path.read_bytes(); n=plan(3).grid_thw[1]*plan(3).grid_thw[2]*OUT*4
        for i,pair in enumerate(iter_video_pairs(iter(frames),plan(3),M)):
            off=i*(HEADER.size+n);self.assertEqual(HEADER.unpack_from(data,off),(b'SVE5',2,2,1,OUT))
            actual=np.frombuffer(data[off+HEADER.size:off+HEADER.size+n],'<f4').reshape(-1,OUT)
            want=oracle(weights,np.frombuffer(pair.first.rgb,np.uint8).reshape(H,W,3),np.frombuffer(pair.second.rgb,np.uint8).reshape(H,W,3))
            np.testing.assert_allclose(actual,want.reshape(-1,OUT),rtol=3e-4,atol=4e-5)
    @unittest.skipUnless(BIN and np is not None and PROBE and shutil.which('ffmpeg'),'real CPU VFR pipeline required')
    def test_actual_vfr_decoder_to_cpp_parser(self):
        from serve.video_decoder import FFmpegVideoDecoder
        clip=self.root/'vfr.mkv'; model=self.root/'mmproj.gguf';make_model(model,0)
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','lavfi','-i','testsrc2=size=64x32:rate=10:duration=1','-vf',"select='not(mod(n,3))+eq(n,1)'",'-fps_mode','passthrough','-c:v','ffv1',str(clip)],check=True,timeout=20)
        cfg=CpuVideoConfig(Path(BIN).resolve(),model,G,OUT,threads=2)
        with FFmpegVideoDecoder(G) as d:
            asset=d.stage_local(clip);p=plan_selection(VideoSelection(0,900_000,10,1,W,H),asset.metadata,G,VideoLimits())
            v=stage_video_prefill(iter_cpu_embeddings(d.decode(asset,p),p,asset.metadata,cfg),p,asset.metadata,self.root,enc,out_dim=OUT)
        result=compose_prefill([101,S,V,E,102],[v],self.root,max_context=1024,max_new=16)
        ids=self.root/'ids';ids.write_text(' '.join(map(str,result.ids)))
        pr=subprocess.run([PROBE,str(result.path),str(ids),'1024',str(OUT),'1'],capture_output=True,text=True,timeout=10)
        self.assertEqual(pr.returncode,0,pr.stdout+pr.stderr);self.assertEqual(pr.stdout.splitlines()[0],f'OK {v.records} 1')

@unittest.skipUnless(PROBE,'compile q4_video_prefill_probe')
class Cpp(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
    def run_probe(self,data,ids,cells=None,dim=OUT,allow=True,ok=True):
        f=self.root/'records';f.write_bytes(data);p=self.root/'ids';p.write_text(' '.join(map(str,ids)))
        r=subprocess.run([PROBE,str(f),str(p),str(cells or len(ids)+9),str(dim),str(int(allow))],capture_output=True,text=True,timeout=10)
        self.assertEqual(r.returncode,0 if ok else 2,r.stdout+r.stderr);return r.stdout.splitlines()
    def test_mixed_positions_and_ple_actual_kernel(self):
        ids=[42,S,I,I,I,E,248044,55,56,S,V,V,V,V,V,V,E,63,S,V,V,E,77]
        data=record(b'SVE1',1,3)+record(b'SVE5',3,2)+record(b'SVE5',2,1)
        res=self.run_probe(data,ids);self.assertEqual(res[0],'OK 3 1')
        # Explicit independent expected positions: t,h,w and row offsets.
        expected=[(0,0,0),(1,1,1),(2,2,2),(2,3,2),(2,4,2),(5,5,5),(6,6,6),(7,7,7),(8,8,8),(9,9,9),
                  (10,10,10),(10,10,11),(10,10,12),(10,11,10),(10,11,11),(10,11,12),(13,13,13),(14,14,14),(15,15,15),(16,16,16),(16,16,17),(18,18,18),(19,19,19)]
        off={i:j*OUT for j,i in enumerate([2,3,4,10,11,12,13,14,15,19,20])}
        for i,row in enumerate(res[1:]):
            values=list(map(int,row.split()))
            self.assertEqual(tuple(values[:3]),expected[i] if i<len(expected) else (20+i-len(expected),)*3)
            if i<len(ids):
                self.assertEqual(values[3],off.get(i,-1));self.assertEqual(values[4:],oracle_ple(ids,i))
        self.assertNotEqual(oracle_ple(ids,10),oracle_ple([I if x==V else x for x in ids],10))
    def test_image_legacy_and_invalid_records(self):
        a=record(b'SVE1',2,1);v=record(b'SVE5',2,1);ids=[7,S,I,I,E,9]
        self.assertEqual(self.run_probe(a,ids,allow=False),self.run_probe(a,ids,allow=True))
        vid=[7,S,V,V,E,9]
        for data,seq,allow in [(v,vid,False),(a,vid,True),(v,ids,True),(v[:-1],vid,True),(v+b'x',vid,True),
             (v[:19],vid,True),(v+v,vid,True),(record(b'SVE5',2,1,d=OUT+1),vid,True),
             (record(b'SVE5',2,1,value=float('nan')),vid,True),(record(b'SVE5',2,1,value=float('inf')),vid,True),
             (HEADER.pack(b'SVE5',0xffffffff,0xffffffff,1,OUT),vid,True),
             (v,[S,V,V,E],True),(v,[7,S,V,V,9],True),(v,[7,S,V,E,9],True),(v,[7,S,V,V,V,E,9],True),
             (v,[S,S,V,V,E,9],True),(v,[7,S,V,V],True),(b'',vid,True)]:
            with self.subTest(data=len(data),seq=seq,allow=allow):self.run_probe(data,seq,allow=allow,ok=False)
        self.run_probe(a,ids,cells=len(ids),ok=False)
        self.run_probe(a,ids,dim=0,ok=False)
    def test_large_context_positions(self):
        # CPU table only; no claim about GPU KV allocations or 512k inference.
        ids=[42,S,V,V,E,9];res=self.run_probe(record(b'SVE5',2,1),ids,cells=524288)
        self.assertEqual(len(res),524289);self.assertEqual(res[-1],'524287 524287 524287')

if __name__=='__main__':unittest.main()
