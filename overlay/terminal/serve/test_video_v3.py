"""V3 tests. Optional compiled tower tests use STRATA_VIDEO_CPU_TEST_BIN + numpy."""
import os
import struct
import subprocess
import tempfile
from pathlib import Path
import unittest
import shutil

from serve.video_contract import (DecodedFrame, FrameStamp, VideoError, VideoGeometry,
                                  VideoLimits, VideoMetadata, VideoSelection, plan_selection)
from serve.video_pairs import iter_video_pairs

G = VideoGeometry(16, 2, 2)
W, H = 64, 32
M = VideoMetadata(1_000_000, W, H, 0, 1, 1000, -100)

def plan(count):
    return plan_selection(VideoSelection(0,count*100_000,10,1,W,H),M,G,VideoLimits())

def sample(i):
    return DecodedFrame(FrameStamp(i, i*100-100, i*100_000), W,H,bytes([i])*W*H*3)

class PairContract(unittest.TestCase):
    def test_padding_preserves_pts(self):
        a,b,c = map(sample,range(3))
        p = list(iter_video_pairs(iter((a,b,c)),plan(3),M))
        self.assertEqual(len(p),2)
        self.assertIs(p[0].first,a); self.assertIs(p[0].second,b)
        self.assertIs(p[1].first,c); self.assertIs(p[1].second,c)
        self.assertFalse(p[0].padded); self.assertTrue(p[1].padded)
        self.assertEqual(p[0].second_target_us,100_000)
        self.assertIsNone(p[1].second_target_us)
        self.assertEqual(p[1].second.stamp.pts,100)
    def test_even_and_repeated_real_sample(self):
        a,b=sample(0),sample(1)
        p=list(iter_video_pairs(iter((a,a,b,b)),plan(4),M))
        self.assertEqual([x.padded for x in p],[False,False])
        self.assertEqual([x.index for x in p],[0,1])
    def test_single(self):
        p=list(iter_video_pairs(iter((sample(0),)),plan(1),M))
        self.assertTrue(p[0].padded)
    def test_bad_frame_counts(self):
        for n in (1,3):
            with self.subTest(n=n), self.assertRaises(VideoError):
                list(iter_video_pairs(iter(map(sample,range(n))),plan(2),M))
    def test_bad_order(self):
        with self.assertRaises(VideoError):
            list(iter_video_pairs(iter((sample(1),sample(0))),plan(2),M))
    def test_close_releases_decoder(self):
        closed=[]
        def stream():
            try:
                yield from map(sample,range(3))
            finally:
                closed.append(True)
        it=iter_video_pairs(stream(),plan(3),M)
        next(it); it.close()
        self.assertEqual(closed,[True])

BIN=os.getenv('STRATA_VIDEO_CPU_TEST_BIN')
try:
    import numpy as np
except ImportError:
    np=None

# Small but structurally complete synthetic two-tap tower. Fused QKV, 2 heads,
# two layers, nonzero positional weights and biases, asymmetric temporal taps.
D,F,HEADS,LAYERS,P,POS,HID,OUT=16,24,2,2,16,3,20,12

def make_model(path, kind, taps=2):
    rng=np.random.default_rng(413)
    t={}
    def put(n,shape,scale=.12,mean=0):
        t[n]=(rng.normal(mean,scale,shape)).astype('<f4')
    put('v.patch_embd.weight',(D,3,P,P),.06)
    if taps==2: put('v.patch_embd.weight.1',(D,3,P,P),.09)
    put('v.patch_embd.bias',(D,),.2)
    put('v.position_embd.weight',(POS*POS,D),.12)
    for i in range(LAYERS):
        s=f'v.blk.{i}.'
        for name in ('ln1','ln2'):
            put(s+name+'.weight',(D,),.12,1)
            put(s+name+'.bias',(D,),.05)
        for name,di,do in [('attn_qkv',D,3*D),('attn_out',D,D),('ffn_up',D,F),('ffn_down',F,D)]:
            put(s+name+'.weight',(do,di)); put(s+name+'.bias',(do,),.06)
    put('v.post_ln.weight',(D,),.1,1); put('v.post_ln.bias',(D,),.05)
    put('mm.0.weight',(HID,4*D)); put('mm.0.bias',(HID,),.05)
    put('mm.2.weight',(OUT,HID)); put('mm.2.bias',(OUT,),.05)
    u=lambda v:struct.pack('<I',v)
    q=lambda v:struct.pack('<Q',v)
    st=lambda s:q(len(s.encode()))+s.encode()
    meta={'general.architecture':(8,st('clip')),'clip.has_vision_encoder':(7,b'\1'),
          'clip.projector_type':(8,st('qwen3vl_merger')),'clip.use_gelu':(7,b'\1')}
    for k,v in [('block_count',LAYERS),('embedding_length',D),('attention.head_count',HEADS),('feed_forward_length',F),('patch_size',P),('projection_dim',OUT),('image_size',POS*P)]:
        meta['clip.vision.'+k]=(4,u(v))
    head=b'GGUF'+u(3)+q(len(t))+q(len(meta))+b''.join(st(k)+u(typ)+v for k,(typ,v) in meta.items())
    chunks=[]; offset=0
    for k,a in t.items():
        # Bias/norm tensors remain F32. Matrices and patch taps test all storage types.
        typ=kind if a.ndim>=2 else 0
        if typ==1:
            raw=a.astype('<f2').tobytes(); t[k]=np.frombuffer(raw,'<f2').astype('float64').reshape(a.shape)
        elif typ==30:
            raw=(a.view('<u4')>>16).astype('<u2').tobytes()
            t[k]=(np.frombuffer(raw,'<u2').astype('<u4')<<16).view('<f4').astype('float64').reshape(a.shape)
        else:
            raw=a.tobytes(); t[k]=a.astype('float64')
        head+=st(k)+u(a.ndim)+b''.join(q(d) for d in reversed(a.shape))+u(typ)+q(offset)
        raw+=bytes((-len(raw))%32); chunks.append(raw); offset+=len(raw)
    path.write_bytes(head+bytes((-len(head))%32)+b''.join(chunks))
    return t


def oracle(t, a, b):
    # Independent NumPy float64 implementation of the existing tower's math:
    # 3D convolution -> 2D position/rotary -> per-slice attention -> merger.
    a=a.astype('float64')/127.5-1; b=b.astype('float64')/127.5-1
    ph,pw=a.shape[0]//P,a.shape[1]//P
    coords=[(y+dy,x+dx) for y in range(0,ph,2) for x in range(0,pw,2) for dy in (0,1) for dx in (0,1)]
    def conv(im, weight):
        return np.array([np.einsum('dcij,ijc->d',weight,im[y*P:(y+1)*P,x*P:(x+1)*P]) for y,x in coords])
    x=conv(a,t['v.patch_embd.weight'])+conv(b,t['v.patch_embd.weight.1'])+t['v.patch_embd.bias']
    table=t['v.position_embd.weight'].reshape(POS,POS,D)
    for i,(y,z) in enumerate(coords):
        fy=y*(POS-1)/(ph-1); fx=z*(POS-1)/(pw-1)
        y0,x0=int(fy),int(fx); y1,x1=min(y0+1,POS-1),min(x0+1,POS-1)
        dy,dx=fy-y0,fx-x0
        x[i]+=(1-dy)*((1-dx)*table[y0,x0]+dx*table[y0,x1])+dy*((1-dx)*table[y1,x0]+dx*table[y1,x1])
    def ln(v,prefix):
        v=v-v.mean(axis=-1,keepdims=True)
        return v/np.sqrt((v*v).mean(axis=-1,keepdims=True)+1e-6)*t[prefix+'.weight']+t[prefix+'.bias']
    def lin(v,prefix): return v@t[prefix+'.weight'].T+t[prefix+'.bias']
    def gelu(v): return .5*v*(1+np.tanh(np.sqrt(2/np.pi)*(v+.044715*v**3)))
    hd=D//HEADS; quarter=hd//4; half=hd//2
    freq=10000.**(-np.arange(quarter)/quarter)
    angles=np.array([np.concatenate((y*freq,z*freq)) for y,z in coords])[:,None,:]
    def rope(v):
        u,v=np.split(v,2,axis=-1)
        return np.concatenate((u*np.cos(angles)-v*np.sin(angles),u*np.sin(angles)+v*np.cos(angles)),axis=-1)
    for i in range(LAYERS):
        prefix=f'v.blk.{i}.'
        q,k,v=np.split(lin(ln(x,prefix+'ln1'),prefix+'attn_qkv').reshape(-1,3,HEADS,hd),3,axis=1)
        q,k=rope(q[:,0]),rope(k[:,0]); v=v[:,0]
        scores=np.einsum('qhd,khd->hqk',q,k)/np.sqrt(hd)
        prob=np.exp(scores-scores.max(axis=-1,keepdims=True)); prob/=prob.sum(axis=-1,keepdims=True)
        ctx=np.einsum('hqk,khd->qhd',prob,v).reshape(-1,D)
        x+=lin(ctx,prefix+'attn_out')
        x+=lin(gelu(lin(ln(x,prefix+'ln2'),prefix+'ffn_up')),prefix+'ffn_down')
    return lin(gelu(lin(ln(x,'v.post_ln').reshape(-1,4*D),'mm.0')),'mm.2')

@unittest.skipUnless(BIN and np is not None, 'set STRATA_VIDEO_CPU_TEST_BIN; NumPy required')
class NativeTower(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(); cls.addClassCleanup(cls.tmp.cleanup)
        cls.root=Path(cls.tmp.name); cls.models={}
        for kind in (0,1,30):
            p=cls.root/f'model{kind}.gguf'; cls.models[kind]=(p,make_model(p,kind))
        cls.single=cls.root/'one.gguf'; make_model(cls.single,0,1)
        rng=np.random.default_rng(25)
        cls.a,cls.b,cls.c=rng.integers(0,256,(3,H,W,3),dtype=np.uint8)
    def run_tower(self,model,frames,mode='cpu',isa=None,nth=2,w=W,h=H,ok=True):
        env=dict(os.environ); env.pop('STRATA_VIT_REF_ROUND',None)
        env.pop('STRATA_FORCE_ISA',None)
        if isa: env['STRATA_FORCE_ISA']=isa
        proc=subprocess.run([BIN,str(model),str(w),str(h),str(nth),mode],input=frames,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env,timeout=60)
        if not ok:
            self.assertNotEqual(proc.returncode,0); return proc
        self.assertEqual(proc.returncode,0,proc.stderr.decode(errors='replace'))
        return np.frombuffer(proc.stdout,'<f4').reshape(-1,h//32,w//32,OUT)
    def compare(self,actual,expected):
        np.testing.assert_allclose(actual.reshape(-1,OUT),expected.reshape(-1,OUT),rtol=3e-4,atol=4e-5)
    def test_precision_and_order_all_isa(self):
        for kind,(p,t) in self.models.items():
            pairs=[(self.a,self.b),(self.b,self.a),(self.c,self.c)]
            data=b''.join(a.tobytes()+b.tobytes() for a,b in pairs)
            expected=np.stack([oracle(t,a,b) for a,b in pairs])
            self.assertGreater(np.max(np.abs(expected[0]-expected[1])),.02)
            for mode,isa in [('ref',None)]+[('cpu',x) for x in ('scalar','sse41','avx','avx2','avx512')]:
                with self.subTest(kind=kind,mode=mode,isa=isa):
                    self.compare(self.run_tower(p,data,mode,isa),expected)
    def test_still_pair_matches_old_image_mode(self):
        for kind,(p,t) in self.models.items():
            for mode in ('cpu','ref'):
                with self.subTest(kind=kind,mode=mode):
                    pair=self.run_tower(p,self.a.tobytes()*2,mode)
                    still=self.run_tower(p,self.a.tobytes(),'image-'+mode)
                    self.compare(pair,still)
    def test_threads_and_pair_independence(self):
        p,t=self.models[0]; a,b,c=self.a,self.b,self.c
        both=self.run_tower(p,a.tobytes()+b.tobytes()+c.tobytes()*2,nth=4)
        self.compare(both[0],self.run_tower(p,a.tobytes()+b.tobytes(),nth=1))
        self.compare(both[1],self.run_tower(p,c.tobytes()*2,nth=1))
    def test_bad_input_rejected(self):
        p,_=self.models[0]
        for model,data,w,h in [(p,b'abc',W,H),(p,self.a.tobytes(),W,H),(p,b'',W+1,H),(self.single,b'',W,H)]:
            with self.subTest(model=model.name,bytes=len(data),w=w,h=h):
                res=self.run_tower(model,data,w=w,h=h,ok=False); self.assertEqual(res.stdout,b'')
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg required')
    def test_real_vfr_decoder_to_native_embeddings(self):
        from serve.video_decoder import FFmpegVideoDecoder
        clip=self.root/'vfr.mkv'
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','lavfi','-i','testsrc2=size=64x32:rate=10:duration=1',
                        '-vf',"select='not(mod(n,3))+eq(n,1)'",'-fps_mode','passthrough','-c:v','ffv1',str(clip)],check=True,timeout=20)
        p,t=self.models[0]
        with FFmpegVideoDecoder(G) as d:
            asset=d.stage_local(clip); sel=VideoSelection(0,900_000,10,1,W,H)
            plan_=plan_selection(sel,asset.metadata,G,VideoLimits())
            pairs=list(iter_video_pairs(d.decode(asset,plan_),plan_,asset.metadata))
            self.assertEqual(len(pairs),plan_.grid_thw[0]); self.assertTrue(pairs[-1].padded)
            self.assertTrue(any(x.first.stamp==x.second.stamp for x in pairs[:-1]))
            raw=b''.join(x.first.rgb+x.second.rgb for x in pairs)
            result=self.run_tower(p,raw)
            expected=np.stack([oracle(t,np.frombuffer(x.first.rgb,np.uint8).reshape(H,W,3),np.frombuffer(x.second.rgb,np.uint8).reshape(H,W,3)) for x in pairs])
            self.compare(result,expected)
            self.assertEqual(result.size,plan_.visual_tokens_estimate*OUT)

    @unittest.skipUnless(os.getenv('STRATA_VIDEO_BASELINE_BIN') and os.getenv('STRATA_VIDEO_IMAGE_BIN'),
                         'set both baseline and V3 image reader binaries for byte-exact legacy gate')
    def test_sve1_byte_exact_against_baseline(self):
        # Actual legacy ENC/SVE1 path (not video helper's image mode), nonaligned
        # source dimensions exercise existing resize, padding and normalization.
        rng=np.random.default_rng(98)
        images=[]
        for w,h in [(64,32),(77,45),(35,91)]:
            path=self.root/f'{w}x{h}.ppm'
            path.write_bytes(f'P6\n{w} {h}\n255\n'.encode()+rng.integers(0,256,(h,w,3),dtype=np.uint8).tobytes())
            images.append(path)
        for kind,(model,_) in self.models.items():
            for mode in ('cpu','ref'):
                with self.subTest(kind=kind,mode=mode):
                    outputs=[]
                    for envvar in ('STRATA_VIDEO_BASELINE_BIN','STRATA_VIDEO_IMAGE_BIN'):
                        env=dict(os.environ); env['STRATA_VIT_CPU']=mode; env.pop('STRATA_VIT_REF_ROUND',None)
                        paths=[self.root/f'{envvar}_{i}.sve' for i in range(len(images))]
                        args=[env[envvar],'--mmproj',str(model),'--threads','2','--min-tokens','1','--max-tokens','16']
                        commands=''.join(f'ENC {img} {out}\n' for img,out in zip(images,paths))+'QUIT\n'
                        r=subprocess.run(args,input=commands,text=True,capture_output=True,env=env,timeout=60)
                        self.assertEqual(r.returncode,0,r.stdout+r.stderr)
                        self.assertEqual(sum(s.startswith('OK ') for s in r.stdout.splitlines()),len(images),r.stdout)
                        outputs.append([x.read_bytes() for x in paths])
                    for before,after in zip(*outputs):
                        self.assertEqual(before[:4],b'SVE1'); self.assertEqual(before,after)
