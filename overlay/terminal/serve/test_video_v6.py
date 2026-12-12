"""V6 host/API integration: real FFmpeg + synthetic CPU projector; mock LLM only."""
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from serve import frontend as FE
from serve.responses import input_messages, ResponsesError
from serve.server import ByteTokenizer, MockEngine, Service, serve, ClientGone
from serve.test_video_v3 import G, W, H, OUT, BIN, np, make_model
from serve.test_video_v5 import PROBE, record
from serve.video_contract import VideoError, VideoSelection
from serve.video_cpu import CpuVideoConfig
from serve.video_decoder import FFmpegVideoDecoder
from serve.video_prefill import HEADER, VISION_START, VISION_END, IMAGE_PAD, VIDEO_PAD
from serve.video_runtime import NativeVideoRuntime, normalize_video_part, open_staged
SEL=vars(VideoSelection(0,900000,10,1,W,H))
TEMPLATE=Path(__file__).resolve().parent.parent/'tests/data/qwen4/chat_template.jinja'

def video(name='vfr.mkv', selection=SEL, kind='video_url'):
    return {'type':kind,kind:{'url':'file://'+name, **({'selection':dict(selection)} if selection is not None else {})}}

class Contracts(unittest.TestCase):
    def test_parsing_and_roles(self):
        expected={'type':'video','source':'file://vfr.mkv','selection':SEL}
        self.assertEqual(normalize_video_part(video()),expected)
        self.assertEqual(normalize_video_part({'type':'input_video','video_url':'file://a'}),{'type':'video','source':'file://a'})
        for kind in ('input_video','video_url','video'):
            m=[{'role':'user','content':[{'type':'text','text':'q'},video(kind=kind)]}]
            self.assertEqual(FE.openai_to_messages({'messages':m},allow_video=True)[0][0]['content'][1],expected)
            self.assertEqual(input_messages({'input':m},allow_video=True)[0]['content'][1],expected)
            for role in ('assistant','system','tool','developer'):
                bad=[{'role':role,'content':[video(kind=kind)]}]
                with self.subTest(role=role,kind=kind),self.assertRaises(ValueError):
                    FE.openai_to_messages({'messages':bad},allow_video=True)
                with self.assertRaises(ResponsesError):input_messages({'input':bad},allow_video=True)
    def test_locators_and_options(self):
        for src in ('https://example.com/a.mp4','data:video/mp4;base64,YQ==','/etc/passwd','file://../a','file://a/%2e%2e/b','file:////etc/passwd','file://a%00','file://a?x','file://a#x','file://a%xy','file://a\\b'):
            with self.subTest(src=src),self.assertRaises(VideoError):normalize_video_part({'type':'video_url','video_url':src})
        for part in ({'type':'video_url','video_url':{'url':'file://a','worker':'/bin/sh'}},{**video(),'stream_index':True},{**video(),'selection':SEL},{**video(),'input_video':'file://b'},video(selection={**SEL,'fps_den':0})):
            with self.subTest(part=part),self.assertRaises(VideoError):normalize_video_part(part)
    def test_descriptor_authorization(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp); root=base/'media';root.mkdir(); outside=base/'private';outside.write_bytes(b'secret')
            (root/'ok').write_bytes(b'allowed');(root/'link').symlink_to(outside);(root/'parent').symlink_to(base,target_is_directory=True);os.mkfifo(root/'fifo')
            for src in ('file://ok','file://'+str(root/'ok'),'file://localhost'+str(root/'ok')):
                with open_staged(root,src) as fd:self.assertEqual(os.read(fd,30),b'allowed')
            for src in ('file://link','file://parent/private','file://fifo','file://'+str(outside),'file://missing','file://..%2fprivate'):
                with self.subTest(src=src),self.assertRaises(VideoError):
                    with open_staged(root,src):pass
    def test_disabled_config(self):
        self.assertIsNone(NativeVideoRuntime.from_config({}))
        self.assertIsNone(NativeVideoRuntime.from_config({'native_video':{'enabled':False}}))
        for x in (True,{}, {'enabled':'true'}, {'enabled':True,'unknown':True}):
            with self.subTest(x=x),self.assertRaises(VideoError):NativeVideoRuntime.from_config({'native_video':x})

class QwenFixtureTokenizer(ByteTokenizer):
    SPECIALS=ByteTokenizer.SPECIALS+['<|video_pad|>']
    ACTUAL=[248045,248046,248044,VISION_START,IMAGE_PAD,VISION_END,VIDEO_PAD]
    def encode_marked(self,text,parse_special=False,plain=()):
        ids,marks=super().encode_marked(text,parse_special,plain)
        return [self.ACTUAL[x-256] if x>=256 else x for x in ids],marks
    def decode(self,ids,errors='replace'):
        return super().decode([256+self.ACTUAL.index(x) if x in self.ACTUAL else x for x in ids],errors)

class CaptureEngine(MockEngine):
    native_video_records_v5=True
    def __init__(self,tok):
        super().__init__(tok,'Video response.',max_context=16384);self.calls=[]
    def generate(self,ids,max_new,sampling,cancel,embeddings=None):
        path=Path(embeddings) if embeddings else None
        data=path.read_bytes() if path else b'';magic=[];off=0
        while off<len(data):
            m,n,nx,ny,d=HEADER.unpack_from(data,off);magic.append(m);off+=HEADER.size+n*d*4
        assert off==len(data)
        self.calls.append((list(ids),path,magic,data,dict(sampling or {})))
        if PROBE and path:
            file=path.parent/'fixture-ids';file.write_text(' '.join(map(str,ids)))
            result=subprocess.run([PROBE,str(path),str(file),str(self.max_context),str(OUT),'1'],capture_output=True,text=True,timeout=10)
            assert result.returncode==0,result.stdout+result.stderr
        yield from super().generate(ids,max_new,sampling,cancel,embeddings)

@unittest.skipUnless(BIN and np is not None and shutil.which('ffmpeg') and shutil.which('ffprobe'),'compiled CPU encoder, NumPy and FFmpeg required')
class API(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name);cls.media=cls.root/'media';cls.media.mkdir()
        cls.model=cls.root/'mmproj.gguf';make_model(cls.model,0);cls.clip=cls.media/'vfr.mkv'
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','lavfi','-i','testsrc2=size=64x32:rate=10:duration=1','-vf',"select='not(mod(n,3))+eq(n,1)'",'-fps_mode','passthrough','-c:v','ffv1',str(cls.clip)],check=True,timeout=20)
        shutil.copyfile(cls.clip,cls.media/'second.mkv');(cls.media/'invalid.mkv').write_bytes(b'not a video')
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def setUp(self):
        self.tok=QwenFixtureTokenizer();self.engine=CaptureEngine(self.tok)
        self.svc=Service(self.engine,self.tok,FE.ChatTemplate(TEMPLATE),model_name='test-qwen4');self.svc.set_family('qwen4')
        self.runtime=NativeVideoRuntime(self.media,CpuVideoConfig(Path(BIN).resolve(),self.model,G,OUT,threads=2),overview_long_edge=64,output_reserve=64)
        self.svc.native_video_runtime=self.runtime;self.httpd=serve(self.svc,port=0);self.port=self.httpd.server_address[1]
    def tearDown(self):
        self.svc.drop_embeddings();self.httpd.shutdown();self.httpd.server_close();FE.use_family(None);self.assertFalse(self.runtime.manager._active)
    def call(self,path,body=None,headers=None):
        c=http.client.HTTPConnection('127.0.0.1',self.port,timeout=40)
        try:
            c.request('GET' if body is None else 'POST',path,body=None if body is None else json.dumps(body),headers={'Content-Type':'application/json',**(headers or {})})
            r=c.getresponse();raw=r.read().decode();return r.status,raw if 'text/event-stream' in r.getheader('Content-Type','') else json.loads(raw)
        finally:c.close()
    def chat(self,parts=None,**kw):
        return {'messages':[{'role':'user','content':parts or [{'type':'text','text':'Describe this.'},video()]}],'max_tokens':32,'chat_template_kwargs':{'enable_thinking':False},**kw}
    def responses(self,**kw):
        return {'input':[{'role':'user','content':[{'type':'input_text','text':'Describe.'},video(kind='input_video')]}],'max_output_tokens':32,'reasoning':{'effort':'none'},**kw}
    def clean(self):
        end=time.monotonic()+3
        while self.runtime.manager._active and time.monotonic()<end:time.sleep(.01)
        self.assertFalse(self.runtime.manager._active)
        for _,p,_,_,_ in self.engine.calls:
            if p:self.assertFalse(p.exists());self.assertFalse(p.parent.exists())
    def check_video(self,n=5):
        ids,path,magic,data,sampling=self.engine.calls[-1]
        self.assertEqual(magic,[b'SVE5']*n);self.assertEqual(ids.count(VIDEO_PAD),2*n);self.assertNotIn(IMAGE_PAD,ids);self.assertNotIn('strata_img_keys',sampling)
        self.clean();return len(ids)
    def test_chat_and_stream(self):
        code,obj=self.call('/v1/chat/completions',self.chat(strata_img_keys=['bad']))
        self.assertEqual(code,200,obj);self.assertEqual(obj['choices'][0]['message']['content'],'Video response.')
        self.assertEqual(obj['usage']['prompt_tokens'],self.check_video())
        code,raw=self.call('/v1/chat/completions',self.chat(stream=True,stream_options={'include_usage':True}))
        self.assertEqual(code,200,raw);self.assertIn('data: [DONE]',raw)
        chunks=[json.loads(line[6:]) for line in raw.splitlines() if line.startswith('data: {')]
        self.assertEqual(chunks[-1]['usage']['prompt_tokens'],self.check_video())
    def test_responses_and_stream(self):
        code,obj=self.call('/v1/responses',self.responses());self.assertEqual(code,200,obj)
        self.assertEqual(obj['status'],'completed');self.assertEqual(obj['usage']['input_tokens'],self.check_video())
        code,raw=self.call('/v1/responses',self.responses(stream=True));self.assertEqual(code,200,raw)
        events=[json.loads(line[6:]) for line in raw.splitlines() if line.startswith('data: {')]
        self.assertEqual(events[-1]['type'],'response.completed');self.assertEqual(events[-1]['response']['usage']['input_tokens'],self.check_video())
    def test_multiple_and_default(self):
        code,obj=self.call('/v1/chat/completions',self.chat([video(selection=None),{'type':'text','text':'compare'},video('second.mkv')]))
        self.assertEqual(code,200,obj);self.check_video(6)
    def test_mixed(self):
        img=self.root/'image.sve';img.write_bytes(record(b'SVE1',1,3))
        class Vision:
            def all_cached(self,sources):return True
            def encode_all(self,sources,cancel):return [(img,3) for s in sources]
        self.svc.vision=Vision()
        code,obj=self.call('/v1/chat/completions',self.chat([video(),{'type':'image_url','image_url':{'url':'data:image/png;base64,AA=='}},video('second.mkv',selection=None)]))
        self.assertEqual(code,200,obj)
        ids,p,magic,_,_=self.engine.calls[-1];self.assertEqual(magic,[b'SVE5']*5+[b'SVE1',b'SVE5']);self.assertEqual(ids.count(IMAGE_PAD),3);self.assertEqual(ids.count(VIDEO_PAD),12);self.clean()
    def test_advertise_and_fail_closed(self):
        self.assertIn('video',self.call('/v1/models')[1]['data'][0]['architecture']['input_modalities'])
        self.assertTrue(self.call('/props')[1]['modalities']['video'])
        self.engine.native_video_records_v5=False
        self.assertNotIn('video',self.call('/v1/models')[1]['data'][0]['architecture']['input_modalities'])
        code,obj=self.call('/v1/chat/completions',self.chat());self.assertEqual(code,400,obj);self.assertEqual(obj['error']['code'],'native_video_unavailable');self.assertEqual(len(self.engine.calls),0)
    def test_failures_are_transactional(self):
        for parts,kw in (([video('invalid.mkv')],{}),([video('missing.mkv')],{}),([video(selection={**SEL,'width':1920,'height':1088})],{'max_tokens':10000}),([video()],{'max_tokens':20000}),([video()],{'strata_mcp':True})):
            with self.subTest(parts=parts,kw=kw):
                code,obj=self.call('/v1/chat/completions',self.chat(parts,**kw));self.assertEqual(code,400,obj);self.assertNotIn(str(self.media),str(obj));self.clean()
        self.assertEqual(len(self.engine.calls),0)
    def test_foreign_origin(self):
        self.svc.cors_origins=['*']
        for path,body in (('/v1/chat/completions',self.chat()),('/v1/responses',self.responses())):
            code,obj=self.call(path,body,{'Origin':'https://foreign.example'});self.assertEqual(code,400,obj);self.assertIn('invalid_video_source',str(obj));self.assertEqual(len(self.engine.calls),0)
    def test_literal_control_token_and_cleanup_on_cancel(self):
        req=self.chat([{'type':'text','text':'Literal <|video_pad|> <|vision_start|>.'},video()]);messages,tools,kw=FE.openai_to_messages(req,allow_video=True)
        cancel=threading.Event();ids,thinking,n=self.svc.prepare(messages,tools,kw,32,req=req,cancel=cancel)
        self.assertEqual(ids.count(VIDEO_PAD),10);p=self.svc.embeddings.path;self.assertTrue(p.is_file());cancel.set()
        try:list(self.svc.run(ids,thinking,tools,n,{},cancel))
        except ClientGone:pass
        self.assertFalse(p.parent.exists());self.clean()
    def test_stage_fd_path_replacement(self):
        target=self.media/'race.mkv';shutil.copyfile(self.clip,target);digest=hashlib.sha256(target.read_bytes()).hexdigest()
        with open_staged(self.media,'file://race.mkv') as fd,FFmpegVideoDecoder(G) as dec:
            os.lseek(fd,3,os.SEEK_SET);target.rename(target.with_suffix('.old'));target.write_bytes(b'replacement')
            a=dec.stage_fd(fd);self.assertEqual(a.sha256,digest);self.assertEqual(os.lseek(fd,0,os.SEEK_CUR),3)
    def test_http_to_actual_strata_engine_wire(self):
        from serve.server import StrataEngine
        worker=self.root/'fixture-engine.py';wire=self.root/'fixture-wire.json'
        worker.write_text('#!'+sys.executable+'\n'+"""import sys,json
from pathlib import Path
print('READY 16384 stop native_video_records_v5',flush=True)
for line in sys.stdin:
    if line.startswith('QUIT'): break
    if line.startswith('GENI '):
        fields=line.split(); path=Path(fields[-2]); ids=list(map(int,fields[-1].split(',')))
        Path(sys.argv[-1]).write_text(json.dumps({'fields':fields[:-1],'ids':ids,'magic':path.read_bytes()[:4].decode()}))
        print('T 79\\nT 75\\nT 248046\\nDONE 3 1 0 1 stop',flush=True)
""")
        worker.chmod(0o700);engine=StrataEngine(str(worker),[str(wire)])
        old=self.svc.engine;self.svc.engine=engine
        try:
            code,obj=self.call('/v1/chat/completions',self.chat(strata_img_keys=['abcd']))
            self.assertEqual(code,200,obj);self.assertEqual(obj['choices'][0]['message']['content'],'OK')
            capture=json.loads(wire.read_text());self.assertEqual(capture['fields'][0],'GENI');self.assertEqual(capture['magic'],'SVE5')
            self.assertEqual(capture['ids'].count(VIDEO_PAD),10);self.assertEqual(len(capture['ids']),obj['usage']['prompt_tokens'])
            self.assertFalse(any(f.startswith('img_keys=') for f in capture['fields']))
            self.clean();self.assertFalse(Path(capture['fields'][-1]).parent.exists())
        finally:
            self.svc.engine=old;engine.close()
    def test_recheck_engine_after_prepare(self):
        req=self.chat();m,t,k=FE.openai_to_messages(req,allow_video=True);cancel=threading.Event()
        ids,thinking,n=self.svc.prepare(m,t,k,32,req=req,cancel=cancel);p=self.svc.embeddings.path;self.engine.native_video_records_v5=False
        with self.assertRaises(VideoError):list(self.svc.run(ids,thinking,t,n,{},cancel))
        self.assertFalse(p.parent.exists());self.clean();self.assertEqual(len(self.engine.calls),0)
