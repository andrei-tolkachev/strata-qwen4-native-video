"""V7 integration: actual FFmpeg/CPU vision and typed SVE5; scripted LLM only."""
import json
import sys
from pathlib import Path
import shutil
import threading
import time
import unittest
from unittest.mock import patch
from serve import frontend as FE
from serve import test_video_v6 as v6
from serve.video_adaptive import AdaptiveConfig, AdaptiveController, NAMES, eligible
from serve.video_contract import VideoError
from serve.video_prefill import VIDEO_PAD, IMAGE_PAD

INSPECT='strata_video_inspect'; FRAME='strata_video_frame'; INFO='strata_video_info'
BUDGET='strata_video_budget'; COVERAGE='strata_video_coverage'; OVERVIEW='strata_video_overview'

def call(name, **args):
    return '<tool_call>\n<function='+name+'>\n'+''.join(
        '<parameter='+k+'>\n'+(v if isinstance(v,str) else json.dumps(v))+'\n</parameter>\n' for k,v in args.items())+'</function>\n</tool_call>'

def inspect(vid='video_1',**kw):
    return call(INSPECT,**{'video_id':vid,'start_us':100000,'end_us':500000,'fps_num':10,'fps_den':1,'width':64,'height':32,**kw})

def frame(vid='video_1',**kw):
    return call(FRAME,**{'video_id':vid,'time_us':350000,'width':64,'height':32,**kw})

class Contracts(unittest.TestCase):
    def test_config_and_optout(self):
        self.assertFalse(AdaptiveConfig.from_config(None).enabled)
        self.assertTrue(AdaptiveConfig.from_config(True).enabled)
        for bad in (1,{}, {'enabled':'yes'},{'enabled':True,'max_rounds':0},{'enabled':True,'max_calls_per_round':9},{'enabled':True,'final_reserve':True},{'enabled':True,'max_seconds':3601},{'enabled':True,'extra':1}):
            with self.subTest(bad=bad),self.assertRaises(VideoError): AdaptiveConfig.from_config(bad)
        config=AdaptiveConfig(enabled=True)
        self.assertTrue(eligible(config,{},None))
        self.assertTrue(eligible(config,{'tool_choice':{'type':'auto'}},None))
        for bad in ({'tool_choice':'none'},{'tool_choice':'required'},{'tool_choice':{'type':'function','name':'x'}},{'strata_mcp':True},{'logprobs':True},{'top_logprobs':0},{'response_format':{'type':'json_object'}},{'text':{'format':{'type':'json_schema'}}}):
            with self.subTest(bad=bad): self.assertFalse(eligible(config,bad,None))
        self.assertFalse(eligible(config,{},'force'))
    def test_private_labels_and_names(self):
        m=[{'role':'user','content':[{'type':'video','source':'file://private.mp4'},{'type':'video','source':'file://other.mp4'}]}]
        c=AdaptiveController(AdaptiveConfig(enabled=True),m,None,{})
        self.assertEqual(len(m[0]['content']),2)
        self.assertIn('video_2',c.messages[1]['content'][2]['text'])
        self.assertEqual({t['name'] for t in c.schemas},NAMES)
        for tools,messages in (([{'name':INFO}],m),([],m+[{'role':'assistant','tool_calls':[{'function':{'name':INFO}}]}])):
            with self.subTest(tools=tools),self.assertRaises(VideoError):AdaptiveController(AdaptiveConfig(enabled=True),messages,tools,{})

@unittest.skipUnless(v6.BIN and v6.np is not None and shutil.which('ffmpeg') and shutil.which('ffprobe'),'compiled CPU encoder, NumPy and FFmpeg required')
class API(unittest.TestCase):
    setUpClass=classmethod(v6.API.setUpClass.__func__)
    tearDownClass=classmethod(v6.API.tearDownClass.__func__)
    call=v6.API.call; clean=v6.API.clean
    def setUp(self):
        v6.API.setUp(self)
        self.runtime.adaptive=AdaptiveConfig(enabled=True,final_reserve=128)
    def tearDown(self): v6.API.tearDown(self)
    def chat(self,parts=None,**kw): return v6.API.chat(self,parts,**{'max_tokens':2048,**kw})
    def responses(self,**kw): return v6.API.responses(self,**{'max_output_tokens':2048,**kw})
    def scripts(self,*scripts):
        self.engine.scripts=[self.tok.encode(s,parse_special=True)+[248046] for s in scripts]
        self.engine.script=self.engine.scripts[0]; self.engine.turns=0
    def prompt(self,i): return self.tok.decode(self.engine.calls[i][0])
    def assert_native_growth(self,counts):
        self.assertEqual([c[2].count(b'SVE5') for c in self.engine.calls],counts)
        for a,b in zip(self.engine.calls,self.engine.calls[1:]):
            self.assertTrue(b[3].startswith(a[3]))
        self.clean()
    def test_model_directed_inspect_and_frame(self):
        self.scripts(inspect(),frame(), 'Final video analysis.')
        code,obj=self.call('/v1/chat/completions',self.chat())
        self.assertEqual(code,200,obj); self.assertEqual(obj['choices'][0]['message']['content'],'Final video analysis.')
        self.assertNotIn('tool_calls',obj['choices'][0]['message'])
        self.assert_native_growth([5,7,8])
        self.assertIn('video_1',self.prompt(0)); self.assertIn('<|im_start|>tool',self.prompt(1))
        self.assertIn('"sample_count":1',self.prompt(2))
        self.assertEqual(obj['usage']['prompt_tokens'],len(self.engine.calls[-1][0]))
        self.assertGreater(obj['usage']['completion_tokens'],len('Final video analysis.'))
        self.assertLessEqual(obj['usage']['completion_tokens'],2048)
        d=obj['strata_video'];self.assertEqual(d['generation_rounds'],3);self.assertEqual(d['additional_views'],2)
        self.assertEqual(d['prompt_tokens_seen'],sum(len(c[0]) for c in self.engine.calls))
        self.assertEqual(d['views'][-1]['sample_count'],1);self.assertEqual(d['views'][-1]['first_source_us'],300000)
        self.assertEqual(d['views'][-1]['first_source_pts'],d['views'][-1]['last_source_pts'])
        self.assertNotIn(str(self.media),str(d))
    def test_info_budget_coverage_and_invalid_args(self):
        self.scripts(call(INFO,video_id='video_1')+'\n'+call(BUDGET),
                     frame('video_99')+'\n'+frame(time_us=-1)+'\n'+call(COVERAGE,video_id='video_1'),
                     'Final result.')
        code,obj=self.call('/v1/chat/completions',self.chat()); self.assertEqual(code,200,obj)
        self.assert_native_growth([5,5,5]); p=self.prompt(2)
        self.assertIn('"duration_us":',p); self.assertIn('"remaining_prompt_tokens":',p)
        self.assertIn('video_session_not_found',p); self.assertIn('invalid_video_parameter',p)
        self.assertIn('"unique_source_frames":',p); self.assertIn('"first_source_us":',p)
        self.assertNotIn(str(self.media),p)
    def test_invalid_path_and_fps_and_context(self):
        self.scripts(frame('file://../secret')+'\n'+inspect(fps_num=10000)+'\n'+inspect(width=1920,height=1088,fps_num=30,end_us=800000), 'No extra evidence.')
        code,obj=self.call('/v1/chat/completions',self.chat());self.assertEqual(code,200,obj)
        self.assert_native_growth([5,5]);p=self.prompt(1)
        self.assertIn('video_session_not_found',p); self.assertIn('video_limit',p);self.assertIn('video_context_limit',p)
    def test_two_videos_and_overview(self):
        self.scripts(call(OVERVIEW,video_id='video_2',frames=2,long_edge=64), 'Compared.')
        code,obj=self.call('/v1/chat/completions',self.chat([v6.video(),v6.video('second.mkv')]))
        self.assertEqual(code,200,obj);self.assert_native_growth([10,11]);self.assertIn('video_2',self.prompt(0));self.assertIn('"video_id":"video_2"',self.prompt(1))
    def test_round_limit_and_no_internal_tools_in_final_prompt(self):
        self.runtime.adaptive=AdaptiveConfig(enabled=True,max_rounds=1,final_reserve=128)
        self.scripts(frame(), 'Answer after limit.')
        code,obj=self.call('/v1/chat/completions',self.chat());self.assertEqual(code,200,obj)
        self.assert_native_growth([5,6]);p=self.prompt(1);self.assertIn('tool loop is finished',p);self.assertNotIn('# Tools',p)
    def test_limit_ignored_fails_closed(self):
        self.runtime.adaptive=AdaptiveConfig(enabled=True,max_rounds=1,final_reserve=128)
        self.scripts(frame(),frame())
        code,obj=self.call('/v1/chat/completions',self.chat());self.assertEqual(code,400,obj);self.assertIn('video_tool_limit',str(obj));self.assert_native_growth([5,6])
    def test_explicit_client_policy(self):
        self.scripts('Only fixed video.')
        code,obj=self.call('/v1/chat/completions',self.chat(tool_choice='none'))
        self.assertEqual(code,200,obj);self.assertEqual(obj['choices'][0]['message']['content'],'Only fixed video.')
        self.assertNotIn('strata_video_',self.prompt(0));self.assert_native_growth([5])
    def test_reserved_client_tool(self):
        tools=[{'type':'function','function':{'name':INFO,'parameters':{'type':'object'}}}]
        code,obj=self.call('/v1/chat/completions',self.chat(tools=tools));self.assertEqual(code,400,obj);self.assertEqual(len(self.engine.calls),0);self.clean()
    def test_external_precedence(self):
        tools=[{'type':'function','function':{'name':'client_function','parameters':{'type':'object','properties':{}}}}]
        self.scripts(frame()+'\n'+call('client_function'))
        code,obj=self.call('/v1/chat/completions',self.chat(tools=tools));self.assertEqual(code,200,obj)
        message=obj['choices'][0]['message'];self.assertEqual([x['function']['name'] for x in message['tool_calls']],['client_function'])
        self.assertEqual(obj['choices'][0]['finish_reason'],'tool_calls');self.assert_native_growth([5])
    def test_mixed_images_retained(self):
        img=self.root/'image-v7.sve';img.write_bytes(v6.record(b'SVE1',1,3))
        class Vision:
            def all_cached(self,sources):return True
            def encode_all(self,sources,cancel):return [(img,3) for s in sources]
        self.svc.vision=Vision();self.scripts(frame(),'Image and video.')
        code,obj=self.call('/v1/chat/completions',self.chat([v6.video(),{'type':'image_url','image_url':{'url':'data:image/png;base64,AA=='}}]))
        self.assertEqual(code,200,obj);self.assert_native_growth([5,6]);self.assertEqual(self.engine.calls[1][2],[b'SVE5']*5+[b'SVE1',b'SVE5']);self.assertEqual(self.engine.calls[1][0].count(IMAGE_PAD),3)
    def test_stream_both_apis(self):
        for path,body in (('/v1/chat/completions',self.chat(stream=True,stream_options={'include_usage':True})),('/v1/responses',self.responses(stream=True))):
            with self.subTest(path=path):
                self.engine.calls.clear();self.scripts(frame(),'Streamed result.')
                code,raw=self.call(path,body);self.assertEqual(code,200,raw)
                self.assertNotIn('strata_video_frame',raw)
                events=[json.loads(line[6:]) for line in raw.splitlines() if line.startswith('data: {')]
                if path.endswith('responses'):
                    self.assertEqual(events[-1]['type'],'response.completed');self.assertEqual(events[-1]['response']['usage']['input_tokens'],len(self.engine.calls[-1][0]))
                    self.assertIn('Streamed result.',str(events[-1]))
                    self.assertEqual(events[-1]['response']['strata_video']['additional_views'],1)
                else:
                    self.assertIn('data: [DONE]',raw);self.assertEqual(events[-1]['usage']['prompt_tokens'],len(self.engine.calls[-1][0]))
                    self.assertEqual(next(c['strata_video']['additional_views'] for c in events if 'strata_video' in c),1)
                    self.assertEqual(''.join(c['choices'][0]['delta'].get('content','') for c in events if c.get('choices')),'Streamed result.')
                self.assert_native_growth([5,6])
    def test_cancel_during_tool_work(self):
        self.scripts(frame(),'Should not run.')
        req=self.chat();m,t,k=FE.openai_to_messages(req,allow_video=True);cancel=threading.Event()
        ids,thinking,n=self.svc.prepare(m,t,k,2048,req=req,cancel=cancel);p=self.svc.embeddings.path
        entered=threading.Event();exited=threading.Event()
        def slow(svc,request,session,lease,need,max_bytes,token):
            entered.set()
            try:
                while not token.is_set():time.sleep(.01)
                token.check()
            finally:exited.set()
        with patch.object(self.runtime,'encode_selection',side_effect=slow):
            gen=self.svc.run(ids,thinking,t,n,{},cancel)
            try:
                for kind,_ in gen:
                    if kind=='ping' and entered.is_set():break
                self.assertTrue(entered.is_set())
            finally:gen.close()
        self.assertTrue(exited.is_set());self.assertTrue(cancel.is_set());self.assertFalse(p.parent.exists());self.clean();self.assertEqual(len(self.engine.calls),1)
    def test_advertisement(self):
        self.assertTrue(self.call('/props')[1]['modalities']['adaptive_video'])
        self.runtime.adaptive=AdaptiveConfig()
        self.assertFalse(self.call('/props')[1]['modalities']['adaptive_video'])

    def test_truncated_and_oversized_call_batch(self):
        for script,cap,cfg in ((frame()[:-40],2048,AdaptiveConfig(enabled=True,final_reserve=128)),
                               (frame()+"\n"+frame(),2048,AdaptiveConfig(enabled=True,max_calls_per_round=1,final_reserve=128)),
                               (inspect(),300,AdaptiveConfig(enabled=True,final_reserve=128))):
            with self.subTest(script=script,cap=cap):
                self.engine.calls.clear();self.runtime.adaptive=cfg
                self.scripts(script,'Prior evidence only.')
                code,obj=self.call('/v1/chat/completions',self.chat(max_tokens=cap));self.assertEqual(code,200,obj)
                self.assert_native_growth([5,5]);self.assertEqual(obj['choices'][0]['message']['content'],'Prior evidence only.')
                self.assertEqual(obj['strata_video']['additional_views'],0)
                self.assertIn('not executed',self.prompt(1));self.assertLessEqual(obj['usage']['completion_tokens'],cap)
    def test_short_output_cap_uses_direct_video(self):
        self.scripts('Short.')
        code,obj=self.call('/v1/chat/completions',self.chat(max_tokens=32));self.assertEqual(code,200,obj)
        self.assert_native_growth([5]);self.assertNotIn('strata_video_',self.prompt(0));self.assertNotIn('strata_video',obj)
    def test_unset_output_cap_keeps_room(self):
        self.runtime.output_reserve=1024;self.scripts(frame(),'Done.')
        req=self.chat();req.pop('max_tokens')
        code,obj=self.call('/v1/chat/completions',req);self.assertEqual(code,200,obj);self.assert_native_growth([5,6])
        self.assertLessEqual(obj['usage']['completion_tokens'],1024)
    def test_tool_deadline_finishes_with_prior_evidence(self):
        self.runtime.adaptive=AdaptiveConfig(enabled=True,final_reserve=128,max_seconds=1)
        self.scripts(frame(),'Timed out; using existing view.')
        original=self.runtime.encode_selection
        def slow(svc,request,session,lease,need,max_bytes,token):
            if request.coverage:
                while not token.is_set():time.sleep(.01)
                token.check()
            return original(svc,request,session,lease,need,max_bytes,token)
        with patch.object(self.runtime,'encode_selection',side_effect=slow):
            code,obj=self.call('/v1/chat/completions',self.chat());self.assertEqual(code,200,obj)
        self.assert_native_growth([5,5]);self.assertIn('tool loop is finished',self.prompt(1));self.assertEqual(obj['strata_video']['additional_views'],0)
    def test_two_live_scopes_do_not_share_media(self):
        # Two independent prepare/run threads, with one request held in between.
        # Both reuse local name video_1 but never the same scope or staged files.
        first_ready=threading.Event();release=threading.Event();results={};errors=[]
        def first():
            try:
                req=self.chat();m,t,k=FE.openai_to_messages(req,allow_video=True)
                ids,thinking,n=self.svc.prepare(m,t,k,2048,req=req,cancel=threading.Event())
                req1=self.svc.embeddings.video;results['first']=(req1.sessions[0].id,req1.directory)
                first_ready.set();release.wait(5)
                self.assertTrue(req1.media[0].path.exists())
            except BaseException as e: errors.append(e);first_ready.set()
            finally:self.svc.drop_embeddings()
        thread=threading.Thread(target=first);thread.start()
        try:
            self.assertTrue(first_ready.wait(5));self.scripts(frame('video_2'),'Other video.')
            code,obj=self.call('/v1/chat/completions',self.chat([v6.video('second.mkv')]))
            self.assertEqual(code,200,obj);self.assertIn('video_session_not_found',self.prompt(1));self.assertEqual(obj['strata_video']['additional_views'],0)
            self.assertTrue(results['first'][1].exists())
            self.assertNotEqual(self.engine.calls[0][1].parent,results['first'][1]);self.assertEqual(len(self.runtime.manager._active),1)
        finally:release.set();thread.join(5)
        self.assertFalse(thread.is_alive());self.assertFalse(errors,errors);self.clean()
    def test_actual_engine_geni_rounds(self):
        from serve.server import StrataEngine
        worker=self.root/'v7-engine.py';wire=self.root/'v7-wire.jsonl';commands=[self.tok.encode(frame(),parse_special=True)+[248046],self.tok.encode('Wire complete.',parse_special=True)+[248046]]
        worker.write_text('#!'+sys.executable+'\n'+"""import sys,json
from pathlib import Path
print('READY 16384 stop native_video_records_v5',flush=True)
commands=json.loads(sys.argv[-1]); i=0; previous=None
for line in sys.stdin:
    if line.startswith('QUIT'):break
    if line.startswith('GENI '):
        f=line.split();p=Path(f[-2]);ids=list(map(int,f[-1].split(',')))
        assert previous is None or not previous.exists(), 'obsolete combined prefill retained'
        previous=p
        with open(sys.argv[-2],'a') as out:out.write(json.dumps({'ids':ids,'magic':p.read_bytes()[:4].decode(),'path':str(p)})+'\\n')
        tokens=commands[min(i,len(commands)-1)];i+=1
        for t in tokens:print('T '+str(t),flush=True)
        print('DONE '+str(len(tokens))+' 1 0 1 stop',flush=True)
""")
        worker.chmod(0o700);engine=StrataEngine(str(worker),[str(wire),json.dumps(commands)])
        old=self.svc.engine;self.svc.engine=engine
        try:
            code,obj=self.call('/v1/chat/completions',self.chat());self.assertEqual(code,200,obj)
            self.assertEqual(obj['choices'][0]['message']['content'],'Wire complete.')
            rows=[json.loads(l) for l in wire.read_text().splitlines()]
            self.assertEqual([r['magic'] for r in rows],['SVE5','SVE5']);self.assertEqual([r['ids'].count(VIDEO_PAD) for r in rows],[10,12]);self.assertEqual(obj['strata_video']['additional_views'],1)
            self.assertFalse(Path(rows[-1]['path']).parent.exists())
        finally:self.svc.engine=old;engine.close()
