"""V9 gates: bounded cache, real decoder/CPU tower, scripted LLM and CUDA IPC fixture.
No CUDA hardware inference is claimed. See the inherited V4/V5 qualification gates.
"""
from contextlib import closing
from dataclasses import replace
import os
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
from unittest.mock import patch

from serve import test_video_v6 as v6, test_video_v7 as v7, test_video_v8 as v8, test_video_v4 as v4
from serve.video_analysis import Region, MotionRegion
from serve.video_cache import BudgetLRU, DiskRows, VideoCacheConfig, RequestVideoCache, PairMemo, PairMiss
from serve.video_contract import VideoSelection, VideoLimits, VideoError, plan_selection
from serve.video_cpu import iter_cpu_embeddings
from serve.video_cuda import iter_cuda_embeddings
from serve.video_decoder import FFmpegVideoDecoder
from serve.video_ffmpeg_io import Cancellation, Child
from serve.video_runtime import NativeVideoRuntime, PAIR_OVERHEAD


class CacheUnits(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)

    def test_config_and_strict_caps(self):
        self.assertEqual(VideoCacheConfig.from_config(False),VideoCacheConfig(0,0,0))
        self.assertEqual(VideoCacheConfig.from_config({'frame_mib':0}).frame_mib,0)
        for raw in (True,1,[],{'frame_mib':True},{'frame_mib':-1},{'embedding_mib':2049},{'max_entries':0},{'unknown':1}):
            with self.subTest(raw=raw),self.assertRaises(VideoError):VideoCacheConfig.from_config(raw)

    def test_lru_bytes_entries_pinning_and_optout(self):
        c=BudgetLRU(10,2)
        self.assertTrue(c.put('a',b'a',4));self.assertTrue(c.put('b',b'b',4))
        self.assertEqual(c.get('a'),b'a');self.assertTrue(c.put('c',b'c',6,{'a'}))
        self.assertFalse(c.contains('b'));self.assertEqual(c.used,10)
        self.assertFalse(c.put('d',b'd',1,{'a','c'}))
        self.assertFalse(c.put('e',b'e',11));self.assertIsNone(c.get('b'))
        self.assertTrue(c.put('d',b'd',1));self.assertLessEqual(c.used,10)
        self.assertEqual(len(c.data),2);self.assertEqual(c.stats()['evictions'],2)
        c.clear();self.assertEqual(c.used,0);self.assertFalse(c.data)
        self.assertFalse(BudgetLRU(0,2).put('x',b'x',1))

    def test_disk_integrity_eviction_and_cancel(self):
        c=DiskRows(self.root,10240,2)
        self.assertTrue(c.put('a',b'a'*500,None));self.assertTrue(c.put('b',b'b'*500,None))
        self.assertEqual(c.get('a',500,None),b'a'*500)
        self.assertTrue(c.put('c',b'c'*500,None));self.assertFalse(c.contains('b'))
        self.assertLessEqual(c.stats()['bytes'],10240);self.assertEqual(len(list(self.root.iterdir())),2)
        row=c.lru.data['a'][0];row.path.write_bytes(b'x'*500)
        self.assertIsNone(c.get('a',500,None));self.assertEqual(c.stats()['corrupt'],1)
        self.assertFalse(row.path.exists())
        ev=threading.Event();ev.set()
        with self.assertRaisesRegex(VideoError,'video_cancelled'):c.get('c',500,ev)
        with self.assertRaisesRegex(VideoError,'video_cancelled'):c.put('d',b'd',ev)
        self.assertFalse(c.contains('d'))
        with patch('serve.video_cache.tempfile.mkstemp',side_effect=OSError('no space')):
            self.assertFalse(c.put('d',b'd',None))
        self.assertEqual(c.stats()['io_errors'],1)
        c.clear();self.assertFalse(list(self.root.iterdir()))

    def test_analysis_values_are_isolated_and_scope_cleanup(self):
        c=RequestVideoCache(self.root,VideoCacheConfig())
        c.analysis_put('k',{'track':[{'x':1}]});x=c.analysis_get('k');x['track'][0]['x']=99
        self.assertEqual(c.analysis_get('k'),{'track':[{'x':1}]})
        c.rows.put('a',b'a',None);c.frames.put('a',b'a',20)
        d=RequestVideoCache(self.root,VideoCacheConfig());self.assertIsNone(d.analysis_get('k'));self.assertFalse(d.rows.contains('a'))
        c.close();self.assertFalse(list(self.root.iterdir()));self.assertEqual(c.frames.used,0)

    def test_cuda_protocol_memo_hits_and_partial_worker(self):
        # Actual child IPC fixture; not a CUDA numerical test. Two pairs, one
        # cached. The real CUDA bridge still checks READY, cap and clean EOF.
        worker=self.root/'fake';worker.write_text('#!'+v4.sys.executable+'\n'+v4.FAKE);worker.chmod(0o755)
        cfg=v4.CudaVideoConfig(worker,self.root/'m',v4.G,v4.OUT,0,1,timeout_s=3)
        plan=v4.plan(4);refs=tuple((i,v4.sample(i).stamp) for i in range(4))
        rows=DiskRows(self.root,1<<20,8);m=PairMemo(rows,'fixture',refs,plan,cfg,None)
        baseline=list(iter_cuda_embeddings(iter(map(v4.sample,range(4))),plan,v4.M,cfg))
        rows.put(m.keys[0],baseline[0].rows_f32le,None)
        launches=[]
        got=list(iter_cuda_embeddings(iter(map(v4.sample,range(4))),plan,v4.M,cfg,memo=m,before_worker=lambda:launches.append(1)))
        self.assertEqual(launches,[1]);self.assertEqual([r.rows_f32le for r in got],[r.rows_f32le for r in baseline]);self.assertEqual(got[0].device_bytes,0);self.assertEqual(got[1].device_bytes,4096)
        self.assertTrue(m.all_present());self.assertEqual([r.rows_f32le for r in m.replay()],[r.rows_f32le for r in baseline])
        m.rollback();self.assertTrue(rows.contains(m.keys[0]));self.assertFalse(rows.contains(m.keys[1]));rows.clear()


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg required')
class DecoderCache(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.clip=self.root/'motion.mkv';v8.write_clip(self.clip,[v8.moving_pixels(16+4*i,16+2*i) for i in range(5)])
        self.cache=BudgetLRU(1<<20,64)
        self.d=FFmpegVideoDecoder(v8.G,cache=self.cache);self.addCleanup(self.d.close)
        self.asset=self.d.stage_local(self.clip)

    def plan(self,start=0,end=500000,rate=10,w=128,h=64):
        return plan_selection(VideoSelection(start,end,rate,1,w,h),self.asset.metadata,v8.G,VideoLimits())

    def test_overlap_decodes_only_misses_and_exact_repeat(self):
        d=self.d;a=self.asset
        p=self.plan(end=300000);q=self.plan(start=100000)
        with patch.object(d,'_selected',wraps=d._selected) as selected:
            first=list(d.decode(a,p));second=list(d.decode(a,q));again=list(d.decode(a,q))
        self.assertEqual([call.args[2] for call in selected.call_args_list],[(0,1,2),(3,4)])
        self.assertEqual(first[1:],second[:2]);self.assertEqual(second,again)
        with FFmpegVideoDecoder(v8.G) as uncached:
            b=uncached.stage_local(self.clip);self.assertEqual(second,list(uncached.decode(b,q)))
        self.assertEqual(self.cache.stats()['entries'],5);self.assertEqual(self.cache.stats()['hits'],6)

    def test_source_stream_raster_and_actual_roi_provenance(self):
        d=self.d;a=self.asset;p=self.plan(w=32,h=32)
        ref=d.sample_refs(a,p);left=Region(0,0,2500,5000);right=Region(2500,0,5000,5000)
        self.assertNotEqual(ref,d.sample_refs(a,p,left));self.assertNotEqual(d.sample_refs(a,p,left),d.sample_refs(a,p,right))
        self.assertNotEqual(ref,d.sample_refs(a,self.plan(w=64,h=32)))
        motion=MotionRegion(128,64,32,32,tuple((i,4*i,2*i) for i in range(5)))
        shifted=MotionRegion(128,64,32,32,tuple((i,4*i+1,2*i) for i in range(5)))
        self.assertNotEqual(d.sample_refs(a,p,motion),d.sample_refs(a,p,shifted))
        x=list(d.decode(a,p,region=motion));self.assertEqual(x,list(d.decode(a,p,region=motion)))
        # Different source contents under same locator must not reuse old frames.
        v8.write_clip(self.clip,[bytes(v8.W*v8.H*3)]*5);b=d.stage_local(self.clip)
        self.assertNotEqual(ref,d.sample_refs(b,p));self.assertNotEqual(x,list(d.decode(b,p,region=motion)))
        # The earlier authorized snapshot remains intact.
        self.assertEqual(x,list(d.decode(a,p,region=motion)))

    def test_cancel_and_failed_eof_do_not_publish_new_frames(self):
        d=self.d;a=self.asset;p=self.plan();ev=threading.Event()
        with closing(d.decode(a,p,cancel=ev)) as it:
            next(it);ev.set()
            with self.assertRaisesRegex(VideoError,'video_cancelled'):next(it)
        self.assertEqual(self.cache.stats()['entries'],0)
        original=d._selected
        def broken(*args,**kw):
            yield from original(*args,**kw)
            raise VideoError('video_decode_failed','failed final status')
        with patch.object(d,'_selected',side_effect=broken),self.assertRaisesRegex(VideoError,'video_decode_failed'):
            list(d.decode(a,p))
        self.assertEqual(self.cache.stats()['entries'],0)
        self.assertEqual(len(list(d.decode(a,p))),5)

    def test_repeated_targets_and_dynamic_crop_missing_ordinal(self):
        d=self.d;a=self.asset;p=self.plan(rate=20,w=32,h=32)
        refs=d.sample_refs(a,p);self.assertEqual(refs[0],refs[1]);self.assertEqual(len(refs),10)
        q=self.plan(rate=10,w=32,h=32);self.assertEqual(refs[::2],d.sample_refs(a,q))
        with self.assertRaisesRegex(VideoError,'invalid_video_region'):
            d.sample_refs(a,p,MotionRegion(128,64,32,32,((0,0,0),)))


@unittest.skipUnless(v6.BIN and v6.np is not None and shutil.which('ffmpeg') and shutil.which('ffprobe'),'CPU worker required')
class RuntimeCache(unittest.TestCase):
    setUpClass=classmethod(v8.API.setUpClass.__func__);tearDownClass=classmethod(v6.API.tearDownClass.__func__)
    setUp=v7.API.setUp;tearDown=v7.API.tearDown;call=v7.API.call;clean=v7.API.clean
    chat=v7.API.chat;responses=v7.API.responses;scripts=v7.API.scripts;prompt=v7.API.prompt;assert_native_growth=v7.API.assert_native_growth

    def state(self,selection=None,clip='vfr.mkv'):
        req=self.chat([v6.video(clip,selection=selection or v6.SEL)])
        m,t,k=v6.FE.openai_to_messages(req,allow_video=True)
        self.svc.prepare(m,t,k,2048,req=req,cancel=threading.Event())
        return self.svc.embeddings.video

    def encode(self,r,sel,region=None):
        session=r.sessions[0];p=plan_selection(sel,session.asset.metadata,self.runtime.encoder.geometry,self.runtime.manager.limits)
        with r.scope.reserve(session.id,sel,overhead_tokens=p.grid_thw[0]*PAIR_OVERHEAD) as lease:
            v,c,e=self.runtime.encode_selection(self.svc,r,session,lease,p.visual_tokens_estimate+p.grid_thw[0]*PAIR_OVERHEAD,
                                               self.runtime.max_bytes,threading.Event(),region=region)
            try:return v.path.read_bytes(),v.ids,c,e
            finally:v.path.unlink(missing_ok=True)

    def test_full_replay_no_decoder_or_worker_and_cleanup(self):
        r=self.state();sel=VideoSelection(**v6.SEL);original=r.media[0].path.read_bytes()
        self.assertGreater(r.cache.rows.stats()['entries'],0)
        with patch.object(r.decoder,'decode',side_effect=AssertionError('decoded a full cache hit')),patch('serve.video_runtime.iter_cpu_embeddings',side_effect=AssertionError('started encoder on full hit')):
            data,ids,c,e=self.encode(r,sel)
        self.assertEqual(data,original);self.assertEqual(ids,r.media[0].ids);self.assertEqual(r.cache.full_replays,1)
        self.assertEqual(c['sample_count'],9);self.assertEqual(e['ordinals'],r.sample_evidence[0]['ordinals'])
        self.assertEqual(r.scope.budget().frames_admitted,18) # a hit never bypasses work admission
        directory=r.directory;self.svc.drop_embeddings();self.assertFalse(directory.exists());self.assertEqual(r.cache.rows.stats()['bytes'],0)

    def test_partial_pair_reuse_is_byte_exact_against_uncached(self):
        sel=VideoSelection(0,400000,10,1,64,32);r=self.state(vars(sel),'motion.mkv');q=replace(sel,end_us=500000)
        stats=r.cache.rows.stats();self.assertEqual(stats['entries'],2)
        writes=[];real_write=Child.write_exact
        def write(child,data):writes.append(len(data));return real_write(child,data)
        with patch.object(Child,'write_exact',write):actual=self.encode(r,q)
        self.assertEqual(len(writes),2) # one new pair only, not all three
        self.assertEqual(r.cache.rows.stats()['hits']-stats['hits'],2)
        self.assertEqual(r.cache.rows.stats()['entries'],3)
        self.svc.drop_embeddings();self.runtime.cache_config=VideoCacheConfig.from_config(False)
        r2=self.state(vars(sel),'motion.mkv');expected=self.encode(r2,q)
        self.assertEqual(actual,expected);self.assertEqual(r2.cache.rows.stats()['entries'],0)

    def test_different_fps_same_source_pair_rebuilds_current_metadata(self):
        r=self.state();sel=VideoSelection(300001,300002,1,1,64,32);first=self.encode(r,sel)
        q=replace(sel,start_us=310000,end_us=330000,fps_num=60)
        # VFR 300ms frame remains active: 2 target samples become one identical pair.
        with patch.object(r.decoder,'decode',side_effect=AssertionError('same source pair was decoded')):
            second=self.encode(r,q)
        self.assertEqual(first[:2],second[:2]);self.assertEqual(first[2]['sample_count'],1);self.assertEqual(second[2]['sample_count'],2)
        self.assertEqual(second[2]['selection'],vars(q))

    def test_corrupt_row_recomputes_and_encoder_change_fails_closed(self):
        r=self.state();sel=VideoSelection(**v6.SEL);original=r.media[0].path.read_bytes()
        row=next(iter(r.cache.rows.lru.data.values()))[0];row.path.write_bytes(b'bad')
        data,_,_,_=self.encode(r,sel);self.assertEqual(data,original);self.assertEqual(r.cache.rows.stats()['corrupt'],1)
        # Simulate operator hot replacement without touching shared test weights.
        copy=r.directory/'changed.gguf';shutil.copyfile(self.runtime.encoder.mmproj,copy)
        self.runtime.encoder=replace(self.runtime.encoder,mmproj=copy)
        with self.assertRaisesRegex(VideoError,'encoder or projector changed'):self.encode(r,sel)

    def test_encoder_failure_rolls_back_new_disk_rows(self):
        r=self.state();sel=VideoSelection(0,300000,10,1,32,32);keys=set(r.cache.rows.lru.data)
        def bad(*a,**k):
            with closing(iter_cpu_embeddings(*a,**k)) as g:
                yield from g
                raise VideoError('video_encode_failed','test worker final error')
        with patch('serve.video_runtime.iter_cpu_embeddings',side_effect=bad),self.assertRaisesRegex(VideoError,'video_encode_failed'):
            self.encode(r,sel)
        self.assertEqual(set(r.cache.rows.lru.data),keys);self.assertEqual(len(list(r.directory.glob('v9-row-*'))),len(keys))

    def test_scripted_model_repeated_views_and_analysis_diagnostics(self):
        exact=v7.inspect(start_us=0,end_us=900000)
        scenes=v8.API.scenes()
        self.scripts(exact,scenes,scenes,'Final.')
        code,obj=self.call('/v1/chat/completions',self.chat(max_tokens=4096));self.assertEqual(code,200,obj)
        d=obj['strata_video'];self.assertEqual(d['additional_views'],1);self.assertEqual(d['cache']['full_embedding_replays'],1)
        self.assertEqual(d['cache']['analysis']['hits'],1);self.assertEqual(d['cache']['analysis']['misses'],1)
        self.assertEqual(d['prompt_tokens_reused'],0);self.assertEqual(d['prompt_tokens_processed'],d['prompt_tokens_seen']) # mock only
        self.assert_native_growth([5,10,10,10])
        self.assertEqual(self.engine.calls[1][3],self.engine.calls[0][3]*2)
        # New HTTP request may not reuse any of the private V9 entries.
        self.engine.calls.clear();self.scripts('Final.')
        code,obj=self.call('/v1/chat/completions',self.chat());self.assertEqual(code,200,obj)
        self.assertEqual(obj['strata_video']['cache']['full_embedding_replays'],0)
        # Within a fresh selection VFR can repeat the same pair; cold misses
        # must equal the number of distinct rows, not zero across the request.
        stats=obj['strata_video']['cache']['embedding_pairs']
        self.assertEqual(stats['misses'],stats['entries']);self.assertEqual(stats['hits']+stats['misses'],5)
        self.clean()

    def test_cached_track_metadata_can_create_independent_track_ids(self):
        # Byte-tokenizer fixture is much less compact than Qwen4; reserve room
        # for two complete 5-row metadata replies plus a native tracked view.
        self.engine.max_context=32768
        track=v8.API.track(end_us=500000,samples=5,search_bp=1000,max_error_bp=1000)
        sel=vars(VideoSelection(0,100000,1,1,128,64))
        self.scripts(track,track,v7.call(v8.TRACK_VIEW,video_id='video_1',track_id='track_2',width=32,height=32),'Done.')
        code,obj=self.call('/v1/responses',self.responses(input=[{'role':'user','content':[v6.video('motion.mkv',selection=sel,kind='input_video')]}],max_output_tokens=4096))
        self.assertEqual(code,200,obj);self.assertIn('"track_id":"track_1"',self.prompt(1));self.assertIn('"track_id":"track_2"',self.prompt(2))
        self.assertEqual(obj['strata_video']['cache']['analysis']['hits'],1);self.assert_native_growth([1,1,1,4])
