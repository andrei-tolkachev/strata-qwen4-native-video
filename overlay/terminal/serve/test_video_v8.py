"""V8: region/cut/track/gap unit, real-video and scripted-LLM integration gates."""
from contextlib import closing
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import json
import random
import shutil
import subprocess
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from serve.video_analysis import Region, MotionRegion, analysis_selection, missing_ranges, scene_candidates, track_region
from serve.video_contract import (DecodedFrame, FrameStamp, VideoError, VideoSelection,
                                  VideoGeometry, VideoLimits, VideoMetadata, StagedVideo, plan_selection)
from serve.video_decoder import FFmpegVideoDecoder
from serve.video_ffmpeg_io import Cancellation
from serve.video_sessions import VideoSessionManager
from serve import test_video_v6 as v6, test_video_v7 as v7

G=VideoGeometry(16,2,2)
W,H=128,64
ROI=Region(1250,2500,2500,5000)  # 16x16, at (16,16)
ZOOM='strata_video_zoom'; SCENES='strata_video_scenes'; TRACK='strata_video_track'; GAPS='strata_video_gaps'; TRACK_VIEW='strata_video_track_view'

def frame(i,rgb,w=W,h=H):
    return DecodedFrame(FrameStamp(i,i*100,i*100000),w,h,rgb)

def moving_pixels(x,y,*,clone=None,visible=True):
    rng=random.Random(44); pattern=bytes(rng.randrange(32,256) for _ in range(16*16*3))
    rgb=bytearray(W*H*3)
    if visible:
        for xx,yy in ((x,y),) if clone is None else ((x,y),clone):
            for k in range(16):
                j=((yy+k)*W+xx)*3
                rgb[j:j+48]=pattern[k*48:(k+1)*48]
    return bytes(rgb)


def write_clip(path, images, w=W,h=H):
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
                    '-video_size',f'{w}x{h}','-framerate','10','-i','pipe:0','-c:v','ffv1','-pix_fmt','bgr0',str(path)],
                   input=b''.join(images),check=True,timeout=20)

class Contracts(unittest.TestCase):
    def test_region_exact_rounding_and_validation(self):
        self.assertEqual(ROI.pixels(W,H),(16,16,16,16))
        self.assertEqual(Region(0,0,10000,10000).pixels(641,479),(0,0,641,479))
        self.assertEqual(Region(9999,9999,10000,10000).pixels(641,479),(640,478,1,1))
        for args in ((True,0,100,100),(0,0,0,100),(0,0,100,-1),(0,0,10001,100), (1,0,0,100)):
            with self.subTest(args=args), self.assertRaises(VideoError): Region(*args)
        for w,h in ((128,64),(641,479),(32,32)):
            r=Region.from_pixels(1,2,w-1,h-2,w,h);x,y,cw,ch=r.pixels(w,h)
            self.assertLessEqual(x,1);self.assertLessEqual(y,2);self.assertEqual(x+cw,w);self.assertEqual(y+ch,h)

    def test_multilevel_config_can_retain_v7(self):
        c=v7.AdaptiveController(v7.AdaptiveConfig(enabled=True,multilevel=False),[],[],{})
        self.assertEqual(len(c.internal_names),6);self.assertNotIn(ZOOM,c.internal_names)
        self.assertNotIn('track_view',c.messages[0]['content'])
        with self.assertRaises(VideoError):v7.AdaptiveConfig(enabled=True,multilevel=1)

    def test_motion_region_validation(self):
        r=MotionRegion(W,H,16,16,((1,16,16),(2,20,20)))
        m=VideoMetadata(1000000,W,H,0,1,1000,0)
        self.assertEqual(r.for_ordinals(m,(2,)),((20,20),))
        for bad in (((1,16,16),(1,20,20)),((0,120,0),),((0,0,-1),),()):
            with self.subTest(bad=bad),self.assertRaises(VideoError):MotionRegion(W,H,16,16,bad)
        with self.assertRaises(VideoError):r.for_ordinals(m,(0,))
        with self.assertRaises(VideoError):r.for_ordinals(replace(m,width=64),(1,))

    def test_analysis_samples_bounded_long_short_and_portrait(self):
        for duration in (1,500001,86400*1000000):
            for aspect in (Fraction(16,9),Fraction(9,16),Fraction(1,1000)):
                m=VideoMetadata(duration,64,32,0,1,1000,0)
                sel=analysis_selection(SimpleNamespace(metadata=m),SimpleNamespace(display_aspect=aspect),G,VideoLimits(),
                                        {'start_us':0,'end_us':duration,'samples':128})
                p=plan_selection(sel,m,G,VideoLimits())
                self.assertLessEqual(len(p.targets_us),128);self.assertLessEqual(max(sel.width,sel.height),128)
                self.assertTrue(all(0<=x<duration for x in p.targets_us))
        with self.assertRaises(VideoError):
            analysis_selection(SimpleNamespace(metadata=m),SimpleNamespace(display_aspect=aspect),G,VideoLimits(),
                               {'start_us':0,'end_us':1000000,'samples':33},tracking=True)

    def test_exact_gaps_ignore_roi_low_res_and_duplicate_samples(self):
        views=[{'roi':None,'long_edge':64,'ordinals':(0,0,2,6)}, {'roi':vars(ROI),'long_edge':512,'ordinals':(1,3,4)},
               {'roi':None,'long_edge':32,'ordinals':(1,5,8)}, {'roi':None,'long_edge':96,'ordinals':(2,7)}]
        self.assertEqual(missing_ranges(10,views,64),(4,[(1,1),(3,5),(8,9)]))
        self.assertEqual(missing_ranges(10,views,32),(7,[(3,4),(9,9)]))
        self.assertEqual(missing_ranges(10,views,1024),(0,[(0,9)]))
        self.assertEqual(missing_ranges(10,[{'roi':None,'long_edge':64,'ordinals':tuple(range(10))}],64),(10,[]))
        self.assertEqual(missing_ranges(5_200_000,[],1),(0,[(0,5_199_999)]))

    def test_scene_brackets_duplicate_and_bound(self):
        a=frame(0,bytes(W*H*3));b=frame(2,bytes([255])*W*H*3);c=frame(4,bytes([240])*W*H*3)
        r=scene_candidates(iter((a,a,b,c)),2000,Cancellation())
        self.assertEqual(r['unique_samples'],3);self.assertEqual(r['candidate_count'],1)
        self.assertEqual(r['candidates'][0],{'after':{'ordinal':0,'pts':0,'time_us':0},
                         'at_or_before':{'ordinal':2,'pts':200,'time_us':200000},'change_bp':10000})
        frames=(frame(i,bytes([255*(i%2)])*W*H*3) for i in range(40))
        r=scene_candidates(frames,100,Cancellation());self.assertEqual(r['candidate_count'],39);self.assertEqual(len(r['candidates']),32);self.assertTrue(r['truncated'])

    def test_translation_repeated_frames_and_lost(self):
        seq=[frame(i,moving_pixels(16+4*i,16+2*i)) for i in range(4)]
        lost=frame(4,moving_pixels(0,0,visible=False))
        r=track_region(iter([seq[0],seq[0],*seq[1:],lost,frame(5,moving_pixels(36,26))]),ROI,1000,1000,Cancellation())
        self.assertEqual(r['unique_samples'],6);self.assertEqual(len(r['track']),4)
        for i,row in enumerate(r['track']):
            self.assertEqual(row['roi'],vars(Region.from_pixels(16+4*i,16+2*i,16,16,W,H)))
            self.assertEqual(row['error_bp'],0)
        self.assertEqual(r['lost']['stamp']['ordinal'],4);self.assertEqual(r['lost']['reason'],'appearance_mismatch');self.assertFalse(r['track_complete'])
        self.assertFalse(track_region(iter((seq[0],seq[0])),ROI,1000,1000,Cancellation())['track_complete'])

    def test_ambiguity_low_texture_and_cancel(self):
        a=frame(0,moving_pixels(16,16));b=frame(1,moving_pixels(0,16,clone=(32,16)))
        r=track_region(iter((a,b)),ROI,2500,1000,Cancellation());self.assertEqual(r['lost']['reason'],'ambiguous_match')
        r=track_region(iter((frame(0,bytes(W*H*3)),)),ROI,1000,1000,Cancellation());self.assertEqual(r['lost']['reason'],'low_texture')
        ev=threading.Event();ev.set()
        for fn,args in ((track_region,(ROI,1000,1000)),(scene_candidates,(1000,))):
            with self.subTest(fn=fn.__name__),self.assertRaisesRegex(VideoError,'video_cancelled'):fn(iter((a,b)),*args,Cancellation(ev))

@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg required')
class RealVideo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.addClassCleanup(cls.tmp.cleanup)
        cls.root=Path(cls.tmp.name);cls.clip=cls.root/'motion.mkv'
        cls.images=[moving_pixels(16+4*i,16+2*i) for i in range(5)]
        write_clip(cls.clip,cls.images)
        cls.cuts=cls.root/'cuts.mkv';write_clip(cls.cuts,[bytes([255*(i>=2)])*W*H*3 for i in range(5)])

    def test_native_roi_crop_pixels_and_pts(self):
        with FFmpegVideoDecoder(G) as d:
            a=d.stage_local(self.clip);region=Region(2500,2500,5000,7500)
            p=plan_selection(VideoSelection(0,500000,10,1,32,32),a.metadata,G,VideoLimits())
            frames=list(d.decode(a,p,region=region));self.assertEqual(len(frames),5)
            for i,f in enumerate(frames):
                expected=b''.join(self.images[i][((16+y)*W+32)*3:((16+y)*W+64)*3] for y in range(32))
                self.assertEqual(f.rgb,expected);self.assertEqual(f.stamp,d.frame_stamp(a,i))
            # Bad region fails closed. Decoder remains usable.
            with self.assertRaises(VideoError):list(d.decode(a,p,region={'x':0}))
            self.assertEqual(len(list(d.decode(a,p))),5)
            with self.assertRaises(VideoError):d.frame_stamp(a,5)

    def test_real_cut_and_track(self):
        with FFmpegVideoDecoder(G) as d:
            a=d.stage_local(self.clip);p=plan_selection(VideoSelection(0,500000,10,1,W,H),a.metadata,G,VideoLimits())
            with closing(d.decode(a,p)) as frames:r=track_region(frames,ROI,1000,1000,Cancellation())
            self.assertEqual(len(r['track']),5);self.assertIsNone(r['lost'])
            for i,row in enumerate(r['track']):self.assertEqual(row['roi'],vars(Region.from_pixels(16+4*i,16+2*i,16,16,W,H)))
            b=d.stage_local(self.cuts);p=plan_selection(VideoSelection(0,500000,10,1,W,H),b.metadata,G,VideoLimits())
            with closing(d.decode(b,p)) as frames:r=scene_candidates(frames,3000,Cancellation())
            self.assertEqual(r['candidate_count'],1);self.assertEqual(r['candidates'][0]['after']['time_us'],100000)
            self.assertEqual(r['candidates'][0]['at_or_before']['time_us'],200000)

    def test_moving_crop_from_native_source_exact_pixels_and_repeated_pts(self):
        with FFmpegVideoDecoder(G) as d:
            a=d.stage_local(self.clip);p=plan_selection(VideoSelection(0,500000,20,1,W,H),a.metadata,G,VideoLimits())
            with closing(d.decode(a,p)) as frames:r=track_region(frames,ROI,1000,1000,Cancellation())
            self.assertTrue(r['track_complete']);motion=MotionRegion.from_track(a.metadata,r['track'])
            self.assertEqual(motion.positions,tuple((i,16+4*i,16+2*i) for i in range(5)))
            # Native worker accepts aligned 32x32; use a 32x32 moving source crop
            # to verify pixel-exact dynamic filter with no resize approximation.
            motion=MotionRegion(W,H,32,32,tuple((i,8+4*i,8+2*i) for i in range(5)))
            sel=replace(p.selection,width=32,height=32);p=plan_selection(sel,a.metadata,G,VideoLimits())
            frames=list(d.decode(a,p,region=motion));self.assertEqual(len(frames),10)
            for i,f in enumerate(frames):
                k=i//2;x,y=8+4*k,8+2*k
                expected=b''.join(self.images[k][((y+j)*W+x)*3:((y+j)*W+x+32)*3] for j in range(32))
                self.assertEqual(f.rgb,expected);self.assertEqual(f.stamp.ordinal,k)
            self.assertIs(frames[0],frames[1])
            with self.assertRaises(VideoError):list(d.decode(a,p,region=MotionRegion(W,H,32,32,((0,0,0),))))

    def test_roi_after_rotation(self):
        base=self.root/'crop-original.mp4';rot=self.root/'crop-rotated.mp4'
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(self.clip),'-c:v','libx264','-pix_fmt','yuv420p',str(base)],check=True,timeout=20)
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-display_rotation','90','-i',str(base),'-c','copy',str(rot)],check=True,timeout=20)
        raw=subprocess.check_output(['ffmpeg','-hide_banner','-loglevel','error','-i',str(rot),'-vf','format=rgb24','-c:v','rawvideo','-threads','1','-pix_fmt','rgb24','-f','rawvideo','pipe:1'],timeout=20)
        with FFmpegVideoDecoder(G) as d:
            a=d.stage_local(rot);self.assertEqual((a.metadata.width,a.metadata.height),(H,W))
            p=plan_selection(VideoSelection(0,500000,10,1,32,32),a.metadata,G,VideoLimits());reg=Region(0,2500,5000,5000)
            for f in d.decode(a,p,region=reg):
                src=raw[f.stamp.ordinal*W*H*3:(f.stamp.ordinal+1)*W*H*3]
                expected=b''.join(src[((32+y)*H)*3:((32+y)*H+32)*3] for y in range(32))
                self.assertEqual(f.rgb,expected)

    def test_analysis_lease_charges_work_not_context(self):
        lim=replace(VideoLimits(),max_frames_per_selection=5,max_frames_per_scope=5,max_selections_per_scope=1)
        with FFmpegVideoDecoder(G,lim) as d:
            a=d.stage_local(self.clip);mgr=VideoSessionManager(G,lim)
            with mgr.open(context_tokens=2,existing_prompt_tokens=0,output_reserve=1) as scope:
                s=scope.register(a);sel=VideoSelection(0,500000,10,1,W,H)
                with scope.reserve_analysis(s.id,sel) as lease:
                    self.assertEqual(scope.budget().remaining_tokens,1)
                    self.assertEqual(scope.budget().reserved_tokens,0)
                    self.assertEqual(scope.budget().frames_admitted,5)
                    with self.assertRaises(VideoError):lease.commit(1)
                    with self.assertRaises(VideoError):scope.reserve_analysis(s.id,sel)
                self.assertEqual(scope.budget().inflight,0)
                self.assertEqual(scope.budget().remaining_tokens,1)
                with self.assertRaises(VideoError):scope.reserve_analysis(s.id,sel)

    def test_roi_cancel_releases_decoder(self):
        with FFmpegVideoDecoder(G) as d:
            a=d.stage_local(self.clip);p=plan_selection(VideoSelection(0,500000,10,1,32,32),a.metadata,G,VideoLimits())
            ev=threading.Event()
            with closing(d.decode(a,p,cancel=ev,region=ROI)) as frames:
                next(frames);ev.set()
                with self.assertRaises(VideoError):next(frames)
            self.assertEqual(len(list(d.decode(a,p,region=ROI))),5)

@unittest.skipUnless(v6.BIN and v6.np is not None and shutil.which('ffmpeg') and shutil.which('ffprobe'),'CPU worker required')
class API(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v6.API.setUpClass.__func__(cls)
        write_clip(cls.media/'motion.mkv',[moving_pixels(16+4*i,16+2*i) for i in range(5)])
        write_clip(cls.media/'blank.mkv',[bytes(W*H*3)]*5)
    tearDownClass=classmethod(v6.API.tearDownClass.__func__)
    setUp=v7.API.setUp;tearDown=v7.API.tearDown;call=v7.API.call;clean=v7.API.clean
    chat=v7.API.chat;responses=v7.API.responses;scripts=v7.API.scripts;prompt=v7.API.prompt;assert_native_growth=v7.API.assert_native_growth
    @staticmethod
    def zoom(**kw):
        return v7.call(ZOOM,**{'video_id':'video_1','start_us':100000,'end_us':500000,'fps_num':10,'fps_den':1,'width':32,'height':32,
                               'x0_bp':0,'y0_bp':0,'x1_bp':5000,'y1_bp':10000,**kw})
    @staticmethod
    def scenes(**kw):return v7.call(SCENES,**{'video_id':'video_1','start_us':0,'end_us':900000,'samples':8,'threshold_bp':100,**kw})
    @staticmethod
    def track(**kw):return v7.call(TRACK,**{'video_id':'video_1','start_us':0,'end_us':900000,'samples':5,**vars(ROI),'search_bp':1000,'max_error_bp':1500,**kw})
    @staticmethod
    def gaps(**kw):return v7.call(GAPS,**{'video_id':'video_1','min_long_edge':64,**kw})

    def test_zoom_native_diff_and_gaps_exclude_roi(self):
        # Initial view samples a single full frame. Zoom later frames at higher
        # resolution; gap report must still count only that first full frame.
        sel={**v6.SEL,'end_us':100000,'fps_num':1}
        self.scripts(self.zoom(),self.gaps(),'Final crop analysis.')
        code,obj=self.call('/v1/chat/completions',self.chat([v6.video(selection=sel)]))
        self.assertEqual(code,200,obj);self.assert_native_growth([1,3,3])
        self.assertIn('"source_crop_xywh":[0,0,32,32]',self.prompt(1));self.assertIn('"viewed_full_frames":1',self.prompt(2))
        self.assertEqual(obj['strata_video']['additional_views'],1)
        self.assertEqual(obj['strata_video']['views'][-1]['roi'],{'x0_bp':0,'y0_bp':0,'x1_bp':5000,'y1_bp':10000})

    def test_metadata_then_refine_responses(self):
        self.scripts(self.scenes()+'\n'+self.track(),self.zoom(),'Reviewed motion.')
        code,obj=self.call('/v1/responses',self.responses())
        self.assertEqual(code,200,obj);self.assert_native_growth([5,5,7])
        self.assertIn('"metadata_only":true',self.prompt(1));self.assertIn('"candidates":',self.prompt(1));self.assertIn('"track":',self.prompt(1))
        self.assertIn('"source_crop_xywh":',self.prompt(2))
        self.assertEqual(obj['strata_video']['additional_views'],1)

    def test_invalid_args_no_visual_or_metadata_work(self):
        self.scripts(self.zoom(x1_bp=0)+'\n'+self.scenes(samples=129)+'\n'+self.track(video_id='video_2')+'\n'+self.gaps(min_long_edge=0),'No extra evidence.')
        code,obj=self.call('/v1/chat/completions',self.chat());self.assertEqual(code,200,obj);self.assert_native_growth([5,5]);p=self.prompt(1)
        self.assertIn('invalid_video_region',p);self.assertIn('invalid_video_parameter',p);self.assertIn('video_session_not_found',p)
        self.assertEqual(obj['strata_video']['additional_views'],0)

    def test_track_view_native_and_scoped(self):
        sel={**v6.SEL,'end_us':100000,'fps_num':1,'width':128,'height':64}
        track=self.track(end_us=500000,samples=5,search_bp=1000,max_error_bp=1000)
        view=v7.call(TRACK_VIEW,video_id='video_1',track_id='track_1',width=32,height=32)
        self.scripts(track,view,self.gaps(min_long_edge=64),'Followed source motion.')
        code,obj=self.call('/v1/chat/completions',self.chat([v6.video('motion.mkv',selection=sel)]))
        self.assertEqual(code,200,obj);self.assert_native_growth([1,1,4,4]);self.assertIn('"track_id":"track_1"',self.prompt(1))
        self.assertIn('"source_crop_first_xywh":[16,16,16,16]',self.prompt(2));self.assertIn('"source_crop_last_xywh":[32,24,16,16]',self.prompt(2))
        self.assertIn('"viewed_full_frames":1',self.prompt(3));self.assertEqual(obj['strata_video']['views'][-1]['track_id'],'track_1')
        # The same public ID in a new request has no authority.
        self.engine.calls.clear();self.scripts(view,'No stale track.')
        code,obj=self.call('/v1/chat/completions',self.chat([v6.video('motion.mkv',selection=sel)]))
        self.assertEqual(code,200,obj);self.assert_native_growth([1,1]);self.assertIn('video_track_not_found',self.prompt(1))

    def test_lost_track_has_no_view_and_wrong_video_id_is_rejected(self):
        sel={**v6.SEL,'end_us':100000,'fps_num':1,'width':128,'height':64}
        self.scripts(self.track(end_us=500000,samples=5),v7.call(TRACK_VIEW,video_id='video_1',track_id='track_1',width=32,height=32),'Track lost.')
        code,obj=self.call('/v1/chat/completions',self.chat([v6.video('blank.mkv',selection=sel)]))
        self.assertEqual(code,200,obj);self.assert_native_growth([1,1,1]);self.assertIn('"track_complete":false',self.prompt(1));self.assertIn('video_track_not_found',self.prompt(2))
        self.engine.calls.clear();self.scripts(self.track(end_us=500000,samples=5),v7.call(TRACK_VIEW,video_id='video_2',track_id='track_1',width=32,height=32),'Track belongs to first video.')
        code,obj=self.call('/v1/chat/completions',self.chat([v6.video('motion.mkv',selection=sel),v6.video('blank.mkv',selection=sel)]))
        self.assertEqual(code,200,obj);self.assert_native_growth([2,2,2]);self.assertIn('"track_complete":true',self.prompt(1));self.assertIn('video_track_not_found',self.prompt(2))

    def test_analysis_consumes_shared_work_budget(self):
        self.runtime.manager._limits=replace(self.runtime.manager.limits,max_frames_per_scope=14,max_frames_per_selection=14)
        self.scripts(self.scenes(samples=5),self.scenes(samples=3),'Budget ended.')
        code,obj=self.call('/v1/chat/completions',self.chat());self.assertEqual(code,200,obj);self.assert_native_growth([5,5,5]);p=self.prompt(2)
        self.assertIn('video_limit',p)
        self.assertEqual(obj['strata_video']['additional_views'],0)

if __name__=='__main__': unittest.main()
