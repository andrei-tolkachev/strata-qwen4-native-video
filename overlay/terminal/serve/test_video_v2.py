"""V2 qualification on generated real video; no model weights or external media."""
from __future__ import annotations

from contextlib import closing
from dataclasses import replace
import hashlib
from fractions import Fraction
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from serve.video_contract import VideoError, VideoGeometry, VideoLimits, VideoMetadata, VideoSelection, plan_selection
from serve.video_decoder import FFmpegVideoDecoder, DecoderLimits, _Index
from array import array
from serve.video_ffmpeg_io import Child, Cancellation
from serve.video_sessions import VideoSessionManager

G = VideoGeometry(16, 2, 2)
L = VideoLimits()
W, H = 160, 96


class PipeTests(unittest.TestCase):
    def test_watchdog_cancels_paused_reader_and_reaps_worker(self):
        event = threading.Event()
        with Child([sys.executable, '-c', 'import os\nwhile True: os.write(1,b"x"*65536)'],
                   cancel=Cancellation(event), deadline=time.monotonic()+10) as child:
            self.assertEqual(child.read_exact(32), b'x'*32)
            event.set()
            child.proc.wait(timeout=3)
            with self.assertRaisesRegex(VideoError, 'video_cancelled'):
                child.read_exact(1)
        self.assertTrue(all(not t.is_alive() for t in child.threads))
        self.assertIsNotNone(child.proc.poll())

    def test_exact_fractional_and_negative_pts_index(self):
        # Synthetic edge case independent of muxers that normalize negative PTS.
        m=VideoMetadata(10,32,32,0,1,3_000_000,-12)
        idx=_Index(array('q',[-12,-11,-9,-8,0]),array('I',[0,3]),m,None)
        self.assertEqual([idx.stamp(i).presentation_us for i in range(5)],[0,0,1,1,4])
        self.assertEqual([idx.ordinal_at(i) for i in range(5)],[1,3,3,3,4])

    def test_deadline_kills_worker(self):
        with Child([sys.executable, '-c', 'import time; time.sleep(20)'],
                   cancel=Cancellation(), deadline=time.monotonic()+0.25) as child:
            with self.assertRaisesRegex(VideoError, 'video_timeout'):
                child.read_exact(1)
        self.assertIsNotNone(child.proc.poll())

    def test_stdout_cap_and_bad_worker(self):
        with Child([sys.executable, '-c', 'print("x"*100000)'],
                   cancel=Cancellation(), deadline=time.monotonic()+5) as child:
            with self.assertRaisesRegex(VideoError, 'video_limit'):
                child.read_all(1024)
        with Child([sys.executable, '-c', 'import sys; print("local secret", file=sys.stderr); sys.exit(3)'],
                   cancel=Cancellation(), deadline=time.monotonic()+5) as child:
            with self.assertRaisesRegex(VideoError, 'video_decode_failed') as error:
                child.read_all(1024)
            self.assertNotIn('local secret', str(error.exception))


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg/ffprobe not installed')
class RealVideo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='strata-v2-tests-')
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.cfr = cls.root/'cfr.mp4'
        cls.opengop = cls.root/'open-gop.mp4'
        cls.vfr = cls.root/'vfr.mkv'
        cls.dup = cls.root/'duplicate.mkv'
        cls.offset = cls.root/'offset.mp4'
        cls.rotated = cls.root/'rotated.mp4'
        cls.multi = cls.root/'multi.mkv'
        cls.sar = cls.root/'sar.mkv'
        cls.hdr = cls.root/'hdr.mkv'
        cls.audio = cls.root/'audio.wav'
        cls.webm = cls.root/'clip.webm'
        cls._make('-f','lavfi','-i','testsrc2=size=160x96:rate=10:duration=6',
                  '-c:v','libx264','-g','10','-bf','2','-pix_fmt','yuv420p',str(cls.cfr))
        cls._make('-f','lavfi','-i','testsrc2=size=160x96:rate=10:duration=6',
                  '-c:v','libx264','-x264-params','open-gop=1:keyint=10:min-keyint=10:scenecut=0',
                  '-bf','3','-pix_fmt','yuv420p',str(cls.opengop))
        cls._make('-f','lavfi','-i','testsrc2=size=160x96:rate=10:duration=2',
                  '-vf',"select='not(mod(n,3))+eq(n,1)+eq(n,8)'",'-c:v','ffv1','-fps_mode','passthrough',str(cls.vfr))
        cls._make('-f','lavfi','-i','testsrc2=size=160x96:rate=10:duration=1',
                  '-vf',"setpts='floor(N/2)*2'",'-c:v','ffv1','-fps_mode','passthrough',str(cls.dup))
        cls._make('-i',str(cls.cfr),'-c','copy','-output_ts_offset','3.25',str(cls.offset))
        cls._make('-display_rotation','90','-i',str(cls.cfr),'-c','copy',str(cls.rotated))
        cls._make('-i',str(cls.cfr),'-f','lavfi','-i','color=red:size=160x96:rate=10:duration=2',
                  '-f','lavfi','-i','sine=frequency=440:duration=2','-map','2:a','-map','0:v','-map','1:v',
                  '-c:a','pcm_s16le','-c:v','ffv1',str(cls.multi))
        cls._make('-f','lavfi','-i','testsrc2=size=160x96:rate=5:duration=1','-vf','setsar=2/1',
                  '-c:v','ffv1',str(cls.sar))
        cls._make('-f','lavfi','-i','testsrc2=size=160x96:rate=5:duration=1',
                  '-vf','setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc',
                  '-c:v','ffv1',str(cls.hdr))
        cls._make('-f','lavfi','-i','sine=frequency=440:duration=1',str(cls.audio))
        cls._make('-f','lavfi','-i','testsrc2=size=160x96:rate=5:duration=2','-c:v','libvpx-vp9',str(cls.webm))

    @classmethod
    def _make(cls,*args):
        subprocess.run(['ffmpeg','-hide_banner','-v','error','-y','-filter_threads','1',*args[:-1],
                        '-threads','2',args[-1]],check=True,capture_output=True,timeout=30)

    def _reference(self, path, width=W, height=H, stream=0):
        # Independent sequential decode; no seek, no select, no use of Strata index.
        raw = subprocess.check_output(['ffmpeg','-hide_banner','-nostdin','-v','error','-threads','2','-i',str(path),
            '-map',f'0:{stream}','-an','-sn','-dn','-filter_threads','1','-vf',f'scale={width}:{height}:flags=bilinear,setsar=1,format=rgb24',
            '-fps_mode','passthrough','-c:v','rawvideo','-threads','1','-pix_fmt','rgb24','-f','rawvideo','pipe:1'], timeout=30)
        size = width*height*3
        self.assertEqual(len(raw)%size,0)
        return [raw[i:i+size] for i in range(0,len(raw),size)]

    def _plan(self, asset, start, end, fps=10, den=1, w=W, h=H, limits=L):
        return plan_selection(VideoSelection(start,end,fps,den,w,h), asset.metadata, G, limits)

    def _check_pixels(self, frames, reference):
        for f in frames:
            self.assertEqual(f.rgb, reference[f.stamp.ordinal])

    def test_cfr_bframes_seek_and_repeated_random_access(self):
        ref = self._reference(self.cfr)
        with FFmpegVideoDecoder(G) as d:
            a = d.stage_local(self.cfr)
            self.assertEqual(a.metadata.duration_us,6_000_000)
            self.assertEqual(d.info(a).frame_count,60)
            self.assertEqual(a.sha256,hashlib.sha256(self.cfr.read_bytes()).hexdigest())
            # Include a backwards jump after a late seek. All RGB bytes must equal full decode.
            with patch.object(d,'_decode_run',wraps=d._decode_run) as run:
                for start,end,fps,den in ((4_100_000,5_800_000,24,1),(100_000,450_000,30,1),
                                          (2_700_000,3_800_000,30000,1001),(5_999_999,6_000_000,1,1)):
                    p=self._plan(a,start,end,fps,den)
                    f=list(d.decode(a,p))
                    self.assertEqual([x.stamp.ordinal for x in f],[t//100_000 for t in p.targets_us])
                    self._check_pixels(f,ref)
                self.assertTrue(any(c.args[-1] is not None for c in run.call_args_list),'fast seek never exercised')

    def test_open_gop_preroll_matches_sequential(self):
        ref=self._reference(self.opengop)
        with FFmpegVideoDecoder(G) as d:
            a=d.stage_local(self.opengop)
            for start in (2_000_000,3_000_000,4_000_000,5_000_000):
                p=self._plan(a,start,min(start+700_000,a.metadata.duration_us),20)
                self._check_pixels(list(d.decode(a,p)),ref)

    def test_seek_fallback_preserves_already_emitted_prefix(self):
        with FFmpegVideoDecoder(G) as d:
            a=d.stage_local(self.cfr); p=self._plan(a,4_000_000,4_500_000)
            real=d._decode_run
            attempts=[]
            def simulate(record,plan,ordinals,token,deadline,seek):
                attempts.append((ordinals,seek))
                if seek is not None:
                    with closing(real(record,plan,ordinals,token,deadline,seek)) as it:
                        yield next(it)
                    raise VideoError('video_seek_mismatch','injected seek failure')
                yield from real(record,plan,ordinals,token,deadline,seek)
            with patch.object(d,'_decode_run',side_effect=simulate):
                frames=list(d.decode(a,p))
            self.assertEqual(len(attempts),2)
            self.assertIsNotNone(attempts[0][1]); self.assertIsNone(attempts[1][1])
            self.assertEqual(attempts[1][0],attempts[0][0][1:])
            self.assertEqual([f.stamp.ordinal for f in frames],list(range(40,45)))
            self._check_pixels(frames,self._reference(self.cfr))

    def test_vfr_active_frame_exact_boundaries_and_reuse(self):
        with FFmpegVideoDecoder(G) as d:
            a=d.stage_local(self.vfr); self.assertEqual(d.info(a).frame_count,9)
            self.assertEqual(a.metadata.duration_us,1_900_000)
            frames=list(d.decode(a,self._plan(a,0,1_900_000)))
            self.assertEqual([f.stamp.ordinal for f in frames],[0,1,1,2,2,2,3,3,4,5,5,5,6,6,6,7,7,7,8])
            self.assertIs(frames[1],frames[2]); self.assertIs(frames[3],frames[5])
            self._check_pixels(frames,self._reference(self.vfr))
            for t,ordinal in ((299_999,1),(300_000,2),(300_001,2)):
                f=list(d.decode(a,self._plan(a,t,t+1,1)))[0]
                self.assertEqual(f.stamp.ordinal,ordinal)

    def test_duplicate_pts_choose_last_ordinal(self):
        with FFmpegVideoDecoder(G) as d:
            a=d.stage_local(self.dup)
            self.assertEqual(d.info(a).frame_count,10)
            # Matroska muxers can also emit a final duration. Keep the same
            # inclusive last-PTS interval on either FFmpeg version.
            self.assertGreaterEqual(a.metadata.duration_us,800_001)
            frames=list(d.decode(a,self._plan(a,0,800_001)))
            self.assertEqual([f.stamp.ordinal for f in frames],[1,1,3,3,5,5,7,7,9])
            self._check_pixels(frames,self._reference(self.dup))

    def test_nonzero_pts_and_absolute_seek(self):
        with FFmpegVideoDecoder(G) as d:
            a=d.stage_local(self.offset)
            self.assertGreater(a.metadata.start_pts,0)
            self.assertEqual(a.metadata.duration_us,6_000_000)
            p=self._plan(a,4_000_000,5_000_000)
            frames=list(d.decode(a,p))
            self.assertEqual([f.stamp.presentation_us for f in frames],list(p.targets_us))
            self.assertEqual([f.stamp.ordinal for f in frames],list(range(40,50)))
            self._check_pixels(frames,self._reference(self.offset))

    def test_rotation_and_sar(self):
        with FFmpegVideoDecoder(G) as d:
            a=d.stage_local(self.rotated)
            self.assertEqual((a.metadata.width,a.metadata.height),(H,W))
            self.assertEqual(d.info(a).rotation,90)
            f=list(d.decode(a,self._plan(a,4_000_000,4_500_000,w=H,h=W)))
            self._check_pixels(f,self._reference(self.rotated,H,W))
            b=d.stage_local(self.sar)
            self.assertEqual(d.info(b).display_aspect, Fraction(10,3))

    def test_multiple_streams_and_webm(self):
        with FFmpegVideoDecoder(G) as d:
            a=d.stage_local(self.multi)
            b=d.stage_local(self.multi,stream_index=2)
            self.assertEqual((a.metadata.stream_index,b.metadata.stream_index),(1,2))
            f=list(d.decode(b,self._plan(b,0,1_000_000)))
            self._check_pixels(f,self._reference(self.multi,stream=2))
            c=d.stage_local(self.webm)
            self.assertEqual(d.info(c).codec,'vp9')
            f=list(d.decode(c,self._plan(c,0,c.metadata.duration_us,5)))
            self._check_pixels(f,self._reference(self.webm))

    def test_staging_snapshot_and_scope_isolation(self):
        src=self.root/'mutable.mp4'; shutil.copyfile(self.cfr,src)
        with FFmpegVideoDecoder(G) as d, FFmpegVideoDecoder(G) as other:
            a=d.stage_local(src); src.write_bytes(b'changed')
            f=list(d.decode(a,self._plan(a,0,100_000)))
            self._check_pixels(f,self._reference(self.cfr))
            with self.assertRaisesRegex(VideoError,'video_not_found'):
                list(other.decode(a,self._plan(a,0,100_000)))
            with self.assertRaisesRegex(VideoError,'video_not_found'):
                d.info(replace(a,sha256='a'*64))
            with self.assertRaisesRegex(VideoError,'invalid_video_parameter'):
                list(d.decode(a,replace(self._plan(a,0,100_000),targets_us=(1,))))
            private=Path(d._dir.name); self.assertTrue(private.is_dir())
        self.assertFalse(private.exists())

    def test_invalid_sources_and_limits_clean_up(self):
        bad=self.root/'invalid.mp4'; bad.write_bytes(b'not a video')
        playlist=self.root/'list.txt'; playlist.write_text(f"ffconcat version 1.0\nfile '{self.cfr}'\n")
        symlink=self.root/'symlink.mp4'
        if hasattr(os,'symlink'):
            try: symlink.symlink_to(self.cfr)
            except OSError: pass
        with FFmpegVideoDecoder(G) as d:
            for path in (bad,playlist,self.audio, self.hdr, Path('relative.mp4'), 'https://example.com/video.mp4',symlink):
                with self.subTest(path=str(path)):
                    with self.assertRaises(VideoError) as cm:
                        d.stage_local(path)
                    self.assertNotIn(str(path),str(cm.exception))
                    self.assertEqual(list(Path(d._dir.name).iterdir()),[])
            with self.assertRaisesRegex(VideoError,'video_unsupported'):
                d.stage_local(self.hdr)
            with self.assertRaisesRegex(VideoError,'invalid_video_source'):
                d.stage_local(self.cfr,stream_index=5)
        for limits, io in ((replace(L,max_source_bytes=1),DecoderLimits()),
                           (replace(L,max_source_pixels=100),DecoderLimits()),
                           (replace(L,max_duration_us=1_000_000),DecoderLimits()),
                           (L,DecoderLimits(max_index_frames=3)),(L,DecoderLimits(max_total_staged_bytes=10))):
            with FFmpegVideoDecoder(G,limits,io_limits=io) as d:
                with self.subTest(limits=limits,io=io),self.assertRaises(VideoError):
                    d.stage_local(self.cfr)
                self.assertEqual(list(Path(d._dir.name).iterdir()),[])

    def test_staging_retains_scope_admission_until_worker_exit(self):
        manager=VideoSessionManager(G,replace(L,max_scopes=1))
        with manager.open(context_tokens=1000,existing_prompt_tokens=0,output_reserve=10) as scope:
            with scope.staging():
                with self.assertRaisesRegex(VideoError,'video_limit'):
                    with scope.staging():
                        pass
                scope.close()
                self.assertTrue(scope.is_set())
                with self.assertRaisesRegex(VideoError,'video_limit'):
                    manager.open(context_tokens=1000,existing_prompt_tokens=0,output_reserve=10)
            with manager.open(context_tokens=1000,existing_prompt_tokens=0,output_reserve=10):
                pass

    def test_scope_and_lease_cancellation_and_early_close(self):
        manager=VideoSessionManager(G,replace(L,max_scopes=1))
        scope=manager.open(context_tokens=10000,existing_prompt_tokens=0,output_reserve=100)
        with scope, FFmpegVideoDecoder(G) as d:
            with scope.staging():
                a=d.stage_local(self.cfr,cancel=scope)
                s=scope.register(a)
            with scope.reserve(s.id,VideoSelection(0,5_000_000,10,1,W,H),overhead_tokens=0) as lease:
                with closing(d.decode(a,lease.plan,lease)) as it:
                    next(it)
                    with self.assertRaisesRegex(VideoError,'video_limit'):
                        d.stage_local(self.vfr)
                    scope.close()
                    self.assertTrue(lease.is_set())
                    with self.assertRaisesRegex(VideoError,'video_cancelled'):
                        next(it)
                with self.assertRaisesRegex(VideoError,'video_limit'):
                    manager.open(context_tokens=1000,existing_prompt_tokens=0,output_reserve=10)
            with manager.open(context_tokens=1000,existing_prompt_tokens=0,output_reserve=10):
                pass
        with FFmpegVideoDecoder(G) as d:
            a=d.stage_local(self.cfr)
            with closing(d.decode(a,self._plan(a,0,5_000_000))) as it:
                next(it)
            self.assertEqual(len(list(d.decode(a,self._plan(a,0,100_000)))),1)
            event=threading.Event();event.set()
            with self.assertRaisesRegex(VideoError,'video_cancelled'):
                d.stage_local(self.vfr,cancel=event)


if __name__=='__main__':
    unittest.main()
