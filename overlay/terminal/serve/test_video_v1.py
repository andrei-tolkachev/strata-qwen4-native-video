"""Native-video V1 contract, isolation, accounting, and API fail-closed gates. No weights/GPU."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import http.client
import json
from pathlib import Path
import threading
import unittest

from serve.video_contract import (DecodedFrame, FrameStamp, StagedVideo, VideoError, VideoGeometry,
                                  VideoLimits, VideoMetadata, VideoSelection, VideoSource,
                                  checked_frames, plan_selection)
from serve.video_sessions import VideoSessionManager

G = VideoGeometry(16, 2, 2)
M = VideoMetadata(120_000_000, 1920, 1080, 0, 1, 90_000, -900)
A = StagedVideo('a'*32, 'b'*64, 1024, M)
S = VideoSelection(0, 2_000_000, 2, 1, 320, 192)


class Contracts(unittest.TestCase):
    def test_sources(self):
        for kind in ('input_video', 'video_url', 'video'):
            for value in ('file:///media/test.mp4', {'url': 'https://example.com/video.mp4?key=x'}):
                self.assertEqual(VideoSource.from_part({'type': kind, kind: value}).url,
                                 value['url'] if isinstance(value, dict) else value)
        for value in (None, 0, {}, '', '/etc/passwd', 'ftp://example.com/a', 'file://remote/a',
                      'https://user:pass@example.com/a', 'https://example.com:xyz/a', 'https://example.com/a\n',
                      'http://[invalid', 'https://example.com/a#x', 'https://example.com\\a', 'data:video/mp4;base64,AA'):
            with self.subTest(value=value), self.assertRaisesRegex(VideoError, 'invalid_video_source'):
                VideoSource.from_part({'type': 'input_video', 'input_video': value})
        self.assertNotIn('secret', repr(VideoSource('https://example.com/a?key=secret')))

    def test_pts_nonzero_and_negative_origin(self):
        self.assertEqual(M.presentation_us(-900), 0)
        self.assertEqual(M.presentation_us(89100), 1_000_000)
        self.assertEqual(M.presentation_us(-901), -12)
        FrameStamp(0, -900, 0).validate(M)
        with self.assertRaisesRegex(VideoError, 'invalid_video_timestamp'):
            FrameStamp(1, 89100, 1).validate(M)

    def test_rational_sampling(self):
        p = plan_selection(VideoSelection(5, 1_000_005, 30000, 1001, 320, 192), M, G, VideoLimits())
        self.assertEqual(len(p.targets_us), 30)
        self.assertEqual(p.targets_us[:3], (5, 33371, 66738))
        self.assertLess(p.targets_us[-1], 1_000_005)
        self.assertEqual(p.grid_thw, (15, 6, 10))
        self.assertEqual(p.visual_tokens_estimate, 900)

    def test_odd_and_single_frame_grid(self):
        for end, grid in ((1, (1, 6, 10)), (1_500_000, (2, 6, 10)), (2_000_000, (2, 6, 10))):
            p = plan_selection(replace(S, end_us=end), M, G, VideoLimits())
            self.assertEqual(p.grid_thw, grid)
            self.assertEqual(p.rgb_bytes, len(p.targets_us) * 320 * 192 * 3)

    def test_wire_and_strict_types(self):
        self.assertEqual(VideoSelection.from_wire(vars(S)), S)
        self.assertEqual(replace(S, fps_num=4, fps_den=2), S)
        for val in (dict(vars(S), width=True), dict(vars(S), start_us=0.0), dict(vars(S), fps_den=0),
                    dict(vars(S), path='/tmp/a'), {}, None):
            with self.subTest(val=val), self.assertRaises(VideoError):
                VideoSelection.from_wire(val)
        with self.assertRaises(VideoError):
            VideoGeometry(16, 2, 1)
        with self.assertRaises(VideoError):
            StagedVideo('../tmp/a', 'b'*64, 1024, M)

    def test_reject_limits_before_allocation(self):
        for selection, limits in ((replace(S, end_us=M.duration_us+1), VideoLimits()),
                                  (replace(S, fps_num=61), VideoLimits()),
                                  (replace(S, end_us=M.duration_us, fps_num=60), VideoLimits()),
                                  (replace(S, width=321), VideoLimits()),
                                  (replace(S, width=8192), VideoLimits(max_prepared_pixels=100_000)),
                                  (S, VideoLimits(max_batch_rgb_bytes=10))):
            with self.subTest(selection=selection), self.assertRaises(VideoError):
                plan_selection(selection, M, G, limits)

    def test_stream_validation_vfr_and_duplicates(self):
        plan = plan_selection(S, M, G, VideoLimits())
        rgb = bytes(320 * 192 * 3)
        f0 = DecodedFrame(FrameStamp(0, -900, 0), 320, 192, rgb)
        f1 = DecodedFrame(FrameStamp(1, 89100, 1_000_000), 320, 192, rgb)
        expected = [f0, f0, f1, f1]
        self.assertEqual(list(checked_frames(iter(expected), plan, M)), expected)
        for frames in ([f0], expected + [f1], [f0, f1, f1, f1], [f0, f0, f1, f0],
                       [f0, f0, DecodedFrame(FrameStamp(1, 89100, 0), 320, 192, rgb), f1]):
            with self.subTest(n=len(frames)), self.assertRaises(VideoError):
                list(checked_frames(iter(frames), plan, M))
        with self.assertRaises(VideoError):
            DecodedFrame(f0.stamp, 320, 192, b'')
        closed = []
        def decode():
            try:
                yield from expected
            finally:
                closed.append(True)
        stream = checked_frames(decode(), plan, M)
        next(stream); stream.close()
        self.assertEqual(closed, [True])


class Sessions(unittest.TestCase):
    def open(self, m, limit=1024):
        return m.open(context_tokens=limit, existing_prompt_tokens=100, output_reserve=200, safety_reserve=24)

    def test_accounting_commit_and_release(self):
        with self.open(VideoSessionManager(G)) as scope:
            sid = scope.register(A).id
            self.assertEqual(scope.budget().remaining_tokens, 700)
            with scope.reserve(sid, S, overhead_tokens=10) as work:
                self.assertEqual(scope.budget().reserved_tokens, 130)
                work.commit(125)
                with self.assertRaises(VideoError):
                    work.commit(125)
            self.assertEqual(scope.budget().remaining_tokens, 575)
            with scope.reserve(sid, S, overhead_tokens=0):
                self.assertEqual(scope.budget().remaining_tokens, 455)
            self.assertEqual(scope.budget().remaining_tokens, 575)
            self.assertEqual(scope.budget().frames_admitted, 8)
            self.assertEqual(scope.budget().selections_admitted, 2)

    def test_failed_commit_cannot_overfill_context(self):
        with self.open(VideoSessionManager(G)) as scope:
            sid = scope.register(A).id
            with scope.reserve(sid, S, overhead_tokens=0) as work:
                with self.assertRaisesRegex(VideoError, 'video_context_limit'):
                    work.commit(121)
                self.assertEqual(scope.budget().committed_tokens, 0)
            with self.assertRaisesRegex(VideoError, 'video_context_limit'):
                scope.reserve(sid, S, overhead_tokens=581)
            self.assertEqual(scope.budget().selections_admitted, 1)

    def test_isolation_and_closed_scope(self):
        m = VideoSessionManager(G)
        with self.open(m) as left, self.open(m) as right:
            sid = left.register(A).id
            self.assertNotEqual(sid, right.register(A).id)
            with self.assertRaisesRegex(VideoError, 'video_not_found'):
                right.get(sid)
            work = left.reserve(sid, S, overhead_tokens=0)
            left.close()
            with self.assertRaisesRegex(VideoError, 'video_scope_closed'):
                work.commit(120)
            work.close(); left.close()
            self.assertEqual(right.budget().remaining_tokens, 700)

    def test_caps_and_cleanup(self):
        m = VideoSessionManager(G, VideoLimits(max_scopes=1, max_videos=1, max_frames_per_selection=4,
                                max_frames_per_scope=8, max_selections_per_scope=2))
        with self.open(m) as scope:
            with self.assertRaises(VideoError):
                self.open(m)
            with self.assertRaises(VideoError):
                scope.register(replace(A, size_bytes=m.limits.max_source_bytes + 1))
            sid = scope.register(A).id
            with self.assertRaises(VideoError):
                scope.register(A)
            for _ in range(2):
                with scope.reserve(sid, S, overhead_tokens=0):
                    with self.assertRaises(VideoError):
                        scope.reserve(sid, S, overhead_tokens=0)
            with self.assertRaises(VideoError):
                scope.reserve(sid, S, overhead_tokens=0)
        with self.open(m):
            pass
        with self.assertRaises(VideoError):
            m.open(context_tokens=100, existing_prompt_tokens=80, output_reserve=20)

    def test_cancellation_holds_admission_until_worker_exits(self):
        m = VideoSessionManager(G, VideoLimits(max_scopes=1))
        scope = self.open(m)
        sid = scope.register(A).id
        lease = scope.reserve(sid, S, overhead_tokens=0)
        scope.close()
        with self.assertRaisesRegex(VideoError, 'video_limit'):
            self.open(m)
        with self.assertRaisesRegex(VideoError, 'video_scope_closed'):
            lease.commit(120)
        lease.close()
        with self.open(m):
            pass

    def test_committed_worker_still_holds_admission(self):
        with self.open(VideoSessionManager(G)) as scope:
            sid = scope.register(A).id
            with scope.reserve(sid, S, overhead_tokens=0) as lease:
                lease.commit(120)
                self.assertEqual(scope.budget().inflight, 1)
                with self.assertRaisesRegex(VideoError, 'video_limit'):
                    scope.reserve(sid, S, overhead_tokens=0)
            self.assertEqual(scope.budget().inflight, 0)

    def test_concurrent_reservations_are_atomic(self):
        m = VideoSessionManager(G, VideoLimits(max_inflight_selections=4))
        with self.open(m, limit=524) as scope:
            sid = scope.register(A).id
            barrier = threading.Barrier(8)
            def attempt(_):
                barrier.wait()
                try:
                    return scope.reserve(sid, S, overhead_tokens=0)
                except VideoError:
                    return None
            with ThreadPoolExecutor(max_workers=8) as pool:
                leases = [x for x in pool.map(attempt, range(8)) if x is not None]
            self.assertEqual(len(leases), 1)
            leases[0].close()
            self.assertEqual(scope.budget().remaining_tokens, 200)


class ApiGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from serve.frontend import ChatTemplate
        from serve.server import ByteTokenizer, MockEngine, Service, serve
        tok = ByteTokenizer()
        cls.svc = Service(MockEngine(tok, 'ok', max_context=4096), tok,
                          ChatTemplate(Path(__file__).with_name('chat_template.jinja')))
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown(); cls.httpd.server_close()

    def call(self, path, body=None):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        try:
            c.request('GET' if body is None else 'POST', path, body=None if body is None else json.dumps(body),
                      headers={'Content-Type': 'application/json'})
            response = c.getresponse()
            return response.status, json.loads(response.read())
        finally:
            c.close()

    def test_video_parts_fail_closed_all_routes(self):
        for kind in ('input_video', 'video_url', 'video'):
            parts = [{'type':'text','text':'describe'}, {'type':kind, kind:{'url':'file:///secret.mp4'}}]
            messages = [{'role':'user','content':parts}]
            for path, body in (('/v1/chat/completions', {'messages':messages,'max_tokens':8}),
                               ('/v1/messages', {'messages':messages,'max_tokens':8}),
                               ('/v1/messages/count_tokens', {'messages':messages}),
                               ('/v1/responses', {'input':messages,'max_output_tokens':8})):
                with self.subTest(kind=kind,path=path):
                    status, obj = self.call(path, body)
                    self.assertEqual(status, 400, obj)
                    self.assertIn('native_video_unavailable', obj['error']['message'])
                    self.assertNotIn('secret.mp4', json.dumps(obj))

    def test_text_and_capabilities_unchanged(self):
        status, obj = self.call('/v1/models')
        self.assertEqual(status, 200)
        self.assertNotIn('video', obj['data'][0]['architecture']['input_modalities'])
        status, obj = self.call('/v1/chat/completions', {'messages':[{'role':'user','content':'hello'}], 'max_tokens':8})
        self.assertEqual(status, 200, obj)


if __name__ == '__main__':
    unittest.main()
