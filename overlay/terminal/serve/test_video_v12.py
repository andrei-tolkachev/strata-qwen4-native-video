"""V12 audit regressions. Real host binaries; no CUDA or LLM claimed."""
import os
import struct
import subprocess
import tempfile
from pathlib import Path

import pytest
from serve import test_video_v3 as v3


@pytest.mark.parametrize('mode', ['cpu', 'ref'])
def test_poisoned_projector_never_publishes_embedding(mode):
    if not v3.BIN or v3.np is None:
        pytest.skip('compiled CPU worker and numpy required')
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)/'poison.gguf'
        weights = v3.make_model(p, 0)
        bias = weights['mm.2.bias'].astype('<f4').tobytes()
        original = p.read_bytes()
        assert original.count(bias) == 1
        p.write_bytes(original.replace(bias, struct.pack('<f', float('nan'))*(len(bias)//4)))
        data = v3.sample(0).rgb + v3.sample(1).rgb
        run = subprocess.run([v3.BIN, str(p), str(v3.W), str(v3.H), '2', mode], input=data, capture_output=True, timeout=60)
        assert run.returncode != 0
        assert run.stdout == b''
        assert b'nonfinite video embedding' in run.stderr, run.stderr


def test_framed_worker_never_acknowledges_nan():
    worker = os.environ.get('STRATA_VIDEO_V10_WIRE_PROBE')
    if not worker:
        pytest.skip('compiled V10 wire probe required')
    data = b'PAIR' + v3.sample(0).rgb + v3.sample(1).rgb + b'DONE'
    run = subprocess.run([worker, 'nonfinite'], input=data, capture_output=True, timeout=10)
    assert run.returncode != 0
    assert run.stdout == b''


def test_qualification_fixture_and_sampling(tmp_path):
    from tools.qualify_video_v12 import make_event_clip, observed_events
    from serve.video_contract import VideoGeometry, VideoLimits, VideoSelection, plan_selection
    from serve.video_decoder import FFmpegVideoDecoder
    path = tmp_path/'events.mkv'
    make_event_clip(path, ('RED','GREEN'))
    g, limits = VideoGeometry(16,2,2), VideoLimits()
    with FFmpegVideoDecoder(g, limits) as decoder:
        asset = decoder.stage_local(path)
        plan = plan_selection(VideoSelection(0,6_000_000,1,1,64,32),asset.metadata,g,limits)
        frames = list(decoder.decode(asset,plan))
    assert len(frames) == 6
    assert max(frames[0].rgb) < 20
    assert frames[2].rgb[0] > 180 and frames[2].rgb[1] < 60
    assert frames[4].rgb[1] > 180 and frames[4].rgb[0] < 60
    view = dict(video_id='video_1', selection=dict(start_us=0,end_us=6_000_000,fps_num=1,fps_den=1),first_source_us=0,last_source_us=5_000_000,sample_count=6)
    diag = dict(mode='adaptive_native_sve5',additional_views=1,generation_rounds=2,initial_views=1,views=[{},view])
    assert observed_events(diag) == {1,2}
    view['sample_count'] = 3
    assert observed_events(diag) == {1}


def test_qualification_rejects_leaked_tools_and_nonloopback():
    from tools.qualify_video_v12 import parse_completion, LocalHTTP, observed_events
    import json
    with pytest.raises(RuntimeError, match='loopback'):
        LocalHTTP('http://192.0.2.1:8080',1)
    with pytest.raises(RuntimeError, match='escaped'):
        parse_completion(json.dumps({'choices':[{'message':{'tool_calls':[{}]}}]}),False)
    with pytest.raises(RuntimeError, match='incomplete'):
        parse_completion('data: {}\n\n',True)
    with pytest.raises(RuntimeError, match='additional'):
        observed_events({'mode':'adaptive_native_sve5','additional_views':0})
