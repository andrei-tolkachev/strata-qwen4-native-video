#!/usr/bin/env python3
"""V12 target-machine qualification: real mmproj parity and resident adaptive HTTP.

Never installs, starts or stops services. Use a dedicated test instance and a
private operator-owned media root, not a production service.
Report PASS only if all selected assertions execute. Host-only tests are separate.
"""
from __future__ import annotations

import argparse
import http.client
import ipaddress
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def write_report(out, data):
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def parity(args, report):
    import numpy as np
    from serve.video_contract import VideoGeometry, VideoLimits, VideoSelection, plan_selection
    from serve.video_decoder import FFmpegVideoDecoder
    from serve.video_cpu import CpuVideoConfig, iter_cpu_embeddings
    from serve.video_cuda import CudaVideoConfig, iter_cuda_embeddings
    g = VideoGeometry(16, 2, 2)
    limits = VideoLimits()
    require(args.width % 32 == args.height % 32 == 0 and 32 <= args.width <= 384 and 32 <= args.height <= 384,
            'parity fixture raster must be aligned, 32..384 per side')
    require(1 <= args.seconds <= 4 and 1 <= args.fps <= 4, 'parity fixture bounded to 16 frames')
    require(0 < args.min_cosine <= 1 and 0 < args.max_relative_l2 <= 1, 'invalid parity thresholds')
    cfg_cpu = CpuVideoConfig(args.cpu_worker.resolve(strict=True), args.mmproj.resolve(strict=True), g, 2048,
                             threads=args.threads, timeout_s=args.timeout)
    cfg_gpu = CudaVideoConfig(args.cuda_worker.resolve(strict=True), cfg_cpu.mmproj, g, 2048, args.device,
                              args.vram_mib, timeout_s=args.timeout)
    from dataclasses import replace
    with FFmpegVideoDecoder(g, limits) as decoder:
        asset = decoder.stage_local(args.video.resolve(strict=True))
        plan = plan_selection(VideoSelection(0, min(asset.metadata.duration_us, args.seconds * 1_000_000),
                              args.fps, 1, args.width, args.height), asset.metadata, g, limits)
        frames = tuple(decoder.decode(asset, plan))
    require(len({f.stamp.ordinal for f in frames}) >= 2, 'need two different source frames')
    require(len({f.rgb for f in frames}) >= 2, 'need visibly different source frames')
    report['grid_thw'] = list(plan.grid_thw)
    report['source_pts'] = [f.stamp.pts for f in frames]
    report['thresholds'] = {'min_cosine': args.min_cosine, 'max_relative_l2': args.max_relative_l2}
    def run(config, encoder):
        start = time.monotonic()
        rows = list(encoder(iter(frames), plan, asset.metadata, config))
        require(len(rows) == plan.grid_thw[0], 'wrong number of native pairs')
        for i, row in enumerate(rows):
            require(row.index == i and row.first_stamp == frames[2*i].stamp and
                    row.second_stamp == frames[min(2*i+1, len(frames)-1)].stamp,
                    'embedding provenance differs from decoded input')
        values = np.concatenate([np.frombuffer(row.rows_f32le, '<f4').reshape(-1, 2048) for row in rows]).astype(np.float64)
        require(values.shape == (plan.visual_tokens_estimate, 2048) and np.isfinite(values).all(), 'wrong shape or nonfinite rows')
        return values, {'seconds': time.monotonic()-start, 'peak_tracked_device_bytes': max(row.device_bytes for row in rows)}
    cpu, report['cpu'] = run(cfg_cpu, iter_cpu_embeddings)
    def compare(ref, actual, label):
        nr = np.linalg.norm(ref, axis=1); na = np.linalg.norm(actual, axis=1)
        require((nr > 1e-12).all() and (na > 1e-12).all(), 'degenerate vision output')
        cosine = np.sum(ref*actual, axis=1)/(nr*na)
        rel = np.linalg.norm(ref-actual, axis=1)/nr
        stats = {'min_cosine': float(cosine.min()), 'max_relative_l2': float(rel.max()),
                 'max_abs': float(np.abs(ref-actual).max()), 'rows': len(ref)}
        report[label] = stats
        require(stats['min_cosine'] >= args.min_cosine and stats['max_relative_l2'] <= args.max_relative_l2,
                label + ' numerical tolerance failed; inspect report')
    gpu, report['cuda_svc4'] = run(cfg_gpu, iter_cuda_embeddings)
    compare(cpu, gpu, 'cpu_vs_svc4')
    rgb, report['cuda_svcx'] = run(replace(cfg_gpu, rgb8=True), iter_cuda_embeddings)
    compare(cpu, rgb, 'cpu_vs_svcx')
    compare(gpu, rgb, 'svc4_vs_svcx')


def make_event_clip(path, order):
    """Six seconds CFR 8fps, H.264 SDR (NVDEC-compatible). Initial sample entirely black."""
    colors = {'RED': (240, 15, 15), 'GREEN': (15, 240, 15), 'BLACK': (0, 0, 0)}
    frames = {c: bytes(rgb)*256*160 for c, rgb in colors.items()}
    raw = b''.join(frames[order[0] if 16 <= i < 24 else order[1] if 32 <= i < 40 else 'BLACK'] for i in range(48))
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24',
                    '-s','256x160','-r','8','-i','pipe:0','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','12','-preset','fast','-g','8','-threads','2','-bf','0',str(path)],
                   input=raw, check=True, timeout=60)


class LocalHTTP:
    def __init__(self, base, timeout):
        url = urlsplit(base)
        require(url.scheme == 'http' and url.hostname and not url.username and not url.password and
                url.path in ('','/') and not url.query and not url.fragment,
                'use an explicit dedicated loopback HTTP origin')
        require(ipaddress.ip_address(url.hostname).is_loopback, 'only literal loopback addresses permitted')
        self.host, self.port, self.timeout = url.hostname, url.port or 80, timeout
        self.key = os.environ.get('STRATA_V12_API_KEY')

    def request(self, method, path, body=None):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        headers = {'Content-Type': 'application/json'}
        if self.key:
            headers['Authorization'] = 'Bearer '+self.key
        try:
            conn.request(method, path, None if body is None else json.dumps(body).encode(), headers)
            response = conn.getresponse()
            raw = response.read(8*1024**2+1)
            require(len(raw) <= 8*1024**2, 'qualification HTTP response too large')
            return response.status, raw.decode('utf-8')
        finally:
            conn.close()


def parse_completion(raw, streaming):
    if not streaming:
        obj = json.loads(raw)
        require('error' not in obj and len(obj['choices']) == 1, 'bad completion')
        choice = obj['choices'][0]
        msg = choice['message']
        require(not msg.get('tool_calls'), 'internal tool call escaped to client')
        return msg.get('content') or '', choice.get('finish_reason'), obj.get('strata_video'), obj.get('usage')
    chunks = [line[6:] for line in raw.splitlines() if line.startswith('data: ')]
    require(chunks and chunks[-1] == '[DONE]', 'incomplete SSE')
    text, finish, diag, usage = '', None, None, None
    for payload in chunks[:-1]:
        obj = json.loads(payload)
        require('error' not in obj, 'SSE returned an error')
        for choice in obj.get('choices', []):
            delta = choice.get('delta', {})
            require(not delta.get('tool_calls'), 'internal tool call escaped to SSE')
            text += delta.get('content') or ''
            finish = choice.get('finish_reason') or finish
        if 'strata_video' in obj: diag = obj['strata_video']
        if obj.get('usage'): usage = obj['usage']
    return text, finish, diag, usage


def observed_events(diag):
    """Check concrete sampled source ordinals, not merely interval overlap.

    Fixture CFR=8, source PTS relative timeline; selection uses last source
    frame <= target. Check returned source bounds and sampling plan.
    """
    require(isinstance(diag, dict) and diag.get('mode') == 'adaptive_native_sve5', 'missing adaptive diagnostic')
    require(diag.get('additional_views', 0) > 0 and diag.get('generation_rounds', 0) >= 2,
            'model did not request additional native evidence')
    seen = set()
    views = diag.get('views', [])
    require(len(views) > diag['initial_views'], 'no additional views recorded')
    for v in views[diag['initial_views']:]:
        if v.get('video_id') != 'video_1': continue
        s = v['selection']; lo, hi = v['first_source_us'], v['last_source_us']
        for i in range(min(v['sample_count'], 4096)):
            target = s['start_us'] + i*1_000_000*s['fps_den']//s['fps_num']
            if target >= s['end_us']: break
            pts = target//125_000*125_000
            if lo <= pts <= hi:
                if 2_000_000 <= pts < 3_000_000: seen.add(1)
                if 4_000_000 <= pts < 5_000_000: seen.add(2)
    return seen


def adaptive_http(args, report):
    client = LocalHTTP(args.base_url, args.timeout)
    status, raw = client.request('GET', '/props')
    require(status == 200, 'props unavailable')
    props = json.loads(raw); modalities = props.get('modalities', {})
    context = props.get('default_generation_settings', {}).get('n_ctx')
    require(props.get('model_alias') == args.model and props.get('is_sleeping') is False and
            modalities.get('video') is True and modalities.get('adaptive_video') is True,
            'resident model/adaptive video capability mismatch')
    require(type(context) is int and context >= 8192, 'resident context too small')
    if args.expect_context is not None:
        require(context == args.expect_context, 'resident context differs from expected')
    report['context'] = context
    root = args.media_root.resolve(strict=True)
    require(root.is_dir() and root not in (Path('/'), Path.home().resolve()), 'use a private test staging directory')
    report['cases'] = []
    with tempfile.TemporaryDirectory(prefix='strata-v12-test-', dir=root) as directory:
        for order, streaming in [(('RED','GREEN'),False), (('GREEN','RED'),True)]:
            path = Path(directory)/'events.mp4'
            path.unlink(missing_ok=True); make_event_clip(path, order)
            selection = {'start_us':0,'end_us':1_000_000,'fps_num':2,'fps_den':1,'width':256,'height':160}
            prompt = ('The initial video view is only the first second. Locate the two later non-black color events '
                      'using additional native video views. Report the two colors in chronological order, '
                      'exactly two English color words separated by a space. Do not guess.')
            part = {'type':'input_video','input_video':{'url':path.as_uri(),'selection':selection}}
            body = {'model':args.model, 'messages':[{'role':'user','content':[{'type':'text','text':prompt},part]}],
                    'max_tokens':args.max_new, 'temperature':0, 'stream':streaming,
                    'chat_template_kwargs':{'enable_thinking':False}}
            start = time.monotonic(); status, raw = client.request('POST','/v1/chat/completions',body)
            case = {'expected':' '.join(order),'stream':streaming,'http_status':status,'seconds':time.monotonic()-start}
            report['cases'].append(case)
            require(status == 200, 'adaptive HTTP request failed')
            text, finish, diag, usage = parse_completion(raw,streaming)
            case.update(answer=text,finish=finish,diagnostics=diag,usage=usage)
            require(finish == 'stop', 'adaptive request did not end normally')
            require(observed_events(diag) == {1,2}, 'additional views did not sample both hidden events')
            expected = ' '.join(order)
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            case['exact_answer_format'] = text.strip().upper() == expected
            case['color_order_correct'] = bool(lines and lines[-1].rstrip('.').strip().upper() == expected)
            require(case['color_order_correct'], 'incorrect color order in final answer')
            require(isinstance(usage,dict) and type(usage.get('prompt_tokens')) is int and
                    type(usage.get('completion_tokens')) is int and 0 < usage['prompt_tokens'] <= context and
                    0 < usage['completion_tokens'] <= args.max_new, 'missing usage or budget exceeded')
        # Failure must not poison the next request. No arbitrary file access.
        bad = {'model':args.model,'messages':[{'role':'user','content':[{'type':'input_video',
               'input_video':{'url':'file://../outside.mkv'}}]}],'max_tokens':32}
        status, _ = client.request('POST','/v1/chat/completions',bad)
        report['invalid_video_status'] = status
        require(400 <= status < 500, 'invalid path was not rejected by the API')
        good = {'model':args.model,'messages':[{'role':'user','content':'Reply with READY.'}],
                'max_tokens':32,'temperature':0,'chat_template_kwargs':{'enable_thinking':False}}
        status, raw = client.request('POST','/v1/chat/completions',good)
        require(status == 200, 'text generation did not recover after invalid video')
        text, finish, _, _ = parse_completion(raw,False)
        report['text_after_invalid'] = text
        require(finish == 'stop' and 'READY' in text.upper(), 'text regression after rejected video')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='gate',required=True)
    p = sub.add_parser('parity'); p.add_argument('--cpu-worker',type=Path,required=True); p.add_argument('--cuda-worker',type=Path,required=True)
    p.add_argument('--mmproj',type=Path,required=True); p.add_argument('--video',type=Path,required=True)
    for k,v in [('width',256),('height',160),('seconds',3),('fps',2),('threads',8),('device',0),('vram-mib',4096)]:
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--min-cosine',type=float,default=.995); p.add_argument('--max-relative-l2',type=float,default=.05)
    h = sub.add_parser('adaptive-http'); h.add_argument('--base-url',required=True); h.add_argument('--model',required=True)
    h.add_argument('--media-root',type=Path,required=True); h.add_argument('--expect-context',type=int); h.add_argument('--max-new',type=int,default=4096)
    for p in (p,h):
        p.add_argument('--out',type=Path,required=True); p.add_argument('--timeout',type=int,default=1800)
    args = parser.parse_args()
    require(not args.out.exists(), '--out must be a new report file')
    require(args.out.parent.is_dir(), 'report directory must exist')
    report = {'gate':args.gate,'status':'FAIL'}
    try:
        if args.gate == 'parity': parity(args,report)
        else: adaptive_http(args,report)
        report['status'] = 'PASS'
    except Exception as exc:
        report['error'] = str(exc)
        write_report(args.out,report)
        print('FAIL qualification; inspect report',file=sys.stderr)
        return 1
    write_report(args.out,report)
    print('PASS selected qualification gate; see report')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
