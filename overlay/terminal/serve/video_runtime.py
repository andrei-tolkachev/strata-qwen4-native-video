"""V6 public request orchestration for Qwen4 GGUF native video.

Only operator-approved staged files; no network fetch, data URLs, client-supplied
worker paths, or image substitutes. One request owns its decoder, leases and SVE
files until generation has ended. V7 can extend this request state rather than
inventing another video transport. The existing Service FIFO guards encoders.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from fractions import Fraction
from dataclasses import replace
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import time
from urllib.parse import unquote

from .video_contract import (VIDEO_PARTS, VideoError, VideoGeometry, VideoLimits,
                             VideoSelection, _integer, plan_selection, US)
from .video_cpu import CpuVideoConfig, iter_cpu_embeddings
from .video_cuda import CudaVideoConfig, CudaWorkerPool, iter_cuda_embeddings
from .video_performance import VideoPerformance, NvdecConfig, prefetch_frames
from .video_decoder import FFmpegVideoDecoder, _check_fd_protocol
from .video_ffmpeg_io import Cancellation
from .video_prefill import (CTX_SLACK, MAX_EMBEDDING_BYTES, VISION_START, VISION_END,
                            IMAGE_PAD, VIDEO_PAD, compose_prefill, prepared_image,
                            stage_video_prefill)
from .video_sessions import VideoSessionManager
from .video_adaptive import AdaptiveConfig
from .video_analysis import region_report, aligned_raster
from .video_cache import VideoCacheConfig, RequestVideoCache, PairMemo, PairMiss

# The V5 stage bounds every timestamp encoding to 128 tokens, plus two wrappers.
PAIR_OVERHEAD = 130


def _locator(value):
    """V6 file:// transport: rooted relative names (llama media-path convention),
    or absolute names under the configured root. No authority/network resolution.
    Do not normalize away dot segments. Decode percent escapes exactly once.
    """
    if (not isinstance(value, str) or not 7 < len(value) <= 8192 or
            not value.startswith('file://') or any(ord(c) <= 32 or ord(c) == 127 for c in value)
            or any(c in value for c in ('?', '#', '\\'))):
        raise VideoError('invalid_video_source', 'only staged file:// video references are supported')
    path = value[7:]
    if path.startswith('localhost/'):
        path = path[len('localhost'):]
    if re.search(r'%(?![0-9a-fA-F]{2})', path):
        raise VideoError('invalid_video_source', 'invalid staged file URL encoding')
    try:
        path = unquote(path, errors='strict')
    except UnicodeError:
        raise VideoError('invalid_video_source', 'invalid staged file URL encoding') from None
    if (not path or path.startswith('//') or '\\' in path or any(ord(c) < 32 or ord(c) == 127 for c in path)
            or any(p in ('', '.', '..') for p in (path[1:] if path.startswith('/') else path).split('/'))):
        raise VideoError('invalid_video_source', 'invalid staged video path')
    return path


def normalize_video_part(part):
    """Convert external media part to trusted template shape; no I/O here."""
    if not isinstance(part, dict) or part.get('type') not in VIDEO_PARTS:
        raise VideoError('invalid_video_source', 'expected video content part')
    kind = part['type']
    # Responses input_video can use the same video_url string as image_url.
    fields = [k for k in VIDEO_PARTS if k in part]
    if len(fields) != 1 or fields[0] not in (kind, 'video_url' if kind == 'input_video' else kind):
        raise VideoError('invalid_video_source', 'expected exactly one video URL field')
    value = part[fields[0]]
    media = value if isinstance(value, dict) else {'url': value}
    if set(media) - {'url', 'selection', 'stream_index'} or set(part) - {'type', fields[0], 'selection', 'stream_index'}:
        raise VideoError('invalid_video_parameter', 'unsupported video content field')
    url = media.get('url')
    _locator(url)
    item = {'type': 'video', 'source': url}
    for key in ('selection', 'stream_index'):
        if key in part and key in media:
            raise VideoError('invalid_video_parameter', 'duplicate video option')
        if key in part or key in media:
            val = part[key] if key in part else media[key]
            if key == 'selection':
                val = vars(VideoSelection.from_wire(val))
            else:
                _integer('stream_index', val, 0, 2**31-1)
            item[key] = val
    return item


def visual_items(messages):
    return [p for m in messages if isinstance(m.get('content'), list)
            for p in m['content'] if isinstance(p, dict) and p.get('type') in ('image', 'video')]


def has_video(messages):
    return any(p['type'] == 'video' for p in visual_items(messages))


@contextmanager
def open_staged(root: Path, url: str):
    """Linux descriptor-relative traversal. Every component opened NOFOLLOW.

    The staging root and all directory writes are trusted operator/stager
    responsibilities. Do not expose this as an upload or arbitrary local file API.
    """
    path = Path(_locator(url))
    try:
        rel = path.relative_to(root) if path.is_absolute() else path
    except ValueError:
        raise VideoError('invalid_video_source', 'video is outside configured staging root') from None
    if not rel.parts:
        raise VideoError('invalid_video_source', 'expected a staged regular file')
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY | getattr(os, 'O_CLOEXEC', 0)
    fd = media = None
    try:
        # No symlinks even if a parent is replaced since config validation.
        fd = os.open('/', flags)
        for name in (*root.parts[1:], *rel.parts[:-1]):
            nxt = os.open(name, flags, dir_fd=fd)
            os.close(fd); fd = nxt
        media = os.open(rel.parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK |
                        getattr(os, 'O_CLOEXEC', 0), dir_fd=fd)
        if not stat.S_ISREG(os.fstat(media).st_mode):
            raise VideoError('invalid_video_source', 'expected a staged regular file')
    except BaseException as e:
        if media is not None: os.close(media)
        if fd is not None: os.close(fd)
        if isinstance(e, OSError):
            raise VideoError('invalid_video_source', 'could not open approved staged media') from None
        raise
    try:
        yield media
    finally:
        os.close(media); os.close(fd)


def default_selection(asset, info, geometry, limits, *, tokens, payload_bytes, out_dim, frames, long_edge):
    """Bounded whole-timeline overview, not exhaustive or model-directed (V7).
    Reserve pessimistic timestamp overhead BEFORE decoding; reduce only an
    implicit selection, never silently modify a client's explicit selection.
    """
    duration = asset.metadata.duration_us
    max_n = min(frames, limits.max_frames_per_selection, limits.max_frames_per_scope,
                max(1, (duration*2+US-1)//US))
    if info.frame_count > 1 and max_n >= 2:
        # A 2-frame overview has temporal variation even for subsecond clips.
        min_n = 2
    else:
        min_n = 1
    # Choose integer sample count; duration rounded to milliseconds ensures
    # the rational wire representation stays in range even for hour-long files.
    # Fraction from exact duration for <= 2^31-1 us, otherwise use ceil seconds.
    den = duration if duration <= 2**31-1 else ((duration+US-1)//US)*US
    # For long videos express rate using whole seconds (do not pass huge denominator).
    def rate(n):
        return Fraction(n*US, den) if den <= 2**31-1 else Fraction(n, den//US)
    for n in range(max_n, min_n-1, -1):
        f = min(Fraction(limits.max_fps), rate(n))
        if f.numerator > 2**31-1 or f.denominator > 2**31-1:
            f = Fraction(n, max(1, (duration+US-1)//US))
        for edge in range(long_edge, geometry.alignment-1, -geometry.alignment):
            w,h = aligned_raster(info.display_aspect, edge, geometry.alignment)
            try:
                sel = VideoSelection(0, duration, f.numerator, f.denominator, w, h)
                p = plan_selection(sel, asset.metadata, geometry, limits)
            except VideoError:
                continue
            if (p.visual_tokens_estimate + p.grid_thw[0]*PAIR_OVERHEAD <= tokens and
                    p.visual_tokens_estimate*out_dim*4 <= payload_bytes):
                return sel
    raise VideoError('video_context_limit', 'insufficient context or byte budget for a video overview')


class VideoRequest:
    """Owned by Service.embeddings until run/HTTP finally. Idempotent cleanup."""
    def __init__(self):
        self.stack = ExitStack()
        self.prefill = None
        self.scope = self.decoder = self.directory = None
        self.sessions = []   # scoped IDs, never client paths
        self.media = []       # only retained in adaptive mode
        self.coverage = []
        self.sample_evidence = []  # exact delivered source ordinals, not approximate intervals
        self.tracks = {}  # request-owned completed tracking plans; never a model locator
        self.controller = None
        self.context_tokens = None
        self.resident_context_tokens = None  # V11: distinguish request cap from resident engine size
        self.cache = None
        self.cuda_pool = None  # only inside an existing Service FIFO turn
        self.performance_stats = {'decode_backend':'cpu','prefetched_selections':0,'max_prefetch_depth':0,
                                  'worker_starts':0,'worker_reuses':0,'peak_tower_bytes':0}

    def close(self):
        try:
            self.stack.close()
        finally:
            if self.controller is not None:
                self.controller.request=None
                self.controller=None
            self.media.clear()
            self.coverage.clear()
            self.sample_evidence.clear()
            self.tracks.clear()
            self.sessions.clear()


class NativeVideoRuntime:
    def __init__(self, root, encoder, *, limits=None, ffmpeg='ffmpeg', ffprobe='ffprobe',
                 overview_frames=64, overview_long_edge=384, output_reserve=4096,
                 max_bytes=512*1024**2, cuda_headroom_mib=512, adaptive=None, cache=None, performance=None):
        if not (os.name == 'posix' and hasattr(os,'O_NOFOLLOW') and hasattr(os,'O_DIRECTORY') and hasattr(os,'pread')):
            raise VideoError('video_dependency_missing', 'V6 staged file transport requires POSIX descriptor-relative I/O')
        if not isinstance(encoder,(CpuVideoConfig,CudaVideoConfig)):
            raise VideoError('invalid_video_parameter', 'invalid native video encoder')
        try:
            self.root = Path(root).resolve(strict=True)
        except (OSError, TypeError, ValueError):
            raise VideoError('video_dependency_missing', 'native video staging root is unavailable') from None
        if not self.root.is_dir() or self.root == Path('/'):
            raise VideoError('video_dependency_missing', 'native video needs a dedicated staging root')
        self.performance = performance if isinstance(performance,VideoPerformance) else VideoPerformance.from_config(performance)
        perf=self.performance
        if not isinstance(encoder,CudaVideoConfig) and (perf.rgb8 or perf.reuse_worker or perf.dynamic_vram or perf.decode_backend=='nvdec'):
            raise VideoError('invalid_video_parameter','CUDA performance options require CUDA video backend')
        if isinstance(encoder,CudaVideoConfig) and perf.rgb8:
            encoder=replace(encoder,rgb8=True)
        self.encoder = encoder
        self.adaptive = adaptive if isinstance(adaptive,AdaptiveConfig) else AdaptiveConfig.from_config(adaptive)
        self.cache_config=cache if isinstance(cache,VideoCacheConfig) else VideoCacheConfig.from_config(cache)
        self.manager = VideoSessionManager(encoder.geometry, limits)
        self.ffmpeg = shutil.which(os.fspath(ffmpeg)); self.ffprobe = shutil.which(os.fspath(ffprobe))
        if not self.ffmpeg or not self.ffprobe or not encoder.worker.is_file() or not os.access(encoder.worker,os.X_OK) or not encoder.mmproj.is_file():
            raise VideoError('video_dependency_missing', 'native video worker, projector or FFmpeg is missing')
        _check_fd_protocol(self.ffmpeg); _check_fd_protocol(self.ffprobe)
        self.overview_frames = _integer('overview_frames',overview_frames,1,self.manager.limits.max_frames_per_selection)
        self.overview_long_edge = _integer('overview_long_edge',overview_long_edge,encoder.geometry.alignment,1920)
        self.overview_long_edge -= self.overview_long_edge % encoder.geometry.alignment
        self.output_reserve = _integer('output_reserve',output_reserve,1,2**31-1)
        self.max_bytes = _integer('max_embedding_bytes',max_bytes,4,MAX_EMBEDDING_BYTES)
        self.cuda_headroom_mib = _integer('cuda_headroom_mib',cuda_headroom_mib,256,65536)

    @classmethod
    def from_config(cls, cfg):
        """Operator configuration, never derived from HTTP fields. Opt-in only."""
        raw = cfg.get('native_video')
        if raw is None or raw is False: return None
        if not isinstance(raw,dict) or type(raw.get('enabled')) is not bool:
            raise VideoError('invalid_video_parameter','native_video.enabled must be boolean')
        if not raw['enabled']: return None
        known = {'enabled','media_root','worker','mmproj','backend','threads','timeout_s','device',
                 'vram_mib','cuda_headroom_mib','ffmpeg','ffprobe','overview_frames','overview_long_edge',
                 'output_reserve','max_embedding_bytes','adaptive','cache','performance'}
        if set(raw)-known:
            raise VideoError('invalid_video_parameter','unknown native_video configuration field')
        def path(value):
            if not isinstance(value,str) or not value:
                raise VideoError('invalid_video_parameter','native_video requires media_root, worker and mmproj paths')
            p=Path(value)
            return (Path(cfg.get('cwd') or '.')/p).resolve() if not p.is_absolute() else p.resolve()
        geom=VideoGeometry(16,2,2)
        worker=path(raw.get('worker')); mmproj=path(raw.get('mmproj') or (cfg.get('vision') or {}).get('mmproj'))
        backend=raw.get('backend','cpu'); timeout=raw.get('timeout_s',300)
        if backend=='cpu':
            enc=CpuVideoConfig(worker,mmproj,geom,2048,threads=raw.get('threads',8),timeout_s=timeout)
        elif backend=='cuda':
            enc=CudaVideoConfig(worker,mmproj,geom,2048,raw.get('device',0),raw.get('vram_mib',4096),timeout_s=timeout)
        else:
            raise VideoError('invalid_video_parameter','native_video.backend must be cpu or cuda')
        return cls(path(raw.get('media_root')),enc,ffmpeg=raw.get('ffmpeg','ffmpeg'),ffprobe=raw.get('ffprobe','ffprobe'),
                   overview_frames=raw.get('overview_frames',64),overview_long_edge=raw.get('overview_long_edge',384),
                   output_reserve=raw.get('output_reserve',4096),max_bytes=raw.get('max_embedding_bytes',512*1024**2),
                   cuda_headroom_mib=raw.get('cuda_headroom_mib',512),adaptive=raw.get('adaptive'),cache=raw.get('cache'),performance=raw.get('performance'))

    def engine_ok(self, svc):
        return bool(getattr(svc,'family',None)=='qwen4' and getattr(svc.template,'_is_qwen4',False)
                    and getattr(svc.engine,'native_video_records_v5',False) is True
                    and not getattr(svc.engine,'batch',0) and not getattr(svc.engine,'split_engine',False)
                    and not getattr(svc.engine,'q4s_engine',False)
                    and not hasattr(svc.engine,'replica_view'))

    def require_engine(self, svc):
        if not self.engine_ok(svc):
            raise VideoError('native_video_unavailable','native video requires a solo Qwen4 GGUF engine advertising SVE5')
        for text, tid in (('<|vision_start|>',VISION_START),('<|vision_end|>',VISION_END),
                          ('<|image_pad|>',IMAGE_PAD),('<|video_pad|>',VIDEO_PAD)):
            if list(svc.tok.encode(text,parse_special=True)) != [tid]:
                raise VideoError('native_video_unavailable','active tokenizer is not the Qwen4 visual tokenizer')

    def _gpu_room(self, svc, *, decoder=False, resident=False):
        if not isinstance(self.encoder,CudaVideoConfig): return
        # Same GPU only. No unverified expert-cache shrink or silent CPU fallback.
        physical=self.encoder.device
        visible=os.environ.get('CUDA_VISIBLE_DEVICES')
        if visible is not None:
            devices=visible.split(',')
            if physical>=len(devices) or not all(d.isdecimal() for d in devices):
                raise VideoError('native_video_unavailable','CUDA device mapping cannot be verified')
            physical=int(devices[physical])
        if physical != int(getattr(svc,'gpu_index',0) or 0) or getattr(svc,'backend',None)=='hip':
            raise VideoError('native_video_unavailable','V6 CUDA video worker must use the engine GPU')
        free=svc.free_vram_mib()
        # Existing tower is already accounted for by free VRAM. Before NVDEC
        # starts, reserve room for the tower (if not resident) and surfaces.
        if resident:
            reserve=self.cuda_headroom_mib+(self.performance.nvdec_reserve_mib if decoder else 0)
            if type(free) is not int or free<reserve:
                raise VideoError('video_limit','insufficient verified free VRAM beside resident video encoder')
            return None
        return self.performance.encoder_cap(free,self.encoder.vram_mib,self.cuda_headroom_mib,decoding=decoder)

    @contextmanager
    def _worker_turn(self, request, cancel):
        # Keep a tower only while the enclosing FIFO is held; closing the
        # worker validates process EOF BEFORE generation or lock release.
        if not self.performance.reuse_worker:
            yield
            return
        if request.cuda_pool is not None:
            raise VideoError('video_limit','nested video worker turn')
        pool=None
        try:
            with CudaWorkerPool(self.encoder,Cancellation(cancel,request.scope)) as pool:
                request.cuda_pool=pool
                yield
        finally:
            if pool is not None:
                request.performance_stats['worker_starts']+=pool.starts
                request.performance_stats['worker_reuses']+=pool.reuses
            request.cuda_pool=None

    def encode_selection(self, svc, request, session, lease, need, max_bytes, cancel, *, region=None):
        if self.performance.decode_backend=='nvdec':
            with request.decoder.hardware_selection(NvdecConfig(self.encoder.device,self.performance.extra_hw_frames)):
                return self._encode_selection(svc,request,session,lease,need,max_bytes,cancel,region=region)
        return self._encode_selection(svc,request,session,lease,need,max_bytes,cancel,region=region)

    def _encode_selection(self, svc, request, session, lease, need, max_bytes, cancel, *, region=None):
        """One shared CPU/CUDA native path, with bounded source timestamp evidence.

        The caller holds FIFO and the V1 lease; it commits only validated output.
        The stage consumes/owns the generator, including on failure/cancellation.
        """
        asset=session.asset; token=Cancellation(cancel,lease)
        cache=request.cache
        memo=None
        if cache is not None and cache.rows.lru.limit:
            signature=cache.pin_encoder(self.encoder)
            refs=request.decoder.sample_refs(asset,lease.plan,region)
            memo=PairMemo(cache.rows,signature,refs,lease.plan,self.encoder,token)

        def normal():
            perf=self.performance
            pool=request.cuda_pool
            if pool is not None:
                # A different raster cannot reuse the fixed-size tower. Release
                # it before starting the decoder, not after a new allocation.
                pool.prepare_shape((lease.plan.selection.width,lease.plan.selection.height))
            if perf.decode_backend=='nvdec':
                self._gpu_room(svc,decoder=True,resident=pool is not None and pool.worker is not None)
            def decode(c):
                return (request.decoder.decode(asset,lease.plan,cancel=c) if region is None else
                        request.decoder.decode(asset,lease.plan,cancel=c,region=region))
            depth=perf.depth(lease.plan.selection.width,lease.plan.selection.height)
            stats=request.performance_stats
            stats['decode_backend']=perf.decode_backend
            if depth:
                stats['prefetched_selections']+=1
                stats['max_prefetch_depth']=max(stats['max_prefetch_depth'],depth)
            frames=prefetch_frames(decode,token,depth) if depth else decode(token)
            kwargs={'memo':memo} if memo is not None else {}
            if isinstance(self.encoder,CudaVideoConfig):
                # Recheck free VRAM AFTER the decoder has supplied its first
                # pair. Reserve decoder headroom again conservatively, since
                # driver surfaces may still grow while the worker is active.
                before=lambda:self._gpu_room(svc,decoder=perf.decode_backend=='nvdec')
                if pool is not None: kwargs['pool']=pool
                return iter_cuda_embeddings(frames,lease.plan,asset.metadata,self.encoder,cancel=token,
                                            before_worker=before,**kwargs)
            return iter_cpu_embeddings(frames,lease.plan,asset.metadata,self.encoder,cancel=token,**kwargs)

        stamps=[]
        def stage(slices):
            def observe():
                try:
                    for row in slices:
                        request.performance_stats['peak_tower_bytes']=max(request.performance_stats['peak_tower_bytes'],row.device_bytes)
                        stamps.append(row.first_stamp)
                        if not row.padded: stamps.append(row.second_stamp)
                        yield row
                finally: slices.close()
            return stage_video_prefill(observe(),lease.plan,asset.metadata,request.directory,
                lambda text:svc.tok.encode(text,parse_special=False),out_dim=self.encoder.out_dim,
                max_tokens=need,max_bytes=max_bytes,cancel=token)
        v=None
        try:
            if memo is not None and memo.all_present():
                try:
                    v=stage(memo.replay()); cache.full_replays+=1
                except PairMiss:
                    # A missing/corrupt private disk row is not model evidence.
                    # The provisional SVE5 file was removed by the staging layer.
                    stamps.clear(); v=stage(normal())
            else:
                v=stage(normal())
            if memo is not None:
                request.decoder.cache_identity(); cache.pin_encoder(self.encoder)
            token.check()
            if memo is not None: memo.commit()
        except BaseException:
            if memo is not None: memo.rollback()
            if v is not None: v.path.unlink(missing_ok=True)
            raise
        coverage={'selection':vars(lease.plan.selection),'sample_count':len(stamps),
                  'unique_source_frames':len({f.ordinal for f in stamps}),
                  'first_source_us':stamps[0].presentation_us,'last_source_us':stamps[-1].presentation_us,
                  'first_source_pts':stamps[0].pts,'last_source_pts':stamps[-1].pts,
                  'first_ordinal':stamps[0].ordinal,'last_ordinal':stamps[-1].ordinal}
        coverage.update(region_report(region,asset.metadata))
        evidence={'ordinals':tuple(sorted({f.ordinal for f in stamps})),
                  'roi':coverage.get('roi'),
                  'long_edge':max(lease.plan.selection.width,lease.plan.selection.height)}
        return v,coverage,evidence

    def prepare(self, svc, messages, ids, max_new, cancel, fetched, *, fetch_image, controller=None, context_limit=None):
        """Called once per request by Service.prepare. Own all resources on success;
        failures are transactional and leave no thread-local embeddings behind.
        """
        self.require_engine(svc)
        items=visual_items(messages); videos=[p for p in items if p['type']=='video']; images=[p for p in items if p['type']=='image']
        if not videos or len(videos)>self.manager.limits.max_videos:
            raise VideoError('video_limit','invalid number of videos in request')
        if images and svc.vision is None:
            raise VideoError('native_video_unavailable','mixed input requires the existing image encoder')
        token=Cancellation(cancel); token.check()
        resident_ctx=svc.engine.max_context
        if type(resident_ctx) is not int or resident_ctx<=CTX_SLACK+1:
            raise VideoError('native_video_unavailable','resident engine context is unavailable')
        if context_limit is not None and (type(context_limit) is not int or not CTX_SLACK+1<context_limit<=resident_ctx):
            raise VideoError('video_context_limit','request context cap is outside resident context')
        ctx=resident_ctx if context_limit is None else context_limit
        requested=max_new if max_new is not None and max_new>0 else None
        output=requested or min(self.output_reserve,max(1,ctx//4))
        # Verify the rendered template's placeholder order before any media work.
        expected=[IMAGE_PAD if p['type']=='image' else VIDEO_PAD for p in items]
        actual=[]; i=0
        while i<len(ids):
            if ids[i]==VISION_START and i+2<len(ids) and ids[i+1] in (IMAGE_PAD,VIDEO_PAD) and ids[i+2]==VISION_END:
                actual.append(ids[i+1]); i+=3
            elif ids[i] in (VISION_START,VISION_END,IMAGE_PAD,VIDEO_PAD):
                raise VideoError('invalid_video_prompt','unexpected visual control token')
            else: i+=1
        if actual!=expected:
            raise VideoError('invalid_video_prompt','rendered visual placeholders do not match ordered media')
        text_tokens=len(ids)-3*len(items)
        if text_tokens+output+CTX_SLACK>=ctx:
            raise VideoError('video_context_limit','text and requested output exhaust video context')
        # Acquire manager admission BEFORE image fetch, video staging or encoder work.
        request=VideoRequest()
        request.context_tokens=ctx
        request.resident_context_tokens=resident_ctx
        request.controller=controller
        try:
            request.scope=request.stack.enter_context(self.manager.open(context_tokens=ctx,
                    existing_prompt_tokens=text_tokens,output_reserve=output,safety_reserve=CTX_SLACK))
            request.directory=Path(request.stack.enter_context(tempfile.TemporaryDirectory(prefix='strata-v6-'))).resolve()
            request.cache=RequestVideoCache(request.directory,self.cache_config)
            request.stack.callback(request.cache.close)
            request.decoder=request.stack.enter_context(FFmpegVideoDecoder(self.encoder.geometry,self.manager.limits,
                                            ffmpeg=self.ffmpeg,ffprobe=self.ffprobe,temp_root=request.directory,
                                            cache=request.cache.frames))
            # Fetch images outside FIFO; preserve existing trusted image handling.
            sources=[fetch_image(p['source'],fetched) for p in images]
            # Stage/index video outside engine FIFO. No GPU work here.
            for part in videos:
                with request.scope.staging():
                    with open_staged(self.root,part['source']) as fd:
                        asset=request.decoder.stage_fd(fd,stream_index=part.get('stream_index'),cancel=Cancellation(token,request.scope))
                    session=request.scope.register(asset); request.sessions.append(session)
            # Serialization matches image-only Service.prepare. Cache batch pins SVE1
            # files until final composed SVE is copied, even when many images occur.
            with svc._turn(cancel), self._worker_turn(request,token):
                token.check(); svc.ensure_loaded(); self.require_engine(svc)
                if svc.engine.max_context!=resident_ctx:
                    raise VideoError('native_video_unavailable','engine context changed during video preparation')
                with ExitStack() as image_stack:
                    prepared_images=[]
                    if images:
                        if hasattr(svc.vision,'batch'): image_stack.enter_context(svc.vision.batch())
                        if not (hasattr(svc.vision,'all_cached') and svc.vision.all_cached(sources)): svc._vision_up()
                        try:
                            encoded=svc.vision.encode_all(sources,cancel) if hasattr(svc.vision,'encode_all') else [svc.vision.encode(src) for src in sources]
                        finally: svc.last_image_at=time.time()
                        image_bytes=0
                        for path,n in encoded:
                            p=prepared_image(Path(path),out_dim=self.encoder.out_dim)
                            if p.visual_tokens!=n: raise VideoError('invalid_video_prompt','image encoder token count mismatch')
                            image_bytes+=p.payload_bytes
                            if image_bytes>self.max_bytes:
                                raise VideoError('video_context_limit','images exhaust video request byte budget')
                            if controller is not None:
                                # Image cache batch pins the old record only until
                                # this preparation ends. Keep a private copy for
                                # recomposition in later adaptive rounds.
                                fd,name=tempfile.mkstemp(prefix='strata-image-v7-',suffix='.sve',dir=request.directory)
                                os.close(fd); path=Path(name)
                                shutil.copyfile(p.path,path)
                                p=replace(p,path=path)
                            prepared_images.append(p)
                    image_tokens=sum(len(p.ids) for p in prepared_images)
                    payload=sum(p.payload_bytes for p in prepared_images)
                    if payload>self.max_bytes or image_tokens>=request.scope.budget().remaining_tokens:
                        raise VideoError('video_context_limit','images exhaust video request budget')
                    # The manager accounts video prompt additions; images reserve via
                    # a separate exact subtraction from remaining budget. Nothing is truncated.
                    prepared_videos=[]
                    for j,(part,session) in enumerate(zip(videos,request.sessions)):
                        token.check(); asset=session.asset; remaining=len(videos)-j
                        available=request.scope.budget().remaining_tokens-image_tokens
                        if 'selection' in part:
                            sel=VideoSelection.from_wire(part['selection'])
                        else:
                            kwargs=dict(tokens=available//remaining,payload_bytes=(self.max_bytes-payload)//remaining,
                                out_dim=self.encoder.out_dim,frames=self.overview_frames,long_edge=self.overview_long_edge)
                            if controller is not None:
                                # Leave headroom for model-directed evidence when
                                # the initial selection was implicit. A small
                                # context may require the full budget for even
                                # the minimum initial view; use the V6 fallback.
                                try:
                                    sel=default_selection(asset,request.decoder.info(asset),self.encoder.geometry,self.manager.limits,
                                        **{**kwargs,'tokens':kwargs['tokens']//2,'payload_bytes':kwargs['payload_bytes']//2})
                                except VideoError:
                                    sel=default_selection(asset,request.decoder.info(asset),self.encoder.geometry,self.manager.limits,**kwargs)
                            else:
                                sel=default_selection(asset,request.decoder.info(asset),self.encoder.geometry,self.manager.limits,**kwargs)
                        plan=plan_selection(sel,asset.metadata,self.encoder.geometry,self.manager.limits)
                        need=plan.visual_tokens_estimate+plan.grid_thw[0]*PAIR_OVERHEAD
                        if need>available or plan.visual_tokens_estimate*self.encoder.out_dim*4>self.max_bytes-payload:
                            raise VideoError('video_context_limit','selection exceeds remaining request budget')
                        with request.scope.reserve(session.id,sel,overhead_tokens=plan.grid_thw[0]*PAIR_OVERHEAD) as lease:
                            v,coverage,evidence=self.encode_selection(svc,request,session,lease,need,self.max_bytes-payload,token)
                            lease.commit(len(v.ids)); prepared_videos.append(v); payload+=v.payload_bytes
                            if controller is not None:
                                request.coverage.append({'video_id':f'video_{j+1}',**coverage})
                                request.sample_evidence.append({'video_id':f'video_{j+1}',**evidence})
                    ii=iter(prepared_images); vi=iter(prepared_videos)
                    media=[next(ii) if p['type']=='image' else next(vi) for p in items]
                    request.prefill=compose_prefill(ids,media,request.directory,max_context=ctx,max_new=output,
                                                   max_bytes=self.max_bytes,cancel=token)
                    if controller is not None:
                        request.media=media
                        controller.bind(request,self)
                    else:
                        for v in prepared_videos: v.path.unlink(missing_ok=True)
            token.check()
            # V6 preserves its unlimited semantics. Adaptive rounds reserve a
            # finite total output budget, not the entire context left to media.
            return request, requested or (output if controller is not None else ctx-CTX_SLACK-len(request.prefill.ids))
        except OSError:
            request.close()
            raise VideoError("video_io_failed","video preparation I/O failed") from None
        except BaseException:
            request.close()
            raise
