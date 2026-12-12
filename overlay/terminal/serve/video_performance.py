"""V10 opt-in performance policy; no hardware choice comes from a model or HTTP.

NVDEC uses a strict GPU-frame output path. Its vendor allocations are not a
hard byte cap; the runtime reserves explicit headroom and verifies free VRAM.
The bounded producer owns its decoder iterator for its entire lifetime.
"""
from dataclasses import dataclass
import queue
import threading

from .video_contract import VideoError, _integer
from .video_ffmpeg_io import Cancellation

MIB = 1024**2


@dataclass(frozen=True)
class VideoPerformance:
    decode_backend: str = 'cpu'
    prefetch_frames: int = 0
    prefetch_mib: int = 64
    rgb8: bool = False
    reuse_worker: bool = False
    dynamic_vram: bool = False
    min_encoder_mib: int = 256
    nvdec_reserve_mib: int = 1024
    extra_hw_frames: int = 2

    def __post_init__(self):
        if self.decode_backend not in ('cpu', 'nvdec'):
            raise VideoError('invalid_video_parameter', 'performance.decode_backend must be cpu or nvdec')
        for k in ('rgb8', 'reuse_worker', 'dynamic_vram'):
            if type(getattr(self,k)) is not bool:
                raise VideoError('invalid_video_parameter', f'performance.{k} must be boolean')
        for k, lo, hi in (('prefetch_frames',0,16),('prefetch_mib',1,256),
                         ('min_encoder_mib',1,65536),('nvdec_reserve_mib',256,65536),('extra_hw_frames',0,16)):
            _integer(k,getattr(self,k),lo,hi)
        if self.reuse_worker and not self.rgb8:
            raise VideoError('invalid_video_parameter','performance.reuse_worker requires rgb8 worker protocol')

    @classmethod
    def from_config(cls, raw):
        if raw is None or raw is False: return cls()
        if not isinstance(raw,dict) or set(raw)-set(cls.__dataclass_fields__):
            raise VideoError('invalid_video_parameter','invalid native_video.performance configuration')
        return cls(**raw)

    def depth(self, w, h):
        # Budget covers queued RGB payloads plus ONE producer-in-flight frame.
        # The consumer's current pair and V9 cache have separate budgets.
        size=w*h*3
        return max(0,min(self.prefetch_frames,self.prefetch_mib*MIB//size-1))

    def encoder_cap(self, free, configured, headroom, *, decoding=False):
        reserve=headroom+(self.nvdec_reserve_mib if decoding else 0)
        if type(free) is not int or free<reserve:
            raise VideoError('video_limit','insufficient verified free VRAM for video processing')
        cap=min(configured,free-reserve) if self.dynamic_vram else configured
        minimum=min(configured,self.min_encoder_mib) if self.dynamic_vram else configured
        if cap<minimum or free<cap+reserve:
            raise VideoError('video_limit','insufficient verified free VRAM for video encoder; reserve VRAM or select CPU video backend')
        return cap


@dataclass(frozen=True)
class NvdecConfig:
    device: int
    extra_hw_frames: int = 2
    def __post_init__(self):
        _integer('nvdec.device',self.device,0,1023)
        _integer('nvdec.extra_hw_frames',self.extra_hw_frames,0,16)

    def validate_stream(self, info):
        # First hardware qualification scope: SDR 8-bit 4:2:0, not guessed
        # P010/422/444/HDR conversion. CPU remains the explicit alternative.
        if (info.codec not in ('h264','hevc','av1','vp9') or info.pixel_format!='yuv420p'
                or not info.constant_pixel_format or info.coded_width%2 or info.coded_height%2):
            raise VideoError('video_unsupported','NVDEC requires a constant SDR 8-bit 4:2:0 H264/HEVC/AV1/VP9 stream; select CPU decoding for other formats')

    def input_args(self):
        return ['-hwaccel','cuda','-hwaccel_device',str(self.device),'-hwaccel_output_format','cuda',
                '-extra_hw_frames',str(self.extra_hw_frames),'-noautorotate']

    def post_select(self, rotation):
        # Select on hardware frames; transfer only selected frames. Preserve
        # the software crop/scale path and original showinfo PTS validation.
        transforms={0:'',90:'transpose=cclock,',180:'hflip,vflip,',270:'transpose=clock,'}
        return 'hwdownload,format=nv12,format=yuv420p,'+transforms[rotation%360]


def prefetch_frames(factory, cancel, depth):
    """Yield exactly ordered frames or propagate the producer's terminal error.

    The factory takes a combined cancellation token. On early close its producer
    is stopped and JOINED before returning, so decoder cleanup/lease release
    cannot race an active FFmpeg child. No consumer-side close of a running gen.
    """
    if depth<=0:
        yield from factory(cancel)
        return
    _integer('prefetch depth',depth,1,16)
    stop=threading.Event(); token=Cancellation(cancel,stop); q=queue.Queue(depth)
    def send(item):
        while not token.is_set():
            try: q.put(item,timeout=.05); return True
            except queue.Full: pass
        return False
    def produce():
        stream=None; error=None
        try:
            stream=factory(token)
            for frame in stream:
                if not send(('frame',frame)): break
        except BaseException as exc:
            error=exc
        finally:
            if stream is not None:
                try:
                    close=getattr(stream,'close',None)
                    if close: close()
                except BaseException as exc:
                    if error is None: error=exc
            send(('end',error))
    thread=threading.Thread(target=produce,name='strata-video-prefetch')
    token.check(); thread.start()
    try:
        while True:
            token.check()
            try: kind,value=q.get(timeout=.05)
            except queue.Empty: continue
            token.check()
            if kind=='end':
                if value is not None: raise value
                break
            yield value
    finally:
        stop.set()
        thread.join()  # the bounded Child watchdog observes stop, even on pipe I/O
        while True:
            try: q.get_nowait()
            except queue.Empty: break
