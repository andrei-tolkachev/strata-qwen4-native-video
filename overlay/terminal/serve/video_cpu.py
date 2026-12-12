"""V5 private CPU bridge to the V3 native temporal worker (not a fallback to stills)."""
from __future__ import annotations
from dataclasses import dataclass, field
from contextlib import ExitStack
from pathlib import Path
import time
from typing import Iterator
from .video_contract import DecodedFrame, VideoError, VideoGeometry, VideoMetadata, VideoPlan, _integer
from .video_ffmpeg_io import Cancellation, Child
from .video_pairs import VideoEmbeddingSlice, iter_video_pairs, validate_embedding_plan

@dataclass(frozen=True)
class CpuVideoConfig:
    worker: Path = field(repr=False)
    mmproj: Path = field(repr=False)
    geometry: VideoGeometry
    out_dim: int
    threads: int = 8
    reference: bool = False
    timeout_s: int = 300
    max_slice_embedding_bytes: int = 64*1024**2

    def __post_init__(self):
        if any(not isinstance(p, Path) or not p.is_absolute() for p in (self.worker,self.mmproj)):
            raise VideoError('invalid_video_parameter','CPU worker and projector require trusted absolute paths')
        if not isinstance(self.geometry,VideoGeometry) or self.geometry.spatial_merge!=2 or self.geometry.temporal_patch!=2:
            raise VideoError('invalid_video_parameter','CPU video requires a two-tap, two-by-two merger')
        _integer('out_dim',self.out_dim,1,65536)
        _integer('threads',self.threads,1,256)
        _integer('timeout_s',self.timeout_s,1,86400)
        _integer('max_slice_embedding_bytes',self.max_slice_embedding_bytes,4,256*1024**2)
        if type(self.reference) is not bool:
            raise VideoError('invalid_video_parameter','reference must be boolean')


def iter_cpu_embeddings(frames: Iterator[DecodedFrame], plan: VideoPlan, metadata: VideoMetadata,
                        config: CpuVideoConfig, cancel=None, *, memo=None) -> Iterator[VideoEmbeddingSlice]:
    """Consume through EOF; all slices remain provisional until clean worker exit."""
    token=Cancellation(cancel); pairs=None
    try:
        token.check()
        w,h,t,ny,nx,size=validate_embedding_plan(config,plan)
        argv=[str(config.worker),str(config.mmproj),str(w),str(h),str(config.threads),'ref' if config.reference else 'cpu']
        with ExitStack() as stack:
            worker=None
            pairs=iter_video_pairs(frames,plan,metadata); count=0
            for pair in pairs:
                token.check()
                if pair.index!=count or count>=t:
                    raise VideoError('video_encode_failed','invalid CPU temporal slice order')
                data=memo.get(pair) if memo is not None else None
                if data is None:
                    if worker is None:
                        worker=stack.enter_context(Child(argv,cancel=token,deadline=time.monotonic()+config.timeout_s,encoder=True))
                    worker.write_exact(pair.first.rgb); worker.write_exact(pair.second.rgb)
                    data=worker.read_exact(size)
                    if memo is not None: memo.put(pair,data)
                token.check(); count+=1
                yield VideoEmbeddingSlice(pair.index,pair.first.stamp,pair.second.stamp,pair.first_target_us,
                    pair.second_target_us,pair.padded,(ny,nx),config.out_dim,0,data)
            if count!=t:
                raise VideoError('video_encode_failed','CPU worker returned too few slices')
            if worker is not None: worker.close_input(); worker.finish()
            token.check()
    finally:
        try:
            if pairs is not None: pairs.close()
        finally:
            close=getattr(frames,'close',None)
            if close is not None: close()
