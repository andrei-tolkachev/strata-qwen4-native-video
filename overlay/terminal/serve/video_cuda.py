"""V4 private bridge: V2 RGB8/PTS -> CUDA temporal-pair embeddings.

A caller holds the V1 SelectionLease until this iterator is exhausted/closed.
Each yielded slice is provisional: DO NOT commit context until successful EOF.
This module is not a public endpoint, and accepts only trusted local worker and
mmproj paths. One CUDA process per selection; never silently falls back to CPU.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from contextlib import ExitStack
from pathlib import Path
from typing import Iterator
import struct
import time

from .video_contract import (DecodedFrame, FrameStamp, VideoError, VideoGeometry,
                             VideoMetadata, VideoPlan, _integer)
from .video_ffmpeg_io import Cancellation, Child
from .video_pairs import iter_video_pairs, VideoEmbeddingSlice, validate_embedding_plan

# Exactly 32 bytes, explicit little-endian wire (not SVE1 and not public IPC).
READY = struct.Struct('<4sIIIIIQ')  # magic, spatial patch, merge, nx, ny, out_dim, tracked bytes


@dataclass(frozen=True)
class CudaVideoConfig:
    worker: Path = field(repr=False)
    mmproj: Path = field(repr=False)
    geometry: VideoGeometry
    out_dim: int
    device: int
    vram_mib: int  # tower-owned allocation cap, excludes context/vendor workspace
    timeout_s: int = 300
    max_slice_embedding_bytes: int = 64 * 1024**2
    rgb8: bool = False  # opt-in SVCX framed GPU normalization protocol

    def __post_init__(self):
        for name in ('worker', 'mmproj'):
            val = getattr(self, name)
            if not isinstance(val, Path) or not val.is_absolute():
                raise VideoError('invalid_video_parameter', 'CUDA worker and projector require trusted absolute paths')
        if (not isinstance(self.geometry, VideoGeometry) or
                self.geometry.spatial_merge != 2 or self.geometry.temporal_patch != 2):
            raise VideoError('invalid_video_parameter', 'CUDA video requires a two-tap, two-by-two merger')
        _integer('out_dim', self.out_dim, 1, 2**24)
        _integer('device', self.device, 0, 1023)
        _integer('vram_mib', self.vram_mib, 1, 1048576)
        _integer('timeout_s', self.timeout_s, 1, 86400)
        _integer('max_slice_embedding_bytes', self.max_slice_embedding_bytes, 4, 256*1024**2)
        if type(self.rgb8) is not bool: raise VideoError('invalid_video_parameter','CUDA rgb8 must be boolean')


# Backward-compatible name for the V4 bridge. Both workers share the same slice contract.
CudaVideoSlice = VideoEmbeddingSlice
_shape = validate_embedding_plan

def _worker_cap(config, before_worker):
    cap=before_worker() if before_worker is not None else None
    if cap is None: cap=config.vram_mib
    return _integer('encoder VRAM cap',cap,1,config.vram_mib)


def _start_worker(config, shape, cancel, before_worker, *, framed):
    w,h,t,ny,nx,size=shape
    cap=_worker_cap(config,before_worker)
    argv=[str(config.worker),str(config.mmproj),str(w),str(h),str(config.device),str(cap),
          'video-v10' if framed else 'video']
    worker=Child(argv,cancel=cancel,deadline=time.monotonic()+config.timeout_s,encoder=True)
    try:
        magic,patch,merge,rx,ry,out,used=READY.unpack(worker.read_exact(READY.size))
        if (magic,patch,merge,rx,ry,out)!=((b'SVCX' if framed else b'SVC4'),config.geometry.spatial_patch,
                                         config.geometry.spatial_merge,nx,ny,config.out_dim):
            raise VideoError('video_encode_failed','CUDA worker geometry or protocol mismatch')
        if not 0<used<=cap*1024**2:
            raise VideoError('video_limit','CUDA worker exceeds tracked device byte budget')
        return worker,used
    except BaseException:
        worker.close(); raise


class CudaWorkerPool:
    """At most one SVCX tower, reusable ONLY inside an existing engine FIFO turn.

    A barrier acknowledges each selection before it is staged. A clean process
    EOF is mandatory before the owner releases FIFO. Never hold GPU allocations
    across LLM generation, other requests, or unverified cancellation.
    """
    def __init__(self, config, cancel=None):
        if not config.rgb8: raise VideoError('invalid_video_parameter','reusable CUDA worker requires SVCX')
        self.config=config; self.cancel=Cancellation(cancel)
        self.worker=None; self.shape=None; self.used=0
        self.starts=0; self.reuses=0

    def prepare_shape(self, shape):
        self.cancel.check()
        if self.worker is not None and self.shape!=(shape[0],shape[1]): self.finish()

    def acquire(self, shape, before_worker):
        self.prepare_shape(shape)
        if self.worker is None:
            self.worker,self.used=_start_worker(self.config,shape,self.cancel,before_worker,framed=True)
            self.shape=shape[:2]; self.starts+=1
        else:
            self.worker._check(); self.reuses+=1
        return self.worker,self.used

    def finish(self):
        worker=self.worker
        self.worker=None; self.shape=None; self.used=0
        if worker is not None:
            try: worker.close_input(); worker.finish()
            finally: worker.close()

    def abort(self):
        worker=self.worker
        self.worker=None; self.shape=None; self.used=0
        if worker is not None: worker.close()

    def __enter__(self): return self
    def __exit__(self, typ, value, tb):
        if typ is None: self.finish()
        else: self.abort()


def iter_cuda_embeddings(frames: Iterator[DecodedFrame], plan: VideoPlan, metadata: VideoMetadata,
                         config: CudaVideoConfig, cancel=None, *, memo=None, before_worker=None,
                         pool=None) -> Iterator[CudaVideoSlice]:
    """Encode a selection, retaining only bounded RGB data and one output slice.

    Legacy SVC4 requires clean EOF. SVCX validates each selection via DONE
    barrier, then validates EOF before FIFO release (local pool or caller-owned
    pool). Any failure aborts a borrowed pool; no dirty worker is reused.
    """
    token=Cancellation(cancel); pairs=None; success=False; owned=None
    try:
        token.check()
        shape=_shape(config,plan); w,h,t,ny,nx,size=shape
        if pool is not None and (not config.rgb8 or pool.config!=config):
            raise VideoError('invalid_video_parameter','inconsistent reusable CUDA worker configuration')
        with ExitStack() as stack:
            if config.rgb8 and pool is None:
                owned=stack.enter_context(CudaWorkerPool(config,token)); pool=owned
            worker=None; used=0; out=config.out_dim
            pairs=iter_video_pairs(frames,plan,metadata); count=0
            for pair in pairs:
                token.check()
                if pair.index!=count or count>=t:
                    raise VideoError('video_encode_failed','invalid temporal slice order')
                data=memo.get(pair) if memo is not None else None
                device_bytes=0
                if data is None:
                    if worker is None:
                        if pool is not None: worker,used=pool.acquire(shape,before_worker)
                        else:
                            worker,used=_start_worker(config,shape,token,before_worker,framed=False)
                            stack.enter_context(worker)
                        token.check()
                    if config.rgb8: worker.write_exact(b'PAIR')
                    worker.write_exact(pair.first.rgb); worker.write_exact(pair.second.rgb)
                    data=worker.read_exact(size); device_bytes=used
                    if memo is not None: memo.put(pair,data)
                token.check(); count+=1
                yield CudaVideoSlice(pair.index,pair.first.stamp,pair.second.stamp,pair.first_target_us,
                                     pair.second_target_us,pair.padded,(ny,nx),out,device_bytes,data)
            if count!=t: raise VideoError('video_encode_failed','CUDA worker returned too few slices')
            if worker is not None:
                if config.rgb8:
                    worker.write_exact(b'DONE')
                    if worker.read_exact(4)!=b'DONE':
                        raise VideoError('video_encode_failed','CUDA worker selection barrier mismatch')
                else: worker.close_input(); worker.finish()
            token.check()
        success=True
    finally:
        try:
            if not success and pool is not None: pool.abort()
            if pairs is not None: pairs.close()
        finally:
            close=getattr(frames,'close',None)
            if close is not None: close()
