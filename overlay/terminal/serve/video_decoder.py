"""V2: authorized local staging, exact presentation index and FFmpeg RGB8 decoding.

This module does not accept URLs or paths from model tools, nor expose HTTP routes.
One decoder instance belongs to one request scope. No whole-video RGB buffer.
The initial index pass decodes the selected stream once (metadata only in Python);
subsequent requests seek near the requested keyframe and select actual PTS.
"""
from __future__ import annotations

from array import array
from bisect import bisect_right
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
import threading
import time
from uuid import uuid4

from serve.video_contract import (US, DecodedFrame, FrameStamp, StagedVideo, VideoError,
                                  VideoGeometry, VideoLimits, VideoMetadata, VideoPlan,
                                  _integer, checked_frames, plan_selection)
from serve.video_ffmpeg_io import Cancellation, Child
from serve.video_analysis import Region, MotionRegion, crop_filter
from serve.video_cache import file_identity
from serve.video_performance import NvdecConfig

# Standalone containers only. In particular no HLS, DASH, concat, image sequences,
# playlists, network protocols or device inputs. MOV external references are off
# by FFmpeg default. Only fd protocol is enabled; the child receives a seekable
# duplicate of the private staged file as fd 0. No file/network protocol.
# This is defense in depth, NOT an OS sandbox for media codecs.
_FORMATS = "mov,matroska,webm,avi,mpegts,mpeg,flv,ogg,asf,mxf"
_MAX_EXACT_DOUBLE = (1 << 53) - 1  # FFmpeg select expressions use double


@lru_cache(maxsize=16)
def _check_fd_protocol(exe):
    """Do not silently fall back to a path/URL-based decoder on old FFmpeg."""
    with Child([exe, '-hide_banner', '-v', 'error', '-protocols'], cancel=Cancellation(),
               deadline=time.monotonic()+5) as child:
        output = child.read_all(65536)
    inputs = output.split(b'Input:', 1)[-1].split(b'Output:', 1)[0]
    if b'fd' not in inputs.split():
        raise VideoError("video_dependency_missing", "FFmpeg/ffprobe with the seekable fd protocol are required")


@dataclass(frozen=True)
class DecoderLimits:
    max_index_frames: int = 5_200_000
    max_total_staged_bytes: int = 16 * 1024**3
    max_probe_bytes: int = 1024**2
    max_alloc_bytes: int = 512 * 1024**2  # one FFmpeg allocation, not RSS
    threads: int = 2
    stage_timeout_s: int = 600
    probe_timeout_s: int = 30
    index_timeout_s: int = 900
    decode_timeout_s: int = 180          # shared by seek + fallback

    def __post_init__(self):
        for name, value in vars(self).items():
            _integer(name, value, 1, 2**63 - 1)
        _integer("max_index_frames", self.max_index_frames, 1, 2**31 - 1)
        _integer("threads", self.threads, 1, 32)


@dataclass(frozen=True)
class StreamInfo:
    """Trusted stream metadata for V3/V7 (display width/height in asset.metadata)."""
    codec: str
    coded_width: int
    coded_height: int
    rotation: int
    sar_num: int
    sar_den: int
    frame_count: int
    keyframe_count: int
    color_space: str
    color_range: str
    color_transfer: str
    duration_source: str  # stream/frame duration or conservative last-PTS lower bound
    inferred_pts_count: int
    pixel_format: str = "unknown"
    constant_pixel_format: bool = False

    @property
    def display_aspect(self):
        ratio = Fraction(self.coded_width * self.sar_num, self.coded_height * self.sar_den)
        return 1 / ratio if self.rotation % 180 else ratio


@dataclass
class _Index:
    pts: array
    keyframes: array  # presentation ordinals, not packet indices
    metadata: VideoMetadata
    info: StreamInfo

    def ordinal_at(self, target_us):
        m = self.metadata
        # Match V1's integer floor conversion exactly even for fractional time bases.
        threshold = m.start_pts + ((target_us + 1) * m.time_base_den - 1) // (m.time_base_num * US)
        return max(0, bisect_right(self.pts, threshold) - 1)

    def stamp(self, ordinal):
        pts = self.pts[ordinal]
        return FrameStamp(ordinal, pts, self.metadata.presentation_us(pts))

    def unique_pts(self, ordinal):
        p = self.pts[ordinal]
        return (ordinal == 0 or p != self.pts[ordinal - 1]) and (ordinal + 1 == len(self.pts) or p != self.pts[ordinal + 1])

    def seek_before(self, ordinal):
        # One earlier keyframe for preroll, if available. No speculative seek for
        # a negative timestamp or a seek near the start; use ordinal path instead.
        pos = bisect_right(self.keyframes, ordinal) - 1
        if pos <= 0:
            return None
        key = self.keyframes[pos - 1]
        if key == 0:
            return None
        m = self.metadata
        micros = self.pts[key] * m.time_base_num * US // m.time_base_den - 1
        return None if micros <= 0 else f"{micros // US}.{micros % US:06d}"


@dataclass
class _Asset:
    asset: StagedVideo
    path: Path
    index: _Index


def _optional_int(value):
    if value is None or value == "N/A":
        return None
    if type(value) is int:
        return value
    if not isinstance(value, str) or len(value) > 24 or not value.lstrip('-').isdigit():
        raise ValueError("not an integer")
    return int(value)


def _rate(value, sep='/'):
    if not isinstance(value, str) or len(value) > 50:
        raise ValueError("invalid time base")
    left, right = value.split(sep)
    num, den = int(left), int(right)
    if not 0 < num <= 2**31 - 1 or not 0 < den <= 2**31 - 1:
        raise ValueError("invalid time base")
    return num, den


def _frame_fields(line):
    if not line.startswith(b'frame|'):
        return None
    # Selected fields are numeric; FFprobe may append side-data fields. Do not
    # parse or retain arbitrary SEI text/metadata, only exact selected keys.
    fields = {}
    for field in line.split(b'|')[1:]:
        key, sep, value = field.partition(b'=')
        if not sep or key not in (b'pts', b'best_effort_timestamp', b'duration', b'pkt_duration', b'key_frame', b'width', b'height', b'color_transfer', b'pix_fmt'):
            continue
        if key in fields:
            raise ValueError("repeated frame field")
        fields[key] = value.decode('ascii') if key in (b'color_transfer', b'pix_fmt') else _optional_int(value.decode('ascii'))
    return fields


class FFmpegVideoDecoder:
    """Request-owned asset store and VideoDecoder implementation.

    `stage_local` is a TRUSTED host/stager boundary, never a public URL resolver.
    It snapshots an already authorized regular file into a private directory;
    `decode` uses only an exact StagedVideo issued by this store. Context-manager
    order: scope -> decoder -> staging()/lease -> closing(frame iterator). A
    scope/lease can act as cancellation token; externally supplied cancel must
    expose is_set(). Use scope.staging() to retain admission while indexing.
    """
    def __init__(self, geometry: VideoGeometry, limits: VideoLimits | None = None, *,
                 io_limits: DecoderLimits | None = None, ffmpeg="ffmpeg", ffprobe="ffprobe",
                 temp_root=None, cache=None):
        if not isinstance(geometry, VideoGeometry) or (limits is not None and not isinstance(limits, VideoLimits)):
            raise VideoError("invalid_video_limits", "invalid decoder geometry or limits")
        if io_limits is not None and not isinstance(io_limits, DecoderLimits):
            raise VideoError("invalid_video_limits", "invalid FFmpeg limits")
        self.geometry, self.limits = geometry, limits or VideoLimits()
        self.io = io_limits or DecoderLimits()
        self.ffmpeg = shutil.which(os.fspath(ffmpeg))
        self.ffprobe = shutil.which(os.fspath(ffprobe))
        if not self.ffmpeg or not self.ffprobe:
            raise VideoError("video_dependency_missing", "FFmpeg and ffprobe must be installed")
        _check_fd_protocol(self.ffmpeg)
        _check_fd_protocol(self.ffprobe)
        self._dir = tempfile.TemporaryDirectory(prefix='strata-video-', dir=temp_root)
        self._lock = threading.RLock()
        self._closed = threading.Event()
        self._busy = False
        self._assets: dict[str, _Asset] = {}
        self._bytes = 0
        self.cache = cache
        self._nvdec = None  # only set within a FIFO-owned native encode selection
        self._cache_identity = self._dependency_identity() if cache is not None else None

    @contextmanager
    def hardware_selection(self, config):
        """Runtime owns FIFO while active. Metadata analysis stays software-only."""
        if not isinstance(config,NvdecConfig):
            raise VideoError('invalid_video_parameter','invalid NVDEC configuration')
        with self._lock:
            if self._busy or self._nvdec is not None or self._closed.is_set():
                raise VideoError('video_limit','decoder cannot change hardware policy during an operation')
            self._nvdec=config
        try:
            yield
        finally:
            with self._lock:
                self._nvdec=None

    def _dependency_identity(self):
        return (file_identity(self.ffmpeg),file_identity(self.ffprobe),self.io.threads)

    def cache_identity(self):
        current=self._dependency_identity()
        if self._cache_identity is not None and current!=self._cache_identity:
            raise VideoError("native_video_unavailable", "video decoder dependencies changed during request")
        return current

    @contextmanager
    def _operation(self, cancel):
        token = Cancellation(self._closed, cancel)
        with self._lock:
            token.check()
            if self._busy:
                raise VideoError("video_limit", "another video operation is active in this request")
            self._busy = True
        try:
            yield token
        finally:
            with self._lock:
                self._busy = False
                if self._closed.is_set():
                    self._cleanup()

    def _cleanup(self):
        self._assets.clear()
        self._bytes = 0
        self._dir.cleanup()

    def close(self):
        with self._lock:
            self._closed.set()
            if not self._busy:
                self._cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _lookup(self, asset):
        with self._lock:
            if self._closed.is_set():
                raise VideoError("video_cancelled", "video decoder closed")
            if not isinstance(asset, StagedVideo):
                raise VideoError("invalid_staged_video", "expected an authorized video asset")
            record = self._assets.get(asset.asset_id)
            if record is None or record.asset != asset:
                raise VideoError("video_not_found", "unknown staged asset in this request")
            return record

    def info(self, asset):
        return self._lookup(asset).index.info

    def frame_stamp(self, asset, ordinal):
        index = self._lookup(asset).index
        _integer("ordinal", ordinal, 0, len(index.pts)-1)
        return index.stamp(ordinal)

    def _input_options(self):
        return ["-max_alloc", str(self.io.max_alloc_bytes), "-protocol_whitelist", "fd", "-fd", "0",
                "-format_whitelist", _FORMATS, "-threads", str(self.io.threads),
                "-max_pixels", str(self.limits.max_source_pixels), "-err_detect", "explode"]

    def stage_local(self, path: Path, *, stream_index=None, cancel=None) -> StagedVideo:
        """Snapshot a host-authorized file, probe, and build a compact presentation index.

        The caller is responsible for authorizing path/parent directories. This
        method rejects URI strings, symlink leaf (where O_NOFOLLOW exists), special
        files, oversized or changing files. No HTTP fetch and no shell expansion.
        """
        if not isinstance(path, Path) or not path.is_absolute():
            raise VideoError("invalid_video_source", "staging requires a trusted absolute local Path")
        return self._stage(path, stream_index=stream_index, cancel=cancel)

    def stage_fd(self, fd: int, *, stream_index=None, cancel=None) -> StagedVideo:
        """Snapshot an already authorized regular file descriptor (trusted host only).

        The caller keeps it open until this method returns. Never accept an fd
        number from an HTTP request. The descriptor's identity, not a pathname,
        is used for the copy, preventing a path/symlink substitution race.
        """
        _integer("fd", fd, 0, 2**31-1)
        return self._stage(fd, stream_index=stream_index, cancel=cancel)

    def _stage(self, source, *, stream_index=None, cancel=None):
        if stream_index is not None:
            _integer("stream_index", stream_index, 0, 2**31 - 1)
        with self._operation(cancel) as token:
            if len(self._assets) >= self.limits.max_videos:
                raise VideoError("video_limit", "too many staged videos in request")
            key = uuid4().hex
            target = Path(self._dir.name) / (key + '.media')
            try:
                size, digest = self._snapshot(source, target, token)
                if self.cache is not None: self.cache_identity()
                index = self._probe_index(target, stream_index, token)
                if self.cache is not None: self.cache_identity()
                asset = StagedVideo(key, digest, size, index.metadata)
                with self._lock:
                    token.check()
                    self._assets[key] = _Asset(asset, target, index)
                    self._bytes += size
                return asset
            except BaseException:
                target.unlink(missing_ok=True)
                raise

    def _snapshot(self, source, target, token):
        deadline = time.monotonic() + self.io.stage_timeout_s
        digest = hashlib.sha256()
        size = 0
        flags = os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_BINARY', 0)
        try:
            if isinstance(source, int):
                fd = os.dup(source)
            else:
                if source.is_symlink():
                    raise VideoError("invalid_video_source", "symlink source is not allowed")
                fd = os.open(source, flags)
            with os.fdopen(fd, 'rb') as src:
                before = os.fstat(src.fileno())
                if not stat.S_ISREG(before.st_mode) or before.st_size <= 0:
                    raise VideoError("invalid_video_source", "expected a nonempty regular media file")
                cap = min(self.limits.max_source_bytes, self.io.max_total_staged_bytes - self._bytes)
                if before.st_size > cap:
                    raise VideoError("video_limit", "staged source byte limit exceeded")
                # stage_fd uses a freshly opened descriptor and pread so the
                # caller's offset is neither trusted nor modified.
                with target.open('xb') as dst:
                    while True:
                        token.check()
                        if time.monotonic() >= deadline:
                            raise VideoError("video_timeout", "media staging deadline exceeded")
                        data = os.pread(src.fileno(), 1024**2, size) if isinstance(source, int) else src.read(1024**2)
                        if not data:
                            break
                        size += len(data)
                        if size > cap or size > before.st_size:
                            raise VideoError("video_limit", "staged source grew or exceeded byte limit")
                        digest.update(data)
                        dst.write(data)
                after = os.fstat(src.fileno())
                if (size != before.st_size or after.st_size != before.st_size or
                    after.st_mtime_ns != before.st_mtime_ns or after.st_ctime_ns != before.st_ctime_ns):
                    raise VideoError("invalid_video_source", "media source changed during staging")
        except OSError:
            raise VideoError("invalid_video_source", "could not snapshot authorized local media") from None
        return size, digest.hexdigest()

    def _probe_index(self, path, stream_index, token):
        fields = ("stream=index,codec_type,codec_name,width,height,time_base,start_pts,duration_ts,"
                  "sample_aspect_ratio,color_space,color_range,color_transfer,pix_fmt:stream_disposition=attached_pic:"
                  "stream_side_data=rotation,side_data_type")
        cmd = [self.ffprobe, '-v', 'error', *self._input_options(), '-select_streams', 'v',
               '-show_entries', fields, '-of', 'json', '-i', 'fd:']
        with Child(cmd, cancel=token, deadline=time.monotonic()+self.io.probe_timeout_s, input_path=path) as child:
            raw = child.read_all(self.io.max_probe_bytes)
        try:
            streams = json.loads(raw)['streams']
            stream = next((s for s in streams if s.get('codec_type') == 'video' and
                           not s.get('disposition', {}).get('attached_pic', 0) and
                           (stream_index is None or s['index'] == stream_index)), None)
            if stream is None:
                raise VideoError("invalid_video_source", "no selected moving-video stream")
            width, height, selected = stream['width'], stream['height'], stream['index']
            _integer('width', width, 1, 2**31-1)
            _integer('height', height, 1, 2**31-1)
            _integer('stream_index', selected, 0, 2**31-1)
            if width * height > self.limits.max_source_pixels:
                raise VideoError("video_limit", "source pixel limit exceeded")
            num, den = _rate(stream['time_base'])
            stream_start = _optional_int(stream.get('start_pts'))
            stream_duration = _optional_int(stream.get('duration_ts'))
            if stream_duration is not None and stream_duration * num * US > self.limits.max_duration_us * den:
                raise VideoError("video_limit", "source duration limit exceeded")
            sar = stream.get('sample_aspect_ratio', '1:1')
            sar_num, sar_den = (1, 1) if sar in ('N/A', '0:1', '0:0') else _rate(sar, ':')
            rotation = 0
            for side in stream.get('side_data_list', []):
                if 'rotation' in side:
                    rotation = _optional_int(side['rotation'])
                    if rotation is None or rotation % 90:
                        raise VideoError("video_unsupported", "non-orthogonal display rotation is not supported")
            transfer = stream.get('color_transfer', 'unknown')
            if transfer in ('smpte2084', 'arib-std-b67'):
                raise VideoError("video_unsupported", "HDR PQ/HLG requires a qualified tone-mapping path")
        except VideoError:
            raise
        except (KeyError, TypeError, ValueError, StopIteration, AttributeError, OverflowError):
            raise VideoError("invalid_video_source", "invalid video stream metadata") from None

        pts, keys = array('q'), array('I')
        last_duration = None
        inferred_pts = 0
        pixel_format = str(stream.get("pix_fmt", "unknown"))
        constant_pixel_format = pixel_format != "unknown"
        cmd = [self.ffprobe, '-v', 'error', *self._input_options(), '-select_streams', str(selected),
               '-show_frames', '-show_entries', 'frame=key_frame,pts,best_effort_timestamp,duration,pkt_duration,width,height,color_transfer,pix_fmt',
               '-of', 'compact=p=1:nk=0', '-i', 'fd:']
        with Child(cmd, cancel=token, deadline=time.monotonic()+self.io.index_timeout_s, input_path=path) as child:
            try:
                for line in child.lines():
                    f = _frame_fields(line)
                    if f is None:
                        continue
                    constant_pixel_format = constant_pixel_format and f.get(b'pix_fmt') == pixel_format
                    p = f.get(b'best_effort_timestamp')
                    if p is None:
                        p = f.get(b'pts')
                    if p != f.get(b'pts'):
                        inferred_pts += 1
                    if p is None or not -(2**63) <= p <= 2**63-1 or (pts and p < pts[-1]):
                        raise VideoError("invalid_video_timestamp", "missing or nonmonotonic presentation timestamps")
                    if f.get(b'color_transfer') in ('smpte2084', 'arib-std-b67'):
                        raise VideoError("video_unsupported", "HDR PQ/HLG requires a qualified tone-mapping path")
                    if (f.get(b'width'), f.get(b'height')) != (width, height):
                        raise VideoError("video_unsupported", "mid-stream raster changes are not supported")
                    if len(pts) >= self.io.max_index_frames:
                        raise VideoError("video_limit", "presentation index frame limit exceeded")
                    if pts and (p - pts[0]) * num * US >= self.limits.max_duration_us * den:
                        raise VideoError("video_limit", "source duration limit exceeded")
                    if f.get(b'key_frame') == 1:
                        keys.append(len(pts))
                    pts.append(p)
                    last_duration = f.get(b'duration') or f.get(b'pkt_duration')
            except (ValueError, OverflowError) as exc:
                if isinstance(exc, VideoError):
                    raise
                raise VideoError("invalid_video_timestamp", "invalid presentation index row") from None
        if not pts:
            raise VideoError("invalid_video_source", "video contains no decodable presentation frames")
        start = min(pts[0], stream_start) if stream_start is not None else pts[0]
        ends = []
        if last_duration is not None and last_duration > 0:
            ends.append(pts[-1] + last_duration)
        if stream_start is not None and stream_duration is not None and stream_duration > 0:
            ends.append(stream_start + stream_duration)
        if ends and max(ends) > pts[-1]:
            duration = ((max(ends) - start) * num * US + den - 1) // den
            duration_source = "stream_or_frame_duration"
        else:
            # Some valid VFR containers omit the final frame duration and end at
            # its PTS (e.g. duplicate timestamps in Matroska). Do not invent a
            # frame period from nominal FPS. Expose only a conservative known
            # interval through the last indexed timestamp, marked in StreamInfo.
            duration = (pts[-1] - start) * num * US // den + 1
            duration_source = "last_pts_lower_bound"
        if not 0 < duration <= self.limits.max_duration_us:
            raise VideoError("video_limit", "source duration limit exceeded")
        display_w, display_h = (height, width) if rotation % 180 else (width, height)
        metadata = VideoMetadata(duration, display_w, display_h, selected, num, den, start)
        info = StreamInfo(str(stream.get('codec_name', 'unknown')), width, height, rotation, sar_num, sar_den,
                          len(pts), len(keys), str(stream.get('color_space', 'unknown')),
                          str(stream.get('color_range', 'unknown')), str(transfer), duration_source, inferred_pts, pixel_format, constant_pixel_format)
        return _Index(pts, keys, metadata, info)

    def decode(self, asset: StagedVideo, plan: VideoPlan, cancel=None, *, region=None):
        """Yield exactly one checked RGB8 frame per target, with actual PTS/ordinal.

        Repeated samples reuse the same immutable DecodedFrame object. Consume to
        EOF (or explicitly close); do not commit encoder/context output until EOF
        validation succeeds. No partial selection may be committed on error.
        """
        with self._operation(cancel) as token:
            record = self._lookup(asset)
            if self._nvdec is not None: self._nvdec.validate_stream(record.index.info)
            if not isinstance(plan, VideoPlan) or plan != plan_selection(plan.selection, asset.metadata, self.geometry, self.limits):
                raise VideoError("invalid_video_parameter", "selection plan is inconsistent with the decoder")
            if region is not None and not isinstance(region, (Region,MotionRegion)):
                raise VideoError("invalid_video_region", "expected validated ROI")
            yield from checked_frames(self._samples(record, plan, token, region), plan, asset.metadata)

    def sample_refs(self, asset, plan, region=None):
        """Exact source identities from the authorized snapshot and V2 PTS index.

        Pair caching may bypass decode only for these immutable source frames.
        The actual raster/crop, not a filename, requested timestamp or track ID,
        determines identity. Repeated VFR targets can share the same source row.
        """
        record=self._lookup(asset)
        if not isinstance(plan,VideoPlan) or plan!=plan_selection(plan.selection,asset.metadata,self.geometry,self.limits):
            raise VideoError('invalid_video_parameter','selection plan is inconsistent with the decoder')
        index=record.index; m=asset.metadata
        if self._nvdec is not None: self._nvdec.validate_stream(index.info)
        ordinals=tuple(index.ordinal_at(t) for t in plan.targets_us)
        if region is None:
            crops=(None,)*len(ordinals)
        elif isinstance(region,Region):
            crops=(('static',*region.pixels(m.width,m.height)),)*len(ordinals)
        elif isinstance(region,MotionRegion):
            crops=tuple(('tracked',x,y,region.width,region.height) for x,y in region.for_ordinals(m,ordinals))
        else:
            raise VideoError('invalid_video_region','expected validated ROI')
        common=(self.cache_identity(),asset.sha256,m,index.info,plan.selection.width,plan.selection.height,
                (self._nvdec,os.environ.get("CUDA_VISIBLE_DEVICES"),os.environ.get("CUDA_DEVICE_ORDER")) if self._nvdec is not None else None)
        return tuple(((common,stamp,crop),stamp) for ordinal,crop in zip(ordinals,crops) for stamp in (index.stamp(ordinal),))

    def _cached_samples(self, record, plan, token, region=None):
        refs=self.sample_refs(record.asset,plan,region)
        # Only one reference per unique ordinal. Pin hits for this iterator so
        # adding misses cannot evict memory still held by the iterator.
        by_ordinal={stamp.ordinal:key for key,stamp in refs}
        hits={}; missing=[]; inserted=set()
        for ordinal,key in by_ordinal.items():
            token.check(); value=self.cache.get(key)
            if value is None: missing.append(ordinal)
            else: hits[ordinal]=value
        protected={by_ordinal[i] for i in hits}
        frames=(self._selected(record,plan,tuple(missing),token) if region is None else
                self._selected(record,plan,tuple(missing),token,region)) if missing else iter(())
        complete=False; previous=None
        try:
            for key,stamp in refs:
                token.check()
                if previous is None or previous.stamp.ordinal!=stamp.ordinal:
                    previous=hits.get(stamp.ordinal)
                    if previous is None:
                        previous=next(frames,None)
                        if (not isinstance(previous,DecodedFrame) or previous.stamp!=stamp or
                            (previous.width,previous.height)!=(plan.selection.width,plan.selection.height)):
                            raise VideoError('invalid_video_frame','decoder missed an indexed frame')
                        if self.cache.put(key,previous,len(previous.rgb)+1024,protected): inserted.add(key)
                    if previous.stamp!=stamp:
                        raise VideoError('invalid_video_frame','cached frame disagrees with PTS index')
                yield previous
            if next(frames,None) is not None:
                raise VideoError('invalid_video_frame','decoder returned unexpected indexed frames')
            self.cache_identity(); token.check(); complete=True
        finally:
            try:
                close=getattr(frames,'close',None)
                if close is not None: close()
            finally:
                if not complete:
                    for key in inserted: self.cache.discard(key)

    def _samples(self, record, plan, token, region=None):
        if self.cache is not None and self.cache.limit:
            yield from self._cached_samples(record,plan,token,region)
            return
        index = record.index
        ordinals = tuple(index.ordinal_at(t) for t in plan.targets_us)
        unique = tuple(dict.fromkeys(ordinals))
        previous = None
        frames = self._selected(record, plan, unique, token) if region is None else self._selected(record, plan, unique, token, region)
        try:
            for ordinal in ordinals:
                token.check()
                if previous is None or previous.stamp.ordinal != ordinal:
                    previous = next(frames, None)
                    if previous is None or previous.stamp.ordinal != ordinal:
                        raise VideoError("invalid_video_frame", "decoder missed an indexed frame")
                yield previous
            if next(frames, None) is not None:
                raise VideoError("invalid_video_frame", "decoder returned unexpected indexed frames")
        finally:
            frames.close()

    def _selected(self, record, plan, ordinals, token, region=None):
        index = record.index
        deadline = time.monotonic() + self.io.decode_timeout_s
        # PTS matching is safe only for unique exact integers. Duplicate PTS must
        # select by ordinal from the beginning, not by a timestamp expression.
        seek = index.seek_before(ordinals[0]) if all(index.unique_pts(i) and
                  abs(index.pts[i]) <= _MAX_EXACT_DOUBLE for i in ordinals) else None
        completed = 0
        if seek is not None:
            try:
                for frame in (self._decode_run(record, plan, ordinals, token, deadline, seek) if region is None else
                              self._decode_run(record, plan, ordinals, token, deadline, seek, region)):
                    completed += 1
                    yield frame
                return
            except VideoError as exc:
                if exc.code not in ('video_seek_mismatch', 'video_decode_failed') or completed == len(ordinals):
                    raise
                # Never replay a previously emitted frame. Remaining frames use
                # the exact start-to-ordinal path with the same overall deadline.
        yield from (self._decode_run(record, plan, ordinals[completed:], token, deadline, None) if region is None else
                    self._decode_run(record, plan, ordinals[completed:], token, deadline, None, region))

    def _decode_run(self, record, plan, ordinals, token, deadline, seek, region=None):
        m = record.asset.metadata
        w, h = plan.selection.width, plan.selection.height
        if seek is not None:
            values = (record.index.pts[i] for i in ordinals)
            expr = '+'.join(f'eq(pts,{i})' for i in values)
        else:
            expr = '+'.join(f'eq(n,{i})' for i in ordinals)
        # `select` before scale/format: only selected frames become RGB. Preserve
        # original presentation timestamps (-copyts, passthrough, no fps filter).
        # Autorotation precedes user filters. RGB before crop avoids chroma
        # subsampling rounding odd edges, including moving crops.
        crop = crop_filter(region,m,ordinals)
        hw=self._nvdec
        transfer=hw.post_select(record.index.info.rotation) if hw is not None else ""
        vf = f"select='{expr}',{transfer}{crop}scale={w}:{h}:flags=bilinear,setsar=1,format=rgb24,showinfo=checksum=0"
        cmd = [self.ffmpeg, '-hide_banner', '-nostdin', '-nostats', '-v', 'info', '-xerror',
               '-copyts', '-filter_threads', '1', *self._input_options()]
        if hw is not None: cmd += hw.input_args()
        if seek is not None:
            cmd += ['-seek_timestamp', '1', '-ss', seek, '-noaccurate_seek']
        cmd += ['-i', 'fd:', '-map', f'0:{m.stream_index}', '-an', '-sn', '-dn', '-vf', vf,
                '-fps_mode', 'passthrough', '-frames:v', str(len(ordinals)), '-c:v', 'rawvideo',
                '-threads', '1', '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1']
        with Child(cmd, cancel=token, deadline=deadline, input_path=record.path, showinfo=True) as child:
            event = child.event()
            if event is None and hw is not None:
                # Strict CUDA frames + hwdownload means FFmpeg cannot silently
                # continue on software. No verified frame sequence is failure.
                raise VideoError('video_decode_failed','NVDEC did not produce a verified hardware frame sequence')
            if event != ('base', (m.time_base_num, m.time_base_den)):
                # Fail closed rather than assume a conversion of the actual
                # integer PTS; FFprobe and showinfo must agree on the time base.
                raise VideoError("video_seek_mismatch", "decoder time base disagrees with index")
            for n, ordinal in enumerate(ordinals):
                stamp = record.index.stamp(ordinal)
                if child.event() != ('frame', (n, stamp.pts, w, h)):
                    raise VideoError("video_seek_mismatch", "decoded PTS or raster disagrees with index")
                rgb = child.read_exact(w * h * 3)
                yield DecodedFrame(stamp, w, h, rgb)
            if child.event() is not None:
                raise VideoError("video_seek_mismatch", "unexpected extra frame metadata")
            child.finish()
