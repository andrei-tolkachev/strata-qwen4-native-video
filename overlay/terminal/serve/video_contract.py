"""Native video V1: validated media, timeline and resource contracts (no media I/O).

Times in the public selection contract are integer microseconds on the presentation
axis relative to stream start. Original PTS and time base are carried separately.
No path or URL obtained from a model tool is ever a decoder argument.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Iterator, Protocol
from urllib.parse import urlsplit

VIDEO_CONTRACT_VERSION = 1
VIDEO_PARTS = ("input_video", "video_url", "video")
VIDEO_UNAVAILABLE = "native_video_unavailable: this build does not yet support native video input"
US = 1_000_000


class VideoError(ValueError):
    """A bounded, client-safe error. Never include source URLs or local paths."""
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


def _integer(name: str, value: int, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise VideoError("invalid_video_parameter", f"{name} must be an integer in [{low}, {high}]")
    return value


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


@dataclass(frozen=True)
class VideoSource:
    """Untrusted input locator, not permission to open it. V2 must stage/authorize it."""
    url: str = field(repr=False)

    def __post_init__(self):
        url = self.url
        if not isinstance(url, str) or not 1 <= len(url) <= 8192 or any(ord(c) <= 32 or ord(c) == 127 for c in url):
            raise VideoError("invalid_video_source", "expected a bounded URL without whitespace or controls")
        try:
            p = urlsplit(url)
            if p.scheme in ("http", "https"):
                if not p.hostname or p.username is not None or p.password is not None or p.fragment or "\\" in url:
                    raise ValueError
                _ = p.port
            elif p.scheme == "file":
                if p.netloc not in ("", "localhost") or not p.path.startswith("/") or p.query or p.fragment:
                    raise ValueError
            else:
                raise ValueError
        except ValueError:
            raise VideoError("invalid_video_source", "expected an HTTP(S) or local staged file URL") from None

    @classmethod
    def from_part(cls, part: dict) -> VideoSource:
        if not isinstance(part, dict) or part.get("type") not in VIDEO_PARTS:
            raise VideoError("invalid_video_source", "expected a video content part")
        kind = part["type"]
        value = part.get(kind)
        if isinstance(value, dict):
            value = value.get("url")
        return cls(value)


@dataclass(frozen=True)
class VideoLimits:
    """Conservative operator defaults, not model training limits. No unbounded allocation."""
    max_scopes: int = 4
    max_videos: int = 4                   # per request scope
    max_source_bytes: int = 8 * 1024**3
    max_duration_us: int = 24 * 3600 * US
    max_source_pixels: int = 8192 * 4320
    max_frames_per_selection: int = 256
    max_frames_per_scope: int = 4096      # cumulative admitted work, even on failure
    max_selections_per_scope: int = 64   # cumulative, even on failure
    max_inflight_selections: int = 1      # per scope
    max_prepared_pixels: int = 1920 * 1088
    max_batch_rgb_bytes: int = 256 * 1024**2   # planned uncompressed RGB output, not total RAM/VRAM
    max_fps: int = 60

    def __post_init__(self):
        for name, val in vars(self).items():
            _integer(name, val, 1, 2**63 - 1)
        if self.max_frames_per_selection > self.max_frames_per_scope:
            raise VideoError("invalid_video_limits", "selection frames exceed request work limit")
        if self.max_fps > US:
            raise VideoError("invalid_video_limits", "FPS exceeds timeline precision")


@dataclass(frozen=True)
class VideoMetadata:
    duration_us: int
    width: int
    height: int
    stream_index: int
    time_base_num: int
    time_base_den: int
    start_pts: int

    def __post_init__(self):
        _integer("duration_us", self.duration_us, 1, 2**63 - 1)
        _integer("width", self.width, 1, 2**31 - 1)
        _integer("height", self.height, 1, 2**31 - 1)
        _integer("stream_index", self.stream_index, 0, 2**31 - 1)
        _integer("time_base_num", self.time_base_num, 1, 2**31 - 1)
        _integer("time_base_den", self.time_base_den, 1, 2**31 - 1)
        _integer("start_pts", self.start_pts, -(2**63), 2**63 - 1)

    def presentation_us(self, pts: int) -> int:
        """Exact rational conversion, rounded down; handles negative/nonzero source start PTS."""
        _integer("pts", pts, -(2**63), 2**63 - 1)
        return (pts - self.start_pts) * self.time_base_num * US // self.time_base_den


@dataclass(frozen=True)
class StagedVideo:
    """Trusted stager result. asset_id is an opaque lookup key, not a path."""
    asset_id: str
    sha256: str
    size_bytes: int
    metadata: VideoMetadata

    def __post_init__(self):
        if not isinstance(self.asset_id, str) or not re.fullmatch(r"[0-9a-f]{32}", self.asset_id):
            raise VideoError("invalid_staged_video", "invalid opaque asset ID")
        if not isinstance(self.sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise VideoError("invalid_staged_video", "invalid content digest")
        _integer("size_bytes", self.size_bytes, 1, 2**63 - 1)
        if not isinstance(self.metadata, VideoMetadata):
            raise VideoError("invalid_staged_video", "missing video metadata")


@dataclass(frozen=True)
class VideoGeometry:
    """Must be constructed from qualified mmproj geometry, not user parameters."""
    spatial_patch: int
    spatial_merge: int
    temporal_patch: int

    def __post_init__(self):
        _integer("spatial_patch", self.spatial_patch, 1, 128)
        _integer("spatial_merge", self.spatial_merge, 1, 16)
        _integer("temporal_patch", self.temporal_patch, 2, 2)  # V1 targets the two-tap Qwen4 tower only

    @property
    def alignment(self) -> int:
        return self.spatial_patch * self.spatial_merge

    def grid(self, frames: int, width: int, height: int) -> tuple[int, int, int]:
        """Merged grid (T,H,W); estimate for a specified prepared shape, not prompt token count."""
        for name, val in (("frames", frames), ("width", width), ("height", height)):
            _integer(name, val, 1, 2**31 - 1)
        a = self.alignment
        if width % a or height % a:
            raise VideoError("invalid_video_shape", "prepared dimensions must align to patch * merge")
        return _ceil_div(frames, self.temporal_patch), height // a, width // a


@dataclass(frozen=True)
class VideoSelection:
    """Half-open [start_us, end_us), rational sampling rate, explicit prepared shape."""
    start_us: int
    end_us: int
    fps_num: int
    fps_den: int
    width: int
    height: int

    def __post_init__(self):
        _integer("start_us", self.start_us, 0, 2**63 - 1)
        _integer("end_us", self.end_us, 1, 2**63 - 1)
        if self.end_us <= self.start_us:
            raise VideoError("invalid_video_interval", "end must be after start")
        _integer("fps_num", self.fps_num, 1, 2**31 - 1)
        _integer("fps_den", self.fps_den, 1, 2**31 - 1)
        _integer("width", self.width, 1, 2**31 - 1)
        _integer("height", self.height, 1, 2**31 - 1)
        fps = Fraction(self.fps_num, self.fps_den)
        object.__setattr__(self, "fps_num", fps.numerator)
        object.__setattr__(self, "fps_den", fps.denominator)

    @classmethod
    def from_wire(cls, value: dict) -> VideoSelection:
        """V1 internal JSON contract. No coercion, paths, unknown keys or float timestamps."""
        fields = {"start_us", "end_us", "fps_num", "fps_den", "width", "height"}
        if not isinstance(value, dict) or set(value) != fields:
            raise VideoError("invalid_video_parameter", "selection must contain exactly start_us, end_us, fps_num, fps_den, width, height")
        return cls(**value)


@dataclass(frozen=True)
class VideoPlan:
    selection: VideoSelection
    targets_us: tuple[int, ...]
    grid_thw: tuple[int, int, int]
    visual_tokens_estimate: int
    rgb_bytes: int


def plan_selection(selection: VideoSelection, metadata: VideoMetadata, geometry: VideoGeometry,
                   limits: VideoLimits) -> VideoPlan:
    if selection.end_us > metadata.duration_us:
        raise VideoError("invalid_video_interval", "selection exceeds stream duration")
    if selection.fps_num > limits.max_fps * selection.fps_den:
        raise VideoError("video_limit", "selection FPS exceeds limit")
    if selection.width * selection.height > limits.max_prepared_pixels:
        raise VideoError("video_limit", "prepared pixel count exceeds limit")
    period_num = selection.fps_den * US
    frames = _ceil_div((selection.end_us - selection.start_us) * selection.fps_num, period_num)
    if frames > limits.max_frames_per_selection:
        raise VideoError("video_limit", "selection frame count exceeds limit; split the interval or lower FPS")
    grid = geometry.grid(frames, selection.width, selection.height)
    rgb = frames * selection.width * selection.height * 3
    if rgb > limits.max_batch_rgb_bytes:
        raise VideoError("video_limit", "planned RGB byte count exceeds limit")
    targets = tuple(selection.start_us + i * period_num // selection.fps_num for i in range(frames))
    return VideoPlan(selection, targets, grid, grid[0] * grid[1] * grid[2], rgb)


@dataclass(frozen=True)
class FrameStamp:
    """A real decoded frame, not a sample target. Equal PTS may have distinct presentation ordinals."""
    ordinal: int
    pts: int
    presentation_us: int

    def __post_init__(self):
        _integer("ordinal", self.ordinal, 0, 2**63 - 1)
        _integer("pts", self.pts, -(2**63), 2**63 - 1)
        _integer("presentation_us", self.presentation_us, 0, 2**63 - 1)

    def validate(self, metadata: VideoMetadata) -> None:
        if self.presentation_us != metadata.presentation_us(self.pts) or self.presentation_us >= metadata.duration_us:
            raise VideoError("invalid_video_timestamp", "frame timestamp disagrees with stream metadata")


@dataclass(frozen=True)
class DecodedFrame:
    """V2 decoder output; tightly packed RGB8, no encoded image or file path."""
    stamp: FrameStamp
    width: int
    height: int
    rgb: bytes = field(repr=False)

    def __post_init__(self):
        if not isinstance(self.stamp, FrameStamp):
            raise VideoError("invalid_video_frame", "missing frame timestamp")
        _integer("width", self.width, 1, 2**31 - 1)
        _integer("height", self.height, 1, 2**31 - 1)
        if not isinstance(self.rgb, bytes) or len(self.rgb) != self.width * self.height * 3:
            raise VideoError("invalid_video_frame", "invalid packed RGB8 byte count")


def checked_frames(frames: Iterator[DecodedFrame], plan: VideoPlan, metadata: VideoMetadata) -> Iterator[DecodedFrame]:
    """Validate the streaming decoder boundary before any encoder sees its output.

    One sample per target, with a stable presentation ordinal. A repeated sample
    (e.g. VFR, or target FPS above the source rate) may reuse the same frame.
    Selection uses the frame active at the target; if no frame is active yet,
    the first available presentation frame is used. V2 owns accurate seeking.
    """
    previous = None
    iterator = iter(frames)
    try:
        for target in plan.targets_us:
            try:
                frame = next(iterator)
            except StopIteration:
                raise VideoError("invalid_video_frame", "decoder returned too few samples") from None
            if not isinstance(frame, DecodedFrame) or (frame.width, frame.height) != (plan.selection.width, plan.selection.height):
                raise VideoError("invalid_video_frame", "decoder sample does not match prepared shape")
            stamp = frame.stamp
            stamp.validate(metadata)
            if stamp.presentation_us > target and stamp.ordinal != 0:
                raise VideoError("invalid_video_timestamp", "sample is later than its target")
            if previous is not None and (stamp.ordinal < previous.ordinal or stamp.presentation_us < previous.presentation_us or
                                         (stamp.ordinal == previous.ordinal and stamp != previous)):
                raise VideoError("invalid_video_timestamp", "decoder presentation order is inconsistent")
            previous = stamp
            yield frame
        try:
            next(iterator)
        except StopIteration:
            return
        raise VideoError("invalid_video_frame", "decoder returned too many samples")
    finally:
        close = getattr(iterator, "close", None)
        if close is not None:
            close()


class VideoDecoder(Protocol):
    """V2 implements authorized staging, bounded streaming and cancellation. V1 does not decode."""
    def decode(self, asset: StagedVideo, plan: VideoPlan, cancel) -> Iterator[DecodedFrame]: ...
