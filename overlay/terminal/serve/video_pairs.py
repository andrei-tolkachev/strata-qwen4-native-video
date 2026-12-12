"""V3 boundary: group checked V2 samples into ordered two-frame temporal slices.

Internal only: not a tool exposed to the model. Consume completely before committing
any result. Caller must close the iterator on cancellation/failure. No resampling,
new timestamps, independent image encodings, or full-video accumulation.
"""
from dataclasses import dataclass, field
from typing import Iterator

from .video_contract import DecodedFrame, FrameStamp, VideoPlan, VideoMetadata, VideoError, checked_frames


@dataclass(frozen=True)
class VideoPair:
    index: int
    first: DecodedFrame
    second: DecodedFrame
    first_target_us: int
    second_target_us: int | None
    padded: bool


def iter_video_pairs(frames: Iterator[DecodedFrame], plan: VideoPlan,
                     metadata: VideoMetadata) -> Iterator[VideoPair]:
    """One merged spatial grid per pair; odd final frame duplicated without a fake PTS."""
    checked = checked_frames(frames, plan, metadata)
    try:
        for i in range(0, len(plan.targets_us), 2):
            first = next(checked)
            padded = i + 1 == len(plan.targets_us)
            second = first if padded else next(checked)
            yield VideoPair(i // 2, first, second, plan.targets_us[i],
                            None if padded else plan.targets_us[i + 1], padded)
        # Mandatory EOF validation: decoder must not return an extra frame.
        try:
            next(checked)
        except StopIteration:
            pass
        else:
            raise AssertionError("checked_frames accepted an extra frame")
    finally:
        checked.close()


@dataclass(frozen=True)
class VideoEmbeddingSlice:
    index: int
    first_stamp: FrameStamp
    second_stamp: FrameStamp
    first_target_us: int
    second_target_us: int | None
    padded: bool
    grid_hw: tuple[int, int]
    out_dim: int
    device_bytes: int
    # No references to input RGB buffers survive in the returned slice.
    rows_f32le: bytes = field(repr=False)

    @property
    def visual_tokens(self) -> int:
        return self.grid_hw[0] * self.grid_hw[1]


def validate_embedding_plan(config, plan: VideoPlan):
    if not isinstance(plan, VideoPlan):
        raise VideoError('invalid_video_parameter', 'expected a reserved video plan')
    sel = plan.selection
    w, h = sel.width, sel.height
    if w > 8192 or h > 8192 or w*h > 1920*1088:
        raise VideoError('video_limit', 'video encoder raster exceeds qualified V3/V4 limit')
    grid = config.geometry.grid(len(plan.targets_us), w, h)
    t, ny, nx = grid
    if (grid != plan.grid_thw or t*ny*nx != plan.visual_tokens_estimate or
            plan.rgb_bytes != len(plan.targets_us)*w*h*3):
        raise VideoError('invalid_video_parameter', 'video plan and encoder geometry disagree')
    size = ny*nx*config.out_dim*4
    if size > config.max_slice_embedding_bytes:
        raise VideoError('video_limit', 'one video embedding slice exceeds host byte budget')
    return w, h, t, ny, nx, size
