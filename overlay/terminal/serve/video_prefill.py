"""V5 Qwen4 private typed GENI staging; no public HTTP capability is enabled.

SVE5 = same fixed little-endian header as SVE1, but distinct magic and native
video-pad semantics. Exactly one record per temporally merged pair, followed by
row-major float32 embeddings. Timestamp text is inserted in token space, never
by re-tokenizing untrusted chat text. Temporary files belong to the caller's
private request directory and must be deleted after GENI completes/cancels.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable
import os
import struct
import tempfile
from .video_contract import FrameStamp, VideoError, VideoMetadata, VideoPlan, _integer
from .video_ffmpeg_io import Cancellation
from .video_pairs import VideoEmbeddingSlice

VISION_START, VISION_END, IMAGE_PAD, VIDEO_PAD = 248053, 248054, 248056, 248057
VOCAB = 248320
HEADER = struct.Struct('<4sIIII')
MAX_EMBEDDING_BYTES = 2*1024**3
CTX_SLACK = 8  # matches GGUF GENI preflight

@dataclass(frozen=True)
class PreparedVisual:
    path: Path = field(repr=False)
    pad: int
    ids: tuple[int,...]
    visual_tokens: int
    payload_bytes: int
    records: int

@dataclass(frozen=True)
class NativePrefill:
    path: Path = field(repr=False)
    ids: tuple[int,...]
    visual_tokens: int
    records: int
    video_records: int
    payload_bytes: int

    def unlink(self):
        self.path.unlink(missing_ok=True)


def _ids(values: Iterable[int], cap: int) -> tuple[int,...]:
    out=[]
    for value in values:
        if type(value) is not int or not 0<=value<VOCAB:
            raise VideoError('invalid_video_prompt','token ID is outside Qwen4 vocabulary')
        if len(out)>=cap:
            raise VideoError('video_context_limit','token sequence exceeds context budget')
        out.append(value)
    return tuple(out)


def timestamp_text(first: FrameStamp, second: FrameStamp, anchor='midpoint') -> str:
    """One decimal place as in Qwen's processor; actual PTS on the relative axis.
    'start' is available for processors configured to anchor a pair at its start.
    Repeating the final frame keeps its timestamp, not a fictional next frame.
    """
    if anchor not in ('midpoint','start'):
        raise VideoError('invalid_video_parameter','unsupported timestamp anchor')
    if first.presentation_us>second.presentation_us:
        raise VideoError('invalid_video_timestamp','temporal pair reversed')
    value=(first.presentation_us/1_000_000 if anchor=='start' else
           (first.presentation_us+second.presentation_us)/2_000_000)
    return f'<{value:.1f} seconds>'


def _temp(directory: Path):
    # The caller (V6) supplies an authorized, private directory. mkstemp uses 0600.
    if not isinstance(directory,Path) or not directory.is_absolute() or not directory.is_dir() or any(ch.isspace() for ch in str(directory)):
        raise VideoError('invalid_video_parameter','expected private request directory')
    fd,name=tempfile.mkstemp(prefix='strata-video-v5-',suffix='.sve',dir=directory)
    return fd,Path(name)


def stage_video_prefill(slices: Iterable[VideoEmbeddingSlice], plan: VideoPlan,
                        metadata: VideoMetadata, directory: Path, encode_text: Callable[[str],Iterable[int]],
                        *, out_dim: int=2048, max_tokens: int=262144,
                        max_bytes: int=MAX_EMBEDDING_BYTES, anchor='midpoint', cancel=None) -> PreparedVisual:
    """Consume one selection transactionally; a worker EOF failure publishes nothing.
    encode_text must use the active tokenizer with parse_special=False.
    No prompt/API state is changed here. A V1 lease must remain held until finish.
    """
    _integer('out_dim',out_dim,1,65536); _integer('max_tokens',max_tokens,1,2**31-1)
    _integer('max_bytes',max_bytes,4,MAX_EMBEDDING_BYTES)
    if not isinstance(plan,VideoPlan) or not isinstance(metadata,VideoMetadata):
        raise VideoError('invalid_video_parameter','expected reserved plan and metadata')
    t,ny,nx=plan.grid_thw; targets=plan.targets_us; per=ny*nx
    if not targets or min(t,ny,nx)<1 or t!=(len(targets)+1)//2 or t*per!=plan.visual_tokens_estimate:
        raise VideoError('invalid_video_parameter','invalid video grid or reserved token count')
    if t*per*out_dim*4>max_bytes or t*(per+3)>max_tokens:
        raise VideoError('video_context_limit','video grid exceeds staging budget')
    token=Cancellation(cancel); it=iter(slices); path=None; previous=None; count=0; ids=[]
    try:
        token.check(); fd,path=_temp(directory)
        with os.fdopen(fd,'wb') as f:
            for s in it:
                token.check()
                if not isinstance(s,VideoEmbeddingSlice) or count>=t or s.index!=count or s.grid_hw!=(ny,nx) or s.out_dim!=out_dim:
                    raise VideoError('video_encode_failed','invalid native embedding slice order or shape')
                first,second=s.first_stamp,s.second_stamp; j=2*count; padded=j+1==len(targets)
                if (s.first_target_us!=targets[j] or s.second_target_us!=(None if padded else targets[j+1]) or
                    s.padded!=padded or (padded and first!=second)):
                    raise VideoError('invalid_video_timestamp','slice targets or temporal padding disagree with plan')
                for stamp,target in ((first,targets[j]),(second,targets[j] if padded else targets[j+1])):
                    if not isinstance(stamp,FrameStamp):
                        raise VideoError('invalid_video_timestamp','missing native frame stamp')
                    stamp.validate(metadata)
                    if stamp.presentation_us>target and stamp.ordinal!=0 or previous is not None and (
                        stamp.ordinal<previous.ordinal or stamp.presentation_us<previous.presentation_us or
                        stamp.ordinal==previous.ordinal and stamp!=previous):
                        raise VideoError('invalid_video_timestamp','slice timestamps are inconsistent')
                    previous=stamp
                if not isinstance(s.rows_f32le,bytes) or len(s.rows_f32le)!=per*out_dim*4:
                    raise VideoError('video_encode_failed','native embedding byte count disagrees with grid')
                ts=_ids(encode_text(timestamp_text(first,second,anchor)),min(128,max_tokens))
                if not ts or any(x in (VISION_START,VISION_END,IMAGE_PAD,VIDEO_PAD,248044,248046) for x in ts):
                    raise VideoError('invalid_video_prompt','timestamp tokenizer returned control tokens or no text')
                if len(ids)+len(ts)+per+2>max_tokens:
                    raise VideoError('video_context_limit','timestamp and video tokens exceed staging budget')
                ids.extend(ts); ids.append(VISION_START); ids.extend([VIDEO_PAD]*per); ids.append(VISION_END)
                f.write(HEADER.pack(b'SVE5',per,nx,ny,out_dim)); f.write(s.rows_f32le); count+=1
            token.check()
            if count!=t:
                raise VideoError('video_encode_failed','native embedding slice count disagrees with plan')
        close=getattr(it,'close',None)
        if close is not None: close()
        token.check()
        return PreparedVisual(path,VIDEO_PAD,tuple(ids),t*per,t*per*out_dim*4,t)
    except BaseException:
        try:
            if path is not None: path.unlink(missing_ok=True)
        finally:
            close=getattr(it,'close',None)
            if close is not None: close()
        raise


def prepared_image(path: Path, *, out_dim: int=2048) -> PreparedVisual:
    """Inspect an existing, trusted SVE1 file from the unchanged image encoder."""
    _integer('out_dim',out_dim,1,65536)
    with path.open('rb') as f:
        raw=f.read(HEADER.size)
        if len(raw)!=HEADER.size:
            raise VideoError('invalid_video_prompt','truncated image record')
        magic,n,nx,ny,dim=HEADER.unpack(raw)
        if (magic!=b'SVE1' or not n or nx*ny!=n or dim!=out_dim or n*out_dim*4>MAX_EMBEDDING_BYTES or
            os.fstat(f.fileno()).st_size!=HEADER.size+n*out_dim*4 or n>1048576):
            raise VideoError('invalid_video_prompt','invalid image record')
    return PreparedVisual(path,IMAGE_PAD,(VISION_START,)+ (IMAGE_PAD,)*n+(VISION_END,),n,n*out_dim*4,1)


def compose_prefill(base_ids: Iterable[int], media: Iterable[PreparedVisual], directory: Path,
                    *, max_context: int, max_new: int, max_bytes: int=MAX_EMBEDDING_BYTES,
                    cancel=None) -> NativePrefill:
    """Replace trusted *single* image/video triplets in prompt order; no truncation.
    The template must already escape literal user control markers. This helper
    rejects unmatched visual pads; it does not interpret text as media.
    """
    _integer('max_context',max_context,CTX_SLACK+2,2**31-1)
    _integer('max_new',max_new,1,max_context-CTX_SLACK-1)
    _integer('max_bytes',max_bytes,4,MAX_EMBEDDING_BYTES)
    budget=max_context-CTX_SLACK-max_new
    base=_ids(base_ids,budget); it=iter(media); items=[]; out=[]; i=0; payload=visual=records=video=0
    token=Cancellation(cancel); token.check()
    while i<len(base):
        token.check()
        if base[i]==VISION_START and i+2<len(base) and base[i+1] in (IMAGE_PAD,VIDEO_PAD) and base[i+2]==VISION_END:
            item=next(it,None)
            if not isinstance(item,PreparedVisual) or item.pad!=base[i+1] or item.visual_tokens<=0 or item.records<=0 or item.payload_bytes<=0:
                raise VideoError('invalid_video_prompt','visual placeholder and staged media disagree')
            if len(out)+len(item.ids)>budget or payload+item.payload_bytes>max_bytes:
                raise VideoError('video_context_limit','expanded prompt or embeddings exceed request budget')
            out.extend(item.ids); items.append(item); payload+=item.payload_bytes; visual+=item.visual_tokens
            records+=item.records; video+=item.records if item.pad==VIDEO_PAD else 0; i+=3
        elif base[i] in (VISION_START,VISION_END,IMAGE_PAD,VIDEO_PAD):
            raise VideoError('invalid_video_prompt','unmatched visual control token')
        else:
            if len(out)>=budget: raise VideoError('video_context_limit','expanded prompt exceeds context')
            out.append(base[i]); i+=1
    sentinel=object()
    if next(it,sentinel) is not sentinel or not video or not out or out[-1] in (IMAGE_PAD,VIDEO_PAD):
        raise VideoError('invalid_video_prompt','missing video, extra staged media or invalid end')
    # Only now create the combined file, using bounded copy and checked sizes.
    fd,path=_temp(directory)
    try:
        with os.fdopen(fd,'wb') as dst:
            for item in items:
                expected=item.payload_bytes+HEADER.size*item.records
                with item.path.open('rb') as src:
                    if os.fstat(src.fileno()).st_size!=expected:
                        raise VideoError('video_encode_failed','staged visual file changed size')
                    while expected:
                        token.check(); chunk=src.read(min(expected,1024*1024))
                        if not chunk: raise VideoError('video_encode_failed','staged visual file truncated')
                        dst.write(chunk); expected-=len(chunk)
                    if src.read(1): raise VideoError('video_encode_failed','staged visual file grew')
        token.check()
        return NativePrefill(path,tuple(out),visual,records,video,payload)
    except BaseException:
        path.unlink(missing_ok=True); raise


def iter_native_generation(engine, prefill: NativePrefill, max_new: int, sampling, cancel):
    """Private V5 GENI entry. V6 owns request serialization, lease and cleanup.

    This is not a public capability, and does not acquire a second engine slot.
    Caller must consume or close the generator before deleting the staged file.
    """
    if not getattr(engine,'native_video_records_v5',False) or getattr(engine,'batch',0):
        raise VideoError('native_video_unavailable','engine does not advertise solo SVE5 GENI')
    if not isinstance(prefill,NativePrefill) or prefill.video_records<1:
        raise VideoError('invalid_video_prompt','expected prepared native video request')
    ctx=getattr(engine,'max_context',0)
    _integer('max_new',max_new,1,max(1,ctx))
    if len(prefill.ids)+max_new+CTX_SLACK>ctx:
        raise VideoError('video_context_limit','native prompt exceeds resident engine context')
    Cancellation(cancel).check()
    if not prefill.path.is_file() or any(ch.isspace() for ch in str(prefill.path)):
        raise VideoError('invalid_video_prompt','invalid private GENI file path')
    if cancel is None:
        import threading
        cancel=threading.Event()
    yield from engine.generate(prefill.ids,max_new,sampling,cancel,embeddings=str(prefill.path))
