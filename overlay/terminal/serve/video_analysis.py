"""V8 bounded visual analysis primitives. No model, I/O or global cache.

Scene and motion scores are heuristic, not semantic detections. All coordinates
are basis points of the autorotated source raster (0..10000, half-open boxes).
"""
from dataclasses import dataclass
from fractions import Fraction
from .video_contract import VideoError, VideoSelection, _integer, US

BP = 10000
MAX_ANALYSIS_SAMPLES = 128
MAX_RESULT_ROWS = 32

@dataclass(frozen=True)
class Region:
    x0_bp: int
    y0_bp: int
    x1_bp: int
    y1_bp: int

    def __post_init__(self):
        for k,v in vars(self).items(): _integer(k,v,0,BP)
        if self.x1_bp<=self.x0_bp or self.y1_bp<=self.y0_bp:
            raise VideoError('invalid_video_region','ROI must be a nonempty half-open rectangle')

    def pixels(self,w,h):
        x=self.x0_bp*w//BP; y=self.y0_bp*h//BP
        right=(self.x1_bp*w+BP-1)//BP; bottom=(self.y1_bp*h+BP-1)//BP
        return x,y,right-x,bottom-y

    @classmethod
    def from_pixels(cls,x,y,w,h,fw,fh):
        return cls(x*BP//fw,y*BP//fh,( (x+w)*BP+fw-1)//fw,((y+h)*BP+fh-1)//fh)


@dataclass(frozen=True)
class MotionRegion:
    """Trusted, request-local trajectory from a completed tracking operation.

    Crops have one source raster size and an indexed position per observed
    ordinal. This is intentionally not an arbitrary model-supplied filter.
    """
    source_width: int
    source_height: int
    width: int
    height: int
    positions: tuple[tuple[int,int,int], ...]

    def __post_init__(self):
        _integer('source_width',self.source_width,1,2**31-1)
        _integer('source_height',self.source_height,1,2**31-1)
        _integer('crop_width',self.width,1,self.source_width)
        _integer('crop_height',self.height,1,self.source_height)
        if not isinstance(self.positions,tuple) or not 1<=len(self.positions)<=MAX_RESULT_ROWS:
            raise VideoError('invalid_video_region','invalid tracked region length')
        last=-1
        for row in self.positions:
            if not isinstance(row,tuple) or len(row)!=3:
                raise VideoError('invalid_video_region','invalid tracked region position')
            ordinal,x,y=row
            _integer('ordinal',ordinal,last+1,2**31-1)
            _integer('x',x,0,self.source_width-self.width)
            _integer('y',y,0,self.source_height-self.height)
            last=ordinal

    @classmethod
    def from_track(cls,metadata,rows):
        if not rows: raise VideoError('invalid_video_region','empty trajectory')
        sw,sh=metadata.width,metadata.height
        _,_,w,h=Region(**rows[0]['roi']).pixels(sw,sh)
        positions=[]
        for row in rows:
            x,y,cw,ch=Region(**row['roi']).pixels(sw,sh)
            # Keep the seed crop size despite conservative normalized rounding.
            # Center subsequent boxes; clamp to the autorotated source raster.
            x=max(0,min(sw-w,x+(cw-w)//2));y=max(0,min(sh-h,y+(ch-h)//2))
            positions.append((row['stamp']['ordinal'],x,y))
        return cls(sw,sh,w,h,tuple(positions))

    def for_ordinals(self,metadata,ordinals):
        if (metadata.width,metadata.height)!=(self.source_width,self.source_height):
            raise VideoError('invalid_video_region','tracked region raster mismatch')
        lookup={i:(x,y) for i,x,y in self.positions}
        try: return tuple(lookup[i] for i in ordinals)
        except KeyError: raise VideoError('invalid_video_region','tracked region does not cover selected source ordinal') from None

    def report(self):
        return {'roi':{'mode':'tracked'},'source_crop_first_xywh':[*self.positions[0][1:],self.width,self.height],
                'source_crop_last_xywh':[*self.positions[-1][1:],self.width,self.height],
                'tracked_source_frames':len(self.positions)}


def crop_filter(region,metadata,ordinals):
    """Build only numeric, internally validated FFmpeg crop expressions.

    The crop filter's n starts at zero *after* select. A seek fallback rebuilds
    this expression for the remaining ordinals; repeated samples reuse RGB.
    """
    if region is None: return ''
    if isinstance(region,Region):
        x,y,w,h=region.pixels(metadata.width,metadata.height)
        return f'format=rgb24,crop={w}:{h}:{x}:{y}:exact=1,'
    if not isinstance(region,MotionRegion): raise VideoError('invalid_video_region','expected validated ROI')
    positions=region.for_ordinals(metadata,ordinals)
    def expr(axis):
        value=str(positions[-1][axis])
        for n in range(len(positions)-2,-1,-1):
            value=f'if(eq(n,{n}),{positions[n][axis]},{value})'
        return value
    return f"format=rgb24,crop={region.width}:{region.height}:x='{expr(0)}':y='{expr(1)}':exact=1,"


def region_report(region,metadata):
    if region is None: return {}
    if isinstance(region,MotionRegion): return region.report()
    return {'roi':vars(region),'source_crop_xywh':region.pixels(metadata.width,metadata.height)}


def aligned_raster(aspect: Fraction, long_edge: int, alignment: int):
    """Align each dimension and preserve display aspect to nearest cell."""
    n=max(1,long_edge//alignment)
    if aspect>=1: return n*alignment,max(1,round(n/aspect))*alignment
    return max(1,round(n*aspect))*alignment,n*alignment


def analysis_selection(asset,info,geometry,limits,args,*,tracking=False):
    start=_integer('start_us',args['start_us'],0,asset.metadata.duration_us-1)
    end=_integer('end_us',args['end_us'],start+1,asset.metadata.duration_us)
    samples=_integer('samples',args['samples'],2,min(MAX_ANALYSIS_SAMPLES,limits.max_frames_per_selection))
    if tracking and samples>MAX_RESULT_ROWS:
        raise VideoError('video_limit','track supports at most 32 samples; split the interval')
    # Exactly n targets when possible, using bounded rational wire values. Long
    # intervals use a rounded-up whole-second denominator, never over-sampling.
    duration=end-start
    fps=Fraction(samples*US,duration) if duration<=2**31-1 else Fraction(samples,(duration+US-1)//US)
    fps=min(fps,Fraction(limits.max_fps))
    if fps.numerator>2**31-1 or fps.denominator>2**31-1:
        fps=min(Fraction(samples,(duration+US-1)//US),Fraction(limits.max_fps))
    a=geometry.alignment
    if a>128: raise VideoError('video_limit','analysis raster alignment exceeds 128 pixels')
    w,h=aligned_raster(info.display_aspect,128,a)
    return VideoSelection(start,end,fps.numerator,fps.denominator,w,h)


def _stamp(s):
    return {'ordinal':s.ordinal,'pts':s.pts,'time_us':s.presentation_us}


def scene_candidates(frames,threshold,cancel):
    """Mean absolute RGB change, with actual sampled PTS brackets, no invented cuts."""
    _integer('threshold_bp',threshold,1,BP)
    previous=None; count=0; candidates=[]; first=None
    for f in frames:
        cancel.check()
        if previous is not None and f.stamp.ordinal==previous.stamp.ordinal: continue
        count+=1
        if first is None: first=_stamp(f.stamp)
        if previous is not None:
            score=sum(abs(a-b) for a,b in zip(previous.rgb,f.rgb))*BP//(255*len(f.rgb))
            if score>=threshold:
                candidates.append({'after':_stamp(previous.stamp),'at_or_before':_stamp(f.stamp),'change_bp':score})
        previous=f
    # Highest evidence first, then return in chronological order. Never conceal
    # omitted candidates or imply exact cut timestamps between sparse samples.
    total=len(candidates)
    selected=sorted(sorted(candidates,key=lambda x:(-x['change_bp'],x['after']['ordinal']))[:MAX_RESULT_ROWS],key=lambda x:x['after']['ordinal'])
    return {'unique_samples':count,'first':first,'last':_stamp(previous.stamp) if previous else None,
            'candidates':selected,'candidate_count':total,'truncated':total>len(selected),
            'method':'sampled RGB difference; brackets are candidates, not exact cuts; motion/light changes may trigger, short cuts may be missed'}


def _patch(f,x,y,w,h,step):
    return tuple(f.rgb[(yy*f.width+xx)*3+c] for yy in range(y,y+h,step) for xx in range(x,x+w,step) for c in range(3))


def track_region(frames,region,search_bp,max_error_bp,cancel):
    """Bounded fixed-template translation tracking on <=128px thumbnails.

    Stops at first lost/ambiguous observation; never extrapolates or reidentifies.
    Uses original template (no drift from updating an erroneous match). No
    semantic identity, scale/rotation/occlusion recovery or confidence claim.
    """
    _integer('search_bp',search_bp,1,2500); _integer('max_error_bp',max_error_bp,1,5000)
    rows=[]; previous=None; template=None; lost=None; samples=0; unique=0
    for f in frames:
        cancel.check(); samples+=1
        if previous==f.stamp.ordinal: continue
        previous=f.stamp.ordinal; unique+=1
        if lost is not None: continue  # drain/validate decoder EOF
        if template is None:
            x,y,w,h=region.pixels(f.width,f.height)
            if w<4 or h<4: raise VideoError('invalid_video_region','tracking ROI must span at least 4x4 thumbnail pixels')
            step=max(1,(max(w,h)+7)//8)
            template=_patch(f,x,y,w,h,step)
            # Uniform/near-uniform patches cannot localize a translation reliably.
            channels=[template[i::3] for i in range(3)]
            if max(max(ch)-min(ch) for ch in channels)<12:
                lost={'stamp':_stamp(f.stamp),'reason':'low_texture'}; continue
            rows.append({'stamp':_stamp(f.stamp),'roi':vars(Region.from_pixels(x,y,w,h,f.width,f.height)), 'error_bp':0,'seed':True})
            continue
        rx=max(1,(f.width*search_bp+BP-1)//BP); ry=max(1,(f.height*search_bp+BP-1)//BP)
        best=None; scores=[]
        # At most 65x65 positions, <=8x8 RGB samples per position, 32 frames.
        for yy in range(max(0,y-ry),min(f.height-h,y+ry)+1):
            cancel.check()
            for xx in range(max(0,x-rx),min(f.width-w,x+rx)+1):
                values=_patch(f,xx,yy,w,h,step)
                err=sum(abs(a-b) for a,b in zip(template,values))
                item=(err,abs(xx-x)+abs(yy-y),yy,xx)
                scores.append(item)
                if best is None or item<best: best=item
        err,_,by,bx=best
        # Nearby subpixel/one-pixel solutions are not competing objects. Compare
        # the best alternative separated by >= 2 thumbnail pixels.
        second=min((p[0] for p in scores if max(abs(p[2]-by),abs(p[3]-bx))>=2),default=None)
        scale=255*len(template); error=err*BP//scale
        if error>max_error_bp or (second is not None and (second-err)*BP<50*scale):
            lost={'stamp':_stamp(f.stamp),'reason':'appearance_mismatch' if error>max_error_bp else 'ambiguous_match','error_bp':error}
            continue
        x,y=bx,by
        rows.append({'stamp':_stamp(f.stamp),'roi':vars(Region.from_pixels(x,y,w,h,f.width,f.height)), 'error_bp':error,'seed':False})
    return {'samples':samples,'unique_samples':unique,'track':rows,'lost':lost,'track_complete':len(rows)>=2 and lost is None,
            'method':'fixed-template thumbnail translation candidates; verify with native zoom; no semantic identity or occlusion recovery'}


def missing_ranges(count,views,min_long_edge):
    """Exact sampled ordinal gaps, not interval coverage. ROI-only views excluded."""
    _integer('min_long_edge',min_long_edge,1,2**31-1)
    seen=set()
    for v in views:
        if v['roi'] is None and v['long_edge']>=min_long_edge: seen.update(v['ordinals'])
    seen={i for i in seen if 0<=i<count}
    ranges=[]; last=-1
    for i in sorted(seen)+[count]:
        if i>last+1: ranges.append((last+1,i-1))
        last=i
    return len(seen),ranges
