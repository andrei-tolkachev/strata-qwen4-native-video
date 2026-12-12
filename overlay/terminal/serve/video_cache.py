"""V9: bounded request-local video memoization. No client-supplied cache keys.

The decoder still owns authorization and PTS validation. Only complete decoder
runs and clean encoder/staging transactions may retain their new entries. Disk
rows are private, ephemeral, checksummed raw FP32 (not tokenized prompts).
All operations are serialized by the request's existing decoder / selection
lease. A cache hit never exempts a selection from V1 work or context admission.
"""
from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
import tempfile

from .video_contract import VideoError, _integer
from .video_ffmpeg_io import Cancellation
from .video_pairs import VideoEmbeddingSlice, validate_embedding_plan

MIB = 1024**2

@dataclass(frozen=True)
class VideoCacheConfig:
    frame_mib: int = 64
    embedding_mib: int = 256
    analysis_mib: int = 2
    max_entries: int = 4096

    def __post_init__(self):
        for k, cap in (('frame_mib',1024),('embedding_mib',2048),('analysis_mib',64),('max_entries',16384)):
            _integer(k,getattr(self,k),0 if k.endswith('_mib') else 1,cap)

    @classmethod
    def from_config(cls, raw):
        if raw is False: return cls(0,0,0)
        if raw is None: return cls()
        if not isinstance(raw,dict) or set(raw)-set(cls.__dataclass_fields__):
            raise VideoError('invalid_video_parameter','invalid native_video.cache configuration')
        return cls(**raw)


def file_identity(path):
    """Trusted local installation identity; not a client path or a content cache.

    Runtime binaries/projectors must not be hot replaced during a video request.
    ctime also detects in-place modification with a restored mtime.
    """
    try:
        st=os.stat(path)
        return (os.path.realpath(path),st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)
    except OSError:
        raise VideoError('native_video_unavailable','video dependency changed or disappeared') from None


def encoder_identity(config):
    # Include backend, all immutable config values, device/ISA/math environment.
    # No reuse across requests/processes, even for identical media.
    env=tuple(sorted((k,v) for k,v in os.environ.items() if k.startswith(('STRATA_','CUDA_','CUBLAS_','NVIDIA_','OMP_','MKL_','OPENBLAS_'))))
    return (type(config).__name__,config,file_identity(config.worker),file_identity(config.mmproj),env)


class BudgetLRU:
    """Payload-byte and entry bounded LRU, serialized by the owner.

    A fixed allowance per entry also bounds bookkeeping; this is not an RSS
    guarantee. The active selection and its worker have their existing limits.
    """
    def __init__(self, limit, entries, dispose=None):
        self.limit=limit; self.entries=entries; self.dispose=dispose
        self.data=OrderedDict(); self.used=0
        self.hits=self.misses=self.evictions=self.rejected=self.corrupt=0

    def contains(self,key): return key in self.data

    def get(self,key):
        item=self.data.get(key)
        if item is None:
            self.misses+=1; return None
        self.data.move_to_end(key); self.hits+=1
        return item[0]

    def discard(self,key):
        item=self.data.pop(key,None)
        if item is not None:
            self.used-=item[1]
            if self.dispose is not None: self.dispose(item[0])

    def room(self,key,size,protected=()):
        if size<=0 or size>self.limit or key in self.data:
            self.rejected+=1; return False
        while self.used+size>self.limit or len(self.data)>=self.entries:
            victim=next((k for k in self.data if k not in protected),None)
            if victim is None:
                self.rejected+=1; return False
            self.discard(victim); self.evictions+=1
        return True

    def insert(self,key,value,size):
        # Call room first (one serialized producer).
        if key in self.data or self.used+size>self.limit or len(self.data)>=self.entries:
            raise AssertionError('cache insertion without reservation')
        self.data[key]=(value,size); self.used+=size

    def put(self,key,value,size,protected=()):
        if not self.room(key,size,protected): return False
        self.insert(key,value,size); return True

    def clear(self):
        for k in list(self.data): self.discard(k)

    def stats(self):
        return {'hits':self.hits,'misses':self.misses,'evictions':self.evictions,
                'rejected':self.rejected,'corrupt':self.corrupt,'entries':len(self.data),
                'bytes':self.used,'limit_bytes':self.limit,'limit_entries':self.entries}


@dataclass(frozen=True)
class _DiskRow:
    path: Path
    size: int
    digest: bytes


class DiskRows:
    def __init__(self,directory,limit,entries):
        self.directory=directory
        self.lru=BudgetLRU(limit,entries,lambda row: row.path.unlink(missing_ok=True))
        self.io_errors=0

    def contains(self,key): return self.lru.contains(key)

    def get(self,key,size,cancel):
        token=Cancellation(cancel); token.check()
        row=self.lru.get(key)
        if row is None: return None
        try:
            if row.size!=size: raise OSError('bad cached row size')
            with row.path.open('rb') as f:
                data=f.read(size+1)
            if len(data)!=size or hashlib.sha256(data).digest()!=row.digest:
                raise OSError('bad cached row checksum')
        except OSError:
            self.lru.hits-=1; self.lru.misses+=1; self.lru.corrupt+=1
            self.lru.discard(key); return None
        token.check(); return data

    def put(self,key,data,cancel):
        token=Cancellation(cancel); token.check()
        # Account for filesystem block rounding + conservative metadata allowance.
        size=((len(data)+4095)//4096)*4096+1024
        if self.contains(key) or not self.lru.room(key,size): return False
        path=None
        try:
            fd,name=tempfile.mkstemp(prefix='v9-row-',dir=self.directory); path=Path(name)
            with os.fdopen(fd,'wb') as f:
                for i in range(0,len(data),MIB):
                    token.check(); f.write(memoryview(data)[i:i+MIB])
            token.check()
            self.lru.insert(key,_DiskRow(path,len(data),hashlib.sha256(data).digest()),size)
            path=None; return True
        except OSError:
            # Cache I/O is optional, not part of the model output contract.
            self.io_errors+=1; return False
        finally:
            if path is not None: path.unlink(missing_ok=True)

    def discard(self,key): self.lru.discard(key)
    def clear(self): self.lru.clear()
    def stats(self): return {**self.lru.stats(),'io_errors':self.io_errors}


class PairMiss(Exception):
    """Private replay miss (e.g. a damaged cache record); retry normal encoding."""


class PairMemo:
    """One selection transaction. Keys use ordered, exact source frame identities.

    The raw temporal tower has no timestamp or FPS input. Different target grids
    may reuse a pair only when the two source frames/crops and raster are equal.
    The current plan supplies PTS, targets and padding anew to SVE5 staging.
    """
    def __init__(self,rows,signature,refs,plan,config,cancel):
        self.rows=rows; self.refs=refs; self.plan=plan; self.config=config; self.cancel=cancel
        self.signature=signature; self.new=set()
        _,_,t,self.ny,self.nx,self.size=validate_embedding_plan(config,plan)
        if len(refs)!=len(plan.targets_us): raise VideoError('invalid_video_frame','cache plan frame count disagrees')
        self.keys=tuple((signature,refs[i][0],refs[min(i+1,len(refs)-1)][0]) for i in range(0,len(refs),2))
        if len(self.keys)!=t: raise AssertionError('invalid pair cache key count')

    def _stamps(self,i):
        j=2*i; k=min(j+1,len(self.refs)-1)
        return self.refs[j][1],self.refs[k][1]

    def get(self,pair):
        if (pair.first.stamp,pair.second.stamp)!=self._stamps(pair.index):
            raise VideoError('invalid_video_frame','decoded frame disagrees with cache provenance')
        return self.rows.get(self.keys[pair.index],self.size,self.cancel)

    def put(self,pair,data):
        if len(data)!=self.size: raise VideoError('video_encode_failed','bad cached embedding size')
        key=self.keys[pair.index]
        if self.rows.put(key,data,self.cancel): self.new.add(key)

    def all_present(self): return all(self.rows.contains(k) for k in self.keys)

    def replay(self):
        for i,key in enumerate(self.keys):
            data=self.rows.get(key,self.size,self.cancel)
            if data is None: raise PairMiss()
            a,b=self._stamps(i); j=2*i; targets=self.plan.targets_us; padded=j+1==len(targets)
            yield VideoEmbeddingSlice(i,a,b,targets[j],None if padded else targets[j+1],padded,
                                      (self.ny,self.nx),self.config.out_dim,0,data)

    def rollback(self):
        for key in self.new: self.rows.discard(key)
        self.new.clear()

    def commit(self): self.new.clear()


class RequestVideoCache:
    def __init__(self,directory,config):
        self.config=config
        self.frames=BudgetLRU(config.frame_mib*MIB,config.max_entries)
        self.rows=DiskRows(directory,config.embedding_mib*MIB,config.max_entries)
        self.analysis=BudgetLRU(config.analysis_mib*MIB,config.max_entries)
        self.signature=None
        self.full_replays=0

    def pin_encoder(self,config):
        sig=encoder_identity(config)
        if self.signature is not None and sig!=self.signature:
            raise VideoError('native_video_unavailable','video encoder or projector changed during request')
        self.signature=sig
        return sig

    def analysis_get(self,key):
        data=self.analysis.get(key)
        return None if data is None else json.loads(data)

    def analysis_put(self,key,result):
        if not self.analysis.limit: return
        data=json.dumps(result,separators=(',',':'),allow_nan=False).encode('utf-8')
        self.analysis.put(key,data,len(data)+1024)

    def close(self):
        self.frames.clear(); self.rows.clear(); self.analysis.clear(); self.signature=None

    def stats(self):
        return {'scope':'request','frames':self.frames.stats(),'embedding_pairs':self.rows.stats(),
                'analysis':self.analysis.stats(),'full_embedding_replays':self.full_replays}
