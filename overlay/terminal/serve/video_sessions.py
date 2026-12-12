"""V1: bounded, request-owned native video sessions and atomic admission ledger.

No HTTP routes or model tools are exposed here yet. A future request handler must
own a scope with `with manager.open(...)` and close it even on cancellation.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock
from uuid import uuid4

from serve.video_contract import (StagedVideo, VideoError, VideoGeometry, VideoLimits,
                                  VideoPlan, VideoSelection, _integer, plan_selection)


@dataclass(frozen=True)
class VideoSession:
    id: str
    asset: StagedVideo


@dataclass(frozen=True)
class VideoBudget:
    remaining_tokens: int
    committed_tokens: int
    reserved_tokens: int
    frames_admitted: int
    selections_admitted: int
    inflight: int


class SelectionLease:
    """A single atomic admission. Failure releases context reservations, not work quotas."""
    def __init__(self, scope: VideoScope, lease_id: str, session: VideoSession, plan: VideoPlan):
        self._scope = scope
        self._id = lease_id
        self.session = session
        self.plan = plan

    def is_set(self) -> bool:
        """Cancellation token for V2: revoked scope or closed lease."""
        with self._scope._lock:
            return self._scope._closed or self._id not in self._scope._leases

    def commit(self, actual_prompt_tokens: int) -> None:
        """Commit actual incremental prompt tokens, including template/timestamp overhead.

        Must happen before adding the segment to model context. Over-reservation is
        released; if actual tokens exceed the reservation, caller must not append.
        """
        self._scope._finish(self._id, actual_prompt_tokens)

    def close(self) -> None:
        self._scope._release(self._id)

    def __enter__(self) -> SelectionLease:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class VideoScope:
    def __init__(self, manager: VideoSessionManager, scope_id: str, token_limit: int):
        self._manager = manager
        self._id = scope_id
        self._token_limit = token_limit
        self._lock = RLock()
        self._closed = False
        self._staging = False  # V2 staging/index worker holds scope admission
        self._sessions: dict[str, VideoSession] = {}
        self._pending: dict[str, int] = {}
        self._leases: set[str] = set()  # hold admission until worker closes, including after commit
        self._committed = self._frames = self._selections = 0

    def is_set(self) -> bool:
        """Cancellation token for V2 staging and indexing."""
        with self._lock:
            return self._closed

    def _ensure_open(self) -> None:
        if self._closed:
            raise VideoError("video_scope_closed", "request video scope is closed")

    @contextmanager
    def staging(self):
        """Hold request admission while the trusted stager/indexer is active.

        Caller passes this scope as cancel token and registers the resulting
        asset inside the context. A cancelled scope is not released until the
        worker exits, even before a selection lease exists.
        """
        with self._lock:
            self._ensure_open()
            if self._staging or self._leases:
                raise VideoError("video_limit", "another video operation is active in this request")
            if len(self._sessions) >= self._manager.limits.max_videos:
                raise VideoError("video_limit", "too many videos in request")
            self._staging = True
        try:
            yield self
        finally:
            with self._lock:
                self._staging = False
                if self._closed and not self._leases:
                    self._manager._close(self._id)

    def register(self, asset: StagedVideo) -> VideoSession:
        """Only called with the trusted stager's result, never a raw user locator."""
        if not isinstance(asset, StagedVideo):
            raise VideoError("invalid_staged_video", "expected a staged video")
        with self._lock:
            self._ensure_open()
            lim = self._manager.limits
            if len(self._sessions) >= lim.max_videos:
                raise VideoError("video_limit", "too many videos in request")
            if (asset.size_bytes > lim.max_source_bytes or asset.metadata.duration_us > lim.max_duration_us or
                    asset.metadata.width * asset.metadata.height > lim.max_source_pixels):
                raise VideoError("video_limit", "source exceeds video byte, duration or pixel limit")
            session = VideoSession(uuid4().hex, asset)
            self._sessions[session.id] = session
            return session

    def get(self, session_id: str) -> VideoSession:
        with self._lock:
            self._ensure_open()
            if not isinstance(session_id, str) or session_id not in self._sessions:
                raise VideoError("video_not_found", "unknown video in this request")
            return self._sessions[session_id]

    def budget(self) -> VideoBudget:
        with self._lock:
            self._ensure_open()
            reserved = sum(self._pending.values())
            return VideoBudget(self._token_limit - self._committed - reserved, self._committed, reserved,
                               self._frames, self._selections, len(self._leases))

    def reserve(self, session_id: str, selection: VideoSelection, *, overhead_tokens: int) -> SelectionLease:
        """Plan and reserve before work starts; overhead is a trusted caller's upper estimate."""
        return self._reserve(session_id, selection, overhead_tokens, analysis=False)

    def reserve_analysis(self, session_id: str, selection: VideoSelection) -> SelectionLease:
        """Metadata-only sampling shares work quotas, consumes no visual context."""
        return self._reserve(session_id, selection, 0, analysis=True)

    def _reserve(self, session_id, selection, overhead_tokens, *, analysis):
        _integer("overhead_tokens", overhead_tokens, 0, 2**31 - 1)
        if not isinstance(selection, VideoSelection):
            raise VideoError("invalid_video_parameter", "expected a video selection")
        with self._lock:
            session = self.get(session_id)
            if self._staging:
                raise VideoError("video_limit", "video staging is active in this request")
            lim = self._manager.limits
            plan = plan_selection(selection, session.asset.metadata, self._manager.geometry, lim)
            budget = self.budget()
            tokens = 0 if analysis else plan.visual_tokens_estimate + overhead_tokens
            if tokens > budget.remaining_tokens:
                raise VideoError("video_context_limit", "selection exceeds remaining prompt token budget")
            if (budget.frames_admitted + len(plan.targets_us) > lim.max_frames_per_scope or
                    budget.selections_admitted >= lim.max_selections_per_scope or
                    budget.inflight >= lim.max_inflight_selections):
                raise VideoError("video_limit", "request work or concurrent selection limit reached")
            key = uuid4().hex
            self._pending[key] = tokens
            self._leases.add(key)
            self._frames += len(plan.targets_us)
            self._selections += 1
            return SelectionLease(self, key, session, plan)

    def _finish(self, key: str, actual: int) -> None:
        _integer("actual_prompt_tokens", actual, 1, 2**31 - 1)
        with self._lock:
            self._ensure_open()
            if key not in self._pending:
                raise VideoError("video_selection_closed", "selection already completed or released")
            if actual > self._pending[key]:
                raise VideoError("video_context_limit", "actual token count exceeds reservation")
            self._pending.pop(key)
            self._committed += actual

    def _release(self, key: str) -> None:
        with self._lock:
            self._pending.pop(key, None)
            self._leases.discard(key)
            if self._closed and not self._leases and not self._staging:
                self._manager._close(self._id)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._pending.clear()
            self._sessions.clear()
            # Cancellation invalidates IDs immediately, but cannot free a worker admission
            # until its lease is closed. V2 must close the decoder before closing its lease.
            if not self._leases and not self._staging:
                self._manager._close(self._id)

    def __enter__(self) -> VideoScope:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class VideoSessionManager:
    """One manager per Control instance, scopes per admitted request (never API-key text)."""
    def __init__(self, geometry: VideoGeometry, limits: VideoLimits | None = None):
        if not isinstance(geometry, VideoGeometry) or (limits is not None and not isinstance(limits, VideoLimits)):
            raise VideoError("invalid_video_limits", "invalid manager geometry or limits")
        self._geometry = geometry
        self._limits = limits or VideoLimits()
        self._lock = RLock()
        self._active: set[str] = set()

    @property
    def geometry(self) -> VideoGeometry:
        return self._geometry

    @property
    def limits(self) -> VideoLimits:
        return self._limits

    def open(self, *, context_tokens: int, existing_prompt_tokens: int, output_reserve: int,
             safety_reserve: int = 0) -> VideoScope:
        _integer("context_tokens", context_tokens, 1, 2**31 - 1)
        _integer("existing_prompt_tokens", existing_prompt_tokens, 0, context_tokens)
        _integer("output_reserve", output_reserve, 1, context_tokens)
        _integer("safety_reserve", safety_reserve, 0, context_tokens)
        available = context_tokens - existing_prompt_tokens - output_reserve - safety_reserve
        if available <= 0:
            raise VideoError("video_context_limit", "no prompt space remains for video")
        with self._lock:
            if len(self._active) >= self.limits.max_scopes:
                raise VideoError("video_limit", "too many concurrent video requests")
            key = uuid4().hex
            scope = VideoScope(self, key, available)
            self._active.add(key)
            return scope

    def _close(self, key: str) -> None:
        with self._lock:
            self._active.discard(key)
