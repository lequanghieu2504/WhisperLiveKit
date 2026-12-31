"""Thread-safe in-memory session and voiceprint store with sliding TTL."""

from __future__ import annotations

import math
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Iterable, Mapping, Optional, Sequence

import numpy as np

from whisperlivekit.pace.schemas import SessionResponse, StudentInput, StudentStatusResponse
from whisperlivekit.pace.voiceprint import (
    MAX_ENROLL_EXEMPLARS,
    MAX_SESSION_EXEMPLARS,
    l2_normalize,
)


class SessionNotFoundError(KeyError):
    """Raised when a requested PACE defense session does not exist or has expired."""


class SessionAlreadyExistsError(ValueError):
    """Raised when attempting to create a session with an existing active ID."""


class StudentNotFoundError(KeyError):
    """Raised when a student_id is not registered in the target defense session."""


DEFAULT_STUDENT_NOISE_FLOOR_DBFS = -45.0
PEER_MIC_SYNC_STALE_SECONDS = 3.0
PHASE0_BLEED_LOOKBACK_SECONDS = 10.0


@dataclass
class StudentProfile:
    """In-memory student state, enrolled voiceprint centroid, and live mic telemetry."""

    student_id: str
    student_name: str
    centroid: Optional[np.ndarray] = None
    exemplars: list[np.ndarray] = field(default_factory=list)
    session_exemplars: list[np.ndarray] = field(default_factory=list)
    embeddings_count: int = 0
    speech_duration_s: float = 0.0
    enrolled: bool = False
    noise_floor_dbfs: float = DEFAULT_STUDENT_NOISE_FLOOR_DBFS
    last_enroll_rms_dbfs: Optional[float] = None
    live_mic_rms_dbfs: Optional[float] = None
    live_mic_updated_at: float = 0.0
    recent_peak_rms_dbfs: Optional[float] = None
    recent_peak_updated_at: float = 0.0


@dataclass
class DefenseSession:
    """In-memory state for one PACE defense session."""

    session_id: str
    students: dict[str, StudentProfile] = field(default_factory=dict)
    domain_terms: list[str] = field(default_factory=list)
    language: str = "auto"
    created_at: float = 0.0
    last_accessed_at: float = 0.0
    expires_at: float = 0.0
    ttl_seconds: int = 3600
    _lock: threading.RLock = field(
        default_factory=threading.RLock, init=False, repr=False, compare=False
    )
    _ws_alert_listeners: dict[str, Callable[[dict[str, Any]], Awaitable[None]]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def register_ws_listener(
        self,
        listener_id: str,
        callback: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        """Register an active WebSocket JSON sender for session-wide alerts (e.g. Phase 0 bleed)."""
        with self._lock:
            self._ws_alert_listeners[listener_id] = callback

    def unregister_ws_listener(self, listener_id: str) -> None:
        with self._lock:
            self._ws_alert_listeners.pop(listener_id, None)

    def snapshot_ws_listeners(self) -> list[Callable[[dict[str, Any]], Awaitable[None]]]:
        with self._lock:
            return list(self._ws_alert_listeners.values())

    def record_mic_level(
        self,
        student_id: str,
        rms_dbfs: float,
        *,
        now: Optional[float] = None,
        noise_floor_dbfs: Optional[float] = None,
        adapt_noise_floor: bool = True,
    ) -> float:
        """Record a student's live 1.5s mic RMS level for Cross-Mic Sync & Phase 0 Active Bleed."""
        ts = time.monotonic() if now is None else float(now)
        clean_rms = float(rms_dbfs) if math.isfinite(rms_dbfs) else DEFAULT_STUDENT_NOISE_FLOOR_DBFS
        with self._lock:
            profile = self.students.get(student_id)
            if profile is None:
                raise StudentNotFoundError(
                    f"Student {student_id!r} not found in session {self.session_id!r}."
                )
            profile.live_mic_rms_dbfs = clean_rms
            profile.live_mic_updated_at = ts

            if (
                profile.recent_peak_rms_dbfs is None
                or (ts - profile.recent_peak_updated_at) > PHASE0_BLEED_LOOKBACK_SECONDS
                or clean_rms >= profile.recent_peak_rms_dbfs
            ):
                profile.recent_peak_rms_dbfs = clean_rms
                profile.recent_peak_updated_at = ts

            if noise_floor_dbfs is not None and math.isfinite(noise_floor_dbfs):
                profile.noise_floor_dbfs = max(-75.0, min(-20.0, float(noise_floor_dbfs)))
            elif adapt_noise_floor and -75.0 <= clean_rms <= (profile.noise_floor_dbfs + 2.5):
                # Slow quiet-room tracking without drifting up during active speech
                updated_nf = 0.85 * profile.noise_floor_dbfs + 0.15 * clean_rms
                profile.noise_floor_dbfs = max(-75.0, min(-25.0, float(updated_nf)))

            return profile.noise_floor_dbfs

    def get_student_noise_floor(self, student_id: str) -> float:
        with self._lock:
            profile = self.students.get(student_id)
            if profile is None:
                return DEFAULT_STUDENT_NOISE_FLOOR_DBFS
            return float(profile.noise_floor_dbfs)

    def snapshot_peer_mic_levels(
        self,
        owner_student_id: str,
        *,
        now: Optional[float] = None,
        stale_after_s: float = PEER_MIC_SYNC_STALE_SECONDS,
    ) -> dict[str, tuple[float, float]]:
        """Return ``{peer_id: (effective_rms_dbfs, noise_floor_dbfs)}`` for Cross-Mic Sync."""
        ts = time.monotonic() if now is None else float(now)
        peers: dict[str, tuple[float, float]] = {}
        with self._lock:
            for sid, profile in self.students.items():
                if sid == owner_student_id:
                    continue
                nf = float(profile.noise_floor_dbfs)
                if (
                    profile.live_mic_rms_dbfs is not None
                    and (ts - profile.live_mic_updated_at) <= stale_after_s
                ):
                    eff_rms = float(profile.live_mic_rms_dbfs)
                else:
                    eff_rms = nf
                peers[sid] = (eff_rms, nf)
        return peers

    def snapshot_phase0_mic_levels(
        self,
        speaking_student_id: str,
        speaking_rms_dbfs: float,
        *,
        now: Optional[float] = None,
        lookback_s: float = PHASE0_BLEED_LOOKBACK_SECONDS,
        explicit_peer_rms: Optional[Mapping[str, float]] = None,
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Return ``(mic_rms_db_by_student, noise_floor_db_by_student)`` for Phase 0 bleed test."""
        ts = time.monotonic() if now is None else float(now)
        explicit = dict(explicit_peer_rms or {})
        rms_map: dict[str, float] = {speaking_student_id: float(speaking_rms_dbfs)}
        nf_map: dict[str, float] = {}
        with self._lock:
            for sid, profile in self.students.items():
                nf_map[sid] = float(profile.noise_floor_dbfs)
                if sid == speaking_student_id:
                    continue
                if sid in explicit and math.isfinite(float(explicit[sid])):
                    rms_map[sid] = float(explicit[sid])
                elif (
                    profile.recent_peak_rms_dbfs is not None
                    and (ts - profile.recent_peak_updated_at) <= lookback_s
                ):
                    rms_map[sid] = float(profile.recent_peak_rms_dbfs)
                elif (
                    profile.live_mic_rms_dbfs is not None
                    and (ts - profile.live_mic_updated_at) <= lookback_s
                ):
                    rms_map[sid] = float(profile.live_mic_rms_dbfs)
        return rms_map, nf_map

    def enrolled_centroids(self) -> dict[str, np.ndarray]:
        """Return a copy of all enrolled student centroids keyed by ``student_id``."""
        with self._lock:
            return {
                sid: profile.centroid.copy()
                for sid, profile in self.students.items()
                if profile.enrolled and profile.centroid is not None
            }

    def enrolled_exemplars(self) -> dict[str, list[np.ndarray]]:
        """Return copies of enrollment + room-adapted exemplars keyed by ``student_id``."""
        with self._lock:
            return {
                sid: [e.copy() for e in (profile.exemplars + profile.session_exemplars)]
                for sid, profile in self.students.items()
                if profile.enrolled and (profile.exemplars or profile.session_exemplars)
            }

    def add_session_exemplar(
        self,
        student_id: str,
        embedding: np.ndarray,
        *,
        max_exemplars: int = MAX_SESSION_EXEMPLARS,
    ) -> None:
        """Append a room-adapted L2-normalized exemplar bounded FIFO to ``max_exemplars``."""
        normed = l2_normalize(np.asarray(embedding, dtype=np.float32))
        if normed.size == 0 or float(np.linalg.norm(normed)) < 1e-6:
            return
        cap = max(1, int(max_exemplars))
        with self._lock:
            profile = self.students.get(student_id)
            if profile is None:
                raise StudentNotFoundError(
                    f"Student {student_id!r} not found in session {self.session_id!r}."
                )
            profile.session_exemplars.append(normed.copy())
            if len(profile.session_exemplars) > cap:
                profile.session_exemplars = profile.session_exemplars[-cap:]

    def student_names(self) -> dict[str, str]:
        """Return mapping of ``student_id -> student_name``."""
        with self._lock:
            return {sid: profile.student_name for sid, profile in self.students.items()}

    def update_student_centroid(
        self, student_id: str, new_centroid: np.ndarray
    ) -> StudentProfile:
        """Thread-safely update a student's voiceprint centroid inside this session."""
        copied = np.asarray(new_centroid, dtype=np.float32).copy()
        with self._lock:
            profile = self.students.get(student_id)
            if profile is None:
                raise StudentNotFoundError(
                    f"Student {student_id!r} not found in session {self.session_id!r}."
                )
            profile.centroid = copied
            profile.enrolled = True
            return profile

    def to_response(self) -> SessionResponse:
        """Convert internal session state to the public ``SessionResponse`` schema."""
        with self._lock:
            return SessionResponse(
                session_id=self.session_id,
                students=[
                    StudentStatusResponse(
                        student_id=p.student_id,
                        student_name=p.student_name,
                        enrolled=p.enrolled,
                        embeddings_count=p.embeddings_count,
                        speech_duration_s=p.speech_duration_s,
                    )
                    for p in self.students.values()
                ],
                domain_terms=list(self.domain_terms),
                language=self.language,
                created_at=self.created_at,
                expires_at=self.expires_at,
                ttl_seconds=self.ttl_seconds,
            )


class SessionStore:
    """Thread-safe in-memory store managing ``DefenseSession`` lifecycle and TTL."""

    def __init__(
        self,
        default_ttl_seconds: int = 3600,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        if (
            isinstance(default_ttl_seconds, bool)
            or not isinstance(default_ttl_seconds, int)
            or default_ttl_seconds < 1
        ):
            raise ValueError("default_ttl_seconds must be a positive integer.")
        self.default_ttl_seconds = default_ttl_seconds
        self._clock: Callable[[], float] = clock if clock is not None else time.monotonic
        self._lock = threading.RLock()
        self._sessions: dict[str, DefenseSession] = {}

    def _purge_expired_locked(self, now: float) -> list[str]:
        expired_ids = [
            sid for sid, sess in self._sessions.items() if now >= sess.expires_at
        ]
        for sid in expired_ids:
            del self._sessions[sid]
        return expired_ids

    def purge_expired(self) -> list[str]:
        """Remove all expired sessions and return their IDs."""
        with self._lock:
            return self._purge_expired_locked(float(self._clock()))

    def create_session(
        self,
        students: Iterable[StudentInput | dict[str, str]] = (),
        domain_terms: Iterable[str] = (),
        language: str = "auto",
        session_id: Optional[str] = None,
        ttl_seconds: Optional[int] = None,
    ) -> DefenseSession:
        """Create and store a new ``DefenseSession``."""
        ttl = self.default_ttl_seconds if ttl_seconds is None else ttl_seconds
        if isinstance(ttl, bool) or not isinstance(ttl, int) or ttl < 1:
            raise ValueError("ttl_seconds must be a positive integer.")

        sid = session_id or uuid.uuid4().hex
        profiles: dict[str, StudentProfile] = {}
        for item in students:
            if isinstance(item, StudentInput):
                st_id, st_name = item.student_id, item.student_name
            elif isinstance(item, dict):
                st_id = str(item["student_id"])
                st_name = str(item["student_name"])
            else:
                raise TypeError(f"Unsupported student entry type: {type(item)!r}")
            if not st_id:
                raise ValueError("student_id must not be empty.")
            if st_id in profiles:
                raise ValueError(f"Duplicate student_id in session: {st_id!r}")
            profiles[st_id] = StudentProfile(student_id=st_id, student_name=st_name)

        terms = [str(term).strip() for term in domain_terms if str(term).strip()]

        with self._lock:
            now = float(self._clock())
            self._purge_expired_locked(now)
            if sid in self._sessions:
                raise SessionAlreadyExistsError(f"Session {sid!r} already exists.")
            session = DefenseSession(
                session_id=sid,
                students=profiles,
                domain_terms=terms,
                language=language or "auto",
                created_at=now,
                last_accessed_at=now,
                expires_at=now + ttl,
                ttl_seconds=ttl,
            )
            self._sessions[sid] = session
            return session

    def get_session(self, session_id: str, *, touch: bool = True) -> DefenseSession:
        """Fetch an active session, optionally refreshing its sliding TTL."""
        with self._lock:
            now = float(self._clock())
            self._purge_expired_locked(now)
            session = self._sessions.get(session_id)
            if session is None:
                raise SessionNotFoundError(f"Session {session_id!r} not found or expired.")
            if touch:
                session.last_accessed_at = now
                session.expires_at = now + session.ttl_seconds
            return session

    def delete_session(self, session_id: str) -> bool:
        """Delete a session by ID; return ``True`` if an active session was removed."""
        with self._lock:
            now = float(self._clock())
            self._purge_expired_locked(now)
            return self._sessions.pop(session_id, None) is not None

    def list_sessions(self) -> list[DefenseSession]:
        """Return all currently active (unexpired) sessions."""
        with self._lock:
            now = float(self._clock())
            self._purge_expired_locked(now)
            return list(self._sessions.values())

    def count(self) -> int:
        """Return the count of active (unexpired) sessions."""
        with self._lock:
            now = float(self._clock())
            self._purge_expired_locked(now)
            return len(self._sessions)

    def get_student(self, session_id: str, student_id: str, *, touch: bool = True) -> StudentProfile:
        """Return a registered student profile from an active session."""
        with self._lock:
            session = self.get_session(session_id, touch=touch)
            with session._lock:
                profile = session.students.get(student_id)
                if profile is None:
                    raise StudentNotFoundError(
                        f"Student {student_id!r} not found in session {session_id!r}."
                    )
                return profile

    def update_student_enrollment(
        self,
        session_id: str,
        student_id: str,
        centroid: np.ndarray,
        embeddings_count: int,
        speech_duration_s: float,
        exemplars: Optional[Sequence[np.ndarray]] = None,
        *,
        noise_floor_dbfs: Optional[float] = None,
        raw_rms_dbfs: Optional[float] = None,
    ) -> StudentProfile:
        """Persist enrollment centroid, optional exemplars, and quality stats for a student."""
        copied = np.asarray(centroid, dtype=np.float32).copy()
        copied_exemplars = (
            [np.asarray(e, dtype=np.float32).copy() for e in exemplars]
            if exemplars is not None
            else []
        )
        with self._lock:
            session = self.get_session(session_id, touch=True)
            with session._lock:
                profile = session.students.get(student_id)
                if profile is None:
                    raise StudentNotFoundError(
                        f"Student {student_id!r} not found in session {session_id!r}."
                    )
                profile.centroid = copied
                profile.exemplars = copied_exemplars
                profile.session_exemplars = []
                profile.embeddings_count = int(embeddings_count)
                profile.speech_duration_s = float(speech_duration_s)
                if noise_floor_dbfs is not None and math.isfinite(noise_floor_dbfs):
                    profile.noise_floor_dbfs = max(-75.0, min(-20.0, float(noise_floor_dbfs)))
                if raw_rms_dbfs is not None and math.isfinite(raw_rms_dbfs):
                    profile.last_enroll_rms_dbfs = float(raw_rms_dbfs)
                profile.enrolled = True
                return profile

    def append_student_enrollment(
        self,
        session_id: str,
        student_id: str,
        centroid: np.ndarray,
        embeddings_count: int,
        speech_duration_s: float,
        exemplars: Optional[Sequence[np.ndarray]] = None,
        *,
        noise_floor_dbfs: Optional[float] = None,
        raw_rms_dbfs: Optional[float] = None,
    ) -> StudentProfile:
        """Incrementally append enrollment exemplars and recompute the combined centroid."""
        with self._lock:
            session = self.get_session(session_id, touch=True)
            with session._lock:
                profile = session.students.get(student_id)
                if profile is None:
                    raise StudentNotFoundError(
                        f"Student {student_id!r} not found in session {session_id!r}."
                    )
                if not profile.enrolled or profile.centroid is None:
                    return self.update_student_enrollment(
                        session_id,
                        student_id,
                        centroid,
                        embeddings_count,
                        speech_duration_s,
                        exemplars=exemplars,
                        noise_floor_dbfs=noise_floor_dbfs,
                        raw_rms_dbfs=raw_rms_dbfs,
                    )
                existing_list = (
                    [np.asarray(e, dtype=np.float32).copy() for e in profile.exemplars]
                    if profile.exemplars
                    else [np.asarray(profile.centroid, dtype=np.float32).copy()]
                )
                incoming_list = (
                    [np.asarray(e, dtype=np.float32).copy() for e in exemplars]
                    if exemplars
                    else [np.asarray(centroid, dtype=np.float32).copy()]
                )
                merged = [l2_normalize(v) for v in (existing_list + incoming_list) if v.size > 0]
                if len(merged) > MAX_ENROLL_EXEMPLARS:
                    idxs = np.linspace(0, len(merged) - 1, MAX_ENROLL_EXEMPLARS, dtype=int)
                    merged = [merged[int(i)] for i in idxs]
                if merged:
                    profile.exemplars = merged
                    profile.centroid = l2_normalize(np.mean(np.stack(merged, axis=0), axis=0))
                profile.embeddings_count = int(profile.embeddings_count) + int(embeddings_count)
                profile.speech_duration_s = float(profile.speech_duration_s) + float(speech_duration_s)
                if noise_floor_dbfs is not None and math.isfinite(noise_floor_dbfs):
                    profile.noise_floor_dbfs = max(-75.0, min(-20.0, float(noise_floor_dbfs)))
                if raw_rms_dbfs is not None and math.isfinite(raw_rms_dbfs):
                    profile.last_enroll_rms_dbfs = float(raw_rms_dbfs)
                profile.enrolled = True
                return profile

    def update_student_centroid(
        self,
        session_id: str,
        student_id: str,
        new_centroid: np.ndarray,
    ) -> StudentProfile:
        """Update an enrolled student's centroid (e.g., after controlled EMA adaptation)."""
        with self._lock:
            session = self.get_session(session_id, touch=True)
            return session.update_student_centroid(student_id, new_centroid)

    def get_enrolled_centroids(self, session_id: str) -> dict[str, np.ndarray]:
        """Thread-safe snapshot of enrolled student centroids for a session."""
        with self._lock:
            session = self.get_session(session_id, touch=False)
            return session.enrolled_centroids()
