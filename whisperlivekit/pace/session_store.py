"""Thread-safe in-memory session and voiceprint store with sliding TTL."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional, Sequence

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


@dataclass
class StudentProfile:
    """In-memory student state and enrolled voiceprint centroid."""

    student_id: str
    student_name: str
    centroid: Optional[np.ndarray] = None
    exemplars: list[np.ndarray] = field(default_factory=list)
    session_exemplars: list[np.ndarray] = field(default_factory=list)
    embeddings_count: int = 0
    speech_duration_s: float = 0.0
    enrolled: bool = False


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
