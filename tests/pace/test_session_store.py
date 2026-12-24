"""Tests for thread-safe in-memory DefenseSession store and deterministic TTL."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from whisperlivekit.pace.schemas import StudentInput
from whisperlivekit.pace.session_store import (
    SessionAlreadyExistsError,
    SessionNotFoundError,
    SessionStore,
    StudentNotFoundError,
)


class FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


def test_session_store_crud_and_enrollment_updates():
    clock = FakeClock(1000.0)
    store = SessionStore(default_ttl_seconds=600, clock=clock)

    sess = store.create_session(
        session_id="s1",
        students=[
            StudentInput(student_id="sv1", student_name="Nguyen Van A"),
            StudentInput(student_id="sv2", student_name="Tran Thi B"),
        ],
        domain_terms=["Kubernetes", "gRPC"],
        language="vi",
    )
    assert sess.session_id == "s1"
    assert store.count() == 1
    assert set(sess.student_names().keys()) == {"sv1", "sv2"}

    with pytest.raises(SessionAlreadyExistsError):
        store.create_session(session_id="s1", students=[])

    vec = np.ones(256, dtype=np.float32) / 16.0
    profile = store.update_student_enrollment(
        "s1", "sv1", centroid=vec, embeddings_count=3, speech_duration_s=5.2
    )
    assert profile.enrolled is True
    assert profile.embeddings_count == 3
    assert profile.speech_duration_s == 5.2

    centroids = store.get_enrolled_centroids("s1")
    assert list(centroids.keys()) == ["sv1"]
    assert np.allclose(centroids["sv1"], vec)

    resp = store.get_session("s1").to_response()
    assert resp.session_id == "s1"
    assert resp.domain_terms == ["Kubernetes", "gRPC"]
    assert resp.students[0].enrolled is True
    assert resp.students[1].enrolled is False

    with pytest.raises(StudentNotFoundError):
        store.get_student("s1", "missing")

    assert store.delete_session("s1") is True
    assert store.delete_session("s1") is False
    with pytest.raises(SessionNotFoundError):
        store.get_session("s1")


def test_session_store_deterministic_ttl_and_sliding_refresh():
    clock = FakeClock(0.0)
    store = SessionStore(default_ttl_seconds=100, clock=clock)

    store.create_session(session_id="s1", students=[{"student_id": "sv1", "student_name": "A"}])
    store.create_session(
        session_id="s2",
        students=[{"student_id": "sv1", "student_name": "A"}],
        ttl_seconds=300,
    )

    # Touch s1 at t=80 -> refreshes s1 expiry to 180
    clock.advance(80.0)
    assert store.get_session("s1", touch=True).expires_at == 180.0

    # At t=120, s1 is still alive because of sliding refresh
    clock.advance(40.0)
    assert store.count() == 2

    # At t=180, s1 expires while s2 remains alive until 300
    clock.advance(60.0)
    purged = store.purge_expired()
    assert purged == ["s1"]
    with pytest.raises(SessionNotFoundError):
        store.get_session("s1")
    assert store.get_session("s2", touch=False).session_id == "s2"


def test_session_store_thread_safety_under_concurrent_access():
    clock = FakeClock(10.0)
    store = SessionStore(default_ttl_seconds=600, clock=clock)

    def worker(idx: int) -> None:
        sid = f"sess-{idx}"
        store.create_session(
            session_id=sid,
            students=[StudentInput(student_id="sv1", student_name=f"Student {idx}")],
        )
        vec = np.full(256, float(idx + 1), dtype=np.float32)
        store.update_student_enrollment(
            sid, "sv1", centroid=vec, embeddings_count=2, speech_duration_s=3.5
        )
        centroids = store.get_enrolled_centroids(sid)
        assert "sv1" in centroids
        store.update_student_centroid(sid, "sv1", vec * 0.5)
        assert store.get_session(sid).session_id == sid

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(40)))

    assert store.count() == 40
    assert len(store.list_sessions()) == 40


def test_defense_session_concurrent_centroid_updates_and_reads():
    store = SessionStore(default_ttl_seconds=600)
    sess = store.create_session(
        session_id="concurrent-ema",
        students=[
            StudentInput(student_id="sv1", student_name="A"),
            StudentInput(student_id="sv2", student_name="B"),
        ],
    )
    init_vec = np.ones(64, dtype=np.float32) / 8.0
    sess.update_student_centroid("sv1", init_vec)
    with pytest.raises(StudentNotFoundError):
        sess.update_student_centroid("missing", init_vec)

    def writer(i: int) -> None:
        vec = np.full(64, float((i % 7) + 1), dtype=np.float32)
        vec /= np.linalg.norm(vec)
        if i % 2 == 0:
            sess.update_student_centroid("sv1", vec)
        else:
            store.update_student_centroid("concurrent-ema", "sv1", vec)

    def reader(_: int) -> None:
        cents = sess.enrolled_centroids()
        assert "sv1" in cents
        assert cents["sv1"].dtype == np.float32
        assert np.all(np.isfinite(cents["sv1"]))
        names = sess.student_names()
        assert names == {"sv1": "A", "sv2": "B"}
        resp = sess.to_response()
        assert resp.students[0].enrolled is True

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [
            pool.submit(writer if idx % 2 == 0 else reader, idx)
            for idx in range(80)
        ]
        for f in futures:
            f.result()
