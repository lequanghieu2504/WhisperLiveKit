"""Offline unit tests for Pass 1 live turn state, prompt budgeting, telemetry, and voiceprint."""

from __future__ import annotations

import asyncio
import math
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from whisperlivekit.local_agreement.backends import WhisperASR
from whisperlivekit.pace.auth import canonical_json, sign_turn_final
from whisperlivekit.pace.live_turn import (
    TurnPhase,
    TurnState,
    build_turn_prompt,
)
from whisperlivekit.pace.schemas import (
    FaceTelemetry,
    TurnFinalMessage,
    VisualTelemetryMessage,
)
from whisperlivekit.pace.session_store import SessionStore
from whisperlivekit.pace.voiceprint import SAMPLE_RATE, FakeSpeakerEmbedder, enroll_student
from whisperlivekit.session_asr_proxy import MAX_SESSION_CONTEXT_CHARS, normalize_session_context
from whisperlivekit.timed_objects import ASRToken, Transcript


def _make_voiced_signal(
    duration_s: float,
    f0_hz: float = 135.0,
    formants_hz: tuple[float, float] = (500.0, 1450.0),
    amplitude: float = 0.25,
) -> np.ndarray:
    n = int(round(duration_s * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    sig = np.zeros(n, dtype=np.float32)
    for k in range(1, 10):
        freq = k * f0_hz
        gain = 1.0 / (k**0.7)
        for center in formants_hz:
            gain += 0.8 * math.exp(-((freq - center) ** 2) / (2.0 * (240.0**2)))
        sig += gain * np.sin(2.0 * math.pi * freq * t + 0.13 * k)
    envelope = 0.65 + 0.35 * np.sin(2.0 * math.pi * 4.0 * t)
    sig = sig * envelope
    sig = sig / max(float(np.max(np.abs(sig))), 1e-6)
    return (sig * amplitude).astype(np.float32)


def _float_to_s16le(audio: np.ndarray) -> bytes:
    clipped = np.clip(audio, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16).tobytes()


class _FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, delta: float) -> float:
        self.now += delta
        return self.now


class _FakeOnlineProcessor:
    def __init__(self, *, sep: str = " ") -> None:
        self.asr = SimpleNamespace(sep=sep)
        self.inserted_calls: list[tuple[int, float]] = []
        self.total_samples = 0
        self.finished = False
        self._committed_once = False

    def insert_audio_chunk(self, audio: np.ndarray, audio_stream_end_time: float) -> None:
        self.total_samples += int(audio.size)
        self.inserted_calls.append((int(audio.size), float(audio_stream_end_time)))

    def process_iter(self):
        if not self._committed_once and self.total_samples >= 8000:
            self._committed_once = True
            return [
                ASRToken(start=0.0, end=0.45, text="Kubernetes", probability=0.92),
                ASRToken(start=0.45, end=0.9, text="scaling", probability=0.88),
            ], self.total_samples / float(SAMPLE_RATE)
        return [], self.total_samples / float(SAMPLE_RATE)

    def get_buffer(self) -> Transcript:
        if self._committed_once:
            return Transcript(start=0.9, end=1.2, text="works")
        return Transcript(start=0.0, end=0.2, text="Ku...")

    def finish(self):
        self.finished = True
        return [ASRToken(start=0.9, end=1.4, text="well", probability=0.95)], self.total_samples / float(SAMPLE_RATE)


class _FakeRecordingASR(WhisperASR):
    def __init__(self) -> None:
        self.backend_choice = "faster-whisper"
        self.sep = ""
        self.original_language = "en"
        self.tokenizer = None
        self.confidence_validation = False
        self.buffer_trimming = "segment"
        self.buffer_trimming_sec = 15.0
        self.transcribe_calls: list[tuple[str | None, str]] = []

    def transcribe(self, audio, init_prompt=""):
        self.transcribe_calls.append((self.original_language, init_prompt))
        return []

    def ts_words(self, segments):
        return []

    def segments_end_ts(self, res):
        return []


def test_build_turn_prompt_budgets_and_sanitizes():
    assert build_turn_prompt([], "", "") is None
    assert build_turn_prompt(["  ", "\x00"], " \x00 ", "") is None

    prompt = build_turn_prompt(
        ["Micro\x00services", "gRPC", "gRPC"],
        "  Explain \x00 backpressure? ",
        "  Distributed systems thesis  ",
    )
    assert prompt is not None
    assert "\x00" not in prompt
    assert "Microservices, gRPC" in prompt
    assert "Explain  backpressure?" in prompt
    assert len(prompt) <= MAX_SESSION_CONTEXT_CHARS
    assert normalize_session_context(prompt) == prompt

    huge_terms = [f"DomainTerm{i:03d}" for i in range(150)]
    huge_question = "Why does Raft consensus require leader election? " * 20
    huge_extra = "Additional background context from previous turn. " * 30
    budgeted = build_turn_prompt(huge_terms, huge_question, huge_extra)
    assert budgeted is not None
    assert len(budgeted) <= MAX_SESSION_CONTEXT_CHARS
    assert normalize_session_context(budgeted) == budgeted
    assert "Terms:" in budgeted
    assert "Question:" in budgeted

    tight = build_turn_prompt(huge_terms, huge_question, huge_extra, max_chars=120)
    assert tight is not None
    assert len(tight) <= 120
    assert normalize_session_context(tight) == tight

    tiny2 = build_turn_prompt(huge_terms, huge_question, huge_extra, max_chars=2)
    assert tiny2 is not None
    assert 1 <= len(tiny2) <= 2
    assert normalize_session_context(tiny2) == tiny2

    tiny1 = build_turn_prompt(huge_terms, huge_question, huge_extra, max_chars=1)
    assert tiny1 is not None
    assert len(tiny1) == 1
    assert normalize_session_context(tiny1) == tiny1

    assert build_turn_prompt(huge_terms, huge_question, huge_extra, max_chars=0) is None


def test_turn_state_pcm_odd_byte_boundary_and_cap():
    turn = TurnState("sess-1", max_pcm_bytes=16)
    samples_in = np.array([1000, -1000, 2000, -2000], dtype=np.int16)
    raw = samples_in.tobytes()  # 8 bytes

    # Split across an odd byte boundary (3 + 5 bytes)
    out1 = turn.append_pcm(raw[:3])
    assert out1.size == 1
    assert math.isclose(float(out1[0]), 1000.0 / 32768.0, rel_tol=1e-5)

    out2 = turn.append_pcm(raw[3:])
    assert out2.size == 3
    assert turn.duration_s == pytest.approx(4.0 / SAMPLE_RATE)
    full = turn.full_audio_float32()
    assert full.dtype == np.float32
    assert np.allclose(full, samples_in.astype(np.float32) / 32768.0)

    # Exceeding max_pcm_bytes raises ValueError cleanly
    with pytest.raises(ValueError, match="maximum size"):
        turn.append_pcm(b"\x00" * 10)


def test_turn_state_append_pcm_atomic_pending_odd_byte_on_overflow():
    turn = TurnState("sess-atomic", max_pcm_bytes=100)
    first = np.array([100, -200, 300, -400, 500], dtype=np.int16)
    turn.append_pcm(first.tobytes())  # 10 bytes

    # Odd-length chunk exceeding max_pcm_bytes must NOT leak _pending_odd_byte
    with pytest.raises(ValueError, match="maximum size"):
        turn.append_pcm(b"\x7f" * 95)

    second = np.array([1111, 2222, 3333, 4444, 5555], dtype=np.int16)
    out = turn.append_pcm(second.tobytes())
    assert np.array_equal(out, second.astype(np.float32) / 32768.0)

    expected = np.concatenate([first, second]).astype(np.float32) / 32768.0
    assert np.array_equal(turn.full_audio_float32(), expected)

    # Also verify pre-existing _pending_odd_byte is preserved intact if an overflow occurs
    turn2 = TurnState("sess-atomic-2", max_pcm_bytes=10)
    pair = np.array([1234, -2345], dtype=np.int16).tobytes()  # 4 bytes
    turn2.append_pcm(pair[:3])  # 2 bytes buffered, pair[2:3] pending
    with pytest.raises(ValueError, match="maximum size"):
        turn2.append_pcm(b"\x55" * 11)
    out2 = turn2.append_pcm(pair[3:])
    assert np.array_equal(out2, np.array([-2345], dtype=np.int16).astype(np.float32) / 32768.0)
    assert np.array_equal(
        turn2.full_audio_float32(),
        np.array([1234, -2345], dtype=np.int16).astype(np.float32) / 32768.0,
    )


def test_turn_state_concurrent_telemetry_ingest_and_lip_lookup():
    turn = TurnState("sess-conc", max_telemetry_samples=50)
    errors: list[BaseException] = []
    stop = threading.Event()

    def writer() -> None:
        try:
            for i in range(400):
                turn.ingest_visual_telemetry(
                    VisualTelemetryMessage(
                        t_ms=i * 10,
                        faces=[
                            FaceTelemetry(
                                student_id="s1",
                                face_visible=True,
                                lip_modulation=2.5,
                                gaze_forward=True,
                            )
                        ],
                    )
                )
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)
        finally:
            stop.set()

    def reader() -> None:
        try:
            while not stop.is_set():
                lip = turn._recent_lip_modulation("s1")
                assert 0.0 <= lip <= 10.0
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t_w = threading.Thread(target=writer)
    t_r = threading.Thread(target=reader)
    t_w.start()
    t_r.start()
    t_w.join(timeout=5.0)
    t_r.join(timeout=5.0)
    assert not errors


def test_visual_telemetry_sanitizes_non_finite_and_bounds_queue():
    clock = _FakeClock(50.0)
    turn = TurnState("sess-1", max_telemetry_samples=3, clock=clock)

    for idx in range(5):
        clock.advance(0.1)
        msg = VisualTelemetryMessage(
            t_ms=idx * 100,
            faces=[
                FaceTelemetry(
                    student_id="s1",
                    face_visible=True,
                    lip_modulation=float("inf") if idx == 4 else 2.5,
                    gaze_forward=float("nan") if idx == 4 else (idx % 2 == 0),
                ),
                FaceTelemetry(
                    student_id="s2",
                    face_visible=False,
                    lip_modulation=50.0,
                    gaze_forward=-2.5,
                ),
            ],
        )
        turn.ingest_visual_telemetry(msg)

    assert len(turn.visual_telemetry) == 3
    latest = turn.visual_telemetry[-1]
    assert latest.t_ms == 400
    assert latest.faces[0].lip_modulation == 0.0
    assert latest.faces[0].gaze_forward == 0.0
    assert latest.faces[1].lip_modulation == 10.0  # clamped to MAX_LIP_MODULATION
    assert latest.faces[1].gaze_forward == 0.0  # clamped to [0, 1]


def test_turn_state_per_turn_asr_proxy_isolation_and_non_prompt_guard():
    shared_asr = _FakeRecordingASR()
    args = SimpleNamespace(backend="faster-whisper", backend_policy="localagreement", lan="en")
    engine = SimpleNamespace(args=args, asr=shared_asr)

    turn1 = TurnState(
        "sess-1",
        question="What is Paxos?",
        language="en",
        domain_terms=["Paxos"],
        transcription_engine=engine,
    )
    turn2 = TurnState(
        "sess-1",
        question="Giai thich Raft?",
        language="vi",
        domain_terms=["Raft"],
        transcription_engine=engine,
    )

    assert turn1.asr_processor is not None
    assert turn2.asr_processor is not None
    turn1.asr_processor.asr.transcribe(np.zeros(1600, dtype=np.float32))
    turn2.asr_processor.asr.transcribe(np.zeros(1600, dtype=np.float32))

    assert shared_asr.original_language == "en"
    assert len(shared_asr.transcribe_calls) == 2
    assert shared_asr.transcribe_calls[0][0] == "en"
    assert "Paxos" in shared_asr.transcribe_calls[0][1]
    assert shared_asr.transcribe_calls[1][0] == "vi"
    assert "Raft" in shared_asr.transcribe_calls[1][1]

    # Unsupported backend (cohere) must not pass context into online_factory (would raise ValueError)
    cohere_asr = SimpleNamespace(
        backend_choice="cohere",
        sep=" ",
        original_language="en",
        tokenizer=None,
        confidence_validation=False,
        buffer_trimming="segment",
        buffer_trimming_sec=15.0,
    )
    cohere_engine = SimpleNamespace(
        args=SimpleNamespace(backend="cohere", backend_policy="localagreement", lan="en"),
        asr=cohere_asr,
    )
    turn_cohere = TurnState(
        "sess-1",
        question="Ignored context",
        language="en",
        transcription_engine=cohere_engine,
    )
    assert turn_cohere.asr_processor is not None
    assert turn_cohere.asr_processor.asr._session_context is None


@pytest.mark.asyncio
async def test_turn_state_streaming_live_update_and_pass1_end_turn():
    clock = _FakeClock(10.0)
    store = SessionStore(clock=clock)
    session = store.create_session(
        students=[
            {"student_id": "s1", "student_name": "Alice"},
            {"student_id": "s2", "student_name": "Bob"},
        ],
        domain_terms=["Kubernetes"],
        session_id="sess-live",
    )
    embedder = FakeSpeakerEmbedder(dim=256, seed=11)

    alice_enroll = _make_voiced_signal(3.5, f0_hz=125.0, formants_hz=(460.0, 1250.0))
    bob_enroll = _make_voiced_signal(3.5, f0_hz=235.0, formants_hz=(860.0, 2350.0))
    res_a = enroll_student("s1", alice_enroll, embedder, vad_fn=lambda a: [(0, a.size)])
    res_b = enroll_student("s2", bob_enroll, embedder, vad_fn=lambda a: [(0, a.size)])
    store.update_student_enrollment("sess-live", "s1", res_a.centroid, res_a.embeddings_count, res_a.speech_duration_s)
    store.update_student_enrollment("sess-live", "s2", res_b.centroid, res_b.embeddings_count, res_b.speech_duration_s)

    fake_proc = _FakeOnlineProcessor()
    turn = TurnState(
        "sess-live",
        turn_id="turn-01",
        question="Explain pod autoscaling",
        domain_terms=session.domain_terms,
        embedder=embedder,
        asr_processor=fake_proc,
        clock=clock,
    )

    clock.advance(0.4)
    turn.ingest_visual_telemetry(
        VisualTelemetryMessage(
            t_ms=400,
            faces=[
                FaceTelemetry(student_id="s1", face_visible=True, lip_modulation=2.0, gaze_forward=True),
                FaceTelemetry(student_id="s2", face_visible=True, lip_modulation=0.0, gaze_forward=False),
            ],
        )
    )

    alice_audio = _make_voiced_signal(1.6, f0_hz=126.0, formants_hz=(465.0, 1260.0))
    chunk1 = _float_to_s16le(alice_audio[:8000])
    chunk2 = _float_to_s16le(alice_audio[8000:])

    update1 = await turn.process_audio_chunk(chunk1, session)
    assert update1 is not None
    assert update1.type == "live_update"
    assert update1.turn_id == "turn-01"
    assert update1.speaker_id == "s1"
    assert update1.speaker_name == "Alice"
    assert 0.0 < update1.confidence <= 1.0
    assert "Kubernetes" in update1.text
    assert update1.unstable_text == "works"

    # Second chunk triggers 1.5s sliding window voiceprint evaluation
    clock.advance(0.5)
    update2 = await turn.process_audio_chunk(chunk2, session)
    assert update2 is None or (update2.speaker_id == "s1" and 0.0 <= update2.confidence <= 1.0)
    assert len(fake_proc.inserted_calls) == 2

    final_msg = await turn.end_turn(session, secret="unit-secret")
    assert turn.phase == TurnPhase.ENDED
    assert fake_proc.finished is True
    assert final_msg.type == "turn_final"
    assert final_msg.payload.session_id == "sess-live"
    assert final_msg.payload.turn_id == "turn-01"
    assert final_msg.payload.response_latency_s == pytest.approx(0.4)
    assert len(final_msg.payload.utterances) == 1
    utt = final_msg.payload.utterances[0]
    assert utt.student_id == "s1"
    assert utt.text == "Kubernetes scaling well"
    assert [w.word for w in utt.words] == ["Kubernetes", "scaling", "well"]
    assert final_msg.payload.silent_students == ["s2"]
    assert final_msg.payload.student_metrics["s1"].utterance_count == 1
    assert final_msg.payload.student_metrics["s2"].utterance_count == 0
    assert final_msg.signature == sign_turn_final(final_msg.payload, secret="unit-secret")
    assert canonical_json(final_msg.payload)


@pytest.mark.asyncio
async def test_turn_state_refiner_hook_and_cancel_turn():
    store = SessionStore()
    session = store.create_session(students=[{"student_id": "s1", "student_name": "Alice"}])

    called = {"count": 0}

    class _FakeAsyncRefiner:
        async def refine_turn(self, turn_state, sess, *, secret=None, dev_no_auth=False):
            called["count"] += 1
            assert turn_state.phase == TurnPhase.FINALIZING
            assert sess.session_id == session.session_id
            payload = {
                "session_id": sess.session_id,
                "turn_id": turn_state.turn_id,
                "duration_s": turn_state.duration_s,
                "response_latency_s": 0.1,
                "utterances": [],
                "student_metrics": {},
                "silent_students": ["s1"],
                "overlap_duration_s": 0.0,
                "external_noise_segments": [],
                "pass2_latency_ms": 12.5,
            }
            return TurnFinalMessage(
                payload=payload,
                signature=sign_turn_final(payload, secret=secret, dev_no_auth=dev_no_auth),
            )

    turn = TurnState("sess-hook", turn_id="t-hook", transcription_engine=None)
    await turn.process_audio_chunk(b"\x01\x00" * 800, session)
    msg = await turn.end_turn(session, refiner=_FakeAsyncRefiner(), dev_no_auth=True)
    assert called["count"] == 1
    assert msg.payload.pass2_latency_ms == 12.5
    assert msg.signature == "dev-no-auth"

    cancelled = TurnState("sess-cancel", turn_id="t-cancel")
    await cancelled.process_audio_chunk(b"\x10\x00" * 800, session)
    cancelled.ingest_visual_telemetry(VisualTelemetryMessage(t_ms=10, faces=[]))
    cancelled.cancel_turn()
    assert cancelled.phase == TurnPhase.CANCELLED
    assert len(cancelled.pcm_buffer) == 0
    assert len(cancelled.visual_telemetry) == 0
    with pytest.raises(RuntimeError, match="cancelled"):
        await cancelled.end_turn(session, dev_no_auth=True)


@pytest.mark.asyncio
async def test_turn_state_parallel_asr_and_voiceprint_execution():
    store = SessionStore()
    session = store.create_session(students=[{"student_id": "s1", "student_name": "Alice"}])
    embedder = FakeSpeakerEmbedder(dim=256, seed=3)
    sig = _make_voiced_signal(3.0, f0_hz=140.0)
    res = enroll_student("s1", sig, embedder, vad_fn=lambda a: [(0, a.size)])
    store.update_student_enrollment(session.session_id, "s1", res.centroid, res.embeddings_count, res.speech_duration_s)

    proc = _FakeOnlineProcessor()
    turn = TurnState(
        session.session_id,
        embedder=embedder,
        asr_processor=proc,
    )
    # 1.6s audio triggers both ASR and 1.5s live voiceprint in one chunk
    update = await turn.process_audio_chunk(_float_to_s16le(sig[:25600]), session)
    assert update is not None
    assert update.speaker_id == "s1"
    assert "Kubernetes" in update.text
    await asyncio.sleep(0)
