"""Offline unit and integration tests for Pass 2 TurnRefiner."""

from __future__ import annotations

import asyncio
import math
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from whisperlivekit.config import WhisperLiveKitConfig
from whisperlivekit.pace.auth import sign_turn_final
from whisperlivekit.pace.live_turn import TurnState
from whisperlivekit.pace.schemas import FaceTelemetry, VisualTelemetryMessage
from whisperlivekit.pace.segmentation import AudioSegment
from whisperlivekit.pace.session_store import SessionStore
from whisperlivekit.pace.turn_refiner import TurnRefiner
from whisperlivekit.pace.voiceprint import SAMPLE_RATE, FakeSpeakerEmbedder, enroll_student


def _make_voice(
    duration_s: float,
    *,
    f0_hz: float,
    formants: tuple[float, float],
    amplitude: float = 0.25,
) -> np.ndarray:
    n = int(round(duration_s * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    sig = np.zeros(n, dtype=np.float32)
    for k in range(1, 10):
        freq = k * f0_hz
        gain = 1.0 / (k**0.7)
        for center in formants:
            gain += 0.85 * math.exp(-((freq - center) ** 2) / (2.0 * (220.0**2)))
        sig += gain * np.sin(2.0 * math.pi * freq * t + 0.11 * k)
    envelope = 0.65 + 0.35 * np.sin(2.0 * math.pi * 4.0 * t)
    sig *= envelope
    sig /= max(float(np.max(np.abs(sig))), 1e-6)
    return (sig * amplitude).astype(np.float32)


def _float_to_s16le(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()


def _make_session(embedder: FakeSpeakerEmbedder, *, enroll_bob: bool = True):
    store = SessionStore()
    session = store.create_session(
        session_id="refiner-sess",
        students=[
            {"student_id": "s1", "student_name": "Alice"},
            {"student_id": "s2", "student_name": "Bob"},
            {"student_id": "s3", "student_name": "Charlie"},
        ],
        domain_terms=["Paxos", "Raft"],
        language="auto",
    )
    alice_sig = _make_voice(3.5, f0_hz=115.0, formants=(420.0, 1150.0))
    res_a = enroll_student("s1", alice_sig, embedder, vad_fn=lambda a: [(0, a.size)])
    store.update_student_enrollment(
        "refiner-sess", "s1", res_a.centroid, res_a.embeddings_count, res_a.speech_duration_s
    )
    if enroll_bob:
        bob_sig = _make_voice(3.5, f0_hz=235.0, formants=(850.0, 2250.0))
        res_b = enroll_student("s2", bob_sig, embedder, vad_fn=lambda a: [(0, a.size)])
        store.update_student_enrollment(
            "refiner-sess", "s2", res_b.centroid, res_b.embeddings_count, res_b.speech_duration_s
        )
    return store, session


def test_whisper_model_resolution_lock_and_encoder_only_guard(tmp_path, monkeypatch):
    class WhisperModel:
        def __init__(self, size, **_kwargs):
            self.size = size
            self.transcribe_calls = []

        def transcribe(self, audio, **kwargs):
            self.transcribe_calls.append(kwargs)
            return iter([]), SimpleNamespace()

    # 1. FasterWhisperASR.model reuse + _session_lock creation
    fw_model = WhisperModel("small")

    class FasterWhisperASR:
        def __init__(self, model):
            self.model = model

    fw_asr = FasterWhisperASR(fw_model)
    cfg = WhisperLiveKitConfig(pace=True, model_size="small")
    engine = SimpleNamespace(args=cfg, asr=fw_asr)
    r1 = TurnRefiner(config=cfg, transcription_engine=engine)
    res1 = r1._resolve_whisper_asr()
    assert res1 is not None
    assert res1.source == "faster_whisper_asr"
    assert res1.model is fw_model
    assert res1.lock is fw_asr._session_lock

    # 2. SimulStreamingASR.fw_encoder reuse when CT2 dir has model.bin
    full_ct2 = tmp_path / "full_ct2"
    full_ct2.mkdir()
    (full_ct2 / "model.bin").write_bytes(b"ct2")
    simul_asr = SimpleNamespace(
        fw_encoder=WhisperModel("base"),
        model_name="base",
        _resolved_encoder_model_path=str(full_ct2),
    )
    cfg_base = WhisperLiveKitConfig(pace=True, model_size="base")
    r2 = TurnRefiner(
        config=cfg_base,
        transcription_engine=SimpleNamespace(args=cfg_base, asr=simul_asr),
    )
    res2 = r2._resolve_whisper_asr()
    assert res2 is not None
    assert res2.source == "simul_fw_encoder"
    assert res2.model is simul_asr.fw_encoder

    # 3. Encoder-only CT2 dir (lacks model.bin & decoder.bin) refuses fw_encoder -> lazy WhisperModel
    enc_only = tmp_path / "enc_only"
    enc_only.mkdir()
    (enc_only / "encoder.bin").write_bytes(b"enc")
    enc_only_asr = SimpleNamespace(
        fw_encoder=WhisperModel("base"),
        model_name="base",
        _resolved_encoder_model_path=str(enc_only),
    )
    import faster_whisper

    created_models = []

    def fake_fw_ctor(size, **kwargs):
        m = WhisperModel(size, **kwargs)
        created_models.append(m)
        return m

    monkeypatch.setattr(faster_whisper, "WhisperModel", fake_fw_ctor)
    r3 = TurnRefiner(
        config=cfg_base,
        transcription_engine=SimpleNamespace(args=cfg_base, asr=enc_only_asr),
    )
    res3 = r3._resolve_whisper_asr()
    assert res3 is not None
    assert res3.source == "lazy_cached"
    assert res3.model is created_models[-1]
    assert res3.model is not enc_only_asr.fw_encoder

    # 4. pace_asr_model_size override bypasses engine model
    cfg_override = WhisperLiveKitConfig(pace=True, model_size="small", pace_asr_model_size="tiny")
    r4 = TurnRefiner(config=cfg_override, transcription_engine=engine)
    res4 = r4._resolve_whisper_asr()
    assert res4 is not None
    assert res4.source == "lazy_cached"
    assert res4.model.size == "tiny"

    # 5. Injected whisper_model takes top priority
    injected = WhisperModel("injected-custom")
    r5 = TurnRefiner(config=cfg_override, transcription_engine=engine, whisper_model=injected)
    res5 = r5._resolve_whisper_asr()
    assert res5 is not None
    assert res5.source == "injected"
    assert res5.model is injected


@pytest.mark.asyncio
async def test_lazy_generator_held_inside_lock_and_concurrent_serialization():
    embedder = FakeSpeakerEmbedder(dim=256, seed=7)
    _, session = _make_session(embedder)

    active_inside_generator = 0
    max_concurrent_inside = 0
    lock_held_during_next = []
    captured_kwargs = []

    class FasterWhisperASR:
        def __init__(self):
            self._session_lock = threading.Lock()
            self.model = self

        def transcribe(self, audio, **kwargs):
            captured_kwargs.append(kwargs)
            lock = self._session_lock

            def _gen():
                nonlocal active_inside_generator, max_concurrent_inside
                lock_held_during_next.append(lock.locked())
                active_inside_generator += 1
                max_concurrent_inside = max(max_concurrent_inside, active_inside_generator)
                time.sleep(0.03)
                yield SimpleNamespace(
                    start=0.0,
                    end=1.0,
                    text="Paxos works.",
                    no_speech_prob=0.05,
                    words=[
                        SimpleNamespace(word=" Paxos", start=0.0, end=0.5, probability=0.95),
                        SimpleNamespace(word=" works.", start=0.5, end=1.0, probability=0.92),
                    ],
                )
                # Should be skipped due to no_speech_prob > 0.9
                yield SimpleNamespace(
                    start=1.0,
                    end=1.3,
                    text=" hallucination",
                    no_speech_prob=0.95,
                    words=[SimpleNamespace(word=" hallucination", start=1.0, end=1.3, probability=0.1)],
                )
                # Missing seg.words fallback
                yield SimpleNamespace(
                    start=1.3,
                    end=1.7,
                    text="Done now.",
                    no_speech_prob=0.1,
                    words=None,
                )
                active_inside_generator -= 1

            return _gen(), SimpleNamespace(language="en")

    asr = FasterWhisperASR()
    cfg = WhisperLiveKitConfig(pace=True, model_size="base", lan="auto")
    refiner = TurnRefiner(
        config=cfg,
        transcription_engine=SimpleNamespace(args=cfg, asr=asr),
        embedder=embedder,
        segmenter=SimpleNamespace(
            name="stub",
            segment=lambda a, sample_rate=SAMPLE_RATE: [AudioSegment(0.0, 1.8)],
        ),
    )

    alice_pcm = _float_to_s16le(_make_voice(1.8, f0_hz=115.0, formants=(420.0, 1150.0)))
    turns = []
    for i in range(3):
        ts = TurnState(
            session_id="refiner-sess",
            turn_id=f"t-{i}",
            question="Explain Paxos",
            language="auto",
            domain_terms=session.domain_terms,
        )
        ts.append_pcm(alice_pcm)
        turns.append(ts)

    results = await asyncio.gather(
        *(refiner.refine_turn(t, session, secret="s3cr3t") for t in turns)
    )

    assert all(lock_held_during_next)
    assert max_concurrent_inside == 1
    assert captured_kwargs[0]["beam_size"] == 5
    assert captured_kwargs[0]["word_timestamps"] is True
    assert captured_kwargs[0]["condition_on_previous_text"] is False
    assert captured_kwargs[0]["language"] is None  # "auto" normalized to None
    assert "Explain Paxos" in (captured_kwargs[0]["initial_prompt"] or "")

    for msg in results:
        texts = " ".join(u.text for u in msg.payload.utterances)
        assert "Paxos works." in texts
        assert "Done now." in texts
        assert "hallucination" not in texts
        assert msg.signature == sign_turn_final(msg.payload, secret="s3cr3t")


@pytest.mark.asyncio
async def test_parallel_asr_and_segmentation_and_empty_turn_fast_path():
    embedder = FakeSpeakerEmbedder(dim=256, seed=12)
    _, session = _make_session(embedder)

    def slow_asr(audio, language=None, initial_prompt=None):
        time.sleep(0.12)
        return [
            SimpleNamespace(
                start=0.0,
                end=1.0,
                text="Hello.",
                no_speech_prob=0.0,
                words=[SimpleNamespace(word="Hello.", start=0.0, end=1.0, probability=0.9)],
            )
        ]

    class SlowSegmenter:
        name = "slow-stub"

        def segment(self, audio_16k, sample_rate=SAMPLE_RATE):
            time.sleep(0.12)
            return [AudioSegment(0.0, 1.0)]

    refiner = TurnRefiner(
        embedder=embedder,
        segmenter=SlowSegmenter(),
        asr_fn=slow_asr,
    )

    # 1. Empty fast-path
    empty_turn = TurnState(session_id="refiner-sess", turn_id="empty")
    empty_res = await refiner.refine_turn(empty_turn, session, dev_no_auth=True)
    assert empty_res.payload.utterances == []
    assert empty_res.payload.silent_students == ["s1", "s2", "s3"]
    assert empty_res.payload.pass2_latency_ms >= 0.0
    assert empty_res.signature == "dev-no-auth"

    # 2. Parallel execution: 0.12s + 0.12s should complete well under 0.22s
    ts = TurnState(session_id="refiner-sess", turn_id="par")
    ts.append_pcm(_float_to_s16le(_make_voice(1.2, f0_hz=115.0, formants=(420.0, 1150.0))))
    t0 = time.perf_counter()
    res = await refiner.refine_turn(ts, session, secret="par-secret")
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.22
    assert res.payload.pass2_latency_ms >= 100.0
    assert res.payload.utterances[0].student_id == "s1"


@pytest.mark.asyncio
async def test_sentence_smoothing_noise_filtering_and_metrics_with_overlap():
    embedder = FakeSpeakerEmbedder(dim=256, seed=31)
    _, session = _make_session(embedder)

    alice = _make_voice(2.2, f0_hz=115.0, formants=(420.0, 1150.0))
    bob = _make_voice(2.0, f0_hz=235.0, formants=(850.0, 2250.0))
    noise = _make_voice(1.0, f0_hz=410.0, formants=(1800.0, 3400.0))
    overlap_mix = (0.5 * alice[:16000] + 0.5 * bob[:16000]).astype(np.float32)
    full_audio = np.concatenate([alice, bob, noise, overlap_mix])

    # Segment layout:
    # [0.0..1.4] Alice, [1.4..1.7] brief Bob jitter inside Sentence 1, [1.7..2.2] Alice (ends with '.')
    # [2.2..4.2] Bob (Sentence 2, ends with '.')
    # [4.2..5.2] External noise (quiet visible faces)
    # [5.2..6.2] Overlap (s1 + s2)
    segments = [
        AudioSegment(0.0, 1.4),
        AudioSegment(1.4, 1.7),
        AudioSegment(1.7, 2.2),
        AudioSegment(2.2, 4.2),
        AudioSegment(4.2, 5.2),
        AudioSegment(5.2, 6.2, is_overlap=True),
    ]

    def fake_asr(audio, language=None, initial_prompt=None):
        return [
            SimpleNamespace(
                start=0.0,
                end=6.2,
                text="",
                no_speech_prob=0.0,
                words=[
                    SimpleNamespace(word="Raft", start=0.05, end=0.4, probability=0.95),
                    SimpleNamespace(word="uses", start=0.4, end=0.8, probability=0.93),
                    SimpleNamespace(word="leader", start=0.8, end=1.35, probability=0.94),
                    SimpleNamespace(word="oops", start=1.42, end=1.65, probability=0.80),
                    SimpleNamespace(word="election", start=1.72, end=1.95, probability=0.94),
                    SimpleNamespace(word="here.", start=1.95, end=2.18, probability=0.96),
                    SimpleNamespace(word="I", start=2.25, end=2.6, probability=0.95),
                    SimpleNamespace(word="agree.", start=2.6, end=4.1, probability=0.97),
                    SimpleNamespace(word="cough", start=4.3, end=5.0, probability=0.40),
                    SimpleNamespace(word="Wait!", start=5.3, end=6.1, probability=0.88),
                ],
            )
        ]

    class StubSegmenter:
        name = "stub"

        def segment(self, audio_16k, sample_rate=SAMPLE_RATE):
            return segments

    from whisperlivekit.pace.av_fusion import AudioVisualFusion

    refiner = TurnRefiner(
        embedder=embedder,
        segmenter=StubSegmenter(),
        av_fusion=AudioVisualFusion(noise_audio_threshold=0.55),
        asr_fn=fake_asr,
    )

    ts = TurnState(session_id="refiner-sess", turn_id="smooth-turn")
    ts.append_pcm(_float_to_s16le(full_audio))
    # Telemetry: at 1.5s Bob briefly twitches while sentence is Alice; at 4.7s 0/2 mouths move; at 5.7s both move
    for t_ms, faces in [
        (500, [("s1", True, 2.2), ("s2", True, 0.0)]),
        (1550, [("s1", True, 0.0), ("s2", True, 2.5)]),
        (3000, [("s1", True, 0.0), ("s2", True, 2.3)]),
        (4700, [("s1", True, 0.0), ("s2", True, 0.0)]),
        (5700, [("s1", True, 2.2), ("s2", True, 2.1)]),
    ]:
        ts.ingest_visual_telemetry(
            VisualTelemetryMessage(
                t_ms=t_ms,
                faces=[FaceTelemetry(student_id=sid, face_visible=vis, lip_modulation=lip) for sid, vis, lip in faces],
            )
        )

    final = await refiner.refine_turn(ts, session, secret="smooth-secret")
    utts = final.payload.utterances

    # Noise word "cough" must be excluded and logged in external_noise_segments
    assert len(final.payload.external_noise_segments) == 1
    assert all("cough" not in u.text for u in utts)

    # Sentence 1 ("Raft uses leader oops election here.") smoothed completely to s1 (Alice)
    # Sentence 2 ("I agree.") stays s2 (Bob)
    # Sentence 3 ("Wait!") stays overlap with s1 & s2
    assert len(utts) == 3
    assert utts[0].student_id == "s1"
    assert utts[0].text == "Raft uses leader oops election here."
    assert utts[1].student_id == "s2"
    assert utts[1].text == "I agree."
    assert utts[2].is_overlap is True
    assert set(utts[2].overlap_speakers) == {"s1", "s2"}

    assert final.payload.silent_students == ["s3"]
    assert final.payload.student_metrics["s1"].utterance_count >= 1
    assert final.payload.student_metrics["s1"].overlap_count == 1
    assert final.payload.student_metrics["s2"].overlap_count == 1
    assert final.payload.student_metrics["s3"].utterance_count == 0
    assert final.payload.overlap_duration_s == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_turn_refiner_controlled_ema_gates():
    embedder = FakeSpeakerEmbedder(dim=256, seed=41)
    _, session = _make_session(embedder)
    initial_centroid = session.enrolled_centroids()["s1"].copy()

    # Construct a slightly shifted voice variant for s1 so EMA adaptation produces a detectable shift
    alice_clean = _make_voice(3.0, f0_hz=118.0, formants=(435.0, 1180.0))

    # Gate 1: < 2.5s -> NO adapt
    r_short = TurnRefiner(
        embedder=embedder,
        segmenter=SimpleNamespace(name="s", segment=lambda a, sample_rate=SAMPLE_RATE: [AudioSegment(0.0, 2.0)]),
        asr_fn=lambda a, language=None, initial_prompt=None: [],
    )
    t_short = TurnState(session_id="refiner-sess", turn_id="g-short")
    t_short.append_pcm(_float_to_s16le(alice_clean[: 2 * SAMPLE_RATE]))
    await r_short.refine_turn(t_short, session, dev_no_auth=True)
    assert np.allclose(session.enrolled_centroids()["s1"], initial_centroid)

    # Gate 2: is_overlap=True -> NO adapt
    r_ovl = TurnRefiner(
        embedder=embedder,
        segmenter=SimpleNamespace(
            name="s", segment=lambda a, sample_rate=SAMPLE_RATE: [AudioSegment(0.0, 3.0, is_overlap=True)]
        ),
        asr_fn=lambda a, language=None, initial_prompt=None: [],
    )
    t_ovl = TurnState(session_id="refiner-sess", turn_id="g-ovl")
    t_ovl.append_pcm(_float_to_s16le(alice_clean))
    await r_ovl.refine_turn(t_ovl, session, dev_no_auth=True)
    assert np.allclose(session.enrolled_centroids()["s1"], initial_centroid)

    # Gate 3 & 4 pass (>= 2.5s, non-overlap, best_score >= 0.75, margin >= 0.15) -> adapts centroid!
    r_ok = TurnRefiner(
        embedder=embedder,
        segmenter=SimpleNamespace(
            name="s", segment=lambda a, sample_rate=SAMPLE_RATE: [AudioSegment(0.0, 3.0, is_overlap=False)]
        ),
        asr_fn=lambda a, language=None, initial_prompt=None: [],
    )
    t_ok = TurnState(session_id="refiner-sess", turn_id="g-ok")
    t_ok.append_pcm(_float_to_s16le(alice_clean))
    await r_ok.refine_turn(t_ok, session, dev_no_auth=True)
    adapted = session.enrolled_centroids()["s1"]
    assert not np.allclose(adapted, initial_centroid)
    assert np.linalg.norm(adapted) == pytest.approx(1.0, abs=1e-4)

    # Gate 5: visual override where chosen student_id is NOT top audio match -> NO adapt
    from whisperlivekit.pace.av_fusion import FusedSegment

    initial_s2 = session.enrolled_centroids()["s2"].copy()
    visual_override_seg = FusedSegment(
        start=0.0,
        end=3.0,
        student_id="s2",
        student_name="Bob",
        is_overlap=False,
        best_audio_score=0.90,
        second_best_audio_score=0.40,
        embedding=embedder.embed(alice_clean),
        audio_scores={"s1": 0.90, "s2": 0.40},
    )
    r_ok._run_ema_adaptation([visual_override_seg], session)
    assert np.allclose(session.enrolled_centroids()["s2"], initial_s2)
