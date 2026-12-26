"""Comprehensive tests for Chặng 6b Demo Hardening (Edge Cases #3-#7)."""

from __future__ import annotations

import io
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from fastapi import FastAPI
from fastapi.testclient import TestClient

import whisperlivekit.pace.router as pace_router_mod
from whisperlivekit.config import WhisperLiveKitConfig
from whisperlivekit.pace.auth import issue_gpu_token
from whisperlivekit.pace.live_turn import LIVE_VP_HOP_SAMPLES, TurnState
from whisperlivekit.pace.router import pace_router
from whisperlivekit.pace.schemas import WordTimestamp
from whisperlivekit.pace.segmentation import AudioSegment
from whisperlivekit.pace.session_store import SessionStore
from whisperlivekit.pace.turn_refiner import TurnRefiner
from whisperlivekit.pace.voiceprint import (
    SAMPLE_RATE,
    FakeSpeakerEmbedder,
    analyze_mic_check,
    cosine_similarity,
    enroll_student,
)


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


def _wav_bytes(audio: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _make_test_app(*, secret: str = "demo-secret", dev_no_auth: bool = False, refiner=None):
    app = FastAPI()
    cfg = WhisperLiveKitConfig(
        pace=True,
        pace_shared_secret=secret,
        pace_dev_no_auth=dev_no_auth,
        pace_embedding_model="Wespeaker/wespeaker-voxceleb-resnet293-LM",
        pace_segmentation_backend="auto",
        model_size="large-v3",
        transcription=False,
    )
    app.state.config = cfg
    app.state.pace_session_store = SessionStore()
    embedder = FakeSpeakerEmbedder(dim=256, seed=9)
    embedder.active_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    embedder.ema_embed_ms = 18.4
    app.state.pace_embedder = embedder
    app.state.pace_turn_refiner = refiner or TurnRefiner(
        config=cfg,
        embedder=embedder,
        segmenter=SimpleNamespace(name="pyannote", segment=lambda a, sample_rate=SAMPLE_RATE: [AudioSegment(0.0, len(a) / SAMPLE_RATE)]),
        asr_fn=lambda a, language=None, initial_prompt=None: [],
    )
    app.state.transcription_engine = SimpleNamespace(args=cfg, asr=None, vac_session=None)
    app.include_router(pace_router)
    return app, app.state.pace_session_store, embedder


def test_append_enrollment_updates_centroid_exemplars_and_similar_pairs(monkeypatch):
    import whisperlivekit.pace.voiceprint as vp_mod

    monkeypatch.setattr(vp_mod, "extract_speech_segments", lambda arr, sample_rate=SAMPLE_RATE: [(0, arr.size)])

    app, store, _ = _make_test_app(dev_no_auth=True)
    client = TestClient(app)

    sess_resp = client.post(
        "/api/v1/pace/sessions",
        json={
            "session_id": "app-sess",
            "students": [
                {"student_id": "s1", "student_name": "SV 1"},
                {"student_id": "s2", "student_name": "SV 2"},
            ],
        },
    )
    assert sess_resp.status_code == 201

    v1 = _make_voice(3.5, f0_hz=120.0, formants=(450.0, 1200.0))
    v1_q = _make_voice(3.5, f0_hz=128.0, formants=(470.0, 1250.0))
    v2 = _make_voice(3.5, f0_hz=122.0, formants=(455.0, 1210.0))  # similar to v1

    r1 = client.post(
        "/api/v1/pace/sessions/app-sess/enroll",
        data={"student_id": "s1"},
        files={"file": ("s1.wav", _wav_bytes(v1), "audio/wav")},
    )
    assert r1.status_code == 200
    c_initial = store.get_enrolled_centroids("app-sess")["s1"].copy()
    ex_initial = len(store.get_session("app-sess").enrolled_exemplars()["s1"])

    r2 = client.post(
        "/api/v1/pace/sessions/app-sess/enroll",
        data={"student_id": "s2"},
        files={"file": ("s2.wav", _wav_bytes(v2), "audio/wav")},
    )
    assert r2.status_code == 200
    assert r2.json()["similar_pairs"]

    r1_app = client.post(
        "/api/v1/pace/sessions/app-sess/enroll",
        data={"student_id": "s1", "append": "true"},
        files={"file": ("s1_q.wav", _wav_bytes(v1_q), "audio/wav")},
    )
    assert r1_app.status_code == 200
    body = r1_app.json()
    assert body["speech_duration_s"] == pytest.approx(7.0, abs=0.1)
    assert body["embeddings_count"] >= 2
    assert len(store.get_session("app-sess").enrolled_exemplars()["s1"]) > ex_initial
    assert not np.allclose(store.get_enrolled_centroids("app-sess")["s1"], c_initial)
    assert body["similar_pairs"]


def test_runtime_status_endpoint_and_mic_check_endpoint(monkeypatch):
    app, _, _ = _make_test_app(dev_no_auth=True)
    app.state.pace_turn_refiner.last_segmenter_fallback_reason = None
    client = TestClient(app)

    st = client.get("/api/v1/pace/status")
    assert st.status_code == 200
    data = st.json()
    assert data["status"] == "ok"
    assert data["asr_model"] == "large-v3"
    assert data["segmenter_active"] == "pyannote"
    assert data["embedding_model"] == "Wespeaker/wespeaker-voxceleb-resnet293-LM"
    assert "CUDAExecutionProvider" in data["embedder_providers"]
    assert data["embedder_ema_ms"] == pytest.approx(18.4)
    assert "secret" not in str(data).lower()

    # Test analyze_mic_check directly across all 4 states
    quiet = _make_voice(2.0, f0_hz=130.0, formants=(480.0, 1300.0), amplitude=0.002)
    assert analyze_mic_check(quiet, vad_fn=lambda a: [(0, a.size)])["status"] == "too_quiet"

    clipped = np.clip(_make_voice(2.0, f0_hz=130.0, formants=(480.0, 1300.0), amplitude=3.5), -1.0, 1.0)
    assert analyze_mic_check(clipped, vad_fn=lambda a: [(0, a.size)])["status"] == "clipping"

    speech = _make_voice(2.0, f0_hz=130.0, formants=(480.0, 1300.0), amplitude=0.15)
    loud_noise = np.random.default_rng(3).normal(0.0, 0.12, size=SAMPLE_RATE).astype(np.float32)
    noisy_mix = np.concatenate([loud_noise, speech])
    assert analyze_mic_check(noisy_mix, vad_fn=lambda a: [(SAMPLE_RATE, a.size)])["status"] == "noisy"

    clean_noise = np.random.default_rng(4).normal(0.0, 0.002, size=SAMPLE_RATE).astype(np.float32)
    good_mix = np.concatenate([clean_noise, speech])
    assert analyze_mic_check(good_mix, vad_fn=lambda a: [(SAMPLE_RATE, a.size)])["status"] == "good"

    # Test REST endpoint /api/v1/pace/mic-check
    import whisperlivekit.pace.voiceprint as vp_mod

    monkeypatch.setattr(vp_mod, "extract_speech_segments", lambda arr, sample_rate=SAMPLE_RATE: [(SAMPLE_RATE, arr.size)])
    resp = client.post(
        "/api/v1/pace/mic-check",
        files={"file": ("check.wav", _wav_bytes(good_mix), "audio/wav")},
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "good"


def test_split_unpunctuated_zero_gap_switch_at_word_boundary():
    emb = FakeSpeakerEmbedder(dim=256, seed=11)
    v1 = _make_voice(3.5, f0_hz=120.0, formants=(440.0, 1180.0))
    v2 = _make_voice(3.5, f0_hz=235.0, formants=(860.0, 2320.0))
    r1 = enroll_student("s1", v1, emb, vad_fn=lambda a: [(0, a.size)])
    r2 = enroll_student("s2", v2, emb, vad_fn=lambda a: [(0, a.size)])
    audio = np.concatenate([v1[: 2 * SAMPLE_RATE], v2[: 2 * SAMPLE_RATE]])

    # Zero punctuation and zero pauses between words!
    words = [
        WordTimestamp(word="a", start=0.1, end=0.5, prob=0.9),
        WordTimestamp(word="b", start=0.5, end=1.0, prob=0.9),
        WordTimestamp(word="c", start=1.0, end=1.5, prob=0.9),
        WordTimestamp(word="d", start=1.5, end=1.98, prob=0.9),
        WordTimestamp(word="e", start=2.02, end=2.5, prob=0.9),
        WordTimestamp(word="f", start=2.5, end=3.1, prob=0.9),
        WordTimestamp(word="g", start=3.1, end=3.8, prob=0.9),
    ]
    split = TurnRefiner._split_unpunctuated_switches(
        [AudioSegment(0.0, 4.0)],
        words,
        audio,
        emb,
        {"s1": r1.centroid, "s2": r2.centroid},
        duration_s=4.0,
    )
    assert len(split) == 2
    assert 1.4 <= split[0].end <= 2.4
    assert cosine_similarity(emb.embed(audio[: int(split[0].end * SAMPLE_RATE)]), r1.centroid) > 0.7
    assert cosine_similarity(emb.embed(audio[int(split[1].start * SAMPLE_RATE) :]), r2.centroid) > 0.7


def test_adaptive_pass1_vp_hop_throttles_on_slow_embedder():
    fast = FakeSpeakerEmbedder()
    fast.ema_embed_ms = 25.0
    slow = FakeSpeakerEmbedder()
    slow.ema_embed_ms = 190.0

    t_fast = TurnState(session_id="s", turn_id="t1", embedder=fast)
    t_slow = TurnState(session_id="s", turn_id="t2", embedder=slow)
    assert t_fast._effective_vp_hop_samples() == LIVE_VP_HOP_SAMPLES
    assert t_slow._effective_vp_hop_samples() > LIVE_VP_HOP_SAMPLES


def test_ws_ping_pong_and_delayed_finalizing_progress(monkeypatch):
    monkeypatch.setattr(pace_router_mod, "WS_FINALIZING_PROGRESS_INTERVAL_S", 0.05)

    def _slow_seg(audio, sample_rate=SAMPLE_RATE):
        time.sleep(0.16)
        return [AudioSegment(0.0, len(audio) / SAMPLE_RATE)]

    app, store, emb = _make_test_app(secret="ws-demo-secret", dev_no_auth=False)
    app.state.pace_turn_refiner = TurnRefiner(
        config=app.state.config,
        embedder=emb,
        segmenter=SimpleNamespace(name="stub", segment=_slow_seg),
        asr_fn=lambda a, language=None, initial_prompt=None: [],
    )
    store.create_session(session_id="ws-demo", students=[{"student_id": "s1", "student_name": "SV 1"}])
    tok = issue_gpu_token("ws-demo-secret", scope="pace:session", session_id="ws-demo")
    client = TestClient(app)

    with client.websocket_connect(f"/api/v1/pace/sessions/ws-demo/ws?token={tok}") as ws:
        ws.send_json({"type": "ping"})
        pong = ws.receive_json()
        assert pong["type"] == "pong"

        ws.send_json({"type": "start_turn", "turn_id": "t-slow"})
        pcm = (np.clip(_make_voice(0.5, f0_hz=130.0, formants=(480.0, 1300.0)), -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
        ws.send_bytes(pcm)
        ws.send_json({"type": "end_turn", "turn_id": "t-slow"})

        seen_progress = False
        while True:
            msg = ws.receive_json()
            if msg["type"] == "finalizing_progress":
                seen_progress = True
                assert msg["turn_id"] == "t-slow"
                assert msg["elapsed_ms"] >= 0.0
            elif msg["type"] == "turn_final":
                break
        assert seen_progress is True
