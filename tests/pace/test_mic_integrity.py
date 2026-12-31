"""Unit and integration tests for Phase 0 & realtime MicIntegrityGuard monitoring."""

from __future__ import annotations

import io
import json
import math
import wave
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.testclient import WebSocketDenialResponse

from whisperlivekit.basic_server import create_app
from whisperlivekit.config import WhisperLiveKitConfig
from whisperlivekit.pace.auth import issue_gpu_token, sign_turn_final
from whisperlivekit.pace.mic_integrity_guard import (
    FEATURE_NAMES,
    MIC_HOP_SAMPLES,
    MIC_WINDOW_SAMPLES,
    MicIntegrityGuard,
    MicWindowFeatures,
    StudentMicMonitor,
    build_mic_window_features,
    compute_rms_db,
    compute_speech_activity_and_zcr,
)
from whisperlivekit.pace.voiceprint import SAMPLE_RATE, FakeSpeakerEmbedder


def _make_tone(duration_s: float, freq_hz: float = 180.0, amp: float = 0.25) -> np.ndarray:
    n = int(round(duration_s * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    sig = amp * (0.7 * np.sin(2.0 * math.pi * freq_hz * t) + 0.3 * np.sin(4.0 * math.pi * freq_hz * t))
    return sig.astype(np.float32)


def _float_to_s16le(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()


def _float_to_wav_bytes(audio: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    pcm = _float_to_s16le(audio)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)
    return buf.getvalue()


def test_feature_extraction_and_sliding_monitor():
    embedder = FakeSpeakerEmbedder(dim=256, seed=7)
    sig_a = _make_tone(3.5, freq_hz=140.0, amp=0.25)
    sig_b = _make_tone(3.5, freq_hz=260.0, amp=0.25)

    emb_a = embedder.embed(sig_a)
    emb_b = embedder.embed(sig_b)
    centroids = {"s1": emb_a, "s2": emb_b}

    win = _make_tone(1.5, freq_hz=260.0, amp=0.05)  # bleed-like quieter peer voice
    rms = compute_rms_db(win)
    act, zcr = compute_speech_activity_and_zcr(win, noise_floor_db=-48.0)
    assert rms > -40.0
    assert 0.5 < act <= 1.0
    assert 0.0 < zcr < 0.5

    feats = build_mic_window_features(
        win,
        owner_student_id="s1",
        embedder=embedder,
        enrolled_centroids=centroids,
        self_noise_floor_db=-45.0,
        peer_mic_levels={"s2": (-16.0, -45.0)},
    )
    assert feats is not None
    vec = feats.to_vector()
    assert len(vec) == len(FEATURE_NAMES) == 12
    assert feats.peer_vad_active_count == 1.0
    assert feats.matched_vs_max_peer_diff_db == pytest.approx(0.0)
    assert feats.energy_ratio_self_peer_db < 0.0

    # StudentMicMonitor sliding window (1.5s window, 1.0s hop) + odd-byte handling
    mon = StudentMicMonitor()
    raw_3s = _float_to_s16le(_make_tone(3.6, freq_hz=180.0))
    # Feed in odd-sized slices
    out_wins = []
    out_wins.extend(mon.push_pcm_s16le(raw_3s[:10001]))
    out_wins.extend(mon.push_pcm_s16le(raw_3s[10001:]))
    assert len(out_wins) == 3  # 1.5s, 2.5s, 3.5s marks
    assert all(w.size == MIC_WINDOW_SAMPLES for w in out_wins)
    assert MIC_HOP_SAMPLES == 16000


def test_mic_guard_debounce_and_real_onnx_if_available():
    # 1. Deterministic debounce test via predict_raw_fn
    def _fake_infer(vec: np.ndarray):
        snr = float(vec[0, FEATURE_NAMES.index("self_snr_db")])
        if snr > 10.0:
            return 2, np.asarray([0.02, 0.05, 0.91, 0.02], dtype=np.float32)  # UNKNOWN_VOICE
        return 0, np.asarray([0.92, 0.03, 0.02, 0.03], dtype=np.float32)      # OWNER_OK

    guard = MicIntegrityGuard(debounce_windows=2, min_alert_confidence=0.60, predict_raw_fn=_fake_infer)
    intruder_feats = {name: 0.0 for name in FEATURE_NAMES}
    intruder_feats["self_snr_db"] = 20.0

    # Window 1 -> raw alert present, debounced NONE
    d1 = guard.predict(intruder_feats, student_id="sess:s1")
    assert d1.label == "UNKNOWN_VOICE"
    assert d1.alert_type == "ALERT_UNKNOWN_SPEAKER"
    assert d1.debounced_alert_type == "NONE"

    # Window 2 -> 2 consecutive windows >= 0.60 -> debounced fires!
    d2 = guard.predict(intruder_feats, student_id="sess:s1")
    assert d2.debounced_alert_type == "ALERT_UNKNOWN_SPEAKER"

    # Reset clears debounce state
    guard.reset_student("sess:s1")
    d3 = guard.predict(intruder_feats, student_id="sess:s1")
    assert d3.debounced_alert_type == "NONE"

    # 2. Real bundled mic_integrity.onnx smoke test when onnxruntime is installed
    pytest.importorskip("onnxruntime")
    real_guard = MicIntegrityGuard(debounce_windows=2, min_alert_confidence=0.60)
    assert real_guard.is_loaded
    assert real_guard.onnx_path.is_file()
    assert real_guard.speaker_embedding_repo == "Wespeaker/wespeaker-voxceleb-resnet293-LM"

    owner_ok = MicWindowFeatures(
        sim_owner=0.84,
        max_sim_peer=0.22,
        second_sim_peer=0.15,
        margin_owner_peer=0.62,
        sim_peer_gap=0.07,
        enroll_sim_owner_peer=0.24,
        self_snr_db=24.0,
        speech_activity_ratio=0.85,
        zero_crossing_rate=0.08,
        energy_ratio_self_peer_db=22.0,
        peer_vad_active_count=0.0,
        matched_vs_max_peer_diff_db=0.0,
    )
    res_ok = real_guard.predict(owner_ok, student_id="real:s1")
    assert res_ok.label == "OWNER_OK"
    assert res_ok.debounced_alert_type == "NONE"


def test_phase0_active_bleed_and_ws_continuous_and_in_turn_alerts(monkeypatch):
    import whisperlivekit.pace.voiceprint as vp_mod

    monkeypatch.setattr(
        vp_mod,
        "extract_speech_segments",
        lambda arr, sample_rate=SAMPLE_RATE: [(int(0.3 * SAMPLE_RATE), arr.size)],
    )

    cfg = WhisperLiveKitConfig(
        pace=True,
        pace_shared_secret="mic-secret",
        pace_dev_no_auth=False,
        backend="faster-whisper",
        backend_policy="localagreement",
        lan="vi",
        transcription=False,
        vac=False,
    )
    app = create_app(cfg)
    embedder = FakeSpeakerEmbedder(dim=256, seed=99)
    app.state.pace_embedder = embedder
    app.state.transcription_engine = SimpleNamespace(args=cfg, asr=None)

    # Deterministic guard: triggers PEER_BLEED if peer_vad_active_count >= 1 and energy_ratio < -5,
    # triggers UNKNOWN_VOICE if sim_owner < 0.45 and peer_vad_active_count == 0
    def _mock_guard_infer(vec: np.ndarray):
        sim_owner = float(vec[0, FEATURE_NAMES.index("sim_owner")])
        peer_cnt = float(vec[0, FEATURE_NAMES.index("peer_vad_active_count")])
        eratio = float(vec[0, FEATURE_NAMES.index("energy_ratio_self_peer_db")])
        if peer_cnt >= 1.0 and eratio < -5.0:
            return 1, np.asarray([0.04, 0.89, 0.04, 0.03], dtype=np.float32)  # PEER_BLEED
        if sim_owner < 0.45 and peer_cnt == 0.0:
            return 2, np.asarray([0.05, 0.05, 0.87, 0.03], dtype=np.float32)  # UNKNOWN_VOICE
        return 0, np.asarray([0.93, 0.03, 0.02, 0.02], dtype=np.float32)      # OWNER_OK

    app.state.pace_mic_guard = MicIntegrityGuard(
        debounce_windows=2,
        min_alert_confidence=0.60,
        predict_raw_fn=_mock_guard_infer,
    )
    # Bypass heavy Pass 2 refiner in offline test so TurnState fallback signs payload directly
    app.state.pace_turn_refiner = None

    client = TestClient(app)
    tok = issue_gpu_token("mic-secret", scope="*", session_id="exam-room-1")
    headers = {"Authorization": f"Bearer {tok}"}

    # 1. Create session with 2 students
    r_sess = client.post(
        "/api/v1/pace/sessions",
        headers=headers,
        json={
            "session_id": "exam-room-1",
            "students": [
                {"student_id": "s1", "student_name": "Nguyen Van A"},
                {"student_id": "s2", "student_name": "Tran Thi B"},
            ],
            "language": "vi",
        },
    )
    assert r_sess.status_code == 201

    # Invalid student_id on WS -> 404 before accept
    with pytest.raises(WebSocketDenialResponse) as denied:
        with client.websocket_connect(f"/api/v1/pace/sessions/exam-room-1/ws?student_id=ghost&token={tok}"):
            pass
    assert denied.value.status_code == 404

    # 2. Enroll s1 while s2 reports elevated mic RMS (-28 dBFS over -45 dBFS noise floor -> +17 dB bleed!)
    quiet_pad = _make_tone(0.3, freq_hz=100.0, amp=0.002)
    sig_s1 = np.concatenate([quiet_pad, _make_tone(3.6, freq_hz=130.0, amp=0.25)])
    sig_s2 = np.concatenate([quiet_pad, _make_tone(3.6, freq_hz=250.0, amp=0.25)])
    sig_intruder = _make_tone(3.0, freq_hz=410.0, amp=0.25)

    r_en1 = client.post(
        "/api/v1/pace/sessions/exam-room-1/enroll",
        headers=headers,
        files={"file": ("s1.wav", _float_to_wav_bytes(sig_s1), "audio/wav")},
        data={
            "student_id": "s1",
            "peer_mic_rms_db": json.dumps({"s2": -28.0}),
        },
    )
    assert r_en1.status_code == 200
    en1_json = r_en1.json()
    assert len(en1_json["bleed_warnings"]) == 1
    assert en1_json["bleed_warnings"][0]["alert_type"] == "WARNING_PROXIMITY_PHASE0"
    assert en1_json["bleed_warnings"][0]["affected_mic_student"] == "s2"

    r_en2 = client.post(
        "/api/v1/pace/sessions/exam-room-1/enroll",
        headers=headers,
        files={"file": ("s2.wav", _float_to_wav_bytes(sig_s2), "audio/wav")},
        data={"student_id": "s2"},
    )
    assert r_en2.status_code == 200

    # Force distinct orthogonal centroids so FakeSpeakerEmbedder clearly separates s1, s2, and intruder
    store = app.state.pace_session_store
    emb_intruder = embedder.embed(sig_intruder[:MIC_WINDOW_SAMPLES])
    orth_s1 = np.zeros_like(emb_intruder)
    orth_s1[0] = 1.0
    if abs(float(np.dot(orth_s1, emb_intruder))) > 0.3:
        orth_s1 = np.zeros_like(emb_intruder)
        orth_s1[1] = 1.0
    store.update_student_centroid("exam-room-1", "s1", orth_s1)

    # 3. Continuous monitoring OUTSIDE a turn on ?student_id=s1
    with client.websocket_connect(f"/api/v1/pace/sessions/exam-room-1/ws?student_id=s1&token={tok}") as ws_s1:
        # 2.6s of intruder audio -> yields 2 windows (at 1.5s and 2.5s) -> triggers debounced ALERT_UNKNOWN_SPEAKER!
        ws_s1.send_bytes(_float_to_s16le(_make_tone(2.6, freq_hz=410.0, amp=0.25)))
        pre_turn_alert = ws_s1.receive_json()
        assert pre_turn_alert["type"] == "mic_integrity_alert"
        assert pre_turn_alert["student_id"] == "s1"
        assert pre_turn_alert["alert_type"] == "ALERT_UNKNOWN_SPEAKER"
        assert pre_turn_alert["turn_id"] is None

        # 4. In-turn Cross-Mic Sync: s2 speaks loudly (-14 dBFS) while s2's voice bleeds quietly into s1 (-30 dBFS)
        ws_s1.send_json({"type": "mic_level", "student_id": "s2", "rms_dbfs": -14.0, "noise_floor_dbfs": -45.0})
        ws_s1.send_json({"type": "start_turn", "turn_id": "turn-bleed-1", "question": "Trình bày kiến trúc"})

        bleed_pcm = _float_to_s16le(_make_tone(2.6, freq_hz=250.0, amp=0.03))
        ws_s1.send_bytes(bleed_pcm)

        in_turn_alert = None
        while True:
            msg = ws_s1.receive_json()
            if msg["type"] == "mic_integrity_alert":
                in_turn_alert = msg
                break
        assert in_turn_alert is not None
        assert in_turn_alert["alert_type"] == "WARNING_PROXIMITY"
        assert in_turn_alert["label"] == "PEER_BLEED"
        assert in_turn_alert["turn_id"] == "turn-bleed-1"

        # Wire offline TurnRefiner stub to verify Pass 2 signs mic_integrity_alerts in turn_final
        from whisperlivekit.pace.segmentation import AudioSegment
        from whisperlivekit.pace.turn_refiner import TurnRefiner

        class _StubSeg:
            name = "stub"

            def segment(self, audio_16k, sample_rate=16000):
                return [AudioSegment(start=0.0, end=1.0)]

        app.state.pace_turn_refiner = TurnRefiner(
            config=cfg,
            embedder=embedder,
            segmenter=_StubSeg(),
            asr_fn=lambda audio, language=None, initial_prompt=None: [],
        )

        ws_s1.send_json({"type": "end_turn", "turn_id": "turn-bleed-1"})
        final_msg = None
        while True:
            msg = ws_s1.receive_json()
            if msg["type"] == "turn_final":
                final_msg = msg
                break

        assert final_msg is not None
        payload = final_msg["payload"]
        assert len(payload["mic_integrity_alerts"]) >= 1
        assert payload["mic_integrity_alerts"][0]["alert_type"] == "WARNING_PROXIMITY"
        assert final_msg["signature"] == sign_turn_final(payload, secret="mic-secret")
