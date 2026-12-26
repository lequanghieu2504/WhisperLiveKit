"""Offline WebSocket multi-turn tests for PACE router."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.testclient import WebSocketDenialResponse

from whisperlivekit.basic_server import create_app
from whisperlivekit.config import WhisperLiveKitConfig
from whisperlivekit.pace.auth import issue_gpu_token, sign_turn_final
from whisperlivekit.pace.voiceprint import SAMPLE_RATE, FakeSpeakerEmbedder, enroll_student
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
    return (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()


class _FakeServerASR:
    def __init__(self) -> None:
        self.backend_choice = "faster-whisper"
        self.sep = ""
        self.original_language = "en"
        self.tokenizer = None
        self.confidence_validation = False
        self.buffer_trimming = "segment"
        self.buffer_trimming_sec = 15.0
        self.calls: list[tuple[str | None, str]] = []
        self._turn_counter = 0

    def transcribe(self, audio: np.ndarray, init_prompt: str = ""):
        self.calls.append((self.original_language, init_prompt))
        return {"len": int(audio.size), "prompt": init_prompt}

    def ts_words(self, res):
        # Emit stable tokens once audio buffer exceeds 0.5s
        if res["len"] >= 8000:
            return [
                ASRToken(start=0.0, end=0.4, text=" hello", probability=0.91),
                ASRToken(start=0.4, end=0.9, text=" world", probability=0.94),
            ]
        return []

    def segments_end_ts(self, res):
        return []


def _make_ws_app(*, secret: str | None = "ws-secret", dev_no_auth: bool = False):
    cfg = WhisperLiveKitConfig(
        pace=True,
        pace_shared_secret=secret,
        pace_dev_no_auth=dev_no_auth,
        backend="faster-whisper",
        backend_policy="localagreement",
        lan="en",
        transcription=False,
        vac=False,
    )
    app = create_app(cfg)
    embedder = FakeSpeakerEmbedder(dim=256, seed=33)
    app.state.pace_embedder = embedder

    fake_asr = _FakeServerASR()
    app.state.transcription_engine = SimpleNamespace(args=cfg, asr=fake_asr)

    store = app.state.pace_session_store
    session = store.create_session(
        session_id="ws-sess",
        students=[
            {"student_id": "s1", "student_name": "Alice"},
            {"student_id": "s2", "student_name": "Bob"},
        ],
        domain_terms=["Raft", "Consensus"],
        language="en",
    )
    alice_sig = _make_voiced_signal(3.5, f0_hz=125.0, formants_hz=(460.0, 1250.0))
    res_a = enroll_student("s1", alice_sig, embedder, vad_fn=lambda a: [(0, a.size)])
    store.update_student_enrollment("ws-sess", "s1", res_a.centroid, res_a.embeddings_count, res_a.speech_duration_s)
    return app, fake_asr, session


def test_ws_pre_accept_denials_401_and_404():
    app, _, _ = _make_ws_app(secret="ws-secret", dev_no_auth=False)
    client = TestClient(app)

    # Missing token -> 401 before accept
    with pytest.raises(WebSocketDenialResponse) as denied_missing:
        with client.websocket_connect("/api/v1/pace/sessions/ws-sess/ws"):
            pass
    assert denied_missing.value.status_code == 401

    # Wrong session_id claim -> 401
    wrong_tok = issue_gpu_token("ws-secret", scope="pace:session", session_id="other")
    with pytest.raises(WebSocketDenialResponse) as denied_wrong:
        with client.websocket_connect(f"/api/v1/pace/sessions/ws-sess/ws?token={wrong_tok}"):
            pass
    assert denied_wrong.value.status_code == 401

    # Valid token, missing session -> 404
    ok_tok = issue_gpu_token("ws-secret", scope="pace:session")
    with pytest.raises(WebSocketDenialResponse) as denied_404:
        with client.websocket_connect(f"/api/v1/pace/sessions/missing-sess/ws?token={ok_tok}"):
            pass
    assert denied_404.value.status_code == 404


def test_ws_multi_turn_end_cancel_telemetry_and_error_resilience():
    app, fake_asr, _ = _make_ws_app(secret="ws-secret", dev_no_auth=False)
    client = TestClient(app)
    token = issue_gpu_token("ws-secret", scope="pace:session", session_id="ws-sess", fmt="jwt")

    alice_chunk = _float_to_s16le(_make_voiced_signal(1.6, f0_hz=125.0, formants_hz=(460.0, 1250.0)))

    with client.websocket_connect(f"/api/v1/pace/sessions/ws-sess/ws?token={token}") as ws:
        # 0. Error resilience before start_turn + malformed JSON + unknown type
        ws.send_bytes(b"\x00\x00" * 100)
        err1 = ws.receive_json()
        assert err1["type"] == "error"
        assert err1["code"] == "no_active_turn"

        ws.send_text("{bad json")
        err2 = ws.receive_json()
        assert err2["type"] == "error"
        assert err2["code"] == "invalid_json"

        ws.send_text('{"type": "bogus_event"}')
        err3 = ws.receive_json()
        assert err3["type"] == "error"
        assert err3["code"] == "unknown_message_type"

        # Turn 1: start_turn -> odd-byte split binary PCM -> +Inf/NaN visual_telemetry -> live_update -> end_turn
        ws.send_json(
            {
                "type": "start_turn",
                "turn_id": "turn-1",
                "question": "Explain Raft leader election",
                "extra_context": "Term 2",
                "language": "en",
            }
        )
        ws.send_json(
            {
                "type": "visual_telemetry",
                "t_ms": 100,
                "faces": [
                    {
                        "student_id": "s1",
                        "face_visible": True,
                        "lip_modulation": 2.4,
                        "gaze_forward": True,
                    },
                    {
                        "student_id": "s2",
                        "face_visible": False,
                        "lip_modulation": 0.0,
                        "gaze_forward": False,
                    },
                ],
            }
        )
        # Also send raw JSON text with Infinity / NaN floats to verify telemetry clamping before signing
        ws.send_text(
            '{"type":"visual_telemetry","t_ms":200,"faces":['
            '{"student_id":"s1","face_visible":true,"lip_modulation":Infinity,"gaze_forward":NaN}'
            "]}"
        )

        # Send 0.6s first (triggering uncommitted/live update), then 1.0s (crossing 1.5s voiceprint window)
        part_a = alice_chunk[:19201]  # odd byte boundary!
        part_b = alice_chunk[19201:]
        ws.send_bytes(part_a)
        live1 = ws.receive_json()
        assert live1["type"] == "live_update"
        assert live1["turn_id"] == "turn-1"
        assert live1["speaker_id"] == "s1"
        assert 0.0 <= live1["confidence"] <= 1.0

        ws.send_bytes(part_b)
        # Next live_update arrives if committed text or confidence changed
        ws.send_json({"type": "end_turn", "turn_id": "turn-1"})

        # Drain any trailing live_update before turn_final
        final1 = ws.receive_json()
        while final1["type"] == "live_update":
            final1 = ws.receive_json()

        assert final1["type"] == "turn_final"
        p1 = final1["payload"]
        assert p1["session_id"] == "ws-sess"
        assert p1["turn_id"] == "turn-1"
        assert p1["duration_s"] == pytest.approx(1.6, abs=0.01)
        assert p1["silent_students"] == ["s2"]
        assert len(p1["utterances"]) == 1
        assert p1["utterances"][0]["student_id"] == "s1"
        assert "hello" in p1["utterances"][0]["text"]
        assert final1["signature"] == sign_turn_final(p1, secret="ws-secret")

        # Turn 2: start_turn -> binary PCM -> cancel_turn (emits NO turn_final)
        ws.send_json({"type": "start_turn", "turn_id": "turn-2", "question": "Aborted turn"})
        ws.send_bytes(alice_chunk[:4000])
        ws.send_json({"type": "cancel_turn", "turn_id": "turn-2"})

        # Turn 3: start_turn -> binary PCM -> end_turn (proves socket continues after cancel_turn)
        ws.send_json({"type": "start_turn", "turn_id": "turn-3", "question": "Final question"})
        ws.send_bytes(alice_chunk)
        ws.send_json({"type": "end_turn", "turn_id": "turn-3"})

        final3 = ws.receive_json()
        while final3["type"] == "live_update":
            final3 = ws.receive_json()

        assert final3["type"] == "turn_final"
        assert final3["payload"]["turn_id"] == "turn-3"
        assert final3["signature"] == sign_turn_final(final3["payload"], secret="ws-secret")

    # Verify per-turn prompt context reached the shared ASR
    assert any("Explain Raft leader election" in prompt for _, prompt in fake_asr.calls)
    assert any("Final question" in prompt for _, prompt in fake_asr.calls)
    assert fake_asr.original_language == "en"


def test_ws_dev_no_auth_without_token():
    app, _, _ = _make_ws_app(secret=None, dev_no_auth=True)
    client = TestClient(app)

    with client.websocket_connect("/api/v1/pace/sessions/ws-sess/ws") as ws:
        ws.send_json({"type": "start_turn", "turn_id": "dev-turn", "question": "Dev check"})
        ws.send_json({"type": "end_turn", "turn_id": "dev-turn"})
        final = ws.receive_json()
        assert final["type"] == "turn_final"
        assert final["signature"] == "dev-no-auth"
        assert isinstance(Transcript(0.0, 0.0, ""), Transcript)


def test_ws_start_turn_language_precedence_and_validation_error():
    # 1. Cohere backend with server lan='en' and sentence trimming + default session.language='auto'
    cfg = WhisperLiveKitConfig(
        pace=True,
        pace_shared_secret="ws-secret",
        backend="cohere",
        backend_policy="localagreement",
        lan="en",
        buffer_trimming="sentence",
        transcription=False,
        vac=False,
    )
    app = create_app(cfg)
    app.state.pace_embedder = FakeSpeakerEmbedder(dim=256, seed=41)
    cohere_asr = SimpleNamespace(
        backend_choice="cohere",
        sep="",
        original_language="en",
        tokenizer=SimpleNamespace(split=lambda s: [s]),
        confidence_validation=False,
        buffer_trimming="sentence",
        buffer_trimming_sec=15.0,
        transcribe=lambda audio, init_prompt="": {"len": int(audio.size)},
        ts_words=lambda res: (
            [ASRToken(start=0.0, end=0.5, text=" ok", probability=0.9)] if res["len"] >= 8000 else []
        ),
        segments_end_ts=lambda res: [],
    )
    app.state.transcription_engine = SimpleNamespace(args=cfg, asr=cohere_asr)
    store = app.state.pace_session_store
    store.create_session(
        session_id="cohere-sess",
        students=[{"student_id": "s1", "student_name": "Alice"}],
        language="auto",
    )

    token = issue_gpu_token("ws-secret", scope="pace:session", session_id="cohere-sess")
    client = TestClient(app)

    with client.websocket_connect(f"/api/v1/pace/sessions/cohere-sess/ws?token={token}") as ws:
        # Invalid turn language returns non-fatal validation_error JSON frame without dropping WS
        ws.send_json(
            {
                "type": "start_turn",
                "turn_id": "bad-lang",
                "question": "Hello?",
                "language": "xx-invalid",
            }
        )
        err = ws.receive_json()
        assert err["type"] == "error"
        assert err["code"] == "validation_error"
        assert "Cohere" in err["detail"]

        # Explicit "auto" on cohere sentence trimming also returns validation_error cleanly
        ws.send_json(
            {
                "type": "start_turn",
                "turn_id": "auto-lang",
                "question": "Hello?",
                "language": "auto",
            }
        )
        err_auto = ws.receive_json()
        assert err_auto["type"] == "error"
        assert err_auto["code"] == "validation_error"

        # Omitted / whitespace-only turn language with default session.language='auto'
        # must keep server args.lan='en' and NOT crash cohere sentence trimming
        ws.send_json(
            {
                "type": "start_turn",
                "turn_id": "ok-turn",
                "question": "Explain consensus",
                "language": "   ",
            }
        )
        ws.send_bytes(_float_to_s16le(_make_voiced_signal(0.6)))
        ws.send_json({"type": "end_turn", "turn_id": "ok-turn"})
        final = ws.receive_json()
        while final["type"] == "live_update":
            final = ws.receive_json()
        assert final["type"] == "turn_final"
        assert final["payload"]["turn_id"] == "ok-turn"
        assert "ok" in final["payload"]["utterances"][0]["text"]
        assert final["signature"] == sign_turn_final(final["payload"], secret="ws-secret")

    # 2. Faster-whisper backend with server lan='en' and session.language='auto' keeps 'en'
    fw_app, fw_asr, _ = _make_ws_app(secret="ws-secret", dev_no_auth=False)
    fw_app.state.pace_session_store.create_session(
        session_id="fw-auto-sess",
        students=[{"student_id": "s1", "student_name": "Alice"}],
        language="auto",
    )
    fw_token = issue_gpu_token("ws-secret", scope="pace:session", session_id="fw-auto-sess")
    fw_client = TestClient(fw_app)
    with fw_client.websocket_connect(f"/api/v1/pace/sessions/fw-auto-sess/ws?token={fw_token}") as ws:
        ws.send_json({"type": "start_turn", "turn_id": "fw-t1", "question": "Check lan", "language": ""})
        ws.send_bytes(_float_to_s16le(_make_voiced_signal(0.6)))
        ws.send_json({"type": "end_turn", "turn_id": "fw-t1"})
        final_fw = ws.receive_json()
        while final_fw["type"] == "live_update":
            final_fw = ws.receive_json()
        assert final_fw["type"] == "turn_final"
    assert fw_asr.calls
    assert all(lang == "en" for lang, _ in fw_asr.calls)

    # 3. Verify explicit session.language ('fr') and stripped start_turn.language (' vi ') precedence
    fw_asr.calls.clear()
    fw_app.state.pace_session_store.create_session(
        session_id="fw-prec-sess",
        students=[{"student_id": "s1", "student_name": "Alice"}],
        language="fr",
    )
    prec_token = issue_gpu_token("ws-secret", scope="pace:session", session_id="fw-prec-sess")
    with fw_client.websocket_connect(f"/api/v1/pace/sessions/fw-prec-sess/ws?token={prec_token}") as ws:
        ws.send_json({"type": "start_turn", "turn_id": "prec-sess", "question": "Session lang"})
        ws.send_bytes(_float_to_s16le(_make_voiced_signal(0.6)))
        ws.send_json({"type": "end_turn", "turn_id": "prec-sess"})
        m1 = ws.receive_json()
        while m1["type"] == "live_update":
            m1 = ws.receive_json()
        assert m1["type"] == "turn_final"

        ws.send_json(
            {"type": "start_turn", "turn_id": "prec-turn", "question": "Turn lang", "language": "  vi  "}
        )
        ws.send_bytes(_float_to_s16le(_make_voiced_signal(0.6)))
        ws.send_json({"type": "end_turn", "turn_id": "prec-turn"})
        m2 = ws.receive_json()
        while m2["type"] == "live_update":
            m2 = ws.receive_json()
        assert m2["type"] == "turn_final"

    assert [lang for lang, _ in fw_asr.calls] == ["fr", "vi"]


def test_ws_pass2_turn_refiner_auto_wiring_and_turn_final():
    cfg = WhisperLiveKitConfig(
        pace=True,
        pace_shared_secret="ws-pass2-secret",
        backend="faster-whisper",
        backend_policy="localagreement",
        lan="en",
        model_size="base",
        transcription=False,
        vac=False,
    )
    app = create_app(cfg)
    embedder = FakeSpeakerEmbedder(dim=256, seed=55)
    app.state.pace_embedder = embedder

    class WhisperModel:
        def __init__(self) -> None:
            self.transcribe_calls = []

        def transcribe(self, audio, **kwargs):
            self.transcribe_calls.append(kwargs)
            return (
                iter(
                    [
                        SimpleNamespace(
                            start=0.0,
                            end=1.8,
                            text="Paxos guarantees safety.",
                            no_speech_prob=0.05,
                            words=[
                                SimpleNamespace(word=" Paxos", start=0.05, end=0.5, probability=0.95),
                                SimpleNamespace(word=" guarantees", start=0.5, end=1.1, probability=0.93),
                                SimpleNamespace(word=" safety.", start=1.1, end=1.75, probability=0.96),
                            ],
                        )
                    ]
                ),
                SimpleNamespace(language="en"),
            )

    class FasterWhisperASR:
        def __init__(self) -> None:
            self.backend_choice = "faster-whisper"
            self.sep = ""
            self.original_language = "en"
            self.tokenizer = None
            self.confidence_validation = False
            self.buffer_trimming = "segment"
            self.buffer_trimming_sec = 15.0
            self.model = WhisperModel()

        def transcribe(self, audio: np.ndarray, init_prompt: str = ""):
            return {"len": int(audio.size)}

        def ts_words(self, res):
            return []

        def segments_end_ts(self, res):
            return []

    fw_asr = FasterWhisperASR()
    app.state.transcription_engine = SimpleNamespace(args=cfg, asr=fw_asr)
    assert app.state.pace_turn_refiner is None  # Will be lazily auto-wired by router

    store = app.state.pace_session_store
    store.create_session(
        session_id="pass2-sess",
        students=[
            {"student_id": "s1", "student_name": "Alice"},
            {"student_id": "s2", "student_name": "Bob"},
        ],
        domain_terms=["Paxos"],
        language="en",
    )
    alice_sig = _make_voiced_signal(3.5, f0_hz=125.0, formants_hz=(460.0, 1250.0))
    res_a = enroll_student("s1", alice_sig, embedder, vad_fn=lambda a: [(0, a.size)])
    store.update_student_enrollment(
        "pass2-sess", "s1", res_a.centroid, res_a.embeddings_count, res_a.speech_duration_s
    )

    token = issue_gpu_token("ws-pass2-secret", scope="pace:session", session_id="pass2-sess")
    client = TestClient(app)

    turn_pcm = _float_to_s16le(_make_voiced_signal(1.8, f0_hz=125.0, formants_hz=(460.0, 1250.0)))
    with client.websocket_connect(f"/api/v1/pace/sessions/pass2-sess/ws?token={token}") as ws:
        ws.send_json(
            {
                "type": "start_turn",
                "turn_id": "p2-turn",
                "question": "Explain Paxos safety",
                "language": "en",
            }
        )
        ws.send_json(
            {
                "type": "visual_telemetry",
                "t_ms": 600,
                "faces": [
                    {"student_id": "s1", "face_visible": True, "lip_modulation": 2.3, "gaze_forward": True},
                    {"student_id": "s2", "face_visible": True, "lip_modulation": 0.0, "gaze_forward": True},
                ],
            }
        )
        ws.send_bytes(turn_pcm)
        ws.send_json({"type": "end_turn", "turn_id": "p2-turn"})

        final = ws.receive_json()
        while final["type"] == "live_update":
            final = ws.receive_json()

    assert app.state.pace_turn_refiner is not None
    assert final["type"] == "turn_final"
    payload = final["payload"]
    assert payload["pass2_latency_ms"] > 0.0
    assert payload["silent_students"] == ["s2"]
    assert len(payload["utterances"]) == 1
    utt = payload["utterances"][0]
    assert utt["student_id"] == "s1"
    assert utt["text"] == "Paxos guarantees safety."
    assert len(utt["words"]) == 3
    assert payload["student_metrics"]["s1"]["word_count"] == 3
    assert payload["student_metrics"]["s1"]["utterance_count"] == 1
    assert final["signature"] == sign_turn_final(payload, secret="ws-pass2-secret")
    assert len(fw_asr.model.transcribe_calls) == 1
    assert fw_asr.model.transcribe_calls[0]["beam_size"] == 5
    assert fw_asr.model.transcribe_calls[0]["word_timestamps"] is True
