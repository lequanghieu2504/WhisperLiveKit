"""Offline FastAPI REST tests for PACE sessions, auth, and student enrollment."""

from __future__ import annotations

import io
import math
import time
from pathlib import Path

import av
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from whisperlivekit.basic_server import create_app
from whisperlivekit.config import WhisperLiveKitConfig
from whisperlivekit.pace.auth import issue_gpu_token
from whisperlivekit.pace.voiceprint import SAMPLE_RATE, FakeSpeakerEmbedder

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "sortformer_2spk"


def _load_real_speech_fixture(filename: str, repeat: int = 2) -> np.ndarray:
    audio, sr = sf.read(FIXTURE_DIR / filename, dtype="float32")
    assert sr == SAMPLE_RATE
    return np.tile(np.asarray(audio, dtype=np.float32), repeat)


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


def _wav_bytes(audio: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _ogg_opus_bytes(audio: np.ndarray, sr: int = 48000) -> bytes:
    # Encode valid OGG/Opus container via PyAV to test container decoding + resampling
    if sr != SAMPLE_RATE:
        t_in = np.linspace(0.0, 1.0, audio.size, endpoint=False)
        t_out = np.linspace(0.0, 1.0, int(round(audio.size * sr / SAMPLE_RATE)), endpoint=False)
        audio = np.interp(t_out, t_in, audio).astype(np.float32)
    pcm_i16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="ogg") as container:
        stream = container.add_stream("libopus", rate=sr)
        stream.layout = "mono"
        frame_size = 960
        for i in range(0, len(pcm_i16), frame_size):
            chunk = pcm_i16[i : i + frame_size]
            if chunk.size < frame_size:
                chunk = np.pad(chunk, (0, frame_size - chunk.size))
            frame = av.AudioFrame.from_ndarray(chunk[None, :], format="s16", layout="mono")
            frame.sample_rate = sr
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode(None):
            container.mux(pkt)
    return buf.getvalue()


def _make_pace_client(
    *,
    secret: str | None = "test-pace-secret",
    dev_no_auth: bool = False,
) -> tuple[TestClient, object]:
    cfg = WhisperLiveKitConfig(
        pace=True,
        pace_shared_secret=secret,
        pace_dev_no_auth=dev_no_auth,
        transcription=False,
        vac=False,
    )
    app = create_app(cfg)
    app.state.pace_embedder = FakeSpeakerEmbedder(dim=256, seed=21)
    return TestClient(app), app


def test_rest_session_crud_and_epoch_timestamps():
    client, _ = _make_pace_client(secret="secret-crud")
    token = issue_gpu_token("secret-crud", scope="pace:session", fmt="jwt")
    headers = {"Authorization": f"Bearer {token}"}

    before = time.time()
    create_resp = client.post(
        "/api/v1/pace/sessions",
        headers=headers,
        json={
            "session_id": "defense-1",
            "students": [
                {"student_id": "s1", "student_name": "Alice"},
                {"student_id": "s2", "student_name": "Bob"},
            ],
            "domain_terms": ["gRPC", "Kubernetes"],
            "language": "en",
            "ttl_seconds": 1200,
        },
    )
    after = time.time()
    assert create_resp.status_code == 201
    data = create_resp.json()
    assert data["session_id"] == "defense-1"
    assert data["ttl_seconds"] == 1200
    assert data["domain_terms"] == ["gRPC", "Kubernetes"]
    assert len(data["students"]) == 2
    assert before - 2.0 <= data["created_at"] <= after + 2.0
    assert data["expires_at"] - data["created_at"] == 1200.0

    # Duplicate session -> 409
    dup_resp = client.post(
        "/api/v1/pace/sessions",
        headers=headers,
        json={"session_id": "defense-1", "students": []},
    )
    assert dup_resp.status_code == 409

    # Duplicate student -> 400; empty session_id -> 400; bool ttl -> 422
    assert (
        client.post(
            "/api/v1/pace/sessions",
            headers=headers,
            json={
                "students": [
                    {"student_id": "s1", "student_name": "A"},
                    {"student_id": "s1", "student_name": "B"},
                ]
            },
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/v1/pace/sessions",
            headers=headers,
            json={"session_id": "   ", "students": []},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/v1/pace/sessions",
            headers=headers,
            json={"ttl_seconds": True, "students": []},
        ).status_code
        == 422
    )

    # GET existing & missing
    get_resp = client.get("/api/v1/pace/sessions/defense-1", headers=headers)
    assert get_resp.status_code == 200
    assert get_resp.json()["session_id"] == "defense-1"
    assert client.get("/api/v1/pace/sessions/missing", headers=headers).status_code == 404

    # DELETE existing & duplicate DELETE
    del_resp = client.delete("/api/v1/pace/sessions/defense-1", headers=headers)
    assert del_resp.status_code == 200
    assert del_resp.json() == {"status": "deleted", "session_id": "defense-1"}
    assert client.delete("/api/v1/pace/sessions/defense-1", headers=headers).status_code == 404
    assert client.get("/api/v1/pace/sessions/defense-1", headers=headers).status_code == 404


def test_rest_auth_enforcement_and_dev_no_auth():
    client, _ = _make_pace_client(secret="secret-auth")

    # Missing token -> 401
    assert client.post("/api/v1/pace/sessions", json={"session_id": "s-auth"}).status_code == 401

    # Expired token -> 401
    expired = issue_gpu_token("secret-auth", scope="pace:session", ttl_seconds=-10)
    assert (
        client.post(
            "/api/v1/pace/sessions",
            headers={"Authorization": f"Bearer {expired}"},
            json={"session_id": "s-auth"},
        ).status_code
        == 401
    )

    # Wrong scope -> 401
    wrong_scope = issue_gpu_token("secret-auth", scope="pace:other")
    assert (
        client.post(
            "/api/v1/pace/sessions",
            headers={"Authorization": f"Bearer {wrong_scope}"},
            json={"session_id": "s-auth"},
        ).status_code
        == 401
    )

    # Session-scoped token mismatch -> 401
    scoped_other = issue_gpu_token("secret-auth", scope="pace:session", session_id="other-sess", fmt="compact")
    assert (
        client.post(
            "/api/v1/pace/sessions",
            headers={"Authorization": f"Bearer {scoped_other}"},
            json={"session_id": "s-auth"},
        ).status_code
        == 401
    )

    # Session-bound token MUST NOT create an unbound (session_id=None) session -> 401
    bound_token = issue_gpu_token("secret-auth", scope="pace:session", session_id="bound-1", fmt="jwt")
    unbound_resp = client.post(
        "/api/v1/pace/sessions",
        headers={"Authorization": f"Bearer {bound_token}"},
        json={"session_id": None, "students": []},
    )
    assert unbound_resp.status_code == 401
    assert "bound" in unbound_resp.json()["detail"].lower()

    # Whitespace-only session_id -> 400 (even with session-bound or unbound token)
    assert (
        client.post(
            "/api/v1/pace/sessions",
            headers={"Authorization": f"Bearer {bound_token}"},
            json={"session_id": "   ", "students": []},
        ).status_code
        == 400
    )

    # Padded matching session_id -> normalized/stripped and allowed (201)
    padded_ok = client.post(
        "/api/v1/pace/sessions",
        headers={"Authorization": f"Bearer {bound_token}"},
        json={"session_id": "  bound-1  ", "students": []},
    )
    assert padded_ok.status_code == 201
    assert padded_ok.json()["session_id"] == "bound-1"

    # Valid compact 2-part token with matching session_id -> 201
    valid_compact = issue_gpu_token("secret-auth", scope="pace:session", session_id="s-auth", fmt="compact")
    assert (
        client.post(
            "/api/v1/pace/sessions",
            headers={"Authorization": f"Bearer {valid_compact}"},
            json={"session_id": "s-auth", "students": [{"student_id": "st1", "student_name": "A"}]},
        ).status_code
        == 201
    )

    # pace:enroll scope allowed on /enroll, rejected on GET session
    enroll_only = issue_gpu_token("secret-auth", scope="pace:enroll", session_id="s-auth")
    assert (
        client.get(
            "/api/v1/pace/sessions/s-auth",
            headers={"Authorization": f"Bearer {enroll_only}"},
        ).status_code
        == 401
    )
    wav = _wav_bytes(_load_real_speech_fixture("6930-75918-0000.flac", repeat=2))
    enroll_resp = client.post(
        "/api/v1/pace/sessions/s-auth/enroll",
        headers={"Authorization": f"Bearer {enroll_only}"},
        data={"student_id": "st1"},
        files={"file": ("voice.wav", wav, "audio/wav")},
    )
    assert enroll_resp.status_code == 200

    # dev_no_auth=True bypasses missing token when secret is None, still validates invalid token when secret is set
    dev_client, _ = _make_pace_client(secret=None, dev_no_auth=True)
    assert dev_client.post("/api/v1/pace/sessions", json={"session_id": "dev-1"}).status_code == 201
    assert dev_client.get("/api/v1/pace/sessions/dev-1").status_code == 200

    dev_with_secret, _ = _make_pace_client(secret="configured", dev_no_auth=True)
    assert dev_with_secret.post("/api/v1/pace/sessions", json={"session_id": "dev-2"}).status_code == 201
    assert (
        dev_with_secret.post(
            "/api/v1/pace/sessions",
            headers={"Authorization": "Bearer bogus.token"},
            json={"session_id": "dev-3"},
        ).status_code
        == 401
    )


def test_rest_enroll_multipart_raw_formats_similar_pairs_and_errors(monkeypatch):
    client, _ = _make_pace_client(secret="secret-enroll")
    token = issue_gpu_token("secret-enroll", scope="pace:session")
    headers = {"Authorization": f"Bearer {token}"}

    assert (
        client.post(
            "/api/v1/pace/sessions",
            headers=headers,
            json={
                "session_id": "s-enr",
                "students": [
                    {"student_id": "s1", "student_name": "Alice"},
                    {"student_id": "s2", "student_name": "Twin"},
                    {"student_id": "s3", "student_name": "Charlie"},
                ],
            },
        ).status_code
        == 201
    )

    alice_sig = _load_real_speech_fixture("6930-75918-0000.flac", repeat=2)
    charlie_sig = _load_real_speech_fixture("7902-96591-0000.flac", repeat=3)

    # 1. Multipart WAV upload for Alice
    r1 = client.post(
        "/api/v1/pace/sessions/s-enr/enroll",
        headers=headers,
        data={"student_id": "s1"},
        files={"file": ("alice.wav", _wav_bytes(alice_sig), "audio/wav")},
    )
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["enrolled"] is True
    assert body1["embeddings_count"] >= 2
    assert body1["speech_duration_s"] >= 3.0
    assert body1["similar_pairs"] == []

    # 2. Raw PCM s16le body for Twin (very close voice -> triggers similar_pairs > 0.72)
    twin_pcm = (np.clip(alice_sig, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    r2 = client.post(
        "/api/v1/pace/sessions/s-enr/enroll?student_id=s2&format=pcm",
        headers={**headers, "Content-Type": "audio/pcm"},
        content=twin_pcm,
    )
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["enrolled"] is True
    assert len(body2["similar_pairs"]) == 1
    assert body2["similar_pairs"][0]["student_id_a"] == "s2"
    assert body2["similar_pairs"][0]["student_id_b"] == "s1"
    assert body2["similar_pairs"][0]["similarity"] > 0.72

    # 3. Real OGG/Opus 48kHz container raw body for Charlie
    ogg_bytes = _ogg_opus_bytes(charlie_sig, sr=48000)
    r3 = client.post(
        "/api/v1/pace/sessions/s-enr/enroll?student_id=s3",
        headers={**headers, "Content-Type": "audio/ogg"},
        content=ogg_bytes,
    )
    assert r3.status_code == 200
    assert r3.json()["enrolled"] is True

    # Verify GET session reflects enrollment status
    sess_body = client.get("/api/v1/pace/sessions/s-enr", headers=headers).json()
    assert all(st["enrolled"] is True for st in sess_body["students"])

    # Error paths: missing student/session -> 404
    assert (
        client.post(
            "/api/v1/pace/sessions/s-enr/enroll?student_id=nobody",
            headers={**headers, "Content-Type": "audio/wav"},
            content=_wav_bytes(alice_sig),
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/api/v1/pace/sessions/no-sess/enroll?student_id=s1",
            headers={**headers, "Content-Type": "audio/wav"},
            content=_wav_bytes(alice_sig),
        ).status_code
        == 404
    )

    # Empty body -> 400
    assert (
        client.post(
            "/api/v1/pace/sessions/s-enr/enroll?student_id=s1",
            headers={**headers, "Content-Type": "audio/wav"},
            content=b"",
        ).status_code
        == 400
    )

    # Corrupt RIFF header -> 400 (ValueError from decode_audio_to_16k_mono)
    assert (
        client.post(
            "/api/v1/pace/sessions/s-enr/enroll?student_id=s1",
            headers={**headers, "Content-Type": "audio/wav"},
            content=b"RIFFcorrupted-wav-payload",
        ).status_code
        == 400
    )

    # Too short (< 3s) -> 400 (EnrollmentError)
    short_wav = _wav_bytes(_make_voiced_signal(1.0))
    assert (
        client.post(
            "/api/v1/pace/sessions/s-enr/enroll?student_id=s1",
            headers={**headers, "Content-Type": "audio/wav"},
            content=short_wav,
        ).status_code
        == 400
    )

    # Upload limit -> 413
    import whisperlivekit.pace.router as pace_router_mod

    monkeypatch.setattr(pace_router_mod, "MAX_ENROLL_UPLOAD_BYTES", 1024)
    assert (
        client.post(
            "/api/v1/pace/sessions/s-enr/enroll?student_id=s1",
            headers={**headers, "Content-Type": "audio/wav"},
            content=_wav_bytes(alice_sig),
        ).status_code
        == 413
    )
