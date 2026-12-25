"""Offline unit tests for Chặng 4 TTS 24kHz PCM streaming proxy."""

from __future__ import annotations

import json

import httpx
import numpy as np
from fastapi.testclient import TestClient

from whisperlivekit.basic_server import create_app
from whisperlivekit.config import WhisperLiveKitConfig
from whisperlivekit.pace.auth import issue_gpu_token
from whisperlivekit.pace.tts_proxy import PcmDownsampler, sanitize_text_for_speech


def test_sanitize_text_for_speech():
    raw = (
        "Xem ảnh ![Biểu đồ](https://example.com/a.png) rồi chạy "
        "```python\nprint(1)\n``` "
        "và kiểm tra hàm `OrderFlow` tại https://pace.local/docs nhé () []."
    )
    cleaned = sanitize_text_for_speech(raw)
    assert "http" not in cleaned
    assert "print(1)" not in cleaned
    assert "Biểu đồ" not in cleaned
    assert "OrderFlow" in cleaned
    assert "()" not in cleaned and "[]" not in cleaned
    assert sanitize_text_for_speech("https://only-url.example/test") == ""


def test_pcm_downsampler_48k_to_24k_with_odd_byte_splits():
    # 6 samples at 48kHz -> 3 samples at 24kHz
    src = np.array([1000, 3000, -32768, -32768, 32767, 32767], dtype="<i2")
    raw = src.tobytes()

    ds = PcmDownsampler(factor=2)
    # Feed 1 byte at a time to verify partial-frame carry-over
    out_parts = [ds.feed(raw[i : i + 1]) for i in range(len(raw))]
    out = np.frombuffer(b"".join(out_parts), dtype="<i2")
    assert out.tolist() == [2000, -32768, 32767]

    # factor=1 must still align on 2-byte Int16 sample boundaries
    ds1 = PcmDownsampler(factor=1)
    assert ds1.feed(raw[:3]) == raw[:2]
    assert ds1.feed(raw[3:6]) == raw[2:6]


def test_tts_stream_endpoint_auth_errors_and_pcm_streaming():
    captured_requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/audio/speech":
            body = json.loads(request.content.decode("utf-8"))
            captured_requests.append({"body": body, "auth": request.headers.get("authorization")})
            if body["input"] == "trigger-500":
                return httpx.Response(500, text="boom")
            if body["input"] == "trigger-connect-error":
                raise httpx.ConnectError("refused", request=request)
            samples = np.array([100, 300, 500, 700, 900, 1100], dtype="<i2").tobytes()
            return httpx.Response(200, content=samples)
        return httpx.Response(404)

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cfg = WhisperLiveKitConfig(
        pace=True,
        pace_shared_secret="tts-hmac-secret",
        pace_tts_url="http://vieneu-tts.internal:8002",
        pace_tts_api_key="upstream-key",
        cors_origins="https://pace-fe.example",
    )
    app = create_app(cfg)
    app.state.pace_tts_http_client = mock_client

    client = TestClient(app)
    token = issue_gpu_token("tts-hmac-secret", scope="pace:tts")

    # 1. Missing token -> 401
    r_unauth = client.post("/api/v1/tts/stream", json={"text": "Xin chào"})
    assert r_unauth.status_code == 401

    # 2. Text empty after sanitization -> 400
    r_empty = client.post(
        "/api/v1/tts/stream",
        headers={"Authorization": f"Bearer {token}"},
        json={"text": "https://only-url.example"},
    )
    assert r_empty.status_code == 400

    # 3. Upstream 500 -> 503
    r_500 = client.post(
        "/api/v1/tts/stream",
        headers={"Authorization": f"Bearer {token}"},
        json={"text": "trigger-500"},
    )
    assert r_500.status_code == 503

    # 4. Upstream network error -> 503
    r_conn = client.post(
        "/api/v1/tts/stream",
        headers={"Authorization": f"Bearer {token}"},
        json={"text": "trigger-connect-error"},
    )
    assert r_conn.status_code == 503

    # 5. Happy path streaming 48k -> 24k PCM + headers + CORS expose
    r_ok = client.post(
        "/api/v1/tts/stream",
        headers={
            "Authorization": f"Bearer {token}",
            "Origin": "https://pace-fe.example",
        },
        json={"text": "Xin chào `OrderFlow` https://ignore.me", "voice": "Ngọc Huyền"},
    )
    assert r_ok.status_code == 200
    assert r_ok.headers["x-audio-format"] == "pcm_s16le;rate=24000;channels=1"
    assert r_ok.headers["x-accel-buffering"] == "no"
    assert "X-Audio-Format" in r_ok.headers.get("access-control-expose-headers", "")
    pcm = np.frombuffer(r_ok.content, dtype="<i2")
    assert pcm.tolist() == [200, 600, 1000]
    assert captured_requests[-1]["body"]["input"] == "Xin chào OrderFlow"
    assert captured_requests[-1]["body"]["voice"] == "Ngọc Huyền"
    assert captured_requests[-1]["auth"] == "Bearer upstream-key"


def test_tts_stream_missing_upstream_url_returns_503():
    cfg = WhisperLiveKitConfig(pace=True, pace_dev_no_auth=True, pace_tts_url=None)
    app = create_app(cfg)
    client = TestClient(app)
    res = client.post("/api/v1/tts/stream", json={"text": "Xin chào"})
    assert res.status_code == 503
    assert "not configured" in res.json()["detail"].lower()
