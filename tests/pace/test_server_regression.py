"""Non-regression tests ensuring CORS expose_headers and all original WLK routes stay intact."""

from __future__ import annotations

import importlib
import sys
from types import SimpleNamespace

from fastapi.testclient import TestClient

from whisperlivekit.config import WhisperLiveKitConfig


def test_cors_exposes_x_audio_format_and_pace_disabled_by_default(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["whisperlivekit-server"])
    server = importlib.reload(importlib.import_module("whisperlivekit.basic_server"))
    monkeypatch.setattr(
        server,
        "TranscriptionEngine",
        lambda **kwargs: SimpleNamespace(args=kwargs["config"], config=kwargs["config"], asr=None),
    )

    app = server.create_app(
        WhisperLiveKitConfig(
            pace=False,
            cors_origins="https://pace-fe.example",
            transcription=False,
            vac=False,
        )
    )
    with TestClient(app, raise_server_exceptions=True) as client:
        # CORS preflight + actual GET expose X-Audio-Format
        preflight = client.options(
            "/health",
            headers={
                "Origin": "https://pace-fe.example",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers["access-control-allow-origin"] == "https://pace-fe.example"

        health = client.get("/health", headers={"Origin": "https://pace-fe.example"})
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert "x-audio-format" in health.headers.get("access-control-expose-headers", "").lower()

        # PACE routes must not be mounted when pace=False
        assert client.post("/api/v1/pace/sessions", json={"students": []}).status_code == 404
        assert client.get("/v1/models").status_code == 200
        assert client.get("/").status_code == 200


def test_pace_enabled_lifespan_off_preserves_original_routes(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["whisperlivekit-server"])
    server = importlib.reload(importlib.import_module("whisperlivekit.basic_server"))

    cfg = WhisperLiveKitConfig(
        pace=True,
        pace_dev_no_auth=True,
        cors_origins="*",
        transcription=False,
        vac=False,
    )
    app = server.create_app(cfg)
    app.state.transcription_engine = SimpleNamespace(args=cfg, config=cfg, asr=None)

    # lifespan="off" (no with-context startup) must work for both PACE and original WLK routes
    client = TestClient(app, raise_server_exceptions=True)

    # 1. Original HTTP routes
    assert client.get("/health").status_code == 200
    assert client.get("/v1/models").status_code == 200
    assert client.get("/").status_code == 200
    openai_resp = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("audio.wav", b"not-used")},
        data={"response_format": "invalid-format"},
    )
    assert openai_resp.status_code == 400
    assert "Unsupported response_format" in openai_resp.json()["detail"]

    # 2. Original WebSocket routes (/asr and /v1/listen)
    class _DummyAudioProcessor:
        def __init__(self, **kwargs):
            self.is_pcm_input = False

        async def create_tasks(self):
            async def _gen():
                if False:
                    yield None

            return _gen()

        async def process_audio(self, chunk):
            return None

        async def cleanup(self):
            return None

    monkeypatch.setattr(server, "AudioProcessor", _DummyAudioProcessor)
    with client.websocket_connect("/asr") as ws:
        config_msg = ws.receive_json()
        assert config_msg["type"] == "config"
        ready = ws.receive_json()
        assert ready == {"type": "ready_to_stop"}

    with client.websocket_connect("/v1/listen") as ws_dg:
        ws_dg.send_json({"type": "CloseStream"})

    # 3. PACE REST route works with lifespan="off"
    pace_resp = client.post(
        "/api/v1/pace/sessions",
        json={"session_id": "reg-1", "students": [{"student_id": "s1", "student_name": "Alice"}]},
    )
    assert pace_resp.status_code == 201
    assert pace_resp.json()["session_id"] == "reg-1"
