"""Streaming TTS proxy forwarding to VieNeu-TTS / OpenAI-compatible ``/v1/audio/speech``."""

from __future__ import annotations

import logging
import os
import re
from typing import Optional

import httpx
import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from whisperlivekit.pace.router import _get_config, _verify_http_auth
from whisperlivekit.pace.schemas import TtsStreamRequest

logger = logging.getLogger(__name__)

_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)?")
_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_RAW_URL_RE = re.compile(r"https?://\S+")
_EMPTY_BRACKETS_RE = re.compile(r"\(\s*\)|\[\s*\]")
_MULTI_SPACE_RE = re.compile(r"\s{2,}")

tts_router = APIRouter(prefix="/api/v1/tts", tags=["pace-tts"])


def sanitize_text_for_speech(text: str) -> str:
    """Strip markdown images, fenced code blocks, and raw URLs before TTS synthesis."""
    if not text:
        return ""
    cleaned = _MD_IMAGE_RE.sub("", text)
    cleaned = _FENCED_CODE_RE.sub("", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _RAW_URL_RE.sub("", cleaned)
    cleaned = _EMPTY_BRACKETS_RE.sub("", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    return cleaned


class PcmDownsampler:
    """Integer-factor mono Int16 little-endian PCM downsampler with partial-frame carry-over."""

    def __init__(self, factor: int) -> None:
        self._factor = max(1, int(factor))
        self._frame_bytes = self._factor * 2  # 2 bytes per s16le sample
        self._pending = b""

    @property
    def factor(self) -> int:
        return self._factor

    def feed(self, chunk: bytes) -> bytes:
        if not chunk:
            return b""
        data = self._pending + chunk
        usable = len(data) - (len(data) % self._frame_bytes)
        self._pending = data[usable:]
        if not usable:
            return b""
        if self._factor == 1:
            return data[:usable]
        samples = np.frombuffer(data[:usable], dtype="<i2").astype(np.float64)
        averaged = samples.reshape(-1, self._factor).mean(axis=1)
        clipped = np.clip(np.rint(averaged), -32768.0, 32767.0)
        return clipped.astype("<i2").tobytes()


def _resolve_tts_url(cfg_url: Optional[str]) -> Optional[str]:
    for candidate in (cfg_url, os.environ.get("PACE_TTS_URL")):
        if candidate and str(candidate).strip():
            return str(candidate).strip().rstrip("/")
    return None


def _resolve_tts_api_key(cfg_key: Optional[str]) -> Optional[str]:
    for candidate in (cfg_key, os.environ.get("PACE_TTS_API_KEY")):
        if candidate and str(candidate).strip():
            return str(candidate).strip()
    return None


def _get_tts_http_client(request: Request) -> httpx.AsyncClient:
    state = getattr(getattr(request, "app", None), "state", None)
    client = getattr(state, "pace_tts_http_client", None) if state is not None else None
    if isinstance(client, httpx.AsyncClient):
        return client
    client = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0))
    if state is not None:
        state.pace_tts_http_client = client
    return client


@tts_router.post("/stream")
async def tts_stream(body: TtsStreamRequest, request: Request) -> StreamingResponse:
    """Proxy speech synthesis and stream 24 kHz mono s16le PCM to PACE-FE."""
    cfg = _get_config(request)
    _verify_http_auth(
        request,
        cfg,
        required_scopes=("pace:tts", "pace:session"),
    )

    clean_text = sanitize_text_for_speech(body.text)
    if not clean_text:
        raise HTTPException(status_code=400, detail="Text is empty after sanitization.")

    base_url = _resolve_tts_url(cfg.pace_tts_url)
    if base_url is None:
        raise HTTPException(
            status_code=503,
            detail="TTS sidecar URL is not configured (set --pace-tts-url or PACE_TTS_URL).",
        )

    headers = {"Content-Type": "application/json"}
    api_key = _resolve_tts_api_key(cfg.pace_tts_api_key)
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": body.model or cfg.pace_tts_model,
        "input": clean_text,
        "voice": body.voice,
        "response_format": "pcm",
    }
    if body.speed is not None:
        payload["speed"] = body.speed

    client = _get_tts_http_client(request)
    upstream_req = client.build_request(
        "POST",
        f"{base_url}/v1/audio/speech",
        headers=headers,
        json=payload,
    )

    try:
        upstream_res = await client.send(upstream_req, stream=True)
    except httpx.HTTPError as exc:
        logger.warning("TTS upstream request failed: %s", exc)
        raise HTTPException(status_code=503, detail=f"TTS upstream unavailable: {exc}") from exc

    if upstream_res.status_code >= 400:
        status_code = upstream_res.status_code
        await upstream_res.aread()
        await upstream_res.aclose()
        logger.warning("TTS upstream returned HTTP %s", status_code)
        raise HTTPException(
            status_code=503,
            detail=f"TTS upstream returned error status {status_code}.",
        )

    factor = max(1, cfg.pace_tts_source_sample_rate // cfg.pace_tts_output_sample_rate)
    out_rate = cfg.pace_tts_source_sample_rate // factor
    downsampler = PcmDownsampler(factor)

    async def audio_generator():
        try:
            async for chunk in upstream_res.aiter_bytes():
                pcm = downsampler.feed(chunk)
                if pcm:
                    yield pcm
        finally:
            await upstream_res.aclose()

    return StreamingResponse(
        audio_generator(),
        media_type="application/octet-stream",
        headers={
            "X-Audio-Format": f"pcm_s16le;rate={out_rate};channels=1",
            "X-Accel-Buffering": "no",
        },
    )
