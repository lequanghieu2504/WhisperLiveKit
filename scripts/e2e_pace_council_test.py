"""Production-grade End-to-End (E2E) verification harness for PACE wlk-engine.

Exercises the complete real-time PACE contract against ANY live ``wlk-engine``
instance (Kaggle GPU, Cloudflare tunnel, ``compose.pace.yml``, or staging/prod):

  Stage 1: Health gate (``GET /health``)
  Stage 2: Two-way HMAC-SHA256 auth gate (dual JWT HS256 + compact 2-part hex,
           negative checks for missing/tampered/expired/wrong-scope/WS denial)
  Stage 3: Session CRUD & voiceprint enrollment QC (5 real speakers + bad-clip 400)
  Stage 4: Full 2-Pass defense turn over real WebSocket (100ms s16le PCM + 10fps
           MediaPipe visual telemetry, TTFT, Pass 2 latency, HMAC signature verify,
           TurnFinalMessage schema validation, Chặng 4 fluency metrics check)
  Stage 5: Cancel turn resilience (``cancel_turn`` emits no ``turn_final``/``error``)
  Stage 6: Optional TTS 24kHz PCM streaming proxy (``--check-tts``)
  Stage 7: Session cleanup (``DELETE`` -> 200, subsequent ``GET`` -> 404)

Supports three audio sources:
  - ``librispeech`` (default): streams 5 distinct real human speakers from
    ``openslr/librispeech_asr`` (validation split) with strict enrollment/test
    separation, builds a realistic multi-event council timeline, and can export
    a reusable manifest via ``--export-manifest-dir`` for ``benchmark_pace_council.py``.
  - ``manifest``: loads a real Vietnamese/English council recording manifest
    matching ``scripts/benchmark_pace_council.py``.
  - ``synthetic``: deterministic offline harmonic tones (smoke-test only).

Examples:
    python scripts/e2e_pace_council_test.py --base-url http://127.0.0.1:8000 --secret "$PACE_GPU_SHARED_SECRET"
    python scripts/e2e_pace_council_test.py --base-url https://xxx.trycloudflare.com \\
        --secret "$PACE_GPU_SHARED_SECRET" --export-manifest-dir /kaggle/working/real_council
    python scripts/e2e_pace_council_test.py --manifest data/council.json --check-tts --max-pass2-ms 8000
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import hmac
import io
import json
import math
import os
import sys
import time
import urllib.parse
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

import httpx
import numpy as np
import soundfile as sf

# Optional: allow importing repo helpers when run from inside WhisperLiveKit.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

SAMPLE_RATE = 16000
CHUNK_DURATION_S = 0.1  # 100ms PCM frame -> 1600 samples -> 3200 bytes s16le mono
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_DURATION_S)
TELEMETRY_FPS = 10
TELEMETRY_STEP_MS = int(round(1000.0 / TELEMETRY_FPS))

EXPECTED_FLUENCY_KEYS = (
    "wpm",
    "articulation_wpm",
    "share_ratio",
    "pause_count",
    "energy_db_mean",
    "eye_contact_ratio",
    "lip_engagement",
)

# ---------------------------------------------------------------------------
# Self-contained HMAC-SHA256 helpers (reuse whisperlivekit.pace.auth if present)
# ---------------------------------------------------------------------------


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _fallback_canonical_json(payload: Any) -> str:
    if hasattr(payload, "model_dump"):
        payload = payload.model_dump(mode="json")
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _fallback_sign_turn_final(
    payload: Any,
    secret: Optional[str] = None,
    dev_no_auth: bool = False,
) -> str:
    resolved = secret or os.environ.get("PACE_GPU_SHARED_SECRET")
    if not resolved:
        if dev_no_auth:
            return "dev-no-auth"
        raise RuntimeError("Shared secret is required to sign/verify turn_final.")
    msg = _fallback_canonical_json(payload).encode("utf-8")
    return hmac.new(resolved.encode("utf-8"), msg, hashlib.sha256).hexdigest()


def _fallback_issue_gpu_token(
    secret: str,
    scope: str | list[str] = "*",
    exp: Optional[int] = None,
    ttl_seconds: int = 300,
    session_id: Optional[str] = None,
    sub: Optional[str] = None,
    extra: Optional[dict[str, Any]] = None,
    fmt: Literal["compact", "jwt"] = "compact",
    sig_encoding: Literal["hex", "base64url"] = "hex",
    now: Optional[float] = None,
) -> str:
    current = time.time() if now is None else float(now)
    claims: dict[str, Any] = dict(extra or {})
    claims["exp"] = int(current + ttl_seconds) if exp is None else int(exp)
    claims["scope"] = scope
    if session_id is not None:
        claims["session_id"] = session_id
    if sub is not None:
        claims["sub"] = sub

    payload_b64 = _b64url_encode(
        json.dumps(claims, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    )
    if fmt == "jwt":
        header_b64 = _b64url_encode(
            json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8")
        )
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        digest = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
        return f"{header_b64}.{payload_b64}.{_b64url_encode(digest)}"

    signing_input = payload_b64.encode("ascii")
    digest = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    sig = digest.hex() if sig_encoding == "hex" else _b64url_encode(digest)
    return f"{payload_b64}.{sig}"


try:
    from whisperlivekit.pace.auth import (  # type: ignore[no-redef]
        canonical_json,
        issue_gpu_token,
        sign_turn_final,
    )
except Exception:
    canonical_json = _fallback_canonical_json  # type: ignore[assignment]
    issue_gpu_token = _fallback_issue_gpu_token  # type: ignore[assignment]
    sign_turn_final = _fallback_sign_turn_final  # type: ignore[assignment]


try:
    from whisperlivekit.pace.schemas import TurnFinalMessage
except Exception:
    TurnFinalMessage = None  # type: ignore[assignment,misc]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str
    stage: str = ""
    latency_ms: Optional[float] = None


@dataclass
class E2EScenario:
    name: str
    language: str
    audio_16k: np.ndarray
    enrollment_audio: dict[str, np.ndarray]
    student_names: dict[str, str]
    ground_truth: list[dict[str, Any]]
    telemetry: list[dict[str, Any]]
    domain_terms: list[str] = field(default_factory=list)
    question: str = ""
    extra_context: str = ""
    reference_text: str = ""
    expected_silent_student: Optional[str] = None
    camera_off_student: Optional[str] = None
    short_utterance_student: Optional[str] = None


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------


def _float_to_s16le_bytes(audio: np.ndarray) -> bytes:
    clipped = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def _encode_wav_bytes(audio_16k: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.asarray(audio_16k, dtype=np.float32), sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _resample_16k_mono(audio: np.ndarray, sr: int) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if sr == SAMPLE_RATE or arr.size == 0:
        return arr.astype(np.float32, copy=False)
    try:
        from scipy.signal import resample_poly

        gcd = math.gcd(int(sr), SAMPLE_RATE)
        return resample_poly(arr, SAMPLE_RATE // gcd, int(sr) // gcd).astype(np.float32)
    except Exception:
        n_out = max(1, int(round(arr.size * (SAMPLE_RATE / float(sr)))))
        x_old = np.linspace(0.0, 1.0, arr.size, dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
        return np.interp(x_new, x_old, arr).astype(np.float32)


def _normalize_rms(audio: np.ndarray, target_dbfs: float = -20.0) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
    if rms < 1e-6:
        return arr
    target = 10.0 ** (target_dbfs / 20.0)
    return np.clip(arr * (target / rms), -1.0, 1.0).astype(np.float32)


def _make_external_noise(duration_s: float = 1.0, seed: int = 42) -> np.ndarray:
    """Create a clearly non-speech harmonic/noise burst for external noise rejection testing."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    # Mix band-limited-ish hum + gentle pink-like filtered noise
    hum = 0.08 * np.sin(2.0 * math.pi * 620.0 * t) + 0.05 * np.sin(2.0 * math.pi * 1240.0 * t)
    white = rng.normal(0.0, 0.06, size=n).astype(np.float32)
    kernel = np.ones(11, dtype=np.float32) / 11.0
    smooth_noise = np.convolve(white, kernel, mode="same")
    burst = hum + smooth_noise
    fade = min(int(0.05 * SAMPLE_RATE), n // 4)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        burst[:fade] *= ramp
        burst[-fade:] *= ramp[::-1]
    return np.clip(burst, -1.0, 1.0).astype(np.float32)


def _build_telemetry_span(
    start_s: float,
    end_s: float,
    all_sids: Sequence[str],
    *,
    active_lip_sids: Sequence[str] = (),
    camera_off_sids: Sequence[str] = (),
    gaze_sids: Sequence[str] = (),
    lip_energy: float = 0.85,
) -> list[dict[str, Any]]:
    active_set = set(active_lip_sids)
    cam_off_set = set(camera_off_sids)
    gaze_set = set(gaze_sids) if gaze_sids else set(all_sids)
    frames: list[dict[str, Any]] = []
    t_ms = int(round(start_s * 1000.0)) + (TELEMETRY_STEP_MS // 2)
    end_ms = int(round(end_s * 1000.0))
    while t_ms < end_ms:
        faces: list[dict[str, Any]] = []
        for sid in all_sids:
            visible = sid not in cam_off_set
            lip = lip_energy if (visible and sid in active_set) else (0.02 if visible else 0.0)
            gaze = 0.9 if (visible and sid in gaze_set) else 0.0
            faces.append(
                {
                    "student_id": sid,
                    "face_visible": visible,
                    "lip_modulation": lip,
                    "gaze_forward": gaze,
                }
            )
        frames.append({"type": "visual_telemetry", "t_ms": t_ms, "faces": faces})
        t_ms += TELEMETRY_STEP_MS
    return frames


def _assemble_5spk_council(
    name: str,
    language: str,
    enrollment_audio: dict[str, np.ndarray],
    student_names: dict[str, str],
    turn_clips: dict[str, list[tuple[np.ndarray, str]]],
    *,
    domain_terms: list[str],
    question: str,
) -> E2EScenario:
    """Assemble the canonical 5-speaker PACE defense turn with synchronized 10fps telemetry.

    Timeline:
      0.6s initial silence (response_latency_s)
      sv-1: ~2.5s speech + 1.3s long pause + ~2.5s speech (alpha=0.8, fluency metrics)
      0.5s gap
      sv-2: 1.1s short utterance (<1.5s) with lip_modulation=0.85 (visual gating alpha=0.45)
      0.5s gap
      sv-3: ~3.0s speech with camera OFF (audio-only fallback alpha=1.0, eye_contact_ratio=None)
      0.5s gap
      overlap: sv-1 + sv-4 mixed ~1.6s with both mouths moving
      0.4s gap
      external_noise: 1.0s non-speech burst with 0/5 mouths moving
      sv-5: completely silent entire turn (silent_students)
    """
    all_sids = list(enrollment_audio.keys())
    chunks: list[np.ndarray] = []
    ground_truth: list[dict[str, Any]] = []
    telemetry: list[dict[str, Any]] = []
    ref_parts: list[str] = []
    cursor_s = 0.0

    def _add_silence(dur_s: float, active_sids: Sequence[str] = (), cam_off: Sequence[str] = ()) -> None:
        nonlocal cursor_s
        n = int(round(dur_s * SAMPLE_RATE))
        chunks.append(np.zeros(n, dtype=np.float32))
        telemetry.extend(
            _build_telemetry_span(
                cursor_s,
                cursor_s + dur_s,
                all_sids,
                active_lip_sids=active_sids,
                camera_off_sids=cam_off,
            )
        )
        cursor_s += n / float(SAMPLE_RATE)

    def _add_segment(
        audio: np.ndarray,
        speaker_id: str,
        category: str,
        *,
        active_lips: Sequence[str] = (),
        cam_off: Sequence[str] = (),
        overlap_speakers: Optional[list[str]] = None,
        text: str = "",
        lip_energy: float = 0.85,
    ) -> None:
        nonlocal cursor_s
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        start_s = cursor_s
        dur_s = arr.size / float(SAMPLE_RATE)
        end_s = start_s + dur_s
        chunks.append(arr)
        ground_truth.append(
            {
                "start": round(start_s, 3),
                "end": round(end_s, 3),
                "speaker_id": speaker_id,
                "overlap_speakers": list(overlap_speakers or []),
                "category": category,
            }
        )
        telemetry.extend(
            _build_telemetry_span(
                start_s,
                end_s,
                all_sids,
                active_lip_sids=active_lips,
                camera_off_sids=cam_off,
                lip_energy=lip_energy,
            )
        )
        if text:
            ref_parts.append(text.strip())
        cursor_s = end_s

    def _take_clip(sid: str, idx: int, max_s: Optional[float] = None, min_s: float = 0.5) -> tuple[np.ndarray, str]:
        clips = turn_clips[sid]
        audio, txt = clips[min(idx, len(clips) - 1)]
        audio = _normalize_rms(audio, -20.0)
        if max_s is not None and audio.size > int(max_s * SAMPLE_RATE):
            audio = audio[: int(max_s * SAMPLE_RATE)]
        if audio.size < int(min_s * SAMPLE_RATE):
            pad = np.zeros(int(min_s * SAMPLE_RATE) - audio.size, dtype=np.float32)
            audio = np.concatenate([audio, pad])
        return audio, txt

    # 1. Initial thinking silence (0.6s -> response_latency_s)
    _add_silence(0.6)

    # 2. sv-1: long utterance split by a 1.3s intra-speaker pause (Chặng 4 long_pause_count)
    sv1_a, sv1_a_txt = _take_clip("sv-1", 0, max_s=3.2)
    sv1_b, sv1_b_txt = _take_clip("sv-1", 1, max_s=3.2)
    if sv1_a.size > int(5.0 * SAMPLE_RATE):
        mid = sv1_a.size // 2
        part1, part2 = sv1_a[:mid], sv1_a[mid:]
        ref1, ref2 = sv1_a_txt, ""
    else:
        part1, part2 = sv1_a, sv1_b
        ref1, ref2 = sv1_a_txt, sv1_b_txt
    _add_segment(part1, "sv-1", "normal", active_lips=["sv-1"], text=ref1)
    _add_silence(1.3, active_sids=[])
    _add_segment(part2, "sv-1", "normal", active_lips=["sv-1"], text=ref2)

    _add_silence(0.5)

    # 3. sv-2: short utterance (< 1.5s) with strong lip modulation (visual gating alpha=0.45)
    sv2_short, sv2_txt = _take_clip("sv-2", 0, max_s=1.1, min_s=1.0)
    _add_segment(sv2_short, "sv-2", "short", active_lips=["sv-2"], text=sv2_txt, lip_energy=0.92)

    _add_silence(0.5)

    # 4. sv-3: normal speech with camera OFF (fallback alpha=1.0, eye_contact_ratio=None)
    sv3_audio, sv3_txt = _take_clip("sv-3", 0, max_s=3.2)
    _add_segment(sv3_audio, "sv-3", "normal", active_lips=[], cam_off=["sv-3"], text=sv3_txt)

    _add_silence(0.5)

    # 5. Overlap: sv-1 + sv-4 mixed (~1.6s) with both faces moving
    ovl_1, _ = _take_clip("sv-1", 1, max_s=1.6, min_s=1.2)
    ovl_4, _ = _take_clip("sv-4", 0, max_s=1.6, min_s=1.2)
    n_ovl = min(ovl_1.size, ovl_4.size, int(1.6 * SAMPLE_RATE))
    mix_ovl = (0.5 * ovl_1[:n_ovl] + 0.5 * ovl_4[:n_ovl]).astype(np.float32)
    _add_segment(
        mix_ovl,
        "overlap",
        "overlap",
        active_lips=["sv-1", "sv-4"],
        overlap_speakers=["sv-1", "sv-4"],
        lip_energy=0.80,
    )

    _add_silence(0.4)

    # 6. External noise burst (0/5 mouths moving -> external_noise_segments)
    _add_segment(_make_external_noise(1.0), "external_noise", "noise", active_lips=[])

    # Trailing short silence
    _add_silence(0.3)

    return E2EScenario(
        name=name,
        language=language,
        audio_16k=np.concatenate(chunks),
        enrollment_audio=enrollment_audio,
        student_names=student_names,
        ground_truth=ground_truth,
        telemetry=telemetry,
        domain_terms=domain_terms,
        question=question,
        extra_context="Real 5-speaker PACE council E2E verification.",
        reference_text=" ".join(p for p in ref_parts if p),
        expected_silent_student="sv-5",
        camera_off_student="sv-3",
        short_utterance_student="sv-2",
    )


# ---------------------------------------------------------------------------
# Scenario loaders
# ---------------------------------------------------------------------------


def _extract_audio_from_hf_item(item: dict[str, Any]) -> tuple[np.ndarray, int]:
    """Handle both classic dicts and torchcodec AudioDecoder objects in datasets."""
    raw = item["audio"]
    if isinstance(raw, dict):
        return np.asarray(raw["array"], dtype=np.float32), int(raw["sampling_rate"])
    if hasattr(raw, "get_all_samples"):
        samples = raw.get_all_samples()
        data = samples.data
        if hasattr(data, "detach"):
            data = data.detach().cpu().numpy()
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] <= 2:
            arr = arr.mean(axis=0)
        return arr, int(samples.sample_rate)
    raise RuntimeError(f"Unsupported Hugging Face audio object type: {type(raw)!r}")


def build_librispeech_5spk_scenario(language: str = "en") -> E2EScenario:
    """Stream 5 distinct real speakers from openslr/librispeech_asr with no enroll/test leakage."""
    from datasets import load_dataset

    print("[audio] Streaming openslr/librispeech_asr (clean/validation) to collect 5 real speakers...")
    ds = load_dataset("openslr/librispeech_asr", "clean", split="validation", streaming=True)

    by_speaker: dict[str, list[tuple[np.ndarray, str]]] = {}
    target_speakers = 5

    for item in ds:
        spk = str(item.get("speaker_id", "unknown"))
        if spk not in by_speaker and len(by_speaker) >= target_speakers:
            continue
        arr, sr = _extract_audio_from_hf_item(item)
        audio_16k = _resample_16k_mono(arr, sr)
        dur_s = audio_16k.size / float(SAMPLE_RATE)
        if dur_s < 1.5:
            continue
        txt = str(item.get("text", "")).strip()
        by_speaker.setdefault(spk, []).append((_normalize_rms(audio_16k, -20.0), txt))

        # Check whether all 5 speakers have enough audio:
        # >= 4.2s reserved for enrollment + >= 2 held-out test clips (>= 1.5s each)
        if len(by_speaker) == target_speakers:
            ready = True
            for clips in by_speaker.values():
                if len(clips) < 3:
                    ready = False
                    break
                enroll_dur = sum(a.size for a, _ in clips[:-2]) / float(SAMPLE_RATE)
                if enroll_dur < 4.2:
                    ready = False
                    break
            if ready:
                break

    if len(by_speaker) < target_speakers:
        raise RuntimeError(f"Only collected {len(by_speaker)}/{target_speakers} speakers from LibriSpeech.")

    speaker_keys = sorted(by_speaker.keys())[:target_speakers]
    names = ["An", "Bình", "Cường", "Dũng", "Em"]
    enrollment_audio: dict[str, np.ndarray] = {}
    student_names: dict[str, str] = {}
    turn_clips: dict[str, list[tuple[np.ndarray, str]]] = {}

    gap = np.zeros(int(0.15 * SAMPLE_RATE), dtype=np.float32)
    for i, spk in enumerate(speaker_keys):
        sid = f"sv-{i + 1}"
        clips = by_speaker[spk]
        enroll_parts = clips[:-2]
        test_parts = clips[-2:]
        joined: list[np.ndarray] = []
        for idx, (a, _) in enumerate(enroll_parts):
            if idx > 0:
                joined.append(gap)
            joined.append(a)
        enr = np.concatenate(joined)
        # Ensure clean length margin above 3.0s VAD QC threshold.
        if enr.size < int(4.5 * SAMPLE_RATE):
            enr = np.concatenate([enr, gap, enr])
        enrollment_audio[sid] = enr.astype(np.float32)
        student_names[sid] = f"{names[i]} (spk-{spk})"
        turn_clips[sid] = test_parts

    print(
        "[audio] Collected 5 real speakers: "
        + ", ".join(
            f"{sid}={enrollment_audio[sid].size / SAMPLE_RATE:.1f}s enroll"
            for sid in enrollment_audio
        )
    )
    return _assemble_5spk_council(
        name="librispeech_5spk_council",
        language=language,
        enrollment_audio=enrollment_audio,
        student_names=student_names,
        turn_clips=turn_clips,
        domain_terms=["WhisperLiveKit", "WeSpeaker", "FastAPI", "PostgreSQL"],
        question="Please summarize the architecture, speaker attribution, and latency trade-offs.",
    )


def _synthesize_harmonic_voice(duration_s: float, f0_hz: float, formants: tuple[float, float]) -> np.ndarray:
    n = int(round(duration_s * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    sig = np.zeros(n, dtype=np.float32)
    for k in range(1, 10):
        freq = k * f0_hz
        gain = 1.0 / (k**0.7)
        for center in formants:
            gain += 0.85 * math.exp(-((freq - center) ** 2) / (2.0 * (220.0**2)))
        sig += gain * np.sin(2.0 * math.pi * freq * t + 0.13 * k)
    sig *= 0.65 + 0.35 * np.sin(2.0 * math.pi * 4.0 * t)
    sig /= max(float(np.max(np.abs(sig))), 1e-6)
    return (sig * 0.25).astype(np.float32)


def build_synthetic_5spk_scenario(language: str = "en") -> E2EScenario:
    """Deterministic offline harmonic fallback (smoke test only)."""
    specs = {
        "sv-1": ("An", 115.0, (420.0, 1150.0)),
        "sv-2": ("Bình", 180.0, (620.0, 1650.0)),
        "sv-3": ("Cường", 240.0, (860.0, 2250.0)),
        "sv-4": ("Dũng", 310.0, (1120.0, 2750.0)),
        "sv-5": ("Em", 150.0, (510.0, 1400.0)),
    }
    enrollment = {
        sid: _synthesize_harmonic_voice(3.8, f0, fm)
        for sid, (_, f0, fm) in specs.items()
    }
    student_names = {sid: name for sid, (name, _, _) in specs.items()}
    turn_clips = {
        sid: [
            (_synthesize_harmonic_voice(2.4, f0, fm), ""),
            (_synthesize_harmonic_voice(2.2, f0, fm), ""),
        ]
        for sid, (_, f0, fm) in specs.items()
    }
    return _assemble_5spk_council(
        name="synthetic_5spk_council",
        language=language,
        enrollment_audio=enrollment,
        student_names=student_names,
        turn_clips=turn_clips,
        domain_terms=["OrderFlow", "IdempotencyKey", "PostgreSQL"],
        question="Nếu cổng thanh toán timeout sau khi trừ tiền thì OrderFlow xử lý thế nào?",
    )


def load_manifest_scenario(manifest_path: Path, default_language: str = "vi") -> E2EScenario:
    """Load a manifest matching ``scripts/benchmark_pace_council.py``."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = manifest_path.parent

    def _read_16k(rel: str) -> np.ndarray:
        audio, sr = sf.read(str(base_dir / rel), dtype="float32")
        return _resample_16k_mono(audio, int(sr))

    enrollment = {sid: _read_16k(rel) for sid, rel in data["enrollment_audio"].items()}
    student_names = dict(data.get("student_names", {sid: sid for sid in enrollment}))
    telemetry: list[dict[str, Any]] = []
    for frame in data.get("telemetry", []):
        telemetry.append(
            {
                "type": "visual_telemetry",
                "t_ms": int(frame["t_ms"]),
                "faces": list(frame.get("faces", [])),
            }
        )
    gt = list(data.get("ground_truth", []))
    active_sids = {
        g.get("speaker_id") for g in gt if g.get("speaker_id") not in ("overlap", "external_noise", None)
    }
    for g in gt:
        if g.get("speaker_id") == "overlap":
            active_sids.update(g.get("overlap_speakers", []))
    silent_candidates = [sid for sid in enrollment if sid not in active_sids]

    return E2EScenario(
        name=str(data.get("name", manifest_path.stem)),
        language=str(data.get("language", default_language)),
        audio_16k=_read_16k(data["audio"]),
        enrollment_audio=enrollment,
        student_names=student_names,
        ground_truth=gt,
        telemetry=telemetry,
        domain_terms=list(data.get("domain_terms", [])),
        question=str(data.get("question", "")),
        extra_context=str(data.get("extra_context", "")),
        reference_text=str(data.get("reference_text", "")),
        expected_silent_student=silent_candidates[0] if len(silent_candidates) == 1 else None,
    )


def export_manifest(scenario: E2EScenario, out_dir: Path) -> Path:
    """Write WAV files + ``council.json`` compatible with ``benchmark_pace_council.py``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    enroll_dir = out_dir / "enroll"
    enroll_dir.mkdir(parents=True, exist_ok=True)

    turn_wav = out_dir / "turn_audio.wav"
    sf.write(str(turn_wav), scenario.audio_16k, SAMPLE_RATE, subtype="PCM_16")

    enroll_map: dict[str, str] = {}
    for sid, audio in scenario.enrollment_audio.items():
        rel = f"enroll/{sid}.wav"
        sf.write(str(out_dir / rel), audio, SAMPLE_RATE, subtype="PCM_16")
        enroll_map[sid] = rel

    manifest = {
        "name": scenario.name,
        "language": scenario.language,
        "audio": "turn_audio.wav",
        "enrollment_audio": enroll_map,
        "student_names": scenario.student_names,
        "ground_truth": scenario.ground_truth,
        "telemetry": [
            {"t_ms": f["t_ms"], "faces": f["faces"]}
            for f in scenario.telemetry
        ],
        "domain_terms": scenario.domain_terms,
        "question": scenario.question,
        "extra_context": scenario.extra_context,
        "reference_text": scenario.reference_text,
    }
    manifest_path = out_dir / "council.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[export] Wrote reusable benchmark manifest -> {manifest_path}")
    return manifest_path


# ---------------------------------------------------------------------------
# URL helpers
# ---------------------------------------------------------------------------


def _http_to_ws_url(base_url: str, path: str, query: Optional[dict[str, str]] = None) -> str:
    parsed = urllib.parse.urlparse(base_url)
    scheme = "wss" if parsed.scheme == "https" else "ws"
    qs = urllib.parse.urlencode(query or {})
    return urllib.parse.urlunparse((scheme, parsed.netloc, path, "", qs, ""))


def _auth_header(token: Optional[str]) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"} if token else {}


# ---------------------------------------------------------------------------
# Core E2E Runner
# ---------------------------------------------------------------------------


async def run_e2e(args: argparse.Namespace) -> dict[str, Any]:
    results: list[CheckResult] = []
    metrics: dict[str, Any] = {
        "base_url": args.base_url,
        "audio_source": args.audio_source,
        "dev_no_auth": bool(args.dev_no_auth),
        "enrollment": {},
        "turn": {},
        "tts": {},
    }

    def record(name: str, passed: bool, detail: str, stage: str, latency_ms: Optional[float] = None) -> None:
        results.append(CheckResult(name=name, passed=passed, detail=detail, stage=stage, latency_ms=latency_ms))
        tag = "PASS" if passed else "FAIL"
        ms_str = f" ({latency_ms:.1f} ms)" if latency_ms is not None else ""
        print(f"[{tag}] [{stage}] {name}: {detail}{ms_str}")

    # 1. Load scenario before opening network connections
    if args.audio_source == "manifest":
        if not args.manifest:
            raise ValueError("--manifest is required when --audio-source manifest")
        scenario = load_manifest_scenario(args.manifest, default_language=args.language or "vi")
    elif args.audio_source == "synthetic":
        scenario = build_synthetic_5spk_scenario(language=args.language or "en")
    else:
        scenario = build_librispeech_5spk_scenario(language=args.language or "en")

    if args.language:
        scenario.language = args.language

    if args.export_manifest_dir is not None:
        export_manifest(scenario, args.export_manifest_dir)

    base_url = args.base_url.rstrip("/")
    secret = args.secret
    dev_no_auth = bool(args.dev_no_auth)
    session_id = f"pace-e2e-{uuid.uuid4().hex[:10]}"

    def make_token(
        *,
        scope: str | list[str] = "pace:session pace:enroll pace:tts",
        ttl_seconds: int = 900,
        bind_session: Optional[str] = None,
        fmt: Literal["compact", "jwt"] = "jwt",
    ) -> Optional[str]:
        if dev_no_auth:
            return None
        return issue_gpu_token(
            secret=secret,
            scope=scope,
            ttl_seconds=ttl_seconds,
            session_id=bind_session,
            sub="pace-e2e-harness",
            fmt=fmt,
        )

    import websockets

    async with httpx.AsyncClient(base_url=base_url, timeout=httpx.Timeout(120.0, connect=15.0)) as client:
        # ------------------------------------------------------------------
        # Stage 1: Health Gate
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        try:
            r_health = await client.get("/health")
            health_ms = (time.perf_counter() - t0) * 1000.0
            record(
                "health_check",
                r_health.status_code == 200,
                f"HTTP {r_health.status_code}",
                "Stage 1: Health",
                health_ms,
            )
            if r_health.status_code != 200:
                return _finalize_report(results, metrics, scenario, args.report_out)
        except Exception as exc:
            record("health_check", False, f"Unreachable: {exc}", "Stage 1: Health")
            return _finalize_report(results, metrics, scenario, args.report_out)

        # ------------------------------------------------------------------
        # Stage 2: Two-Way HMAC-SHA256 Auth Gate
        # ------------------------------------------------------------------
        if dev_no_auth:
            record("auth_gate", True, "Skipped (--dev-no-auth)", "Stage 2: Auth")
        else:
            r_miss = await client.post("/api/v1/pace/sessions", json={"students": []})
            record("auth_missing_token_401", r_miss.status_code == 401, f"HTTP {r_miss.status_code}", "Stage 2: Auth")

            bad_tok = issue_gpu_token(secret=secret + "-wrong", scope="pace:session", fmt="jwt")
            r_bad = await client.post(
                "/api/v1/pace/sessions",
                json={"students": []},
                headers=_auth_header(bad_tok),
            )
            record("auth_tampered_sig_401", r_bad.status_code == 401, f"HTTP {r_bad.status_code}", "Stage 2: Auth")

            exp_tok = issue_gpu_token(secret=secret, scope="pace:session", ttl_seconds=-60, fmt="compact")
            r_exp = await client.post(
                "/api/v1/pace/sessions",
                json={"students": []},
                headers=_auth_header(exp_tok),
            )
            record("auth_expired_token_401", r_exp.status_code == 401, f"HTTP {r_exp.status_code}", "Stage 2: Auth")

            wrong_scope_tok = issue_gpu_token(secret=secret, scope="pace:tts", fmt="compact")
            r_scope = await client.post(
                "/api/v1/pace/sessions",
                json={"students": []},
                headers=_auth_header(wrong_scope_tok),
            )
            record("auth_wrong_scope_401", r_scope.status_code == 401, f"HTTP {r_scope.status_code}", "Stage 2: Auth")

            # WebSocket denial with invalid token
            bad_ws_url = _http_to_ws_url(base_url, f"/api/v1/pace/sessions/{session_id}/ws", {"token": bad_tok})
            ws_denied = False
            ws_detail = ""
            try:
                async with websockets.connect(bad_ws_url, open_timeout=10) as ws:
                    try:
                        await asyncio.wait_for(ws.recv(), timeout=3.0)
                        ws_detail = "unexpected open message"
                    except websockets.ConnectionClosed as closed:
                        ws_denied = closed.code in (4401, 4403, 1008)
                        ws_detail = f"close code={closed.code}"
            except Exception as exc:
                # websockets v14+ raises InvalidStatus; v12/13 raises InvalidStatusCode
                status_code = getattr(getattr(exc, "response", None), "status_code", None)
                if status_code is None:
                    status_code = getattr(exc, "status_code", None)
                if status_code in (401, 403):
                    ws_denied = True
                    ws_detail = f"HTTP {status_code}"
                elif "401" in str(exc) or "403" in str(exc):
                    ws_denied = True
                    ws_detail = str(exc)
                else:
                    ws_detail = f"{type(exc).__name__}: {exc}"
            record("auth_ws_invalid_token_denied", ws_denied, ws_detail, "Stage 2: Auth")

        # ------------------------------------------------------------------
        # Stage 3: Session CRUD & Voiceprint Enrollment QC
        # ------------------------------------------------------------------
        jwt_tok = make_token(scope="pace:session pace:enroll pace:tts", bind_session=session_id, fmt="jwt")
        compact_tok = make_token(scope="pace:session pace:enroll pace:tts", bind_session=session_id, fmt="compact")

        create_payload = {
            "session_id": session_id,
            "students": [
                {"student_id": sid, "student_name": name}
                for sid, name in scenario.student_names.items()
            ],
            "domain_terms": scenario.domain_terms,
            "language": scenario.language,
        }
        t0 = time.perf_counter()
        r_create = await client.post("/api/v1/pace/sessions", json=create_payload, headers=_auth_header(jwt_tok))
        create_ms = (time.perf_counter() - t0) * 1000.0
        record(
            "session_create_jwt",
            r_create.status_code == 201,
            f"HTTP {r_create.status_code} (id={session_id})",
            "Stage 3: Session/Enroll",
            create_ms,
        )
        if r_create.status_code != 201:
            metrics["create_error"] = r_create.text
            return _finalize_report(results, metrics, scenario, args.report_out)

        # Negative enrollment QC: 0.4s near-silent audio should be rejected with HTTP 400
        first_sid = next(iter(scenario.enrollment_audio.keys()))
        silent_wav = _encode_wav_bytes(np.zeros(int(0.4 * SAMPLE_RATE), dtype=np.float32))
        r_qc = await client.post(
            f"/api/v1/pace/sessions/{session_id}/enroll",
            data={"student_id": first_sid},
            files={"file": ("silent.wav", silent_wav, "audio/wav")},
            headers=_auth_header(jwt_tok),
        )
        record(
            "enroll_qc_reject_short_silent_400",
            r_qc.status_code == 400,
            f"HTTP {r_qc.status_code}",
            "Stage 3: Session/Enroll",
        )

        # Enroll all real speakers
        all_enrolled = True
        for sid, audio_16k in scenario.enrollment_audio.items():
            wav_bytes = _encode_wav_bytes(audio_16k)
            t0 = time.perf_counter()
            r_enr = await client.post(
                f"/api/v1/pace/sessions/{session_id}/enroll",
                data={"student_id": sid},
                files={"file": (f"{sid}.wav", wav_bytes, "audio/wav")},
                headers=_auth_header(jwt_tok),
            )
            enr_ms = (time.perf_counter() - t0) * 1000.0
            if r_enr.status_code != 200:
                all_enrolled = False
                record(
                    f"enroll_{sid}",
                    False,
                    f"HTTP {r_enr.status_code}: {r_enr.text[:200]}",
                    "Stage 3: Session/Enroll",
                    enr_ms,
                )
                continue
            body = r_enr.json()
            metrics["enrollment"][sid] = {
                "enroll_ms": round(enr_ms, 1),
                "speech_duration_s": body.get("speech_duration_s"),
                "embeddings_count": body.get("embeddings_count"),
                "raw_rms_dbfs": body.get("raw_rms_dbfs"),
                "snr_db": body.get("snr_db"),
                "quality_warnings": body.get("quality_warnings", []),
                "similar_pairs": body.get("similar_pairs", []),
            }
            ok = bool(body.get("enrolled")) and float(body.get("speech_duration_s", 0.0)) >= 3.0 and int(body.get("embeddings_count", 0)) >= 1
            if not ok:
                all_enrolled = False
            record(
                f"enroll_{sid}",
                ok,
                f"speech={body.get('speech_duration_s'):.2f}s emb={body.get('embeddings_count')} "
                f"snr={body.get('snr_db')}dB warn={body.get('quality_warnings')}",
                "Stage 3: Session/Enroll",
                enr_ms,
            )

        # Wrong-session-bound token check
        if not dev_no_auth:
            other_tok = issue_gpu_token(
                secret=secret,
                scope="pace:session",
                session_id="other-session-id",
                fmt="compact",
            )
            r_cross = await client.get(f"/api/v1/pace/sessions/{session_id}", headers=_auth_header(other_tok))
            record(
                "auth_cross_session_token_401",
                r_cross.status_code == 401,
                f"HTTP {r_cross.status_code}",
                "Stage 3: Session/Enroll",
            )

        # Fetch session status with compact 2-part hex token (proves dual-format support)
        r_get = await client.get(f"/api/v1/pace/sessions/{session_id}", headers=_auth_header(compact_tok))
        if r_get.status_code == 200:
            sess_data = r_get.json()
            students_enrolled = all(s.get("enrolled") for s in sess_data.get("students", []))
            record(
                "session_get_compact_token",
                students_enrolled and len(sess_data.get("students", [])) == len(scenario.enrollment_audio),
                f"HTTP 200, enrolled={sum(1 for s in sess_data.get('students', []) if s.get('enrolled'))}/{len(sess_data.get('students', []))}",
                "Stage 3: Session/Enroll",
            )
        else:
            record(
                "session_get_compact_token",
                False,
                f"HTTP {r_get.status_code}: {r_get.text[:200]}",
                "Stage 3: Session/Enroll",
            )

        if not all_enrolled:
            print("[warn] One or more students failed enrollment; proceeding to WS check with enrolled ones.")

        # ------------------------------------------------------------------
        # Stage 4: Full 2-Pass Defense Turn over Real WebSocket
        # ------------------------------------------------------------------
        ws_query = {"token": compact_tok} if compact_tok else {}
        ws_url = _http_to_ws_url(base_url, f"/api/v1/pace/sessions/{session_id}/ws", ws_query)
        turn_id = "turn-e2e-001"

        live_updates: list[dict[str, Any]] = []
        ws_errors: list[dict[str, Any]] = []
        turn_final_msg: Optional[dict[str, Any]] = None
        stream_start_t = 0.0
        ttft_ms: Optional[float] = None
        end_turn_sent_t = 0.0
        ws_e2e_ms: Optional[float] = None

        try:
            async with websockets.connect(
                ws_url,
                open_timeout=20,
                max_size=16 * 1024 * 1024,
            ) as ws:
                await ws.send(
                    json.dumps(
                        {
                            "type": "start_turn",
                            "turn_id": turn_id,
                            "question": scenario.question,
                            "extra_context": scenario.extra_context,
                            "language": scenario.language,
                        }
                    )
                )

                done_receiving = asyncio.Event()

                async def _receiver() -> None:
                    nonlocal turn_final_msg, ttft_ms, ws_e2e_ms
                    while True:
                        raw = await ws.recv()
                        if not isinstance(raw, str):
                            continue
                        msg = json.loads(raw)
                        mtype = msg.get("type")
                        if mtype == "live_update":
                            if ttft_ms is None and (msg.get("text") or msg.get("unstable_text")):
                                ttft_ms = (time.perf_counter() - stream_start_t) * 1000.0
                            live_updates.append(msg)
                        elif mtype == "error":
                            ws_errors.append(msg)
                        elif mtype == "turn_final":
                            turn_final_msg = msg
                            if end_turn_sent_t > 0:
                                ws_e2e_ms = (time.perf_counter() - end_turn_sent_t) * 1000.0
                            done_receiving.set()
                            return

                recv_task = asyncio.create_task(_receiver())

                # Stream 100ms PCM frames interleaved with synchronized 10fps telemetry
                audio = scenario.audio_16k
                tel_frames = scenario.telemetry
                tel_idx = 0
                stream_start_t = time.perf_counter()
                pos = 0
                chunk_idx = 0
                while pos < audio.size:
                    end_pos = min(audio.size, pos + CHUNK_SAMPLES)
                    chunk_end_ms = int(round(end_pos * 1000.0 / float(SAMPLE_RATE)))
                    while tel_idx < len(tel_frames) and int(tel_frames[tel_idx]["t_ms"]) <= chunk_end_ms:
                        await ws.send(json.dumps(tel_frames[tel_idx]))
                        tel_idx += 1
                    await ws.send(_float_to_s16le_bytes(audio[pos:end_pos]))
                    pos = end_pos
                    chunk_idx += 1
                    if args.realtime_factor > 0:
                        target_elapsed = chunk_idx * CHUNK_DURATION_S * args.realtime_factor
                        sleep_s = target_elapsed - (time.perf_counter() - stream_start_t)
                        if sleep_s > 0:
                            await asyncio.sleep(sleep_s)

                # Flush any remaining telemetry frames
                while tel_idx < len(tel_frames):
                    await ws.send(json.dumps(tel_frames[tel_idx]))
                    tel_idx += 1

                end_turn_sent_t = time.perf_counter()
                await ws.send(json.dumps({"type": "end_turn", "turn_id": turn_id}))

                try:
                    await asyncio.wait_for(done_receiving.wait(), timeout=args.turn_timeout)
                except asyncio.TimeoutError:
                    recv_task.cancel()
                    record("ws_turn_final_received", False, f"Timed out after {args.turn_timeout}s", "Stage 4: WS 2-Pass")
                else:
                    await recv_task

                record("ws_no_error_frames", len(ws_errors) == 0, f"errors={ws_errors}", "Stage 4: WS 2-Pass")

                if turn_final_msg is not None:
                    payload = turn_final_msg.get("payload", {})
                    sig = turn_final_msg.get("signature", "")
                    pass2_ms = float(payload.get("pass2_latency_ms", 0.0))

                    # Signature verification
                    if dev_no_auth:
                        record("turn_final_hmac_signature", True, f"Skipped (--dev-no-auth, sig={sig!r})", "Stage 4: WS 2-Pass")
                    else:
                        expected_sig = sign_turn_final(payload, secret=secret, dev_no_auth=False)
                        sig_ok = hmac.compare_digest(str(sig), expected_sig)
                        record(
                            "turn_final_hmac_signature",
                            sig_ok,
                            "canonical HMAC-SHA256 verified" if sig_ok else f"mismatch got={sig!r}",
                            "Stage 4: WS 2-Pass",
                        )

                    # Pydantic schema validation
                    if TurnFinalMessage is not None:
                        try:
                            TurnFinalMessage.model_validate(turn_final_msg)
                            record("turn_final_schema_valid", True, "TurnFinalMessage validated", "Stage 4: WS 2-Pass")
                        except Exception as exc:
                            record("turn_final_schema_valid", False, str(exc), "Stage 4: WS 2-Pass")

                    utterances = payload.get("utterances", [])
                    dur_s = float(payload.get("duration_s", 0.0))
                    record(
                        "turn_final_has_utterances",
                        dur_s > 0.0 and len(utterances) >= 1,
                        f"duration_s={dur_s:.2f}, utterances={len(utterances)}, live_updates={len(live_updates)}",
                        "Stage 4: WS 2-Pass",
                        ws_e2e_ms,
                    )

                    # Word timestamp monotonicity check
                    ts_ok = True
                    for utt in utterances:
                        prev_start = -1.0
                        for w in utt.get("words", []):
                            ws_t = float(w.get("start", 0.0))
                            if ws_t + 1e-3 < prev_start:
                                ts_ok = False
                                break
                            prev_start = ws_t
                    record("turn_final_word_timestamps_monotonic", ts_ok, f"checked {sum(len(u.get('words', [])) for u in utterances)} words", "Stage 4: WS 2-Pass")

                    # Silent student check
                    silent_students = payload.get("silent_students", [])
                    if scenario.expected_silent_student is not None:
                        record(
                            "turn_final_silent_student",
                            scenario.expected_silent_student in silent_students,
                            f"expected {scenario.expected_silent_student!r} in {silent_students}",
                            "Stage 4: WS 2-Pass",
                        )

                    # Chặng 4 fluency keys check
                    s_metrics = payload.get("student_metrics", {})
                    if s_metrics:
                        first_m = next(iter(s_metrics.values()))
                        missing_keys = [k for k in EXPECTED_FLUENCY_KEYS if k not in first_m]
                        record(
                            "turn_final_fluency_metrics_keys",
                            len(missing_keys) == 0,
                            "all Chặng 4 keys present" if not missing_keys else f"missing={missing_keys}",
                            "Stage 4: WS 2-Pass",
                        )
                    else:
                        record("turn_final_fluency_metrics_keys", False, "student_metrics is empty", "Stage 4: WS 2-Pass")

                    # Optional Pass 2 latency SLA check
                    if args.max_pass2_ms is not None:
                        record(
                            "turn_final_pass2_sla",
                            pass2_ms <= args.max_pass2_ms,
                            f"pass2_latency_ms={pass2_ms:.1f} <= {args.max_pass2_ms:.1f}",
                            "Stage 4: WS 2-Pass",
                            pass2_ms,
                        )

                    metrics["turn"] = {
                        "turn_id": turn_id,
                        "duration_s": dur_s,
                        "response_latency_s": payload.get("response_latency_s"),
                        "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                        "pass2_latency_ms": round(pass2_ms, 1),
                        "ws_e2e_roundtrip_ms": round(ws_e2e_ms, 1) if ws_e2e_ms is not None else None,
                        "live_updates_count": len(live_updates),
                        "utterances_count": len(utterances),
                        "overlap_duration_s": payload.get("overlap_duration_s", 0.0),
                        "external_noise_count": len(payload.get("external_noise_segments", [])),
                        "silent_students": silent_students,
                        "utterances": utterances,
                        "student_metrics": s_metrics,
                    }

                    # Pretty print transcript & fluency metrics
                    print("\n--- Turn Final Transcript ---")
                    for u in utterances:
                        ovl_flag = f" OVERLAP={u.get('overlap_speakers')}" if u.get("is_overlap") else ""
                        print(
                            f"  [{u['start']:.2f}..{u['end']:.2f}] "
                            f"{u.get('student_name') or u.get('student_id') or 'unknown'} "
                            f"(alpha={u.get('fusion_alpha')}, conf={u.get('confidence'):.3f}{ovl_flag}): "
                            f"{u.get('text', '')}"
                        )
                    print(
                        f"  noise_segments={len(payload.get('external_noise_segments', []))} | "
                        f"overlap_s={payload.get('overlap_duration_s', 0.0):.2f} | "
                        f"silent={silent_students} | "
                        f"pass2={pass2_ms:.1f}ms | ttft={f'{ttft_ms:.1f}ms' if ttft_ms is not None else 'n/a'}\n"
                    )
                    if s_metrics:
                        print("--- Student Fluency Metrics (Chặng 4) ---")
                        for sid, m in s_metrics.items():
                            print(
                                f"  {sid}: dur={m.get('speaking_duration_s', 0):.2f}s "
                                f"share={m.get('share_ratio', 0):.2f} wpm={m.get('wpm', 0):.1f} "
                                f"pauses={m.get('pause_count', 0)} (long={m.get('long_pause_count', 0)}) "
                                f"fillers={m.get('filler_count', 0)} dB={m.get('energy_db_mean')} "
                                f"eye={m.get('eye_contact_ratio')} lip={m.get('lip_engagement')}"
                            )
                        print()

                # ----------------------------------------------------------
                # Stage 5: Cancel Turn Resilience
                # ----------------------------------------------------------
                cancel_id = "turn-cancel-check"
                await ws.send(json.dumps({"type": "start_turn", "turn_id": cancel_id, "language": scenario.language}))
                for _ in range(5):
                    await ws.send(_float_to_s16le_bytes(np.zeros(CHUNK_SAMPLES, dtype=np.float32)))
                    await asyncio.sleep(0.02)
                await ws.send(json.dumps({"type": "cancel_turn", "turn_id": cancel_id}))

                bad_after_cancel: list[dict[str, Any]] = []
                deadline = time.perf_counter() + 0.6
                while time.perf_counter() < deadline:
                    rem = max(0.05, deadline - time.perf_counter())
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=rem)
                        if isinstance(raw, str):
                            msg = json.loads(raw)
                            if msg.get("type") in ("turn_final", "error"):
                                bad_after_cancel.append(msg)
                    except asyncio.TimeoutError:
                        break
                record(
                    "ws_cancel_turn_no_final_or_error",
                    len(bad_after_cancel) == 0,
                    "clean cancel" if not bad_after_cancel else f"unexpected={bad_after_cancel}",
                    "Stage 5: Cancel",
                )
        except Exception as exc:
            record("ws_turn_exception", False, f"{type(exc).__name__}: {exc}", "Stage 4: WS 2-Pass")

        # ------------------------------------------------------------------
        # Stage 5b: Mic Integrity Guard (Status + Phase 0 Bleed + Student WS)
        # ------------------------------------------------------------------
        try:
            r_status = await client.get("/api/v1/pace/status")
            if r_status.status_code == 200:
                st_body = r_status.json()
                guard_ok = bool(st_body.get("mic_integrity_loaded"))
                emb_repo = st_body.get("mic_integrity_embedding_repo")
                record(
                    "mic_integrity_status_loaded",
                    guard_ok,
                    f"loaded={guard_ok}, repo={emb_repo}",
                    "Stage 5b: MicGuard",
                )
            else:
                record("mic_integrity_status_loaded", False, f"HTTP {r_status.status_code}", "Stage 5b: MicGuard")

            # Verify Phase 0 Active Bleed detection on /enroll when a peer mic reports high bleed RMS
            sids = list(scenario.enrollment_audio.keys())
            if len(sids) >= 2:
                sp_a, sp_b = sids[0], sids[1]
                r_bleed = await client.post(
                    f"/api/v1/pace/sessions/{session_id}/enroll",
                    data={
                        "student_id": sp_a,
                        "append": "true",
                        "peer_mic_rms_db": json.dumps({sp_b: -26.0}),
                    },
                    files={"file": (f"{sp_a}_bleed.wav", _encode_wav_bytes(scenario.enrollment_audio[sp_a]), "audio/wav")},
                    headers=_auth_header(jwt_tok),
                )
                bleed_list = r_bleed.json().get("bleed_warnings", []) if r_bleed.status_code == 200 else []
                record(
                    "mic_integrity_phase0_bleed_warning",
                    r_bleed.status_code == 200 and any(w.get("affected_mic_student") == sp_b for w in bleed_list),
                    f"HTTP {r_bleed.status_code}, warnings={len(bleed_list)}",
                    "Stage 5b: MicGuard",
                )

                # Verify continuous per-student WebSocket (?student_id=...) accepts pre-turn PCM without no_active_turn error
                guard_ws_query = {"student_id": sp_a}
                if compact_tok:
                    guard_ws_query["token"] = compact_tok
                guard_ws_url = _http_to_ws_url(base_url, f"/api/v1/pace/sessions/{session_id}/ws", guard_ws_query)
                guard_ws_errors: list[dict[str, Any]] = []
                async with websockets.connect(guard_ws_url, open_timeout=15) as gws:
                    clip = scenario.enrollment_audio[sp_a][: int(1.6 * SAMPLE_RATE)]
                    await gws.send(_float_to_s16le_bytes(clip))
                    try:
                        raw_g = await asyncio.wait_for(gws.recv(), timeout=0.6)
                        if isinstance(raw_g, str):
                            gmsg = json.loads(raw_g)
                            if gmsg.get("type") == "error":
                                guard_ws_errors.append(gmsg)
                    except asyncio.TimeoutError:
                        pass
                record(
                    "mic_integrity_continuous_ws_pre_turn",
                    len(guard_ws_errors) == 0,
                    "continuous PCM accepted cleanly" if not guard_ws_errors else f"errors={guard_ws_errors}",
                    "Stage 5b: MicGuard",
                )
        except Exception as exc:
            record("mic_integrity_e2e_exception", False, f"{type(exc).__name__}: {exc}", "Stage 5b: MicGuard")

        # ------------------------------------------------------------------
        # Stage 6: Optional TTS 24kHz PCM Proxy (--check-tts)
        # ------------------------------------------------------------------
        if args.check_tts:
            tts_tok = make_token(scope="pace:tts", fmt="compact")
            r_tts_empty = await client.post(
                "/api/v1/tts/stream",
                json={"text": "![img](https://example.com/a.png)"},
                headers=_auth_header(tts_tok),
            )
            record(
                "tts_sanitize_empty_400",
                r_tts_empty.status_code == 400,
                f"HTTP {r_tts_empty.status_code}",
                "Stage 6: TTS Proxy",
            )

            t0 = time.perf_counter()
            r_tts = await client.post(
                "/api/v1/tts/stream",
                json={"text": "Xin chào hội đồng, hãy xem `OrderFlow` tại https://example.com."},
                headers=_auth_header(tts_tok),
            )
            tts_ms = (time.perf_counter() - t0) * 1000.0
            audio_fmt = r_tts.headers.get("x-audio-format", "")
            pcm_bytes = r_tts.content
            tts_ok = (
                r_tts.status_code == 200
                and "pcm_s16le;rate=24000;channels=1" in audio_fmt
                and len(pcm_bytes) > 0
                and (len(pcm_bytes) % 2 == 0)
            )
            metrics["tts"] = {
                "status_code": r_tts.status_code,
                "x_audio_format": audio_fmt,
                "bytes": len(pcm_bytes),
                "latency_ms": round(tts_ms, 1),
            }
            record(
                "tts_stream_24khz_pcm",
                tts_ok,
                f"HTTP {r_tts.status_code} fmt={audio_fmt!r} bytes={len(pcm_bytes)}",
                "Stage 6: TTS Proxy",
                tts_ms,
            )
        else:
            record("tts_proxy_check", True, "Skipped (pass --check-tts to enable)", "Stage 6: TTS Proxy")

        # ------------------------------------------------------------------
        # Stage 7: Session Cleanup
        # ------------------------------------------------------------------
        r_del = await client.delete(f"/api/v1/pace/sessions/{session_id}", headers=_auth_header(jwt_tok))
        r_after = await client.get(f"/api/v1/pace/sessions/{session_id}", headers=_auth_header(jwt_tok))
        record(
            "session_delete_cleanup",
            r_del.status_code == 200 and r_after.status_code == 404,
            f"DELETE={r_del.status_code}, GET-after={r_after.status_code}",
            "Stage 7: Cleanup",
        )

    return _finalize_report(results, metrics, scenario, args.report_out)


def _finalize_report(
    results: list[CheckResult],
    metrics: dict[str, Any],
    scenario: E2EScenario,
    report_out: Optional[Path],
) -> dict[str, Any]:
    passed_count = sum(1 for r in results if r.passed)
    failed_count = len(results) - passed_count
    all_passed = failed_count == 0

    report = {
        "scenario": scenario.name,
        "language": scenario.language,
        "num_speakers": len(scenario.enrollment_audio),
        "audio_duration_s": round(scenario.audio_16k.size / float(SAMPLE_RATE), 2),
        "passed": passed_count,
        "failed": failed_count,
        "all_passed": all_passed,
        "checks": [
            {
                "stage": r.stage,
                "name": r.name,
                "passed": r.passed,
                "detail": r.detail,
                "latency_ms": round(r.latency_ms, 1) if r.latency_ms is not None else None,
            }
            for r in results
        ],
        "metrics": metrics,
    }

    print("## PACE E2E Verification Scorecard")
    print(f"- Scenario: `{scenario.name}` ({len(scenario.enrollment_audio)} speakers, {report['audio_duration_s']:.2f}s)")
    print(f"- Result: **{passed_count}/{len(results)} passed** ({failed_count} failed)\n")
    print("| Stage | Check | Status | Detail |")
    print("|---|---|---|---|")
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        print(f"| {r.stage} | `{r.name}` | **{status}** | {r.detail} |")

    if report_out is not None:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[report] Saved JSON report -> {report_out}")

    return report


def parse_cli(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Production-grade E2E test harness for PACE wlk-engine")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Target wlk-engine base URL")
    parser.add_argument(
        "--secret",
        default=os.environ.get("PACE_GPU_SHARED_SECRET", "pace-e2e-test-secret"),
        help="HMAC shared secret matching PACE_GPU_SHARED_SECRET on server",
    )
    parser.add_argument(
        "--dev-no-auth",
        action="store_true",
        help="Skip 401 auth checks and strict HMAC verification (when server uses --pace-dev-no-auth)",
    )
    parser.add_argument(
        "--audio-source",
        choices=["librispeech", "manifest", "synthetic"],
        default=None,
        help="Audio source (defaults to 'manifest' if --manifest is provided, else 'librispeech')",
    )
    parser.add_argument("--manifest", type=Path, default=None, help="Path to council.json manifest")
    parser.add_argument(
        "--export-manifest-dir",
        type=Path,
        default=None,
        help="Export assembled real 5-speaker audio + council.json for benchmark_pace_council.py",
    )
    parser.add_argument("--language", default=None, help="Language override (default: 'en' for librispeech, 'vi' for manifest)")
    parser.add_argument("--realtime-factor", type=float, default=0.25, help="0.0=max speed, 1.0=real-time 100ms pacing")
    parser.add_argument("--turn-timeout", type=float, default=180.0, help="Seconds to wait for turn_final")
    parser.add_argument("--check-tts", action="store_true", help="Also verify POST /api/v1/tts/stream")
    parser.add_argument("--max-pass2-ms", type=float, default=None, help="Optional Pass 2 latency SLA threshold (ms)")
    parser.add_argument("--report-out", type=Path, default=None, help="Write full JSON audit report to path")
    args = parser.parse_args(argv)

    if args.audio_source is None:
        args.audio_source = "manifest" if args.manifest is not None else "librispeech"
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_cli(argv)
    report = asyncio.run(run_e2e(args))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
