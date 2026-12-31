"""Pass 1 live turn state, ASR prompt budgeting, visual telemetry queue, and live voiceprint."""

from __future__ import annotations

import asyncio
import inspect
import math
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Optional, Sequence

import numpy as np

from whisperlivekit.core import online_factory
from whisperlivekit.pace.auth import sign_turn_final
from whisperlivekit.pace.schemas import (
    LiveUpdateMessage,
    MicIntegrityAlert,
    StudentMetrics,
    TurnFinalMessage,
    TurnFinalPayload,
    TurnUtterance,
    VisualTelemetryMessage,
    WordTimestamp,
)
from whisperlivekit.pace.session_store import DefenseSession
from whisperlivekit.pace.voiceprint import (
    SAMPLE_RATE,
    SpeakerEmbedder,
    score_student_prototypes,
)
from whisperlivekit.session_asr_proxy import (
    MAX_SESSION_CONTEXT_CHARS,
    normalize_session_context,
    supports_session_context,
)

DEFAULT_MAX_PCM_BYTES = 32 * 1024 * 1024  # 32 MB (~1048s @ 16kHz s16le mono)
DEFAULT_MAX_TELEMETRY_SAMPLES = 6000  # ~10 min @ 10fps
LIVE_VP_WINDOW_SAMPLES = int(1.5 * SAMPLE_RATE)  # 24000 samples (1.5s)
LIVE_VP_HOP_SAMPLES = int(0.5 * SAMPLE_RATE)  # 8000 samples (0.5s)
LIVE_VP_TELEMETRY_WINDOW_MS = 1500
SPEECH_RMS_THRESHOLD_DBFS = -45.0
PRE_ROLL_SAMPLES = int(0.6 * SAMPLE_RATE)
SILENCE_HANGOVER_SAMPLES = int(1.0 * SAMPLE_RATE)
MAX_LIP_MODULATION = 10.0

_HALLUCINATION_SUBSTRINGS = (
    "lalaschool",
    "subscribe cho kênh",
    "hãy subscribe",
    "đăng ký kênh",
    "ghiền mì gõ",
    "bỏ lỡ những video hấp dẫn",
    "trong những video tiếp theo",
    "cảm ơn các bạn đã theo dõi",
)


def is_whisper_hallucination(text: str) -> bool:
    """Detect common Whisper Vietnamese YouTube-outro hallucinations and repetition loops."""
    if not text:
        return False
    normalized = " ".join(str(text).lower().split())
    if not normalized:
        return False
    for phrase in _HALLUCINATION_SUBSTRINGS:
        if phrase in normalized:
            return True
    words = normalized.split()
    if len(words) >= 12:
        counts: dict[str, int] = {}
        for i in range(len(words) - 2):
            trigram = f"{words[i]} {words[i + 1]} {words[i + 2]}"
            c = counts.get(trigram, 0) + 1
            if c >= 3:
                return True
            counts[trigram] = c
    return False
MAX_LIP_BOOST = 0.15


class TurnPhase(str, Enum):
    """Lifecycle states of a single PACE defense turn."""

    ACTIVE = "active"
    FINALIZING = "finalizing"
    ENDED = "ended"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class SanitizedFaceTelemetry:
    """Finite, clamped per-face visual telemetry values safe for JSON serialization."""

    student_id: str
    face_visible: bool
    lip_modulation: float
    gaze_forward: float


@dataclass(frozen=True)
class VisualTelemetrySample:
    """Timestamped visual telemetry snapshot stored in ``TurnState``."""

    t_ms: int
    server_ms: int
    faces: tuple[SanitizedFaceTelemetry, ...]


def _finite_float(
    value: Any,
    *,
    default: float = 0.0,
    low: Optional[float] = None,
    high: Optional[float] = None,
) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    if low is not None and num < low:
        num = low
    if high is not None and num > high:
        num = high
    return num


def _sanitize_text(text: Any) -> str:
    return str(text or "").replace("\x00", "").strip()


def _truncate_text(text: str, max_len: int) -> str:
    if max_len <= 0:
        return ""
    if len(text) <= max_len:
        return text
    if max_len <= 3:
        return text[:max_len].rstrip()
    cut = text[: max_len - 3].rstrip()
    return f"{cut}..." if cut else text[:max_len].rstrip()


def _format_terms_body(terms: list[str], body_budget: int) -> str:
    if body_budget <= 0 or not terms:
        return ""
    kept: list[str] = []
    used = 0
    for term in terms:
        sep = ", " if kept else ""
        candidate_len = used + len(sep) + len(term)
        if candidate_len <= body_budget:
            kept.append(term)
            used = candidate_len
        else:
            if not kept:
                return _truncate_text(term, body_budget)
            break
    return ", ".join(kept)


def build_turn_prompt(
    domain_terms: Sequence[str],
    question: str = "",
    extra_context: str = "",
    max_chars: int = MAX_SESSION_CONTEXT_CHARS,
) -> Optional[str]:
    """Deterministically budget terms, question, and extra context for ``SessionASRProxy``.

    Always strips NUL characters, trims whitespace, respects ``max_chars``
    (capped at ``MAX_SESSION_CONTEXT_CHARS = 1000``), and produces either
    ``None`` or a string that passes ``normalize_session_context()``.
    """
    cap = min(int(max_chars), MAX_SESSION_CONTEXT_CHARS)
    if cap <= 0:
        return None

    clean_terms: list[str] = []
    seen_terms: set[str] = set()
    for raw_term in domain_terms:
        cleaned = _sanitize_text(raw_term)
        if cleaned and cleaned not in seen_terms:
            seen_terms.add(cleaned)
            clean_terms.append(cleaned)

    clean_question = _sanitize_text(question)
    clean_extra = _sanitize_text(extra_context)

    if not clean_terms and not clean_question and not clean_extra:
        return None

    sections: list[tuple[str, str, str]] = []
    if clean_terms:
        full_terms = ", ".join(clean_terms)
        sections.append(("terms", "Terms: ", full_terms))
    if clean_question:
        sections.append(("question", "Question: ", clean_question))
    if clean_extra:
        sections.append(("extra", "Context: ", clean_extra))

    full_lines = [f"{prefix}{body}" for _, prefix, body in sections]
    joined_full = "\n".join(full_lines)
    if len(joined_full) <= cap:
        return normalize_session_context(joined_full)

    # Budget across active sections, reserving 1 char per newline separator.
    n_sections = len(sections)
    avail = cap - max(0, n_sections - 1)
    if avail <= 0:
        fallback_text = clean_question or (", ".join(clean_terms)) or clean_extra
        truncated = _truncate_text(fallback_text, cap) or fallback_text[:cap].strip()
        return normalize_session_context(truncated) if truncated else None

    needs = [len(prefix) + len(body) for _, prefix, body in sections]
    base_targets: list[int] = []
    for kind, _, _ in sections:
        if kind == "terms":
            base_targets.append(max(1, int(cap * 0.40)))
        elif kind == "question":
            base_targets.append(max(1, int(cap * 0.40)))
        else:
            base_targets.append(max(1, cap - int(cap * 0.80)))

    alloc = [min(need, target) for need, target in zip(needs, base_targets)]
    # Scale down proportionally if sum(alloc) exceeds available budget.
    if sum(alloc) > avail:
        scale = avail / float(sum(alloc))
        alloc = [int(a * scale) for a in alloc]
        rem = avail - sum(alloc)
        for i in range(len(alloc)):
            if rem <= 0:
                break
            if alloc[i] < needs[i]:
                add = min(rem, needs[i] - alloc[i])
                alloc[i] += add
                rem -= add
    else:
        rem = avail - sum(alloc)
        for i in range(len(alloc)):
            if rem <= 0:
                break
            extra_room = needs[i] - alloc[i]
            if extra_room > 0:
                add = min(rem, extra_room)
                alloc[i] += add
                rem -= add

    built_lines: list[str] = []
    for (kind, prefix, body), budget in zip(sections, alloc):
        if budget <= len(prefix):
            continue
        body_budget = budget - len(prefix)
        if kind == "terms":
            formatted_body = _format_terms_body(clean_terms, body_budget)
        else:
            formatted_body = _truncate_text(body, body_budget)
        if formatted_body:
            built_lines.append(f"{prefix}{formatted_body}")

    # Fallback if cap was tiny and prefixes consumed everything
    if not built_lines:
        fallback_text = clean_question or (", ".join(clean_terms)) or clean_extra
        built_lines.append(_truncate_text(fallback_text, cap))

    result = "\n".join(built_lines).strip()
    if len(result) > cap:
        result = result[:cap].strip()
    return normalize_session_context(result)


def _create_asr_processor(
    *,
    asr_processor: Optional[Any],
    processor_factory: Optional[Callable[..., Any]],
    transcription_engine: Optional[Any],
    language: Optional[str],
    prompt_context: Optional[str],
) -> Optional[Any]:
    if asr_processor is not None:
        return asr_processor

    if processor_factory is not None:
        sig = inspect.signature(processor_factory)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        positional_count = sum(
            1
            for p in params.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            and p.default is inspect.Parameter.empty
        )
        kwargs: dict[str, Any] = {}
        if has_var_kw or "language" in params:
            kwargs["language"] = language
        if has_var_kw or "context" in params:
            kwargs["context"] = prompt_context
        if positional_count == 0:
            return processor_factory(**kwargs)
        if positional_count == 1:
            return processor_factory(transcription_engine, **kwargs)
        args = getattr(transcription_engine, "args", None) if transcription_engine is not None else None
        asr = getattr(transcription_engine, "asr", None) if transcription_engine is not None else None
        return processor_factory(args, asr, **kwargs)

    if transcription_engine is None:
        return None
    asr = getattr(transcription_engine, "asr", None)
    args = getattr(transcription_engine, "args", None)
    if asr is None or args is None:
        return None

    has_vac = getattr(transcription_engine, "vac_session", None) is not None
    raw_asr = getattr(asr, "_asr", asr)
    if raw_asr.__class__.__name__ == "FasterWhisperASR":
        kargs = getattr(raw_asr, "transcribe_kargs", None)
        if isinstance(kargs, dict):
            if not has_vac:
                kargs.setdefault("vad_filter", True)
            kargs.setdefault("no_speech_threshold", 0.6)
            kargs.setdefault("compression_ratio_threshold", 2.2)
            kargs.setdefault("log_prob_threshold", -1.0)

    ctx = prompt_context if supports_session_context(args, asr) else None
    return online_factory(args, asr, language=language, context=ctx)


class TurnState:
    """Mutable per-turn state for Pass 1 streaming ASR, telemetry, and live voiceprint."""

    def __init__(
        self,
        session_id: str,
        *,
        turn_id: Optional[str] = None,
        owner_student_id: Optional[str] = None,
        question: str = "",
        extra_context: str = "",
        language: Optional[str] = None,
        domain_terms: Sequence[str] = (),
        transcription_engine: Optional[Any] = None,
        embedder: Optional[SpeakerEmbedder] = None,
        asr_processor: Optional[Any] = None,
        processor_factory: Optional[Callable[..., Any]] = None,
        max_pcm_bytes: int = DEFAULT_MAX_PCM_BYTES,
        max_telemetry_samples: int = DEFAULT_MAX_TELEMETRY_SAMPLES,
        asr_min_new_samples: int = 0,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.session_id = session_id
        self.turn_id = (turn_id or "").strip() or uuid.uuid4().hex
        self.owner_student_id = (
            owner_student_id.strip()
            if isinstance(owner_student_id, str) and owner_student_id.strip()
            else None
        )
        self.question = _sanitize_text(question)
        self.extra_context = _sanitize_text(extra_context)
        self.language = language.strip() if isinstance(language, str) and language.strip() else None
        self.domain_terms = tuple(_sanitize_text(t) for t in domain_terms if _sanitize_text(t))
        self.embedder = embedder
        self.max_pcm_bytes = max_pcm_bytes
        self.asr_min_new_samples = max(0, int(asr_min_new_samples))
        self._clock: Callable[[], float] = clock if clock is not None else time.monotonic

        self.phase: TurnPhase = TurnPhase.ACTIVE
        self.started_at: float = float(self._clock())
        self.first_speech_at: Optional[float] = None

        self.pcm_buffer = bytearray()
        self._pending_odd_byte = b""
        self.visual_telemetry: deque[VisualTelemetrySample] = deque(maxlen=max_telemetry_samples)

        self.prompt_context: Optional[str] = build_turn_prompt(
            self.domain_terms,
            self.question,
            self.extra_context,
        )
        self.asr_processor = _create_asr_processor(
            asr_processor=asr_processor,
            processor_factory=processor_factory,
            transcription_engine=transcription_engine,
            language=self.language,
            prompt_context=self.prompt_context,
        )

        self._asr_lock = threading.Lock()
        self._telemetry_lock = threading.Lock()
        self.committed_tokens: list[Any] = []
        self.unstable_text: str = ""
        self._samples_since_asr: int = 0
        self._last_vp_sample_count: int = 0
        self._voiced_samples_seen: bool = False
        self._silence_samples_after_speech: int = 0
        self._preroll_chunks: deque[np.ndarray] = deque()
        self._preroll_samples: int = 0
        self._pending_asr_lock = threading.Lock()
        self._pending_asr_chunks: list[np.ndarray] = []
        self._pending_asr_samples: int = 0
        self._vac: Optional[Any] = None
        self._vac_active: bool = False
        vac_session = getattr(transcription_engine, "vac_session", None) if transcription_engine is not None else None
        if vac_session is not None:
            try:
                from whisperlivekit.silero_vad_iterator import FixedVADIterator, OnnxWrapper

                self._vac = FixedVADIterator(
                    OnnxWrapper(session=vac_session),
                    threshold=0.35,
                    min_silence_duration_ms=600,
                    speech_pad_ms=100,
                )
            except Exception:
                self._vac = None

        self.last_speaker_id: Optional[str] = None
        self.last_speaker_name: Optional[str] = None
        self.last_confidence: float = 0.0
        self._last_emitted_state: Optional[tuple[str, str, Optional[str], float]] = None
        self._alerts_lock = threading.Lock()
        self.mic_integrity_alerts: list[MicIntegrityAlert] = []

    def record_mic_integrity_alert(self, alert: MicIntegrityAlert) -> None:
        """Thread-safely record a debounced mic integrity alert for inclusion in ``turn_final``."""
        with self._alerts_lock:
            self.mic_integrity_alerts.append(alert)

    def snapshot_mic_integrity_alerts(self) -> list[MicIntegrityAlert]:
        """Return a thread-safe snapshot of recorded mic integrity alerts for this turn."""
        with self._alerts_lock:
            return list(self.mic_integrity_alerts)

    @property
    def duration_s(self) -> float:
        """Total duration in seconds of aligned 16kHz PCM audio buffered for this turn."""
        return (len(self.pcm_buffer) // 2) / float(SAMPLE_RATE)

    def full_audio_float32(self) -> np.ndarray:
        """Return the entire turn PCM buffer as a 1D float32 array normalized to ``[-1, 1]``."""
        if not self.pcm_buffer:
            return np.zeros(0, dtype=np.float32)
        usable = len(self.pcm_buffer) - (len(self.pcm_buffer) % 2)
        if usable <= 0:
            return np.zeros(0, dtype=np.float32)
        return np.frombuffer(self.pcm_buffer[:usable], dtype=np.int16).astype(np.float32) / 32768.0

    def append_pcm(self, data: bytes) -> np.ndarray:
        """Append raw 16kHz s16le PCM bytes, preserving odd-byte frame boundaries."""
        if self.phase != TurnPhase.ACTIVE:
            raise RuntimeError(f"Cannot append audio in turn phase {self.phase.value!r}.")
        if not data:
            return np.zeros(0, dtype=np.float32)

        combined = self._pending_odd_byte + bytes(data)
        if len(combined) % 2 == 1:
            next_pending = combined[-1:]
            aligned = combined[:-1]
        else:
            next_pending = b""
            aligned = combined

        if len(self.pcm_buffer) + len(aligned) > self.max_pcm_bytes:
            raise ValueError(
                f"Turn PCM buffer exceeded maximum size ({self.max_pcm_bytes} bytes)."
            )

        self._pending_odd_byte = next_pending
        if not aligned:
            return np.zeros(0, dtype=np.float32)

        self.pcm_buffer.extend(aligned)
        return np.frombuffer(aligned, dtype=np.int16).astype(np.float32) / 32768.0

    def ingest_visual_telemetry(self, msg: VisualTelemetryMessage) -> VisualTelemetrySample:
        """Sanitize/clamp non-finite floats and store a timestamped telemetry snapshot."""
        if self.phase != TurnPhase.ACTIVE:
            raise RuntimeError(f"Cannot ingest telemetry in turn phase {self.phase.value!r}.")

        server_ms = max(0, int((float(self._clock()) - self.started_at) * 1000.0))
        sanitized_faces: list[SanitizedFaceTelemetry] = []
        for face in msg.faces:
            lip = _finite_float(
                face.lip_modulation,
                default=0.0,
                low=0.0,
                high=MAX_LIP_MODULATION,
            )
            if isinstance(face.gaze_forward, bool):
                gaze = 1.0 if face.gaze_forward else 0.0
            else:
                gaze = _finite_float(
                    face.gaze_forward,
                    default=0.0,
                    low=0.0,
                    high=1.0,
                )
            sanitized_faces.append(
                SanitizedFaceTelemetry(
                    student_id=face.student_id,
                    face_visible=bool(face.face_visible),
                    lip_modulation=lip,
                    gaze_forward=gaze,
                )
            )
        sample = VisualTelemetrySample(
            t_ms=int(msg.t_ms),
            server_ms=server_ms,
            faces=tuple(sanitized_faces),
        )
        with self._telemetry_lock:
            self.visual_telemetry.append(sample)
        return sample

    def _snapshot_visual_telemetry(self) -> list[VisualTelemetrySample]:
        with self._telemetry_lock:
            return list(self.visual_telemetry)

    def _recent_lip_modulation(
        self,
        student_id: str,
        window_ms: int = LIVE_VP_TELEMETRY_WINDOW_MS,
        *,
        samples: Optional[Sequence[VisualTelemetrySample]] = None,
    ) -> float:
        snapshot = list(samples) if samples is not None else self._snapshot_visual_telemetry()
        if not snapshot:
            return 0.0
        now_ms = max(0, int((float(self._clock()) - self.started_at) * 1000.0))
        cutoff = now_ms - window_ms
        best_lip = 0.0
        for sample in reversed(snapshot):
            if sample.server_ms < cutoff:
                break
            for face in sample.faces:
                if face.student_id == student_id and face.face_visible:
                    if face.lip_modulation > best_lip:
                        best_lip = face.lip_modulation
        return best_lip

    def _asr_sep(self) -> str:
        asr = getattr(self.asr_processor, "asr", None)
        sep = getattr(asr, "sep", " ")
        return " " if sep is None else str(sep)

    def _committed_text(self) -> str:
        sep = self._asr_sep()
        return sep.join(str(t.text) for t in self.committed_tokens if getattr(t, "text", None)).strip()

    def _run_asr_step(self, samples_f32: np.ndarray, audio_end_s: float, run_iter: bool) -> None:
        assert self.asr_processor is not None
        with self._asr_lock:
            self.asr_processor.insert_audio_chunk(samples_f32, audio_end_s)
            if not run_iter:
                return
            result = self.asr_processor.process_iter()
            new_tokens = list(result[0]) if (isinstance(result, tuple) and len(result) >= 1 and result[0]) else []
            new_text = " ".join(str(getattr(t, "text", "") or "") for t in new_tokens)
            buf = self.asr_processor.get_buffer()
            unstable = str(getattr(buf, "text", "") or "").strip()

            if is_whisper_hallucination(new_text):
                self.unstable_text = ""
                if not self.committed_tokens and hasattr(self.asr_processor, "init"):
                    self.asr_processor.init(offset=audio_end_s)
                return

            if new_tokens:
                self.committed_tokens.extend(new_tokens)

            if is_whisper_hallucination(unstable):
                self.unstable_text = ""
            else:
                self.unstable_text = unstable

    def _effective_vp_hop_samples(self) -> int:
        ema_ms = getattr(self.embedder, "ema_embed_ms", None)
        if ema_ms is None or not math.isfinite(float(ema_ms)) or float(ema_ms) <= 60.0:
            return LIVE_VP_HOP_SAMPLES
        hop_s = min(2.0, max(0.5, (float(ema_ms) / 1000.0) * 6.5))
        return int(round(hop_s * SAMPLE_RATE))

    def _run_voiceprint_step(
        self,
        window: np.ndarray,
        enrolled_centroids: dict[str, np.ndarray],
        student_names: dict[str, str],
        telemetry_snapshot: Optional[Sequence[VisualTelemetrySample]] = None,
        exemplars: Optional[dict[str, Sequence[np.ndarray]]] = None,
    ) -> Optional[tuple[str, str, float]]:
        assert self.embedder is not None
        emb = self.embedder.embed(window)
        snapshot = telemetry_snapshot if telemetry_snapshot is not None else self._snapshot_visual_telemetry()
        ex_map = exemplars or {}
        best_id: Optional[str] = None
        best_score = -1.0
        for sid, centroid in enrolled_centroids.items():
            audio_sim = max(0.0, score_student_prototypes(emb, centroid, ex_map.get(sid, ())))
            lip = self._recent_lip_modulation(sid, samples=snapshot)
            lip_boost = min(MAX_LIP_BOOST, 0.05 * lip) if lip > 0.0 else 0.0
            score = _finite_float(audio_sim + lip_boost, default=0.0, low=0.0, high=1.0)
            if score > best_score:
                best_score = score
                best_id = sid
        if best_id is None:
            return None
        return best_id, student_names.get(best_id, best_id), best_score

    def _gate_and_preroll(self, samples: np.ndarray) -> Optional[np.ndarray]:
        """Gate silence with Silero VAC (or RMS fallback) while preserving 0.6s pre-roll."""
        rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
        rms_dbfs = 20.0 * math.log10(max(rms, 1e-12))

        if self._vac is not None:
            events = self._vac(samples)
            self._vac_active = bool(self._vac.triggered) or any("start" in ev for ev in events)
            is_speech = self._vac_active
        else:
            is_speech = rms_dbfs > SPEECH_RMS_THRESHOLD_DBFS

        if is_speech:
            if self.first_speech_at is None:
                self.first_speech_at = float(self._clock())
            self._voiced_samples_seen = True
            self._silence_samples_after_speech = 0
            if self._preroll_chunks:
                parts = list(self._preroll_chunks)
                parts.append(samples)
                self._preroll_chunks.clear()
                self._preroll_samples = 0
                return np.concatenate(parts)
            return samples

        self._silence_samples_after_speech += int(samples.size)
        if self._voiced_samples_seen and self._silence_samples_after_speech <= SILENCE_HANGOVER_SAMPLES:
            return samples

        self._preroll_chunks.append(samples)
        self._preroll_samples += int(samples.size)
        while self._preroll_samples > PRE_ROLL_SAMPLES and len(self._preroll_chunks) > 1:
            removed = self._preroll_chunks.popleft()
            self._preroll_samples -= int(removed.size)
        return None

    def _maybe_prepare_vp_window(self, session: DefenseSession) -> tuple[bool, Optional[np.ndarray], dict[str, np.ndarray]]:
        total_samples = len(self.pcm_buffer) // 2
        centroids = session.enrolled_centroids()
        if self.embedder is None or not centroids:
            return False, None, centroids
        hop_elapsed = total_samples - self._last_vp_sample_count
        effective_hop = self._effective_vp_hop_samples()
        if (
            total_samples >= LIVE_VP_WINDOW_SAMPLES and hop_elapsed >= effective_hop
        ) or (
            self._last_vp_sample_count == 0
            and self.first_speech_at is not None
            and total_samples >= 400
        ):
            full_audio = self.full_audio_float32()
            candidate_window = full_audio[-LIVE_VP_WINDOW_SAMPLES:].copy()
            win_rms = float(np.sqrt(np.mean(np.square(candidate_window, dtype=np.float64))))
            if win_rms > 1e-4:
                self._last_vp_sample_count = total_samples
                return True, candidate_window, centroids
        return False, None, centroids

    def _build_live_update(self) -> Optional[LiveUpdateMessage]:
        committed_text = self._committed_text()
        if (committed_text or self.unstable_text) and self.first_speech_at is None:
            self.first_speech_at = float(self._clock())

        if not committed_text and not self.unstable_text and self.last_speaker_id is None:
            return None

        state_key = (
            committed_text,
            self.unstable_text,
            self.last_speaker_id,
            round(self.last_confidence, 3),
        )
        if state_key == self._last_emitted_state:
            return None
        self._last_emitted_state = state_key

        return LiveUpdateMessage(
            session_id=self.session_id,
            turn_id=self.turn_id,
            text=committed_text,
            unstable_text=self.unstable_text,
            speaker_id=self.last_speaker_id,
            speaker_name=self.last_speaker_name,
            confidence=round(_finite_float(self.last_confidence, low=0.0, high=1.0), 4),
            timestamp=round(_finite_float(self.duration_s, low=0.0), 4),
        )

    def ingest_audio_fast(self, pcm_bytes: bytes, session: DefenseSession) -> bool:
        """Non-blocking ingestion for async coalescing Pass 1 worker.

        Returns ``True`` when enough gated audio has accumulated for an ASR pass
        or when a live voiceprint hop is ready to run.
        """
        samples = self.append_pcm(pcm_bytes)
        if samples.size == 0:
            return False

        gated = self._gate_and_preroll(samples)
        asr_ready = False
        if gated is not None and self.asr_processor is not None:
            with self._pending_asr_lock:
                self._pending_asr_chunks.append(gated)
                self._pending_asr_samples += int(gated.size)
                asr_ready = self._pending_asr_samples >= max(1, self.asr_min_new_samples)

        total_samples = len(self.pcm_buffer) // 2
        vp_ready = False
        if self.embedder is not None and session.enrolled_centroids():
            hop_elapsed = total_samples - self._last_vp_sample_count
            effective_hop = self._effective_vp_hop_samples()
            vp_ready = (
                (total_samples >= LIVE_VP_WINDOW_SAMPLES and hop_elapsed >= effective_hop)
                or (
                    self._last_vp_sample_count == 0
                    and self.first_speech_at is not None
                    and total_samples >= 400
                )
            )
        return asr_ready or vp_ready

    async def flush_pass1_coalesced(self, session: DefenseSession) -> Optional[LiveUpdateMessage]:
        """Drain all coalesced gated audio and run one Pass 1 ASR + voiceprint step."""
        gated_audio: Optional[np.ndarray] = None
        if self.asr_processor is not None:
            with self._pending_asr_lock:
                if self._pending_asr_chunks:
                    gated_audio = (
                        self._pending_asr_chunks[0]
                        if len(self._pending_asr_chunks) == 1
                        else np.concatenate(self._pending_asr_chunks)
                    )
                    self._pending_asr_chunks.clear()
                    self._pending_asr_samples = 0

        should_run_vp, vp_window, centroids = self._maybe_prepare_vp_window(session)
        tasks: list[Any] = []
        if gated_audio is not None:
            tasks.append(
                asyncio.to_thread(self._run_asr_step, gated_audio, self.duration_s, True)
            )
        if should_run_vp and vp_window is not None:
            telemetry_snapshot = self._snapshot_visual_telemetry()
            tasks.append(
                asyncio.to_thread(
                    self._run_voiceprint_step,
                    vp_window,
                    centroids,
                    session.student_names(),
                    telemetry_snapshot,
                    session.enrolled_exemplars(),
                )
            )

        if tasks:
            results = await asyncio.gather(*tasks)
            if should_run_vp and vp_window is not None:
                vp_result = results[-1]
                if vp_result is not None:
                    self.last_speaker_id, self.last_speaker_name, self.last_confidence = vp_result

        return self._build_live_update()

    async def process_audio_chunk(
        self,
        pcm_bytes: bytes,
        session: DefenseSession,
    ) -> Optional[LiveUpdateMessage]:
        """Ingest a binary PCM chunk, run Pass 1 ASR + live voiceprint, and emit ``live_update``."""
        samples = self.append_pcm(pcm_bytes)
        if samples.size == 0:
            return None

        gated = (
            await asyncio.to_thread(self._gate_and_preroll, samples)
            if self._vac is not None
            else self._gate_and_preroll(samples)
        )
        feed_asr = gated is not None and self.asr_processor is not None
        run_asr_iter = False
        if feed_asr:
            self._samples_since_asr += int(gated.size)
            if self._samples_since_asr >= self.asr_min_new_samples:
                self._samples_since_asr = 0
                run_asr_iter = True

        should_run_vp, vp_window, centroids = self._maybe_prepare_vp_window(session)

        tasks: list[Any] = []
        if feed_asr and gated is not None:
            tasks.append(
                asyncio.to_thread(self._run_asr_step, gated, self.duration_s, run_asr_iter)
            )
        if should_run_vp and vp_window is not None:
            telemetry_snapshot = self._snapshot_visual_telemetry()
            tasks.append(
                asyncio.to_thread(
                    self._run_voiceprint_step,
                    vp_window,
                    centroids,
                    session.student_names(),
                    telemetry_snapshot,
                    session.enrolled_exemplars(),
                )
            )

        if tasks:
            results = await asyncio.gather(*tasks)
            if should_run_vp and vp_window is not None:
                vp_result = results[-1]
                if vp_result is not None:
                    self.last_speaker_id, self.last_speaker_name, self.last_confidence = vp_result

        return self._build_live_update()

    def _finish_asr_sync(self) -> None:
        if self.asr_processor is None or not hasattr(self.asr_processor, "finish"):
            return
        with self._asr_lock:
            result = self.asr_processor.finish()
            if isinstance(result, tuple) and len(result) >= 1 and result[0]:
                final_tokens = list(result[0])
                final_text = " ".join(str(getattr(t, "text", "") or "") for t in final_tokens)
                if not is_whisper_hallucination(final_text):
                    self.committed_tokens.extend(final_tokens)
            self.unstable_text = ""

    async def end_turn(
        self,
        session: DefenseSession,
        *,
        refiner: Optional[Any] = None,
        secret: Optional[str] = None,
        dev_no_auth: bool = False,
    ) -> TurnFinalMessage:
        """Finalize the turn via Pass 2 ``refiner`` or Chặng 2 Pass-1 signed fallback."""
        if self.phase != TurnPhase.ACTIVE:
            raise RuntimeError(f"Cannot end turn in phase {self.phase.value!r}.")
        self.phase = TurnPhase.FINALIZING

        refiner_runs_full_asr = refiner is not None and (
            getattr(refiner, "asr_fn", None) is not None
            or getattr(refiner, "whisper_model", None) is not None
            or getattr(getattr(refiner, "config", None), "transcription", True) is not False
        )
        if not refiner_runs_full_asr:
            await asyncio.to_thread(self._finish_asr_sync)

        if refiner is not None:
            refined = refiner.refine_turn(
                self,
                session,
                secret=secret,
                dev_no_auth=dev_no_auth,
            )
            if inspect.isawaitable(refined):
                refined = await refined
            message = (
                TurnFinalMessage.model_validate(refined)
                if isinstance(refined, dict)
                else refined
            )
            self.phase = TurnPhase.ENDED
            return message

        duration_s = round(_finite_float(self.duration_s, low=0.0), 4)
        response_latency_s = (
            round(_finite_float(self.first_speech_at - self.started_at, low=0.0), 4)
            if self.first_speech_at is not None
            else 0.0
        )

        words: list[WordTimestamp] = []
        for token in self.committed_tokens:
            raw_word = str(getattr(token, "text", "") or "").strip()
            if not raw_word:
                continue
            w_start = _finite_float(getattr(token, "start", 0.0), default=0.0, low=0.0)
            w_end = _finite_float(getattr(token, "end", w_start), default=w_start, low=w_start)
            w_prob = _finite_float(
                getattr(token, "probability", 0.0),
                default=0.0,
                low=0.0,
                high=1.0,
            )
            words.append(
                WordTimestamp(
                    word=raw_word,
                    start=round(w_start, 4),
                    end=round(w_end, 4),
                    prob=round(w_prob, 4),
                )
            )

        full_text = self._committed_text()
        utterances: list[TurnUtterance] = []
        if full_text:
            utt_start = words[0].start if words else 0.0
            utt_end = words[-1].end if words else duration_s
            utt_end = max(utt_start, utt_end)
            conf = round(_finite_float(self.last_confidence, low=0.0, high=1.0), 4)
            utterances.append(
                TurnUtterance(
                    student_id=self.last_speaker_id,
                    student_name=self.last_speaker_name,
                    text=full_text,
                    start=utt_start,
                    end=utt_end,
                    confidence=conf,
                    is_overlap=False,
                    overlap_speakers=[],
                    fusion_alpha=1.0 if not self.visual_telemetry else 0.8,
                    words=words,
                )
            )

        student_metrics: dict[str, StudentMetrics] = {}
        silent_students: list[str] = []
        for sid in session.students:
            sid_utts = [u for u in utterances if u.student_id == sid]
            if not sid_utts:
                silent_students.append(sid)
                student_metrics[sid] = StudentMetrics()
            else:
                speaking_dur = sum(max(0.0, u.end - u.start) for u in sid_utts)
                word_cnt = sum(len(u.words) if u.words else len(u.text.split()) for u in sid_utts)
                avg_conf = sum(u.confidence for u in sid_utts) / float(len(sid_utts))
                student_metrics[sid] = StudentMetrics(
                    speaking_duration_s=round(speaking_dur, 4),
                    utterance_count=len(sid_utts),
                    word_count=word_cnt,
                    overlap_count=0,
                    avg_confidence=round(avg_conf, 4),
                )

        payload = TurnFinalPayload(
            session_id=self.session_id,
            turn_id=self.turn_id,
            duration_s=duration_s,
            response_latency_s=response_latency_s,
            utterances=utterances,
            student_metrics=student_metrics,
            silent_students=silent_students,
            overlap_duration_s=0.0,
            external_noise_segments=[],
            mic_integrity_alerts=self.snapshot_mic_integrity_alerts(),
            pass2_latency_ms=0.0,
        )
        signature = sign_turn_final(payload, secret=secret, dev_no_auth=dev_no_auth)
        self.phase = TurnPhase.ENDED
        return TurnFinalMessage(payload=payload, signature=signature)

    def cancel_turn(self) -> None:
        """Abort the active turn, discard buffered data, and emit nothing."""
        if self.phase == TurnPhase.CANCELLED:
            return
        self.phase = TurnPhase.CANCELLED
        self.pcm_buffer.clear()
        self._pending_odd_byte = b""
        with self._telemetry_lock:
            self.visual_telemetry.clear()
        with self._alerts_lock:
            self.mic_integrity_alerts.clear()
        self.committed_tokens.clear()
        self.unstable_text = ""
        self.asr_processor = None
