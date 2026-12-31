"""Pass 2 TurnRefiner: parallel full-turn ASR + segmentation, AV fusion, smoothing, EMA, and signing."""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from whisperlivekit.config import WhisperLiveKitConfig
from whisperlivekit.pace.auth import sign_turn_final
from whisperlivekit.pace.av_fusion import AudioVisualFusion, FusedSegment
from whisperlivekit.pace.fluency_metrics import compute_response_latency_s, compute_turn_metrics
from whisperlivekit.pace.live_turn import TurnState, is_whisper_hallucination
from whisperlivekit.pace.schemas import (
    ExternalNoiseSegment,
    StudentMetrics,
    TurnFinalMessage,
    TurnFinalPayload,
    TurnUtterance,
    WordTimestamp,
)
from whisperlivekit.pace.segmentation import (
    AudioSegment,
    PyannoteSegmenter,
    SileroChangePointSegmenter,
    TurnSegmenter,
    create_segmenter,
)
from whisperlivekit.pace.session_store import DefenseSession
from whisperlivekit.pace.speaker_refiner import (
    refine_with_in_turn_anchors,
    smooth_short_bursts,
)
from whisperlivekit.pace.voiceprint import (
    EMA_MIN_BEST_SCORE,
    EMA_MIN_DURATION_S,
    SAMPLE_RATE,
    SpeakerEmbedder,
    cosine_similarity,
    maybe_adapt_ema,
)
from whisperlivekit.timed_objects import PUNCTUATION_MARKS

logger = logging.getLogger(__name__)

EXEMPLAR_MIN_DURATION_S = 2.5
EXEMPLAR_MIN_BEST_SCORE = 0.45
EXEMPLAR_MIN_MARGIN = 0.18

_PUNCT_SPACE_RE = re.compile(r"\s+([,.;:!?。！？])")
_TRAILING_QUOTE_CHARS = "\"')]}»”’"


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


def _ends_with_sentence_punctuation(word_text: str) -> bool:
    stripped = word_text.strip().rstrip(_TRAILING_QUOTE_CHARS)
    if not stripped:
        return False
    return stripped[-1] in PUNCTUATION_MARKS


def _join_words_clean(words: Sequence[WordTimestamp]) -> str:
    tokens = [w.word.strip() for w in words if w.word and w.word.strip()]
    if not tokens:
        return ""
    joined = " ".join(tokens)
    return _PUNCT_SPACE_RE.sub(r"\1", joined).strip()


@dataclass
class _ResolvedWhisperASR:
    model: Any
    lock: threading.Lock
    source: str  # "injected" | "faster_whisper_asr" | "simul_fw_encoder" | "lazy_cached"


@dataclass
class _AlignedWord:
    word: WordTimestamp
    segment: FusedSegment
    student_id: Optional[str]
    student_name: Optional[str]
    confidence: float
    fusion_alpha: float
    is_overlap: bool
    overlap_speakers: list[str]


class TurnRefiner:
    """Pass 2 orchestrator converting buffered turn audio + telemetry into signed ``turn_final``."""

    def __init__(
        self,
        *,
        config: Optional[WhisperLiveKitConfig] = None,
        transcription_engine: Optional[Any] = None,
        embedder: Optional[SpeakerEmbedder] = None,
        segmenter: Optional[TurnSegmenter] = None,
        av_fusion: Optional[AudioVisualFusion] = None,
        whisper_model: Optional[Any] = None,
        asr_fn: Optional[Callable[..., Any]] = None,
        model_size: Optional[str] = None,
        ema_alpha: float = 0.1,
        sentence_pause_s: float = 0.8,
        min_switch_words: int = 3,
        min_switch_duration_s: float = 1.2,
    ) -> None:
        self.config = config
        self.transcription_engine = transcription_engine
        self.embedder = embedder
        backend = (
            getattr(config, "pace_segmentation_backend", "auto")
            if config is not None
            else "auto"
        )
        self.segmenter_configured: str = str(backend)
        self.last_segmenter_fallback_reason: Optional[str] = None
        if segmenter is not None:
            self.segmenter: TurnSegmenter = segmenter
        else:
            self.segmenter = create_segmenter(backend=backend, embedder=embedder)
            if backend == "auto" and getattr(self.segmenter, "name", "") != "pyannote":
                ok, reason = PyannoteSegmenter.is_available()
                self.last_segmenter_fallback_reason = reason if not ok else "fallback_to_silero"
        self.av_fusion: AudioVisualFusion = av_fusion if av_fusion is not None else AudioVisualFusion()
        self.whisper_model = whisper_model
        self.asr_fn = asr_fn
        self.model_size = model_size
        self.ema_alpha = float(ema_alpha)
        self.sentence_pause_s = max(0.1, float(sentence_pause_s))
        self.min_switch_words = max(1, int(min_switch_words))
        self.min_switch_duration_s = max(0.1, float(min_switch_duration_s))

        self._resolve_lock = threading.Lock()
        self._injected_model_lock = threading.Lock()
        self._cached_model_lock = threading.Lock()
        self._cached_whisper_model: Optional[Any] = None

    @staticmethod
    def _normalize_language(lang: Optional[str]) -> Optional[str]:
        if lang is None:
            return None
        cleaned = str(lang).strip()
        if not cleaned or cleaned.lower() == "auto":
            return None
        return cleaned

    def _effective_language(
        self,
        turn_state: TurnState,
        session: DefenseSession,
    ) -> Optional[str]:
        turn_lang = self._normalize_language(turn_state.language)
        if turn_lang is not None:
            return turn_lang
        sess_lang = self._normalize_language(session.language)
        if sess_lang is not None:
            return sess_lang
        cfg_lang = self._normalize_language(
            getattr(self.config, "lan", None) if self.config is not None else None
        )
        return cfg_lang

    @staticmethod
    def _is_complete_ct2_encoder(asr: Any) -> bool:
        enc_path = getattr(asr, "_resolved_encoder_model_path", None)
        if not enc_path:
            return True
        path_obj = Path(str(enc_path))
        if not path_obj.is_dir():
            # Hub repo ID or file path -> allow unless explicitly missing decoder files in local dir
            return True
        return (path_obj / "model.bin").exists() or (path_obj / "decoder.bin").exists()

    def _resolve_whisper_asr(self) -> Optional[_ResolvedWhisperASR]:
        with self._resolve_lock:
            if self.whisper_model is not None:
                return _ResolvedWhisperASR(
                    self.whisper_model,
                    self._injected_model_lock,
                    "injected",
                )

            cfg = self.config
            raw_override = self.model_size or (
                getattr(cfg, "pace_asr_model_size", None) if cfg is not None else None
            )
            requested_override = (
                str(raw_override).strip()
                if isinstance(raw_override, str) and raw_override.strip()
                else None
            )

            engine = self.transcription_engine
            raw_asr = getattr(engine, "asr", None) if engine is not None else None
            asr = getattr(raw_asr, "_asr", raw_asr) if raw_asr is not None else None

            # 1. Reuse FasterWhisperASR.model under shared _session_lock
            if asr is not None and getattr(asr, "model", None) is not None:
                model_obj = asr.model
                if asr.__class__.__name__ == "FasterWhisperASR" or (
                    hasattr(model_obj, "transcribe")
                    and "WhisperModel" in type(model_obj).__name__
                ):
                    engine_size = getattr(getattr(engine, "args", None), "model_size", None)
                    if requested_override is None or requested_override == engine_size:
                        lock = getattr(asr, "_session_lock", None)
                        if lock is None:
                            lock = threading.Lock()
                            asr._session_lock = lock
                        return _ResolvedWhisperASR(model_obj, lock, "faster_whisper_asr")

            # 2. Reuse full CTranslate2 SimulStreamingASR.fw_encoder under shared _session_lock
            if asr is not None and getattr(asr, "fw_encoder", None) is not None:
                engine_size = getattr(asr, "model_name", None) or getattr(
                    getattr(engine, "args", None), "model_size", None
                )
                if (
                    (requested_override is None or requested_override == engine_size)
                    and self._is_complete_ct2_encoder(asr)
                ):
                    lock = getattr(asr, "_session_lock", None)
                    if lock is None:
                        lock = threading.Lock()
                        asr._session_lock = lock
                    return _ResolvedWhisperASR(asr.fw_encoder, lock, "simul_fw_encoder")

            # M2 offline compatibility: if transcription=False with no WhisperModel and no
            # explicit Pass 2 model override, reuse Pass 1 committed_tokens without HF download.
            if (
                requested_override is None
                and cfg is not None
                and getattr(cfg, "transcription", True) is False
            ):
                return None

            # 3. Lazy cached fallback WhisperModel
            target_size = (
                requested_override
                or getattr(getattr(engine, "args", None), "model_size", None)
                or (getattr(cfg, "model_size", None) if cfg is not None else None)
                or "base"
            )
            cache_dir = getattr(getattr(engine, "args", None), "model_cache_dir", None) or (
                getattr(cfg, "model_cache_dir", None) if cfg is not None else None
            )
            if self._cached_whisper_model is None:
                from faster_whisper import WhisperModel

                self._cached_whisper_model = WhisperModel(
                    target_size,
                    device="auto",
                    compute_type="auto",
                    download_root=cache_dir,
                )
            return _ResolvedWhisperASR(
                self._cached_whisper_model,
                self._cached_model_lock,
                "lazy_cached",
            )

    @staticmethod
    def _tokens_to_words(tokens: Sequence[Any], duration_s: float) -> list[WordTimestamp]:
        words: list[WordTimestamp] = []
        for tok in tokens:
            text = str(getattr(tok, "text", "") or "").strip()
            if not text:
                continue
            w_start = _finite_float(getattr(tok, "start", 0.0), default=0.0, low=0.0, high=duration_s)
            w_end = _finite_float(
                getattr(tok, "end", w_start),
                default=w_start,
                low=w_start,
                high=duration_s,
            )
            w_prob = _finite_float(getattr(tok, "probability", 0.0), default=0.0, low=0.0, high=1.0)
            words.append(
                WordTimestamp(
                    word=text,
                    start=round(w_start, 4),
                    end=round(w_end, 4),
                    prob=round(w_prob, 4),
                )
            )
        words.sort(key=lambda item: (item.start, item.end))
        return words

    @staticmethod
    def _segments_to_words(raw_items: Sequence[Any], duration_s: float) -> list[WordTimestamp]:
        words: list[WordTimestamp] = []
        for item in raw_items:
            if isinstance(item, WordTimestamp):
                clean_w = item.word.strip()
                if not clean_w:
                    continue
                ws = _finite_float(item.start, low=0.0, high=duration_s)
                we = _finite_float(item.end, default=ws, low=ws, high=duration_s)
                wp = _finite_float(item.prob, default=0.0, low=0.0, high=1.0)
                words.append(
                    WordTimestamp(word=clean_w, start=round(ws, 4), end=round(we, 4), prob=round(wp, 4))
                )
                continue

            no_speech = _finite_float(getattr(item, "no_speech_prob", 0.0), default=0.0, low=0.0, high=1.0)
            if no_speech > 0.85:
                continue
            avg_logprob = getattr(item, "avg_logprob", None)
            if avg_logprob is not None:
                try:
                    lp = float(avg_logprob)
                    if math.isfinite(lp) and no_speech > 0.6 and lp < -0.8:
                        continue
                except (TypeError, ValueError):
                    pass
            compression_ratio = getattr(item, "compression_ratio", None)
            if compression_ratio is not None:
                try:
                    cr = float(compression_ratio)
                    if math.isfinite(cr) and cr > 2.4:
                        continue
                except (TypeError, ValueError):
                    pass

            seg_words = getattr(item, "words", None)
            raw_seg_text = str(getattr(item, "text", "") or "").strip()
            if not raw_seg_text and seg_words:
                raw_seg_text = " ".join(str(getattr(w, "word", "") or "").strip() for w in seg_words)
            if is_whisper_hallucination(raw_seg_text):
                continue
            if seg_words:
                for w in seg_words:
                    clean_w = str(getattr(w, "word", "") or "").strip()
                    if not clean_w:
                        continue
                    ws = _finite_float(getattr(w, "start", 0.0), default=0.0, low=0.0, high=duration_s)
                    we = _finite_float(getattr(w, "end", ws), default=ws, low=ws, high=duration_s)
                    wp = _finite_float(
                        getattr(w, "probability", getattr(w, "prob", 0.0)),
                        default=0.0,
                        low=0.0,
                        high=1.0,
                    )
                    words.append(
                        WordTimestamp(
                            word=clean_w,
                            start=round(ws, 4),
                            end=round(we, 4),
                            prob=round(wp, 4),
                        )
                    )
            else:
                seg_text = str(getattr(item, "text", "") or "").strip()
                if not seg_text:
                    continue
                parts = seg_text.split()
                s_start = _finite_float(getattr(item, "start", 0.0), default=0.0, low=0.0, high=duration_s)
                s_end = _finite_float(
                    getattr(item, "end", duration_s),
                    default=duration_s,
                    low=s_start,
                    high=duration_s,
                )
                span = max(0.0, s_end - s_start)
                step = span / float(len(parts)) if parts else 0.0
                for idx, tok_text in enumerate(parts):
                    ws = s_start + idx * step
                    we = s_start + (idx + 1) * step if step > 0 else s_end
                    words.append(
                        WordTimestamp(
                            word=tok_text,
                            start=round(ws, 4),
                            end=round(max(ws, we), 4),
                            prob=0.5,
                        )
                    )

        words.sort(key=lambda item: (item.start, item.end))
        return words

    def _invoke_asr_fn(
        self,
        audio_16k: np.ndarray,
        effective_lang: Optional[str],
        initial_prompt: Optional[str],
    ) -> Sequence[Any]:
        assert self.asr_fn is not None
        sig = inspect.signature(self.asr_fn)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if has_var_kw or ("language" in params and "initial_prompt" in params):
            return list(
                self.asr_fn(
                    audio_16k,
                    language=effective_lang,
                    initial_prompt=initial_prompt,
                )
            )
        return list(self.asr_fn(audio_16k, effective_lang, initial_prompt))

    def _run_full_asr_sync(
        self,
        audio_16k: np.ndarray,
        turn_state: TurnState,
        session: DefenseSession,
        duration_s: float,
    ) -> list[WordTimestamp]:
        effective_lang = self._effective_language(turn_state, session)
        initial_prompt = turn_state.prompt_context

        if self.asr_fn is not None:
            raw_items = self._invoke_asr_fn(audio_16k, effective_lang, initial_prompt)
            return self._segments_to_words(raw_items, duration_s)

        resolved = self._resolve_whisper_asr()
        if resolved is None:
            return self._tokens_to_words(turn_state.committed_tokens, duration_s)

        # Materialize lazy generator INSIDE lock so CTranslate2 model is never accessed concurrently.
        transcribe_kwargs: dict[str, Any] = {
            "language": effective_lang,
            "initial_prompt": initial_prompt,
            "beam_size": 5,
            "word_timestamps": True,
            "condition_on_previous_text": False,
        }
        try:
            sig_params = inspect.signature(resolved.model.transcribe).parameters
        except (TypeError, ValueError):
            sig_params = {}
        optional_kwargs: dict[str, Any] = {
            "vad_filter": True,
            "vad_parameters": {
                "threshold": 0.35,
                "min_speech_duration_ms": 150,
                "min_silence_duration_ms": 350,
                "speech_pad_ms": 400,
            },
            "repetition_penalty": 1.1,
            "no_speech_threshold": 0.6,
            "compression_ratio_threshold": 2.2,
            "log_prob_threshold": -1.0,
            "hallucination_silence_threshold": 1.0,
        }
        if session.domain_terms:
            optional_kwargs["hotwords"] = ", ".join(session.domain_terms)
        for key, val in optional_kwargs.items():
            if key in sig_params:
                transcribe_kwargs[key] = val

        with resolved.lock:
            segments_iter, _info = resolved.model.transcribe(audio_16k, **transcribe_kwargs)
            raw_segments = list(segments_iter)

        return self._segments_to_words(raw_segments, duration_s)

    @staticmethod
    def _refine_segments_with_asr_boundaries(
        segments: Sequence[AudioSegment],
        words: Sequence[WordTimestamp],
        duration_s: float,
        *,
        min_split_seg_s: float = 1.4,
        min_clause_s: float = 0.55,
        pause_split_s: float = 0.35,
    ) -> list[AudioSegment]:
        if not segments or not words:
            return list(segments)

        refined: list[AudioSegment] = []
        for seg in segments:
            if seg.is_overlap or seg.duration_s < min_split_seg_s:
                refined.append(seg)
                continue

            seg_words = [
                w
                for w in words
                if seg.start <= 0.5 * (w.start + w.end) <= seg.end
            ]
            if len(seg_words) < 2:
                refined.append(seg)
                continue

            cut_points: list[float] = []
            last_cut = seg.start
            for idx in range(len(seg_words) - 1):
                cur_w = seg_words[idx]
                nxt_w = seg_words[idx + 1]
                is_punct = _ends_with_sentence_punctuation(cur_w.word)
                is_pause = (nxt_w.start - cur_w.end) >= pause_split_s
                if not (is_punct or is_pause):
                    continue
                cut_t = min(max(cur_w.end, 0.5 * (cur_w.end + nxt_w.start)), nxt_w.start)
                if (cut_t - last_cut) >= min_clause_s and (seg.end - cut_t) >= min_clause_s:
                    cut_points.append(max(0.0, min(duration_s, cut_t)))
                    last_cut = cut_t

            if not cut_points:
                refined.append(seg)
                continue

            cur_start = seg.start
            for cp in cut_points:
                refined.append(
                    AudioSegment(
                        start=cur_start,
                        end=cp,
                        is_overlap=False,
                        speaker_label=seg.speaker_label,
                        confidence=seg.confidence,
                    )
                )
                cur_start = cp
            refined.append(
                AudioSegment(
                    start=cur_start,
                    end=seg.end,
                    is_overlap=False,
                    speaker_label=seg.speaker_label,
                    confidence=seg.confidence,
                )
            )
        return refined

    @classmethod
    def _split_unpunctuated_switches(
        cls,
        segments: Sequence[AudioSegment],
        words: Sequence[WordTimestamp],
        audio_16k: np.ndarray,
        embedder: Optional[SpeakerEmbedder],
        enrolled_centroids: dict[str, np.ndarray],
        duration_s: float,
        *,
        min_seg_s: float = 2.2,
        min_half_s: float = 0.9,
        min_acoustic_dist: float = 0.45,
        min_margin: float = 0.08,
        max_depth: int = 1,
    ) -> list[AudioSegment]:
        if (
            not segments
            or not words
            or embedder is None
            or len(enrolled_centroids) < 2
            or audio_16k.size < 400
        ):
            return list(segments)

        def _score_slice(start_s: float, end_s: float) -> Optional[tuple[np.ndarray, str, float]]:
            s_i = max(0, min(audio_16k.size, int(round(start_s * SAMPLE_RATE))))
            e_i = max(s_i, min(audio_16k.size, int(round(end_s * SAMPLE_RATE))))
            sl = audio_16k[s_i:e_i]
            if sl.size < 400:
                return None
            rms = float(np.sqrt(np.mean(np.square(sl, dtype=np.float64))))
            if not math.isfinite(rms) or rms < 1e-6:
                return None
            emb = embedder.embed(sl)
            ranked = sorted(
                ((sid, cosine_similarity(emb, c)) for sid, c in enrolled_centroids.items()),
                key=lambda kv: kv[1],
                reverse=True,
            )
            if len(ranked) < 2:
                return None
            return emb, ranked[0][0], float(ranked[0][1] - ranked[1][1])

        def _recurse(seg: AudioSegment, depth: int) -> list[AudioSegment]:
            if seg.is_overlap or seg.duration_s < min_seg_s:
                return [seg]
            seg_words = [
                w for w in words if seg.start <= 0.5 * (w.start + w.end) <= seg.end
            ]
            if len(seg_words) < 4:
                return [seg]

            raw_cuts: list[float] = []
            for idx in range(len(seg_words) - 1):
                cur_w = seg_words[idx]
                nxt_w = seg_words[idx + 1]
                cut_t = min(max(cur_w.end, 0.5 * (cur_w.end + nxt_w.start)), nxt_w.start)
                if (cut_t - seg.start) >= min_half_s and (seg.end - cut_t) >= min_half_s:
                    raw_cuts.append(max(0.0, min(duration_s, cut_t)))
            if not raw_cuts:
                return [seg]

            if len(raw_cuts) > 10:
                idxs = np.linspace(0, len(raw_cuts) - 1, 10, dtype=int)
                candidates = [raw_cuts[int(i)] for i in idxs]
            else:
                candidates = raw_cuts

            best_cut: Optional[float] = None
            best_score = -1.0
            for cut_t in candidates:
                left = _score_slice(seg.start, cut_t)
                right = _score_slice(cut_t, seg.end)
                if left is None or right is None:
                    continue
                emb_l, spk_l, margin_l = left
                emb_r, spk_r, margin_r = right
                if spk_l == spk_r:
                    continue
                dist = 1.0 - cosine_similarity(emb_l, emb_r)
                if dist < min_acoustic_dist or margin_l < min_margin or margin_r < min_margin:
                    continue
                score = dist + 0.5 * (margin_l + margin_r)
                if score > best_score:
                    best_score = score
                    best_cut = cut_t

            if best_cut is None:
                return [seg]

            left_seg = AudioSegment(
                start=seg.start,
                end=best_cut,
                is_overlap=False,
                speaker_label=seg.speaker_label,
                confidence=seg.confidence,
            )
            right_seg = AudioSegment(
                start=best_cut,
                end=seg.end,
                is_overlap=False,
                speaker_label=seg.speaker_label,
                confidence=seg.confidence,
            )
            if depth < max_depth:
                out: list[AudioSegment] = []
                out.extend(_recurse(left_seg, depth + 1) if left_seg.duration_s >= 2.6 else [left_seg])
                out.extend(_recurse(right_seg, depth + 1) if right_seg.duration_s >= 2.6 else [right_seg])
                return out
            return [left_seg, right_seg]

        result: list[AudioSegment] = []
        for s in segments:
            result.extend(_recurse(s, 0))
        return result

    def _run_segmentation_sync(self, audio_16k: np.ndarray) -> list[AudioSegment]:
        try:
            return self.segmenter.segment(audio_16k, sample_rate=SAMPLE_RATE)
        except Exception as exc:
            if getattr(self.segmenter, "name", "") == "pyannote":
                self.last_segmenter_fallback_reason = f"pyannote runtime error: {type(exc).__name__}: {exc}"
                logger.warning(
                    "Pyannote segmentation failed at runtime (%s); falling back to SileroChangePointSegmenter",
                    exc,
                )
                self.segmenter = SileroChangePointSegmenter(embedder=self.embedder)
                return self.segmenter.segment(audio_16k, sample_rate=SAMPLE_RATE)
            raise

    @staticmethod
    def _word_in_noise(
        word: WordTimestamp,
        noise_segments: Sequence[ExternalNoiseSegment],
    ) -> bool:
        mid = 0.5 * (word.start + word.end)
        return any(ns.start <= mid <= ns.end for ns in noise_segments)

    @staticmethod
    def _match_word_to_segment(
        word: WordTimestamp,
        segments: Sequence[FusedSegment],
    ) -> FusedSegment:
        best_seg = segments[0]
        best_overlap = -1.0
        for seg in segments:
            overlap = min(word.end, seg.end) - max(word.start, seg.start)
            if overlap > best_overlap:
                best_overlap = overlap
                best_seg = seg
        if best_overlap > 0.0:
            return best_seg

        mid = 0.5 * (word.start + word.end)
        best_dist = float("inf")
        for seg in segments:
            if mid < seg.start:
                dist = seg.start - mid
            elif mid > seg.end:
                dist = mid - seg.end
            else:
                dist = 0.0
            if dist < best_dist:
                best_dist = dist
                best_seg = seg
        return best_seg

    def _smooth_by_sentence_boundaries(
        self,
        aligned: list[_AlignedWord],
        student_names: dict[str, str],
    ) -> list[_AlignedWord]:
        if not aligned:
            return []

        # Partition into sentence / pause / overlap-bounded groups
        groups: list[list[_AlignedWord]] = [[aligned[0]]]
        for item in aligned[1:]:
            prev = groups[-1][-1]
            pause_gap = item.word.start - prev.word.end
            boundary = (
                _ends_with_sentence_punctuation(prev.word.word)
                or pause_gap >= self.sentence_pause_s
                or item.is_overlap != prev.is_overlap
            )
            if boundary:
                groups.append([item])
            else:
                groups[-1].append(item)

        smoothed: list[_AlignedWord] = []
        for group in groups:
            if any(entry.is_overlap for entry in group):
                smoothed.extend(group)
                continue

            weights: dict[str, float] = {}
            for entry in group:
                if entry.student_id is None:
                    continue
                dur = max(0.05, entry.word.end - entry.word.start)
                conf = max(0.1, entry.confidence)
                weights[entry.student_id] = weights.get(entry.student_id, 0.0) + dur * conf

            if len(weights) <= 1:
                smoothed.extend(group)
                continue

            majority_sid = max(weights.items(), key=lambda kv: kv[1])[0]
            majority_name = student_names.get(majority_sid, majority_sid)

            # Preserve substantial contiguous speaker switches inside long unpunctuated clauses,
            # while smoothing brief jitter/boundary flips to the sentence majority speaker.
            runs: list[list[_AlignedWord]] = [[group[0]]]
            for entry in group[1:]:
                if entry.student_id == runs[-1][-1].student_id:
                    runs[-1].append(entry)
                else:
                    runs.append([entry])

            for run in runs:
                run_sid = run[0].student_id
                run_dur = max(0.0, run[-1].word.end - run[0].word.start)
                keep_switch = (
                    run_sid is not None
                    and len(run) >= self.min_switch_words
                    and run_dur >= self.min_switch_duration_s
                )
                if keep_switch or run_sid == majority_sid:
                    smoothed.extend(run)
                else:
                    for entry in run:
                        smoothed.append(
                            _AlignedWord(
                                word=entry.word,
                                segment=entry.segment,
                                student_id=majority_sid,
                                student_name=majority_name,
                                confidence=entry.confidence,
                                fusion_alpha=entry.fusion_alpha,
                                is_overlap=False,
                                overlap_speakers=[],
                            )
                        )
        return smoothed

    @staticmethod
    def _coalesce_utterances(aligned: Sequence[_AlignedWord]) -> list[TurnUtterance]:
        if not aligned:
            return []

        buckets: list[list[_AlignedWord]] = [[aligned[0]]]
        for entry in aligned[1:]:
            prev = buckets[-1][-1]
            same_key = (
                entry.student_id == prev.student_id
                and entry.is_overlap == prev.is_overlap
                and tuple(entry.overlap_speakers) == tuple(prev.overlap_speakers)
            )
            gap = entry.word.start - prev.word.end
            if same_key and gap < 1.0 and not _ends_with_sentence_punctuation(prev.word.word):
                buckets[-1].append(entry)
            else:
                buckets.append([entry])

        utterances: list[TurnUtterance] = []
        for bucket in buckets:
            words = [item.word for item in bucket]
            text = _join_words_clean(words)
            if not text:
                continue
            u_start = round(_finite_float(words[0].start, low=0.0), 4)
            u_end = round(_finite_float(words[-1].end, default=u_start, low=u_start), 4)

            total_w = 0.0
            conf_sum = 0.0
            alpha_sum = 0.0
            for item in bucket:
                w_dur = max(0.05, item.word.end - item.word.start)
                total_w += w_dur
                conf_sum += w_dur * item.confidence
                alpha_sum += w_dur * item.fusion_alpha

            avg_conf = round(
                _finite_float(conf_sum / max(total_w, 1e-9), low=0.0, high=1.0), 4
            )
            avg_alpha = round(
                _finite_float(alpha_sum / max(total_w, 1e-9), low=0.0, high=1.0), 4
            )
            first = bucket[0]
            utterances.append(
                TurnUtterance(
                    student_id=first.student_id,
                    student_name=first.student_name,
                    text=text,
                    start=u_start,
                    end=u_end,
                    confidence=avg_conf,
                    is_overlap=first.is_overlap,
                    overlap_speakers=list(first.overlap_speakers),
                    fusion_alpha=avg_alpha,
                    words=words,
                )
            )
        return utterances

    def _run_ema_adaptation(
        self,
        fused_segments: Sequence[FusedSegment],
        session: DefenseSession,
    ) -> None:
        current_centroids = session.enrolled_centroids()
        for seg in fused_segments:
            if (
                seg.student_id is None
                or seg.is_overlap
                or seg.embedding is None
            ):
                continue
            centroid = current_centroids.get(seg.student_id)
            if centroid is None:
                continue
            if seg.audio_scores:
                max_audio_score = max(seg.audio_scores.values())
                student_audio_score = seg.audio_scores.get(seg.student_id, 0.0)
                if student_audio_score + 1e-9 < max_audio_score:
                    continue

            # Room-adapted exemplar collection (works even at lower noisy-room cosines)
            margin = float(seg.best_audio_score) - float(seg.second_best_audio_score)
            if (
                seg.duration_s >= EXEMPLAR_MIN_DURATION_S
                and seg.best_audio_score >= EXEMPLAR_MIN_BEST_SCORE
                and margin + 1e-9 >= EXEMPLAR_MIN_MARGIN
            ):
                session.add_session_exemplar(seg.student_id, seg.embedding)

            # Strict 5-gate base centroid EMA adaptation
            if (
                seg.duration_s < EMA_MIN_DURATION_S
                or seg.best_audio_score < EMA_MIN_BEST_SCORE
            ):
                continue
            adapted = maybe_adapt_ema(
                centroid,
                seg.embedding,
                duration_s=seg.duration_s,
                is_overlap=seg.is_overlap,
                best_score=seg.best_audio_score,
                second_best_score=seg.second_best_audio_score,
                alpha=self.ema_alpha,
            )
            if adapted is not None:
                session.update_student_centroid(seg.student_id, adapted)
                current_centroids[seg.student_id] = adapted

    @staticmethod
    def _compute_metrics_and_silent(
        session: DefenseSession,
        utterances: Sequence[TurnUtterance],
    ) -> tuple[dict[str, StudentMetrics], list[str]]:
        student_metrics: dict[str, StudentMetrics] = {}
        silent_students: list[str] = []
        with session._lock:
            registered_ids = list(session.students.keys())

        for sid in registered_ids:
            sid_utts = [u for u in utterances if u.student_id == sid]
            sid_overlaps = [
                u
                for u in utterances
                if u.is_overlap and (u.student_id == sid or sid in u.overlap_speakers)
            ]
            if not sid_utts and not sid_overlaps:
                silent_students.append(sid)
                student_metrics[sid] = StudentMetrics()
            else:
                speaking_dur = sum(max(0.0, u.end - u.start) for u in sid_utts)
                word_cnt = sum(len(u.words) if u.words else len(u.text.split()) for u in sid_utts)
                avg_conf = (
                    sum(u.confidence for u in sid_utts) / float(len(sid_utts))
                    if sid_utts
                    else 0.0
                )
                student_metrics[sid] = StudentMetrics(
                    speaking_duration_s=round(_finite_float(speaking_dur, low=0.0), 4),
                    utterance_count=len(sid_utts),
                    word_count=word_cnt,
                    overlap_count=len(sid_overlaps),
                    avg_confidence=round(_finite_float(avg_conf, low=0.0, high=1.0), 4),
                )
        return student_metrics, silent_students

    async def refine_turn(
        self,
        turn_state: TurnState,
        session: DefenseSession,
        *,
        secret: Optional[str] = None,
        dev_no_auth: bool = False,
    ) -> TurnFinalMessage:
        """Run Pass 2 refinement and return a signed ``TurnFinalMessage``."""
        t0 = time.perf_counter()

        audio_16k = turn_state.full_audio_float32()
        duration_s = round(_finite_float(turn_state.duration_s, low=0.0), 4)
        response_latency_s = (
            round(_finite_float(turn_state.first_speech_at - turn_state.started_at, low=0.0), 4)
            if turn_state.first_speech_at is not None
            else 0.0
        )

        # Empty / ultra-short fast-path (< 400 samples = < 25ms @ 16kHz)
        if audio_16k.size < 400:
            student_metrics, silent_students = compute_turn_metrics(
                session=session,
                utterances=(),
                audio_16k=audio_16k,
                turn_duration_s=duration_s,
            )
            pass2_ms = round(_finite_float((time.perf_counter() - t0) * 1000.0, low=0.0), 2)
            payload = TurnFinalPayload(
                session_id=turn_state.session_id,
                turn_id=turn_state.turn_id,
                duration_s=duration_s,
                response_latency_s=response_latency_s,
                utterances=[],
                student_metrics=student_metrics,
                silent_students=silent_students,
                overlap_duration_s=0.0,
                external_noise_segments=[],
                mic_integrity_alerts=turn_state.snapshot_mic_integrity_alerts(),
                pass2_latency_ms=pass2_ms,
            )
            signature = sign_turn_final(payload, secret=secret, dev_no_auth=dev_no_auth)
            return TurnFinalMessage(payload=payload, signature=signature)

        telemetry = turn_state._snapshot_visual_telemetry()
        centroids = session.enrolled_centroids()
        exemplars = session.enrolled_exemplars()
        student_names = session.student_names()

        words, raw_segments = await asyncio.gather(
            asyncio.to_thread(
                self._run_full_asr_sync,
                audio_16k,
                turn_state,
                session,
                duration_s,
            ),
            asyncio.to_thread(self._run_segmentation_sync, audio_16k),
        )

        # If VAD returned nothing on low-energy speech while ASR produced words, provide a fallback span
        segments_for_fusion = list(raw_segments)
        if not segments_for_fusion and words:
            w_start = max(0.0, words[0].start)
            w_end = min(max(duration_s, w_start + 0.05), max(w_start + 0.05, words[-1].end))
            segments_for_fusion = [AudioSegment(start=w_start, end=w_end)]
        else:
            segments_for_fusion = self._refine_segments_with_asr_boundaries(
                segments_for_fusion,
                words,
                duration_s,
            )
            if self.embedder is not None and len(centroids) >= 2:
                segments_for_fusion = await asyncio.to_thread(
                    self._split_unpunctuated_switches,
                    segments_for_fusion,
                    words,
                    audio_16k,
                    self.embedder,
                    centroids,
                    duration_s,
                )

        fusion_result = await asyncio.to_thread(
            self.av_fusion.fuse,
            audio_16k=audio_16k,
            segments=segments_for_fusion,
            telemetry=telemetry,
            embedder=self.embedder,
            enrolled_centroids=centroids,
            student_names=student_names,
            turn_duration_s=duration_s,
            enrolled_exemplars=exemplars,
        )

        refined_segments = refine_with_in_turn_anchors(fusion_result.segments, student_names)
        refined_segments = smooth_short_bursts(refined_segments, student_names)

        # Filter words falling inside external_noise_segments
        speech_words = [
            w for w in words if not self._word_in_noise(w, fusion_result.external_noise_segments)
        ]

        utterances: list[TurnUtterance] = []
        if speech_words and refined_segments:
            aligned = [
                _AlignedWord(
                    word=w,
                    segment=(seg := self._match_word_to_segment(w, refined_segments)),
                    student_id=seg.student_id,
                    student_name=seg.student_name,
                    confidence=seg.confidence,
                    fusion_alpha=seg.fusion_alpha,
                    is_overlap=seg.is_overlap,
                    overlap_speakers=list(seg.overlap_speakers),
                )
                for w in speech_words
            ]
            smoothed = self._smooth_by_sentence_boundaries(aligned, student_names)
            utterances = self._coalesce_utterances(smoothed)

        # Run controlled EMA adaptation & room-exemplar capture on pre-smoothing clean segments
        self._run_ema_adaptation(refined_segments, session)

        first_speech_offset = (
            turn_state.first_speech_at - turn_state.started_at
            if turn_state.first_speech_at is not None
            else None
        )
        response_latency_s = compute_response_latency_s(
            first_speech_offset,
            utterances=utterances,
            vad_segments=raw_segments,
        )
        student_metrics, silent_students = compute_turn_metrics(
            session=session,
            utterances=utterances,
            audio_16k=audio_16k,
            vad_segments=raw_segments,
            telemetry=telemetry,
            turn_duration_s=duration_s,
        )
        pass2_ms = round(_finite_float((time.perf_counter() - t0) * 1000.0, low=0.0), 2)

        payload = TurnFinalPayload(
            session_id=turn_state.session_id,
            turn_id=turn_state.turn_id,
            duration_s=duration_s,
            response_latency_s=response_latency_s,
            utterances=utterances,
            student_metrics=student_metrics,
            silent_students=silent_students,
            overlap_duration_s=fusion_result.overlap_duration_s,
            external_noise_segments=fusion_result.external_noise_segments,
            mic_integrity_alerts=turn_state.snapshot_mic_integrity_alerts(),
            pass2_latency_ms=pass2_ms,
        )
        signature = sign_turn_final(payload, secret=secret, dev_no_auth=dev_no_auth)
        return TurnFinalMessage(payload=payload, signature=signature)
