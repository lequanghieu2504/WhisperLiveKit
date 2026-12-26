"""Confidence-gated Audio-Visual Late Fusion for Pass 2 speaker attribution."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np

from whisperlivekit.pace.live_turn import VisualTelemetrySample
from whisperlivekit.pace.schemas import ExternalNoiseSegment
from whisperlivekit.pace.voiceprint import (
    ENROLL_HOP_SECONDS,
    ENROLL_WINDOW_SECONDS,
    SAMPLE_RATE,
    SpeakerEmbedder,
    WeSpeakerOnnxEmbedder,
    cosine_similarity,
    extract_speech_segments,
    l2_normalize,
    score_student_prototypes,
)

MAX_LIP_MODULATION = 10.0
MIN_EXPAND_SAMPLES = int(0.5 * SAMPLE_RATE)  # 8000 samples (0.5s)
VAD_STRIP_MIN_S = 1.2
VAD_MIN_SPEECH_S = 0.45
VAD_MAX_SPEECH_RATIO = 0.88
MULTI_WINDOW_EMBED_MIN_S = 4.5
SESSION_CENTER_SHRINKAGE = 0.5
SESSION_CENTER_WEIGHT = 0.25
POSTERIOR_TEMPERATURE = 0.15
SIGNED_FALLBACK_MARGIN = 0.08


def calibrated_confidence(
    final_scores: dict[str, float],
    best_sid: Optional[str],
    best_final: float,
) -> float:
    """Compute calibrated posterior confidence in ``[0, 1]`` from fusion scores."""
    if best_sid is None:
        return 0.0
    bf = _finite_float(best_final, default=0.0, low=0.0, high=1.0)
    if len(final_scores) < 2:
        return round(bf, 4)
    vals = [
        _finite_float(v, default=0.0, low=0.0, high=1.0)
        for v in final_scores.values()
    ]
    top = max(vals)
    exps = [math.exp(max(-50.0, min(50.0, (v - top) / POSTERIOR_TEMPERATURE))) for v in vals]
    denom = max(sum(exps), 1e-12)
    best_val = _finite_float(final_scores.get(best_sid, 0.0), default=0.0, low=0.0, high=1.0)
    p_post = math.exp(max(-50.0, min(50.0, (best_val - top) / POSTERIOR_TEMPERATURE))) / denom
    evidence = _finite_float(bf / 0.50, default=0.0, low=0.0, high=1.0)
    return round(_finite_float(0.40 * bf + 0.60 * p_post * evidence, default=0.0, low=0.0, high=1.0), 4)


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


@dataclass
class FusedSegment:
    """Speech segment annotated with Audio-Visual Late Fusion attribution."""

    start: float
    end: float
    student_id: Optional[str] = None
    student_name: Optional[str] = None
    confidence: float = 0.0
    fusion_alpha: float = 1.0
    is_overlap: bool = False
    overlap_speakers: list[str] = field(default_factory=list)
    is_external_noise: bool = False
    best_audio_score: float = 0.0
    second_best_audio_score: float = 0.0
    embedding: Optional[np.ndarray] = None
    audio_scores: dict[str, float] = field(default_factory=dict)
    raw_audio_scores: dict[str, float] = field(default_factory=dict)
    visual_scores: dict[str, float] = field(default_factory=dict)
    final_scores: dict[str, float] = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class FusionResult:
    """Complete output of Pass 2 Audio-Visual Late Fusion across a turn."""

    segments: list[FusedSegment] = field(default_factory=list)
    external_noise_segments: list[ExternalNoiseSegment] = field(default_factory=list)
    overlap_duration_s: float = 0.0


class AudioVisualFusion:
    """Confidence-Gated Audio-Visual Late Fusion over a ``±150ms`` telemetry window."""

    def __init__(
        self,
        *,
        telemetry_window_ms: int = 150,
        short_segment_s: float = 1.5,
        high_audio_threshold: float = 0.65,
        audio_margin_threshold: float = 0.10,
        noise_audio_threshold: float = 0.35,
        lip_active_threshold: float = 0.5,
        lip_norm_scale: float = 2.5,
        overlap_score_threshold: float = 0.45,
        dual_audio_threshold: float = 0.50,
        dual_audio_margin: float = 0.08,
        alpha_audio_dominant: float = 0.80,
        alpha_visual_gated: float = 0.45,
        alpha_audio_only: float = 1.0,
    ) -> None:
        self.telemetry_window_ms = max(0, int(telemetry_window_ms))
        self.short_segment_s = max(0.0, float(short_segment_s))
        self.high_audio_threshold = float(high_audio_threshold)
        self.audio_margin_threshold = float(audio_margin_threshold)
        self.noise_audio_threshold = float(noise_audio_threshold)
        self.lip_active_threshold = float(lip_active_threshold)
        self.lip_norm_scale = max(1e-3, float(lip_norm_scale))
        self.overlap_score_threshold = float(overlap_score_threshold)
        self.dual_audio_threshold = float(dual_audio_threshold)
        self.dual_audio_margin = float(dual_audio_margin)
        self.alpha_audio_dominant = float(alpha_audio_dominant)
        self.alpha_visual_gated = float(alpha_visual_gated)
        self.alpha_audio_only = float(alpha_audio_only)

    @staticmethod
    def _select_time_extractor(
        telemetry: Sequence[VisualTelemetrySample],
        turn_duration_ms: float,
    ) -> Callable[[VisualTelemetrySample], float]:
        if not telemetry:
            return lambda s: float(s.t_ms)
        max_t = max(float(getattr(s, "t_ms", 0)) for s in telemetry)
        # Use client turn-relative t_ms when plausible; fall back to server_ms if epoch-scaled.
        if max_t <= max(turn_duration_ms + 5000.0, 60_000.0):
            return lambda s: float(s.t_ms)
        return lambda s: float(s.server_ms)

    @staticmethod
    def _unpack_segment(seg: Any) -> tuple[float, float, bool, float]:
        if isinstance(seg, tuple):
            start = _finite_float(seg[0], low=0.0)
            end = _finite_float(seg[1], default=start, low=start)
            is_overlap = bool(seg[2]) if len(seg) > 2 else False
            conf = _finite_float(seg[3], default=1.0, low=0.0, high=1.0) if len(seg) > 3 else 1.0
            return start, end, is_overlap, conf
        start = _finite_float(getattr(seg, "start", 0.0), low=0.0)
        end = _finite_float(getattr(seg, "end", start), default=start, low=start)
        is_overlap = bool(getattr(seg, "is_overlap", False))
        conf = _finite_float(getattr(seg, "confidence", 1.0), default=1.0, low=0.0, high=1.0)
        return start, end, is_overlap, conf

    @staticmethod
    def _extract_embedding_slice(
        audio_16k: np.ndarray,
        start_s: float,
        end_s: float,
        *,
        safe_left_s: Optional[float] = None,
        safe_right_s: Optional[float] = None,
    ) -> Optional[np.ndarray]:
        n_samples = int(audio_16k.size)
        if n_samples < 400:
            return None
        s_idx = max(0, min(n_samples, int(round(start_s * SAMPLE_RATE))))
        e_idx = max(s_idx, min(n_samples, int(round(end_s * SAMPLE_RATE))))
        seg_audio = audio_16k[s_idx:e_idx]
        if seg_audio.size == 0:
            return None
        seg_rms = float(np.sqrt(np.mean(np.square(seg_audio, dtype=np.float64))))
        if not math.isfinite(seg_rms) or seg_rms < 1e-6:
            return None

        # Safe symmetric expansion for short slices (< 0.5s) clamped by neighboring segments.
        if seg_audio.size < MIN_EXPAND_SAMPLES:
            bound_l = (
                max(0, min(s_idx, int(round(safe_left_s * SAMPLE_RATE))))
                if safe_left_s is not None
                else 0
            )
            bound_r = (
                max(e_idx, min(n_samples, int(round(safe_right_s * SAMPLE_RATE))))
                if safe_right_s is not None
                else n_samples
            )
            avail = bound_r - bound_l
            target = min(MIN_EXPAND_SAMPLES, avail)
            if target > seg_audio.size:
                need = target - seg_audio.size
                grow_l = min(need // 2, s_idx - bound_l)
                grow_r = min(need - grow_l, bound_r - e_idx)
                grow_l = min(need - grow_r, s_idx - bound_l)
                s_idx -= grow_l
                e_idx += grow_r
                seg_audio = audio_16k[s_idx:e_idx]

        if seg_audio.size >= 400:
            return seg_audio
        # Guard <400-sample segments by expanding a centered 400-sample window within turn audio.
        mid = (s_idx + e_idx) // 2
        half = 200
        left = max(0, mid - half)
        right = left + 400
        if right > n_samples:
            right = n_samples
            left = max(0, right - 400)
        expanded = audio_16k[left:right]
        return expanded if expanded.size >= 400 else None

    @staticmethod
    def _embed_segment(
        slice_audio: np.ndarray,
        embedder: SpeakerEmbedder,
        *,
        vad_fn: Optional[Callable[[np.ndarray], list[tuple[int, int]]]] = None,
    ) -> np.ndarray:
        work = slice_audio
        dur_s = work.size / float(SAMPLE_RATE)
        use_vad = vad_fn is not None or isinstance(embedder, WeSpeakerOnnxEmbedder)
        if use_vad and dur_s >= VAD_STRIP_MIN_S:
            try:
                regions = (
                    vad_fn(work)
                    if vad_fn is not None
                    else extract_speech_segments(work, sample_rate=SAMPLE_RATE)
                )
                chunks: list[np.ndarray] = []
                for rs, re in regions:
                    s_i = max(0, min(work.size, int(rs)))
                    e_i = max(s_i, min(work.size, int(re)))
                    if e_i > s_i:
                        chunks.append(work[s_i:e_i])
                if chunks:
                    speech = np.concatenate(chunks).astype(np.float32)
                    if (
                        speech.size >= int(VAD_MIN_SPEECH_S * SAMPLE_RATE)
                        and speech.size < int(VAD_MAX_SPEECH_RATIO * work.size)
                    ):
                        work = speech
            except Exception:
                pass

        work_dur_s = work.size / float(SAMPLE_RATE)
        if work_dur_s >= MULTI_WINDOW_EMBED_MIN_S:
            win_samp = int(round(ENROLL_WINDOW_SECONDS * SAMPLE_RATE))
            hop_samp = max(1, int(round(ENROLL_HOP_SECONDS * SAMPLE_RATE)))
            windows: list[np.ndarray] = []
            pos = 0
            while pos + win_samp <= work.size:
                windows.append(work[pos : pos + win_samp])
                pos += hop_samp
            last_end = (pos - hop_samp) + win_samp
            if work.size - last_end >= min(hop_samp, win_samp // 4):
                windows.append(work[-win_samp:])
            if windows:
                embs = [l2_normalize(embedder.embed(w)) for w in windows]
                return l2_normalize(np.mean(np.stack(embs, axis=0), axis=0))

        return l2_normalize(embedder.embed(work))

    def fuse(
        self,
        *,
        audio_16k: np.ndarray,
        segments: Sequence[Any],
        telemetry: Sequence[VisualTelemetrySample],
        embedder: Optional[SpeakerEmbedder],
        enrolled_centroids: dict[str, np.ndarray],
        student_names: Optional[dict[str, str]] = None,
        turn_duration_s: Optional[float] = None,
        enrolled_exemplars: Optional[dict[str, Sequence[np.ndarray]]] = None,
        vad_fn: Optional[Callable[[np.ndarray], list[tuple[int, int]]]] = None,
    ) -> FusionResult:
        """Fuse audio embeddings and ``±150ms`` visual telemetry across speech segments."""
        arr = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        if arr.size > 0 and not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)

        inferred_dur_s = (
            float(turn_duration_s)
            if turn_duration_s is not None
            else arr.size / float(SAMPLE_RATE)
        )
        turn_dur_ms = max(0.0, inferred_dur_s * 1000.0)
        time_fn = self._select_time_extractor(telemetry, turn_dur_ms)
        names_map = dict(student_names or {})
        registered_ids = set(names_map.keys()) if names_map else None
        exemplars_map = enrolled_exemplars or {}

        # Precompute session-mean centered centroids for room/channel debiasing.
        session_mean: Optional[np.ndarray] = None
        centered_centroids: dict[str, np.ndarray] = {}
        if len(enrolled_centroids) >= 2:
            centroid_list = [np.asarray(c, dtype=np.float32).reshape(-1) for c in enrolled_centroids.values()]
            first_shape = centroid_list[0].shape
            if first_shape != (0,) and all(c.shape == first_shape for c in centroid_list):
                session_mean = np.mean(np.stack(centroid_list, axis=0), axis=0).astype(np.float32)
                for sid, c in enrolled_centroids.items():
                    c_arr = np.asarray(c, dtype=np.float32).reshape(-1)
                    centered_centroids[sid] = l2_normalize(c_arr - SESSION_CENTER_SHRINKAGE * session_mean)

        unpacked = [self._unpack_segment(seg) for seg in segments]
        fused_segments: list[FusedSegment] = []
        noise_segments: list[ExternalNoiseSegment] = []
        overlap_duration_s = 0.0

        for idx, (start, end, seg_is_overlap, seg_conf) in enumerate(unpacked):
            if end <= start:
                continue
            seg_duration = end - start
            safe_left_s = unpacked[idx - 1][1] if idx > 0 else 0.0
            safe_right_s = unpacked[idx + 1][0] if idx + 1 < len(unpacked) else inferred_dur_s

            # 1. Audio scoring (S_audio) with multi-prototype bank + session debiasing
            audio_scores: dict[str, float] = {}
            raw_audio_scores: dict[str, float] = {}
            emb: Optional[np.ndarray] = None
            if embedder is not None and enrolled_centroids:
                slice_audio = self._extract_embedding_slice(
                    arr,
                    start,
                    end,
                    safe_left_s=safe_left_s,
                    safe_right_s=safe_right_s,
                )
                if slice_audio is not None:
                    emb = self._embed_segment(slice_audio, embedder, vad_fn=vad_fn)
                    emb_centered = (
                        l2_normalize(emb - SESSION_CENTER_SHRINKAGE * session_mean)
                        if session_mean is not None and emb.shape == session_mean.shape
                        else None
                    )
                    for sid, centroid in enrolled_centroids.items():
                        proto_raw = score_student_prototypes(
                            emb,
                            centroid,
                            exemplars_map.get(sid, ()),
                        )
                        if emb_centered is not None and sid in centered_centroids:
                            c_raw = cosine_similarity(emb_centered, centered_centroids[sid])
                            blended = (
                                (1.0 - SESSION_CENTER_WEIGHT) * proto_raw
                                + SESSION_CENTER_WEIGHT * c_raw
                            )
                        else:
                            blended = proto_raw
                        blended_safe = _finite_float(blended, default=0.0, low=-1.0, high=1.0)
                        raw_audio_scores[sid] = blended_safe
                        audio_scores[sid] = _finite_float(blended_safe, default=0.0, low=0.0, high=1.0)

            sorted_audio = sorted(audio_scores.items(), key=lambda kv: kv[1], reverse=True)
            best_audio_score = sorted_audio[0][1] if sorted_audio else 0.0
            second_best_audio_score = sorted_audio[1][1] if len(sorted_audio) >= 2 else 0.0
            audio_margin = best_audio_score - second_best_audio_score

            # 2. Visual telemetry alignment over ±150ms (S_visual)
            win_start_ms = max(0.0, start * 1000.0 - float(self.telemetry_window_ms))
            win_end_ms = end * 1000.0 + float(self.telemetry_window_ms)
            win_samples = [s for s in telemetry if win_start_ms <= time_fn(s) <= win_end_ms]

            any_face_visible = False
            lip_values_by_student: dict[str, list[float]] = {}
            for sample in win_samples:
                for face in sample.faces:
                    if registered_ids is not None and face.student_id not in registered_ids:
                        continue
                    if face.face_visible:
                        any_face_visible = True
                        lip = _finite_float(
                            face.lip_modulation,
                            default=0.0,
                            low=0.0,
                            high=MAX_LIP_MODULATION,
                        )
                        lip_values_by_student.setdefault(face.student_id, []).append(lip)

            visual_scores: dict[str, float] = {}
            active_lip_ids: list[str] = []
            for sid, lips in lip_values_by_student.items():
                mean_lip = sum(lips) / float(len(lips))
                visual_scores[sid] = _finite_float(
                    mean_lip / self.lip_norm_scale,
                    default=0.0,
                    low=0.0,
                    high=1.0,
                )
                if mean_lip >= self.lip_active_threshold:
                    active_lip_ids.append(sid)

            active_lip_count = len(active_lip_ids)

            # 3. External noise rejection (never triggered when enrolled_centroids is empty or audio was not scored)
            if (
                bool(enrolled_centroids)
                and bool(audio_scores)
                and best_audio_score < self.noise_audio_threshold
                and any_face_visible
                and active_lip_count == 0
            ):
                noise_conf = round(
                    _finite_float(1.0 - best_audio_score, default=0.0, low=0.0, high=1.0),
                    4,
                )
                noise_segments.append(
                    ExternalNoiseSegment(
                        start=round(start, 4),
                        end=round(end, 4),
                        confidence=noise_conf,
                        reason="external_noise",
                    )
                )
                continue

            # 4. Confidence-gated alpha selection
            if not win_samples or not any_face_visible:
                alpha = self.alpha_audio_only
            elif (
                seg_duration < self.short_segment_s
                or best_audio_score < self.high_audio_threshold
                or audio_margin < self.audio_margin_threshold
            ) and active_lip_count == 1:
                alpha = self.alpha_visual_gated
            else:
                alpha = self.alpha_audio_dominant

            # 5. Late fusion S_final(i) = alpha * S_audio(i) + (1 - alpha) * S_visual(i)
            candidate_ids = sorted(set(enrolled_centroids.keys()) | set(visual_scores.keys()))
            final_scores: dict[str, float] = {}
            for sid in candidate_ids:
                s_a = audio_scores.get(sid, 0.0)
                s_v = visual_scores.get(sid, 0.0)
                final_scores[sid] = _finite_float(
                    alpha * s_a + (1.0 - alpha) * s_v,
                    default=0.0,
                    low=0.0,
                    high=1.0,
                )

            ranked_final = sorted(final_scores.items(), key=lambda kv: kv[1], reverse=True)
            best_sid: Optional[str] = None
            best_final = 0.0
            second_final = 0.0
            if ranked_final and ranked_final[0][1] > 0.0:
                top_sid, top_score = ranked_final[0]
                has_audio_evidence = audio_scores.get(top_sid, 0.0) > 0.0
                has_active_lip = top_sid in active_lip_ids
                if has_audio_evidence or has_active_lip:
                    best_sid = top_sid
                    best_final = top_score
                    if len(ranked_final) >= 2:
                        second_final = ranked_final[1][1]
            elif raw_audio_scores:
                # Signed fallback when all clipped audio scores are <= 0.0 (e.g. noisy low cosine).
                sorted_raw = sorted(raw_audio_scores.items(), key=lambda kv: kv[1], reverse=True)
                best_raw = sorted_raw[0][1]
                second_raw = sorted_raw[1][1] if len(sorted_raw) >= 2 else -1.0
                if best_raw > 0.0 or (len(sorted_raw) >= 2 and best_raw - second_raw >= SIGNED_FALLBACK_MARGIN):
                    best_sid = sorted_raw[0][0]
                    best_final = max(0.0, best_raw)
                    second_final = max(0.0, second_raw)

            # 6. Overlap handling
            dual_audio_ambiguous = (
                len(enrolled_centroids) >= 2
                and best_audio_score >= self.dual_audio_threshold
                and second_best_audio_score >= self.dual_audio_threshold
                and audio_margin < self.dual_audio_margin
                and alpha != self.alpha_visual_gated
            )
            dual_visual_active = (
                active_lip_count >= 2 and second_final >= self.overlap_score_threshold
            )
            is_overlap = bool(seg_is_overlap or dual_visual_active or dual_audio_ambiguous)

            overlap_speakers: list[str] = []
            if is_overlap:
                if best_sid is not None:
                    overlap_speakers.append(best_sid)
                for sid, score in ranked_final:
                    if sid not in overlap_speakers and (
                        score >= self.overlap_score_threshold or sid in active_lip_ids
                    ):
                        overlap_speakers.append(sid)
                if len(overlap_speakers) < 2 and len(ranked_final) >= 2:
                    for sid, _ in ranked_final:
                        if sid not in overlap_speakers:
                            overlap_speakers.append(sid)
                        if len(overlap_speakers) >= 2:
                            break
                overlap_duration_s += seg_duration

            # Never fall back to segmenter speech confidence (1.0) for unknown ("Chưa rõ") speakers.
            confidence = (
                calibrated_confidence(final_scores, best_sid, best_final)
                if best_sid is not None
                else 0.0
            )
            fused_segments.append(
                FusedSegment(
                    start=round(start, 4),
                    end=round(end, 4),
                    student_id=best_sid,
                    student_name=names_map.get(best_sid, best_sid) if best_sid else None,
                    confidence=round(_finite_float(confidence, default=0.0, low=0.0, high=1.0), 4),
                    fusion_alpha=round(_finite_float(alpha, default=1.0, low=0.0, high=1.0), 4),
                    is_overlap=is_overlap,
                    overlap_speakers=overlap_speakers,
                    is_external_noise=False,
                    best_audio_score=round(
                        _finite_float(best_audio_score, default=0.0, low=0.0, high=1.0), 4
                    ),
                    second_best_audio_score=round(
                        _finite_float(second_best_audio_score, default=0.0, low=0.0, high=1.0), 4
                    ),
                    embedding=emb,
                    audio_scores=audio_scores,
                    raw_audio_scores=raw_audio_scores,
                    visual_scores=visual_scores,
                    final_scores=final_scores,
                )
            )

        return FusionResult(
            segments=fused_segments,
            external_noise_segments=noise_segments,
            overlap_duration_s=round(
                _finite_float(overlap_duration_s, default=0.0, low=0.0), 4
            ),
        )
