"""In-turn acoustic anchor refinement and Viterbi short-burst continuity (Chặng 6)."""

from __future__ import annotations

from dataclasses import replace
from typing import Optional, Sequence

import numpy as np

from whisperlivekit.pace.av_fusion import FusedSegment, calibrated_confidence
from whisperlivekit.pace.voiceprint import cosine_similarity, l2_normalize

ANCHOR_MIN_DURATION_S = 1.0
ANCHOR_MIN_MARGIN = 0.12
VISUAL_LOCK_MAX_ALPHA = 0.50

UNCERTAIN_MAX_MARGIN = 0.20
UNCERTAIN_SHORT_DURATION_S = 2.2

DEFAULT_MAX_BURST_S = 0.55
DEFAULT_MAX_GAP_S = 1.2
DEFAULT_STAY_GAP_S = 1.0
DEFAULT_STAY_MAX_MARGIN = 0.08


def _audio_margin(seg: FusedSegment) -> float:
    return max(0.0, float(seg.best_audio_score) - float(seg.second_best_audio_score))


def _is_anchor(seg: FusedSegment) -> bool:
    return (
        not seg.is_overlap
        and not seg.is_external_noise
        and seg.student_id is not None
        and seg.embedding is not None
        and seg.duration_s >= ANCHOR_MIN_DURATION_S
        and (_audio_margin(seg) >= ANCHOR_MIN_MARGIN or seg.fusion_alpha <= VISUAL_LOCK_MAX_ALPHA)
    )


def _adaptive_gamma(seg: FusedSegment) -> float:
    margin = _audio_margin(seg)
    if margin < 0.08:
        return 0.40
    if margin < 0.15:
        return 0.28
    return 0.15


def refine_with_in_turn_anchors(
    segments: Sequence[FusedSegment],
    student_names: dict[str, str],
    *,
    max_iters: int = 2,
) -> list[FusedSegment]:
    """Refine uncertain non-overlap segments via iterative leave-one-out in-turn anchors."""
    if len(segments) < 2:
        return list(segments)

    current = list(segments)
    iters = max(1, int(max_iters))

    for _ in range(iters):
        anchor_indices = [i for i, seg in enumerate(current) if _is_anchor(seg)]
        if len(anchor_indices) < 2:
            return current

        changed = False
        next_pass: list[FusedSegment] = []
        for k, seg in enumerate(current):
            margin = _audio_margin(seg)
            eligible = (
                not seg.is_overlap
                and not seg.is_external_noise
                and seg.embedding is not None
                and seg.fusion_alpha > VISUAL_LOCK_MAX_ALPHA
                and (margin < UNCERTAIN_MAX_MARGIN or seg.duration_s < UNCERTAIN_SHORT_DURATION_S)
            )
            if not eligible or seg.embedding is None:
                next_pass.append(seg)
                continue

            # Leave-one-out duration-weighted anchor centroids excluding segment k.
            weighted_sum: dict[str, np.ndarray] = {}
            weight_total: dict[str, float] = {}
            for j in anchor_indices:
                if j == k:
                    continue
                other = current[j]
                sid = other.student_id
                if sid is None or other.embedding is None:
                    continue
                if other.embedding.shape != seg.embedding.shape:
                    continue
                w = max(0.1, other.duration_s)
                vec = l2_normalize(other.embedding)
                if sid in weighted_sum:
                    weighted_sum[sid] = weighted_sum[sid] + w * vec
                    weight_total[sid] += w
                else:
                    weighted_sum[sid] = w * vec
                    weight_total[sid] = w

            # Require at least 2 anchored speakers so we never bias toward a single speaker.
            if len(weighted_sum) < 2:
                next_pass.append(seg)
                continue

            anchor_centroids = {
                sid: l2_normalize(vec_sum / max(weight_total[sid], 1e-9))
                for sid, vec_sum in weighted_sum.items()
            }

            base_scores = seg.final_scores if seg.final_scores else seg.audio_scores
            if not base_scores:
                next_pass.append(seg)
                continue

            # Require top candidates to be represented in the anchor bank when possible.
            top_two = [
                sid
                for sid, _ in sorted(base_scores.items(), key=lambda kv: kv[1], reverse=True)[:2]
            ]
            if not all(sid in anchor_centroids for sid in top_two):
                next_pass.append(seg)
                continue

            gamma = _adaptive_gamma(seg)
            new_final: dict[str, float] = {}
            for sid, base in base_scores.items():
                if sid in anchor_centroids:
                    sim = max(0.0, cosine_similarity(seg.embedding, anchor_centroids[sid]))
                    new_final[sid] = float(max(0.0, min(1.0, (1.0 - gamma) * base + gamma * sim)))
                else:
                    new_final[sid] = float(max(0.0, min(1.0, base)))

            ranked = sorted(new_final.items(), key=lambda kv: kv[1], reverse=True)
            best_sid, best_score = ranked[0]
            if best_score <= 0.0:
                next_pass.append(seg)
                continue

            if best_sid != seg.student_id:
                changed = True
            new_conf = calibrated_confidence(new_final, best_sid, best_score)
            next_pass.append(
                replace(
                    seg,
                    student_id=best_sid,
                    student_name=student_names.get(best_sid, best_sid),
                    confidence=new_conf,
                    final_scores=new_final,
                )
            )

        current = next_pass
        if not changed:
            break

    return current


def smooth_short_bursts(
    segments: Sequence[FusedSegment],
    student_names: dict[str, str],
    *,
    max_burst_s: float = DEFAULT_MAX_BURST_S,
    max_gap_s: float = DEFAULT_MAX_GAP_S,
    stay_gap_s: float = DEFAULT_STAY_GAP_S,
    stay_max_margin: float = DEFAULT_STAY_MAX_MARGIN,
) -> list[FusedSegment]:
    """Resolve ultra-short unknown/uncertain bursts using neighboring confident segments."""
    if len(segments) < 2:
        return list(segments)

    def _left_neighbor(idx: int, limit_gap: float) -> Optional[tuple[FusedSegment, float]]:
        seg = segments[idx]
        for j in range(idx - 1, -1, -1):
            cand = segments[j]
            gap = max(0.0, seg.start - cand.end)
            if gap > limit_gap:
                return None
            if cand.student_id is not None and not cand.is_overlap and not cand.is_external_noise:
                return cand, gap
        return None

    def _right_neighbor(idx: int, limit_gap: float) -> Optional[tuple[FusedSegment, float]]:
        seg = segments[idx]
        for j in range(idx + 1, len(segments)):
            cand = segments[j]
            gap = max(0.0, cand.start - seg.end)
            if gap > limit_gap:
                return None
            if cand.student_id is not None and not cand.is_overlap and not cand.is_external_noise:
                return cand, gap
        return None

    smoothed: list[FusedSegment] = []
    for i, seg in enumerate(segments):
        if (
            seg.is_overlap
            or seg.is_external_noise
            or seg.duration_s >= max_burst_s
            or seg.fusion_alpha <= VISUAL_LOCK_MAX_ALPHA
        ):
            smoothed.append(seg)
            continue

        # Case 1: ultra-short unknown ("Chưa rõ") burst -> borrow nearest confident neighbor.
        if seg.student_id is None:
            left = _left_neighbor(i, max_gap_s)
            right = _right_neighbor(i, max_gap_s)
            chosen: Optional[FusedSegment] = None
            if left is not None and right is not None:
                if left[0].student_id == right[0].student_id:
                    chosen = left[0] if left[0].confidence >= right[0].confidence else right[0]
                else:
                    chosen = left[0] if left[1] <= right[1] else right[0]
            elif left is not None:
                chosen = left[0]
            elif right is not None:
                chosen = right[0]

            if chosen is not None and chosen.student_id is not None:
                sid = chosen.student_id
                smoothed.append(
                    replace(
                        seg,
                        student_id=sid,
                        student_name=student_names.get(sid, chosen.student_name or sid),
                        confidence=round(min(0.45, max(0.0, chosen.confidence)), 4),
                    )
                )
                continue

        # Case 2: ultra-short ambiguous micro-flip sandwiched between the same confident speaker.
        elif _audio_margin(seg) < stay_max_margin:
            left = _left_neighbor(i, stay_gap_s)
            right = _right_neighbor(i, stay_gap_s)
            if (
                left is not None
                and right is not None
                and left[0].student_id == right[0].student_id
                and left[0].student_id != seg.student_id
            ):
                sid = left[0].student_id
                smoothed.append(
                    replace(
                        seg,
                        student_id=sid,
                        student_name=student_names.get(sid, left[0].student_name or sid),
                        confidence=round(max(0.45, seg.confidence), 4),
                    )
                )
                continue

        smoothed.append(seg)

    return smoothed
