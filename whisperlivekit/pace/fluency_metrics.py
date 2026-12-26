"""Objective per-student delivery, fluency, energy, and visual metrics (Chặng 4)."""

from __future__ import annotations

import math
import unicodedata
from typing import Any, Callable, Optional, Sequence

import numpy as np

from whisperlivekit.pace.live_turn import VisualTelemetrySample
from whisperlivekit.pace.schemas import (
    FillerEvent,
    PauseEvent,
    StudentMetrics,
    TurnUtterance,
    VoicedHesitationEvent,
    WordTimestamp,
)
from whisperlivekit.pace.session_store import DefenseSession
from whisperlivekit.pace.voiceprint import SAMPLE_RATE
from whisperlivekit.timed_objects import PUNCTUATION_MARKS

PAUSE_MIN_S = 0.5
LONG_PAUSE_MIN_S = 1.2
MAX_INTRA_TURN_GAP_S = 10.0
VOICED_HESITATION_MIN_S = 0.25
STRETCHED_WORD_MIN_S = 0.65
WORD_SPAN_PAD_S = 0.05
HESITATION_ATTACH_MAX_DIST_S = 1.5
ENERGY_FRAME_S = 0.05
ENERGY_FLOOR_DB = -65.0
MIN_SPEECH_RATE_DENOM_S = 0.2
TELEMETRY_PAD_MS = 150.0
MAX_LIP_MODULATION = 10.0

SINGLE_WORD_FILLERS: frozenset[str] = frozenset(
    unicodedata.normalize("NFC", w)
    for w in (
        "ờ",
        "ờm",
        "ừ",
        "ừm",
        "à",
        "àm",
        "ơ",
        "uh",
        "um",
        "uhm",
        "erm",
        "hmm",
        "hm",
        "ah",
    )
)

MULTI_WORD_FILLERS: tuple[tuple[str, ...], ...] = tuple(
    sorted(
        (
            tuple(unicodedata.normalize("NFC", tok) for tok in phrase.split())
            for phrase in (
                "nói chung là",
                "cái gọi là",
                "kiểu như",
                "thì là",
                "tức là",
            )
        ),
        key=len,
        reverse=True,
    )
)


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


def _normalize_word(raw: str) -> str:
    nfc = unicodedata.normalize("NFC", str(raw or "")).strip().lower()
    chars = [ch for ch in nfc if not unicodedata.category(ch).startswith("P")]
    return "".join(chars).strip()


def _ends_with_sentence_punctuation(raw: str) -> bool:
    stripped = str(raw or "").strip().rstrip("\"')]}»”’")
    return bool(stripped) and stripped[-1] in PUNCTUATION_MARKS


def _is_numeric_token(norm: str) -> bool:
    return bool(norm) and all(ch.isdigit() for ch in norm)


def _merge_intervals(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    cleaned: list[tuple[float, float]] = []
    for s_raw, e_raw in intervals:
        s = _finite_float(s_raw, low=0.0)
        e = _finite_float(e_raw, default=s, low=s)
        if e > s:
            cleaned.append((s, e))
    if not cleaned:
        return []
    cleaned.sort()
    merged: list[tuple[float, float]] = [cleaned[0]]
    for s, e in cleaned[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def _subtract_intervals(
    base: Sequence[tuple[float, float]],
    cut: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    if not base:
        return []
    if not cut:
        return list(base)
    merged_cut = _merge_intervals(cut)
    remaining: list[tuple[float, float]] = []
    for b_start, b_end in base:
        cursor = b_start
        for c_start, c_end in merged_cut:
            if c_end <= cursor:
                continue
            if c_start >= b_end:
                break
            if c_start > cursor:
                remaining.append((cursor, c_start))
            cursor = max(cursor, c_end)
            if cursor >= b_end:
                break
        if cursor < b_end:
            remaining.append((cursor, b_end))
    return remaining


def _select_time_extractor(
    telemetry: Sequence[VisualTelemetrySample],
    turn_duration_ms: float,
) -> Callable[[VisualTelemetrySample], float]:
    if not telemetry:
        return lambda s: float(s.t_ms)
    max_t = max(float(getattr(s, "t_ms", 0)) for s in telemetry)
    if max_t <= max(turn_duration_ms + 5000.0, 60_000.0):
        return lambda s: float(s.t_ms)
    return lambda s: float(s.server_ms)


def _extract_vad_interval(seg: Any) -> Optional[tuple[float, float]]:
    if isinstance(seg, tuple):
        if len(seg) < 2:
            return None
        s_raw, e_raw = seg[0], seg[1]
    else:
        s_raw = getattr(seg, "start", None)
        e_raw = getattr(seg, "end", None)
    if s_raw is None or e_raw is None:
        return None
    s = _finite_float(s_raw, low=0.0)
    e = _finite_float(e_raw, default=s, low=s)
    if e <= s:
        return None
    return (s, e)


def compute_response_latency_s(
    first_speech_at_offset_s: Optional[float] = None,
    utterances: Sequence[TurnUtterance] = (),
    vad_segments: Sequence[Any] = (),
) -> float:
    """Compute seconds elapsed from ``start_turn`` until the first speech onset."""
    if first_speech_at_offset_s is not None:
        offset = _finite_float(first_speech_at_offset_s, default=0.0, low=0.0)
        if offset > 0.0:
            return round(offset, 4)

    candidates: list[float] = []
    for u in utterances:
        if u.words:
            candidates.append(_finite_float(u.words[0].start, low=0.0))
        else:
            candidates.append(_finite_float(u.start, low=0.0))
    for seg in vad_segments:
        interval = _extract_vad_interval(seg)
        if interval is not None:
            candidates.append(interval[0])

    if not candidates:
        return 0.0
    return round(max(0.0, min(candidates)), 4)


def _detect_fillers(words: Sequence[WordTimestamp]) -> list[FillerEvent]:
    if not words:
        return []
    norms = [_normalize_word(w.word) for w in words]
    n = len(words)
    consumed: set[int] = set()
    events: list[FillerEvent] = []

    # Multi-word fillers first so their component words are not double-counted
    for phrase in MULTI_WORD_FILLERS:
        plen = len(phrase)
        if plen > n:
            continue
        for i in range(n - plen + 1):
            if any(idx in consumed for idx in range(i, i + plen)):
                continue
            if tuple(norms[i : i + plen]) == phrase:
                for idx in range(i, i + plen):
                    consumed.add(idx)
                events.append(
                    FillerEvent(
                        text=" ".join(phrase),
                        start=round(_finite_float(words[i].start, low=0.0), 4),
                        end=round(
                            _finite_float(
                                words[i + plen - 1].end,
                                default=words[i].start,
                                low=words[i].start,
                            ),
                            4,
                        ),
                        source="text",
                    )
                )

    for i, (w, norm) in enumerate(zip(words, norms)):
        if i in consumed or not norm:
            continue
        if norm in SINGLE_WORD_FILLERS:
            consumed.add(i)
            events.append(
                FillerEvent(
                    text=norm,
                    start=round(_finite_float(w.start, low=0.0), 4),
                    end=round(_finite_float(w.end, default=w.start, low=w.start), 4),
                    source="text",
                )
            )

    # Consecutive identical-word repetition detection (e.g., "em em dùng")
    for i in range(1, n):
        if i in consumed or (i - 1) in consumed:
            continue
        prev_norm, cur_norm = norms[i - 1], norms[i]
        if not prev_norm or prev_norm != cur_norm or _is_numeric_token(cur_norm):
            continue
        gap = _finite_float(words[i].start, low=0.0) - _finite_float(words[i - 1].end, low=0.0)
        if gap < 1.0:
            events.append(
                FillerEvent(
                    text=cur_norm,
                    start=round(_finite_float(words[i - 1].start, low=0.0), 4),
                    end=round(
                        _finite_float(
                            words[i].end,
                            default=words[i - 1].start,
                            low=words[i - 1].start,
                        ),
                        4,
                    ),
                    source="repetition",
                )
            )

    events.sort(key=lambda ev: (ev.start, ev.end))
    return events


def _compute_energy_stats(
    audio_16k: Optional[np.ndarray],
    utterances: Sequence[TurnUtterance],
) -> tuple[Optional[float], Optional[float]]:
    if audio_16k is None or audio_16k.size == 0 or not utterances:
        return None, None
    arr = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return None, None
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)

    frame_samples = max(1, int(round(ENERGY_FRAME_S * SAMPLE_RATE)))
    db_values: list[float] = []
    for u in utterances:
        if u.is_overlap:
            continue
        s_idx = max(0, min(arr.size, int(round(_finite_float(u.start, low=0.0) * SAMPLE_RATE))))
        e_idx = max(s_idx, min(arr.size, int(round(_finite_float(u.end, low=0.0) * SAMPLE_RATE))))
        seg = arr[s_idx:e_idx]
        if seg.size < frame_samples:
            if seg.size > 0:
                rms = float(np.sqrt(np.mean(np.square(seg, dtype=np.float64))))
                if math.isfinite(rms) and rms > 1e-12:
                    db = 20.0 * math.log10(rms)
                    if db > ENERGY_FLOOR_DB:
                        db_values.append(db)
            continue
        n_frames = seg.size // frame_samples
        framed = seg[: n_frames * frame_samples].reshape(n_frames, frame_samples)
        rms_vals = np.sqrt(np.mean(np.square(framed, dtype=np.float64), axis=1))
        for rms in rms_vals:
            val = float(rms)
            if math.isfinite(val) and val > 1e-12:
                db = 20.0 * math.log10(val)
                if db > ENERGY_FLOOR_DB:
                    db_values.append(db)

    if not db_values:
        return None, None
    mean_db = _finite_float(float(np.mean(db_values)), default=0.0)
    std_db = _finite_float(float(np.std(db_values)), default=0.0, low=0.0)
    return round(mean_db, 2), round(std_db, 2)


def _compute_visual_stats(
    student_id: str,
    utterances: Sequence[TurnUtterance],
    telemetry: Sequence[VisualTelemetrySample],
    time_fn: Callable[[VisualTelemetrySample], float],
) -> tuple[Optional[float], Optional[float]]:
    if not utterances or not telemetry:
        return None, None

    gaze_vals: list[float] = []
    lip_vals: list[float] = []
    windows = [
        (
            max(0.0, _finite_float(u.start, low=0.0) * 1000.0 - TELEMETRY_PAD_MS),
            _finite_float(u.end, low=0.0) * 1000.0 + TELEMETRY_PAD_MS,
        )
        for u in utterances
    ]
    for sample in telemetry:
        t_val = _finite_float(time_fn(sample), default=-1.0)
        if not any(ws <= t_val <= we for ws, we in windows):
            continue
        for face in sample.faces:
            if face.student_id != student_id or not face.face_visible:
                continue
            gaze_raw = face.gaze_forward
            if isinstance(gaze_raw, bool):
                gaze = 1.0 if gaze_raw else 0.0
            else:
                gaze = _finite_float(gaze_raw, default=0.0, low=0.0, high=1.0)
            lip = _finite_float(face.lip_modulation, default=0.0, low=0.0, high=MAX_LIP_MODULATION)
            gaze_vals.append(gaze)
            lip_vals.append(lip)

    if not gaze_vals:
        return None, None
    eye_contact = round(_finite_float(sum(gaze_vals) / float(len(gaze_vals)), low=0.0, high=1.0), 4)
    lip_eng = round(_finite_float(sum(lip_vals) / float(len(lip_vals)), low=0.0, high=MAX_LIP_MODULATION), 4)
    return eye_contact, lip_eng


def _attach_untranscribed_hesitations(
    utterances: Sequence[TurnUtterance],
    vad_segments: Sequence[Any],
) -> dict[str, list[VoicedHesitationEvent]]:
    by_student: dict[str, list[VoicedHesitationEvent]] = {}
    if not vad_segments or not utterances:
        return by_student

    vad_intervals: list[tuple[float, float]] = []
    for seg in vad_segments:
        interval = _extract_vad_interval(seg)
        if interval is not None:
            vad_intervals.append(interval)
    merged_vad = _merge_intervals(vad_intervals)
    if not merged_vad:
        return by_student

    word_spans: list[tuple[float, float]] = []
    for u in utterances:
        if u.words:
            for w in u.words:
                ws = max(0.0, _finite_float(w.start, low=0.0) - WORD_SPAN_PAD_S)
                we = max(ws, _finite_float(w.end, default=w.start, low=w.start) + WORD_SPAN_PAD_S)
                word_spans.append((ws, we))
        else:
            us = max(0.0, _finite_float(u.start, low=0.0) - WORD_SPAN_PAD_S)
            ue = max(us, _finite_float(u.end, default=u.start, low=u.start) + WORD_SPAN_PAD_S)
            word_spans.append((us, ue))

    gaps = _subtract_intervals(merged_vad, word_spans)
    for g_start, g_end in gaps:
        dur = g_end - g_start
        if dur + 1e-9 < VOICED_HESITATION_MIN_S:
            continue
        mid = 0.5 * (g_start + g_end)
        best_sid: Optional[str] = None
        best_dist = float("inf")
        for u in utterances:
            if not u.student_id:
                continue
            if mid < u.start:
                dist = u.start - mid
            elif mid > u.end:
                dist = mid - u.end
            else:
                dist = 0.0
            if dist < best_dist:
                best_dist = dist
                best_sid = u.student_id
        if best_sid is not None and best_dist <= HESITATION_ATTACH_MAX_DIST_S:
            by_student.setdefault(best_sid, []).append(
                VoicedHesitationEvent(
                    start=round(g_start, 4),
                    end=round(g_end, 4),
                    duration_s=round(dur, 4),
                    reason="untranscribed_vad",
                )
            )
    return by_student


def compute_turn_metrics(
    *,
    session: DefenseSession,
    utterances: Sequence[TurnUtterance],
    audio_16k: Optional[np.ndarray] = None,
    vad_segments: Sequence[Any] = (),
    telemetry: Sequence[VisualTelemetrySample] = (),
    turn_duration_s: Optional[float] = None,
) -> tuple[dict[str, StudentMetrics], list[str]]:
    """Compute Chặng 3 baseline + Chặng 4 delivery/fluency metrics per student."""
    with session._lock:
        registered_ids = list(session.students.keys())
        names_map = {sid: session.students[sid].student_name for sid in registered_ids}

    if turn_duration_s is not None:
        dur_ms = max(0.0, _finite_float(turn_duration_s, low=0.0) * 1000.0)
    elif audio_16k is not None and audio_16k.size > 0:
        dur_ms = (audio_16k.size / float(SAMPLE_RATE)) * 1000.0
    else:
        dur_ms = max((_finite_float(u.end, low=0.0) for u in utterances), default=0.0) * 1000.0
    time_fn = _select_time_extractor(telemetry, dur_ms)

    # First pass: speaking duration per student (for share_ratio)
    speaking_by_sid: dict[str, float] = {}
    for sid in registered_ids:
        speaking_by_sid[sid] = sum(
            max(0.0, _finite_float(u.end, low=0.0) - _finite_float(u.start, low=0.0))
            for u in utterances
            if u.student_id == sid
        )
    total_speaking_s = sum(speaking_by_sid.values())

    vad_hesitations_by_sid = _attach_untranscribed_hesitations(utterances, vad_segments)

    student_metrics: dict[str, StudentMetrics] = {}
    silent_students: list[str] = []

    for sid in registered_ids:
        student_name = names_map.get(sid)
        sid_utts = [u for u in utterances if u.student_id == sid]
        sid_overlaps = [
            u
            for u in utterances
            if u.is_overlap and (u.student_id == sid or sid in u.overlap_speakers)
        ]
        if not sid_utts and not sid_overlaps:
            silent_students.append(sid)
            student_metrics[sid] = StudentMetrics(student_name=student_name)
            continue

        speaking_dur = speaking_by_sid[sid]
        share_ratio = (
            _finite_float(speaking_dur / total_speaking_s, low=0.0, high=1.0)
            if total_speaking_s > 0.0
            else 0.0
        )
        word_cnt = sum(len(u.words) if u.words else len(u.text.split()) for u in sid_utts)
        avg_conf = (
            sum(_finite_float(u.confidence, low=0.0, high=1.0) for u in sid_utts)
            / float(len(sid_utts))
            if sid_utts
            else 0.0
        )

        # Intra-speaker pauses: inside each utterance and between consecutive utterances
        # of the SAME student (with no intervening different student).
        pauses: list[PauseEvent] = []
        for idx, u in enumerate(utterances):
            if u.student_id != sid:
                continue
            words = u.words or []
            for w_idx in range(1, len(words)):
                gap = _finite_float(words[w_idx].start, low=0.0) - _finite_float(
                    words[w_idx - 1].end, low=0.0
                )
                if PAUSE_MIN_S <= gap <= MAX_INTRA_TURN_GAP_S:
                    pauses.append(
                        PauseEvent(
                            start=round(_finite_float(words[w_idx - 1].end, low=0.0), 4),
                            end=round(_finite_float(words[w_idx].start, low=0.0), 4),
                            duration_s=round(gap, 4),
                            is_long=gap >= LONG_PAUSE_MIN_S,
                        )
                    )
            if idx > 0 and utterances[idx - 1].student_id == sid:
                prev_u = utterances[idx - 1]
                prev_end = prev_u.words[-1].end if prev_u.words else prev_u.end
                cur_start = u.words[0].start if u.words else u.start
                gap = _finite_float(cur_start, low=0.0) - _finite_float(prev_end, low=0.0)
                if PAUSE_MIN_S <= gap <= MAX_INTRA_TURN_GAP_S:
                    pauses.append(
                        PauseEvent(
                            start=round(_finite_float(prev_end, low=0.0), 4),
                            end=round(_finite_float(cur_start, low=0.0), 4),
                            duration_s=round(gap, 4),
                            is_long=gap >= LONG_PAUSE_MIN_S,
                        )
                    )
        pauses.sort(key=lambda ev: (ev.start, ev.end))
        pause_count = len(pauses)
        long_pause_count = sum(1 for p in pauses if p.is_long)
        total_pause_s = sum(p.duration_s for p in pauses)
        longest_pause_s = max((p.duration_s for p in pauses), default=0.0)

        # Fillers (multi-word, single-word, consecutive repetition)
        fillers: list[FillerEvent] = []
        voiced_hesitations: list[VoicedHesitationEvent] = list(vad_hesitations_by_sid.get(sid, ()))
        for u in sid_utts:
            if u.words:
                fillers.extend(_detect_fillers(u.words))
                # Stretched short non-final words (audio hesitation cue)
                for w_idx, w in enumerate(u.words):
                    if w_idx == len(u.words) - 1:
                        continue
                    if _ends_with_sentence_punctuation(w.word):
                        continue
                    norm = _normalize_word(w.word)
                    w_dur = _finite_float(w.end, low=0.0) - _finite_float(w.start, low=0.0)
                    if norm and len(norm) <= 4 and w_dur > STRETCHED_WORD_MIN_S:
                        voiced_hesitations.append(
                            VoicedHesitationEvent(
                                start=round(_finite_float(w.start, low=0.0), 4),
                                end=round(_finite_float(w.end, default=w.start, low=w.start), 4),
                                duration_s=round(w_dur, 4),
                                reason="stretched_word",
                            )
                        )
        fillers.sort(key=lambda ev: (ev.start, ev.end))
        voiced_hesitations.sort(key=lambda ev: (ev.start, ev.end))

        # Speaking rates
        wpm = (
            _finite_float((word_cnt / speaking_dur) * 60.0, low=0.0)
            if speaking_dur >= MIN_SPEECH_RATE_DENOM_S and word_cnt > 0
            else 0.0
        )
        articulation_dur = max(0.0, speaking_dur - total_pause_s)
        articulation_wpm = (
            _finite_float((word_cnt / articulation_dur) * 60.0, low=0.0)
            if articulation_dur >= MIN_SPEECH_RATE_DENOM_S and word_cnt > 0
            else 0.0
        )

        energy_mean, energy_std = _compute_energy_stats(audio_16k, sid_utts)
        eye_contact, lip_eng = _compute_visual_stats(sid, sid_utts, telemetry, time_fn)

        student_metrics[sid] = StudentMetrics(
            student_name=student_name,
            speaking_duration_s=round(_finite_float(speaking_dur, low=0.0), 4),
            share_ratio=round(share_ratio, 4),
            utterance_count=len(sid_utts),
            word_count=word_cnt,
            overlap_count=len(sid_overlaps),
            avg_confidence=round(_finite_float(avg_conf, low=0.0, high=1.0), 4),
            wpm=round(wpm, 2),
            articulation_wpm=round(articulation_wpm, 2),
            pause_count=pause_count,
            long_pause_count=long_pause_count,
            total_pause_s=round(_finite_float(total_pause_s, low=0.0), 4),
            longest_pause_s=round(_finite_float(longest_pause_s, low=0.0), 4),
            pauses=pauses,
            filler_count=len(fillers),
            fillers=fillers,
            voiced_hesitation_count=len(voiced_hesitations),
            voiced_hesitations=voiced_hesitations,
            energy_db_mean=energy_mean,
            energy_db_std=energy_std,
            eye_contact_ratio=eye_contact,
            lip_engagement=lip_eng,
        )

    return student_metrics, silent_students
