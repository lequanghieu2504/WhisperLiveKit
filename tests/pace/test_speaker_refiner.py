"""Tests for Chặng 6 speaker accuracy upgrades: prototypes, debiasing, anchors, Viterbi, ASR split."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from whisperlivekit.pace.av_fusion import AudioVisualFusion, FusedSegment, calibrated_confidence
from whisperlivekit.pace.live_turn import TurnState
from whisperlivekit.pace.schemas import WordTimestamp
from whisperlivekit.pace.segmentation import AudioSegment
from whisperlivekit.pace.session_store import SessionStore
from whisperlivekit.pace.speaker_refiner import (
    refine_with_in_turn_anchors,
    smooth_short_bursts,
)
from whisperlivekit.pace.turn_refiner import TurnRefiner
from whisperlivekit.pace.voiceprint import (
    SAMPLE_RATE,
    FakeSpeakerEmbedder,
    enroll_student,
    l2_normalize,
    score_student_prototypes,
)


def _make_voice(
    duration_s: float,
    *,
    f0_hz: float,
    formants: tuple[float, float],
    amplitude: float = 0.25,
) -> np.ndarray:
    n = int(round(duration_s * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    sig = np.zeros(n, dtype=np.float32)
    for k in range(1, 10):
        freq = k * f0_hz
        gain = 1.0 / (k**0.7)
        for center in formants:
            gain += 0.85 * math.exp(-((freq - center) ** 2) / (2.0 * (220.0**2)))
        sig += gain * np.sin(2.0 * math.pi * freq * t + 0.11 * k)
    envelope = 0.65 + 0.35 * np.sin(2.0 * math.pi * 4.0 * t)
    sig *= envelope
    sig /= max(float(np.max(np.abs(sig))), 1e-6)
    return (sig * amplitude).astype(np.float32)


def _float_to_s16le(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()


def test_multi_prototype_scoring_and_session_exemplar_fifo():
    c = l2_normalize(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    ex = l2_normalize(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
    q = l2_normalize(np.array([0.2, 0.98, 0.0, 0.0], dtype=np.float32))

    base = score_student_prototypes(q, c)
    boosted = score_student_prototypes(q, c, [ex])
    assert boosted > base

    store = SessionStore()
    sess = store.create_session(
        session_id="proto-sess",
        students=[{"student_id": "s1", "student_name": "An"}],
    )
    store.update_student_enrollment("proto-sess", "s1", c, 1, 3.5, exemplars=[ex])
    assert len(sess.enrolled_exemplars()["s1"]) == 1

    # Add 8 session exemplars -> FIFO capped to max_exemplars=6
    for i in range(8):
        v = np.zeros(4, dtype=np.float32)
        v[i % 4] = 1.0
        sess.add_session_exemplar("s1", v, max_exemplars=6)
    assert len(sess.enrolled_exemplars()["s1"]) == 1 + 6

    # Re-enrollment resets session_exemplars cleanly
    store.update_student_enrollment("proto-sess", "s1", c, 1, 3.5, exemplars=[ex])
    assert len(sess.enrolled_exemplars()["s1"]) == 1


def test_unknown_speaker_never_gets_confidence_1_and_calibrated_confidence():
    fusion = AudioVisualFusion()
    audio = _make_voice(1.2, f0_hz=150.0, formants=(500.0, 1500.0))
    res = fusion.fuse(
        audio_16k=audio,
        segments=[AudioSegment(start=0.0, end=1.0, confidence=1.0)],
        telemetry=[],
        embedder=None,
        enrolled_centroids={},
        student_names={"s1": "An"},
    )
    assert len(res.segments) == 1
    assert res.segments[0].student_id is None
    assert res.segments[0].confidence == 0.0

    # Confident winner gets higher calibrated confidence than near-tie
    conf_clear = calibrated_confidence({"s1": 0.65, "s2": 0.15}, "s1", 0.65)
    conf_tie = calibrated_confidence({"s1": 0.42, "s2": 0.40}, "s1", 0.42)
    assert conf_clear > conf_tie
    assert 0.0 <= conf_tie <= 1.0


def test_asr_guided_clause_splitting_reproduces_red_x_zero_gap_switch():
    segs = [AudioSegment(start=0.0, end=4.0, is_overlap=False)]
    words = [
        WordTimestamp(word="đang", start=0.2, end=0.5, prob=0.9),
        WordTimestamp(word="ở", start=0.5, end=0.7, prob=0.9),
        WordTimestamp(word="quán", start=0.7, end=1.1, prob=0.9),
        WordTimestamp(word="gì?", start=1.1, end=1.55, prob=0.9),
        WordTimestamp(word="tôi", start=1.60, end=1.9, prob=0.9),  # zero-gap switch after '?'
        WordTimestamp(word="đang", start=1.9, end=2.3, prob=0.9),
        WordTimestamp(word="review", start=2.3, end=2.9, prob=0.9),
    ]
    split = TurnRefiner._refine_segments_with_asr_boundaries(segs, words, duration_s=4.0)
    assert len(split) == 2
    assert split[0].end == pytest.approx(1.575, abs=0.05)
    assert split[1].start == pytest.approx(split[0].end, abs=1e-6)


def test_in_turn_leave_one_out_anchor_refinement_and_viterbi_short_burst():
    names = {"s1": "Thành viên 1", "s2": "Thành viên 2"}
    v1 = l2_normalize(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    v2 = l2_normalize(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
    # Ambiguous segment acoustically closer to in-turn anchor s1, even though enrollment barely favored s2
    v_q = l2_normalize(np.array([0.92, 0.39, 0.0, 0.0], dtype=np.float32))

    segments = [
        FusedSegment(
            start=0.0, end=2.0, student_id="s1", student_name=names["s1"],
            confidence=0.80, fusion_alpha=1.0, best_audio_score=0.65, second_best_audio_score=0.25,
            embedding=v1, audio_scores={"s1": 0.65, "s2": 0.25}, final_scores={"s1": 0.65, "s2": 0.25},
        ),
        FusedSegment(
            start=2.0, end=3.6, student_id="s2", student_name=names["s2"],
            confidence=0.40, fusion_alpha=1.0, best_audio_score=0.40, second_best_audio_score=0.38,
            embedding=v_q, audio_scores={"s1": 0.38, "s2": 0.40}, final_scores={"s1": 0.38, "s2": 0.40},
        ),
        FusedSegment(
            start=3.6, end=6.0, student_id="s2", student_name=names["s2"],
            confidence=0.82, fusion_alpha=1.0, best_audio_score=0.68, second_best_audio_score=0.22,
            embedding=v2, audio_scores={"s1": 0.22, "s2": 0.68}, final_scores={"s1": 0.22, "s2": 0.68},
        ),
    ]
    refined = refine_with_in_turn_anchors(segments, names)
    assert refined[1].student_id == "s1"

    # Viterbi short-burst continuity rescues unknown "Hello" sandwiched near s1
    burst_segs = [
        FusedSegment(
            start=0.0, end=2.0, student_id="s1", student_name=names["s1"],
            confidence=0.60, fusion_alpha=1.0, best_audio_score=0.55, second_best_audio_score=0.25,
        ),
        FusedSegment(
            start=2.2, end=2.55, student_id=None, student_name=None,
            confidence=0.0, fusion_alpha=1.0,
        ),
        FusedSegment(
            start=2.7, end=4.5, student_id="s1", student_name=names["s1"],
            confidence=0.58, fusion_alpha=1.0, best_audio_score=0.52, second_best_audio_score=0.22,
        ),
    ]
    smoothed = smooth_short_bursts(burst_segs, names)
    assert smoothed[1].student_id == "s1"
    assert smoothed[1].confidence <= 0.45


@pytest.mark.asyncio
async def test_room_exemplar_collection_and_red_x_end_to_end():
    embedder = FakeSpeakerEmbedder(dim=256, seed=7)
    store = SessionStore()
    session = store.create_session(
        session_id="cafe-sess",
        students=[
            {"student_id": "s1", "student_name": "Thành viên 1"},
            {"student_id": "s2", "student_name": "Thành viên 2"},
        ],
        domain_terms=["FastAPI", "PostgreSQL"],
        language="vi",
    )
    v1 = _make_voice(3.5, f0_hz=120.0, formants=(450.0, 1200.0))
    v2 = _make_voice(3.5, f0_hz=235.0, formants=(850.0, 2350.0))
    r1 = enroll_student("s1", v1, embedder, vad_fn=lambda a: [(0, a.size)])
    r2 = enroll_student("s2", v2, embedder, vad_fn=lambda a: [(0, a.size)])
    store.update_student_enrollment("cafe-sess", "s1", r1.centroid, r1.embeddings_count, r1.speech_duration_s, exemplars=r1.exemplars)
    store.update_student_enrollment("cafe-sess", "s2", r2.centroid, r2.embeddings_count, r2.speech_duration_s, exemplars=r2.exemplars)

    # Single merged segment [0..6s] containing s1 (0..3s) + s2 (3..6s) with zero-gap '?' switch
    merged_audio = np.concatenate([v1[: 3 * SAMPLE_RATE], v2[: 3 * SAMPLE_RATE]])
    refiner = TurnRefiner(
        embedder=embedder,
        segmenter=SimpleNamespace(name="stub", segment=lambda a, sample_rate=SAMPLE_RATE: [AudioSegment(0.0, 6.0)]),
        asr_fn=lambda a, language=None, initial_prompt=None: [
            SimpleNamespace(
                start=0.0,
                end=6.0,
                no_speech_prob=0.0,
                words=[
                    SimpleNamespace(word="Đang", start=0.2, end=0.8, probability=0.9),
                    SimpleNamespace(word="ở", start=0.8, end=1.4, probability=0.9),
                    SimpleNamespace(word="quán", start=1.4, end=2.2, probability=0.9),
                    SimpleNamespace(word="gì?", start=2.2, end=2.95, probability=0.9),
                    SimpleNamespace(word="Tôi", start=3.02, end=3.6, probability=0.9),
                    SimpleNamespace(word="đang", start=3.6, end=4.4, probability=0.9),
                    SimpleNamespace(word="review.", start=4.4, end=5.8, probability=0.9),
                ],
            )
        ],
    )
    ts = TurnState(session_id="cafe-sess", turn_id="t-cafe")
    ts.append_pcm(_float_to_s16le(merged_audio))
    final = await refiner.refine_turn(ts, session, dev_no_auth=True)
    utts = final.payload.utterances
    assert len(utts) == 2
    assert utts[0].student_id == "s1"
    assert utts[1].student_id == "s2"
    # Both 3.0s clean segments should also be captured as room-adapted exemplars
    assert len(session.students["s1"].session_exemplars) == 1
    assert len(session.students["s2"].session_exemplars) == 1
