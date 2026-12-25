"""Offline unit tests for Chặng 4 delivery/fluency/visual metrics."""

from __future__ import annotations

import unicodedata

import numpy as np
import pytest

from whisperlivekit.pace.auth import canonical_json
from whisperlivekit.pace.fluency_metrics import (
    compute_response_latency_s,
    compute_turn_metrics,
)
from whisperlivekit.pace.live_turn import SanitizedFaceTelemetry, VisualTelemetrySample
from whisperlivekit.pace.schemas import TurnFinalPayload, TurnUtterance, WordTimestamp
from whisperlivekit.pace.segmentation import AudioSegment
from whisperlivekit.pace.session_store import SessionStore
from whisperlivekit.pace.voiceprint import SAMPLE_RATE


def _make_session():
    store = SessionStore()
    return store.create_session(
        session_id="metrics-sess",
        students=[
            {"student_id": "s1", "student_name": "An"},
            {"student_id": "s2", "student_name": "Bình"},
            {"student_id": "s3", "student_name": "Cường"},
        ],
        domain_terms=["OrderFlow"],
        language="vi",
    )


def _tone(duration_s: float, amplitude: float = 0.2) -> np.ndarray:
    n = int(round(duration_s * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    return (amplitude * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)


def test_response_latency_explicit_and_fallbacks():
    assert compute_response_latency_s(1.42) == pytest.approx(1.42)
    u = TurnUtterance(
        student_id="s1",
        student_name="An",
        text="Dạ",
        start=1.2,
        end=2.0,
        confidence=0.9,
        words=[WordTimestamp(word="Dạ", start=1.25, end=1.5, prob=0.9)],
    )
    assert compute_response_latency_s(None, utterances=[u]) == pytest.approx(1.25)
    assert compute_response_latency_s(0.0, utterances=[u], vad_segments=[AudioSegment(0.9, 2.0)]) == pytest.approx(0.9)
    assert compute_response_latency_s(None, utterances=[], vad_segments=[]) == 0.0


def test_intra_speaker_pauses_fillers_repetitions_and_speech_rates():
    session = _make_session()
    # Build NFD-encoded Vietnamese filler "ờm" to verify NFC normalization works
    nfd_om = unicodedata.normalize("NFD", "ờm")

    u1 = TurnUtterance(
        student_id="s1",
        student_name="An",
        text="Dạ ờm kiểu như em em làm OrderFlow.",
        start=1.0,
        end=6.0,
        confidence=0.9,
        words=[
            WordTimestamp(word="Dạ", start=1.0, end=1.2, prob=0.95),
            WordTimestamp(word=nfd_om, start=1.8, end=2.0, prob=0.80),        # pause 0.6s (normal)
            WordTimestamp(word="kiểu", start=2.1, end=2.3, prob=0.90),
            WordTimestamp(word="như", start=2.3, end=2.5, prob=0.90),
            WordTimestamp(word="em", start=3.9, end=4.1, prob=0.92),          # pause 1.4s (long)
            WordTimestamp(word="em", start=4.2, end=4.4, prob=0.92),          # repetition "em"
            WordTimestamp(word="làm", start=4.5, end=4.8, prob=0.95),
            WordTimestamp(word="OrderFlow.", start=4.8, end=6.0, prob=0.96),
        ],
    )
    # Cross-speaker gap (6.0 -> 8.0) must NOT count as intra-speaker pause for s1 or s2
    u2 = TurnUtterance(
        student_id="s2",
        student_name="Bình",
        text="uh okay.",
        start=8.0,
        end=10.0,
        confidence=0.85,
        words=[
            WordTimestamp(word="uh", start=8.0, end=8.2, prob=0.80),
            WordTimestamp(word="okay.", start=8.3, end=10.0, prob=0.90),
        ],
    )
    # Subsequent utterance by s2 with 0.7s gap after u2 MUST count as intra-speaker pause
    u3 = TurnUtterance(
        student_id="s2",
        student_name="Bình",
        text="Done.",
        start=10.7,
        end=11.5,
        confidence=0.88,
        words=[WordTimestamp(word="Done.", start=10.7, end=11.5, prob=0.90)],
    )

    metrics, silent = compute_turn_metrics(
        session=session,
        utterances=[u1, u2, u3],
        turn_duration_s=12.0,
    )
    assert silent == ["s3"]

    m1 = metrics["s1"]
    assert m1.student_name == "An"
    assert m1.pause_count == 2
    assert m1.long_pause_count == 1
    assert m1.total_pause_s == pytest.approx(2.0, abs=1e-3)
    assert m1.longest_pause_s == pytest.approx(1.4, abs=1e-3)
    assert m1.filler_count == 3  # "ờm", "kiểu như", repetition "em"
    sources = [f.source for f in m1.fillers]
    assert sources.count("text") == 2
    assert sources.count("repetition") == 1
    assert m1.wpm == pytest.approx((8 / 5.0) * 60.0, rel=1e-2)
    assert m1.articulation_wpm == pytest.approx((8 / 3.0) * 60.0, rel=1e-2)
    assert m1.articulation_wpm > m1.wpm

    m2 = metrics["s2"]
    assert m2.pause_count == 1
    assert m2.long_pause_count == 0
    assert m2.filler_count == 1
    assert m2.fillers[0].text == "uh"

    assert m1.share_ratio + m2.share_ratio == pytest.approx(1.0, abs=1e-3)
    assert metrics["s3"].share_ratio == 0.0
    assert metrics["s3"].student_name == "Cường"


def test_voiced_hesitations_energy_and_visual_metrics():
    session = _make_session()
    audio = np.concatenate([np.zeros(SAMPLE_RATE, dtype=np.float32), _tone(4.0, amplitude=0.2)])

    u1 = TurnUtterance(
        student_id="s1",
        student_name="An",
        text="Em thì dùng cache.",
        start=1.0,
        end=4.5,
        confidence=0.92,
        words=[
            WordTimestamp(word="Em", start=1.0, end=1.2, prob=0.95),
            # Uncovered VAD speech from 1.25..1.85 -> 0.55s voiced gap (>= 0.25s)
            WordTimestamp(word="thì", start=1.9, end=2.8, prob=0.90),  # stretched short word 0.9s > 0.65s
            WordTimestamp(word="dùng", start=2.9, end=3.2, prob=0.95),
            WordTimestamp(word="cache.", start=3.3, end=4.5, prob=0.96),
        ],
    )
    vad_segs = [AudioSegment(start=1.0, end=4.5)]
    telemetry = [
        VisualTelemetrySample(
            t_ms=1500,
            server_ms=10,
            faces=(
                SanitizedFaceTelemetry("s1", True, 2.0, 1.0),
                SanitizedFaceTelemetry("s2", True, 0.0, 0.0),
            ),
        ),
        VisualTelemetrySample(
            t_ms=2500,
            server_ms=20,
            faces=(
                SanitizedFaceTelemetry("s1", True, 1.0, 0.6),
                SanitizedFaceTelemetry("s1", False, 5.0, 0.0),  # occluded -> ignored
            ),
        ),
    ]

    metrics, silent = compute_turn_metrics(
        session=session,
        utterances=[u1],
        audio_16k=audio,
        vad_segments=vad_segs,
        telemetry=telemetry,
        turn_duration_s=5.0,
    )
    assert silent == ["s2", "s3"]
    m1 = metrics["s1"]
    reasons = {h.reason for h in m1.voiced_hesitations}
    assert "untranscribed_vad" in reasons
    assert "stretched_word" in reasons
    assert m1.voiced_hesitation_count == 2
    assert m1.energy_db_mean is not None and -25.0 < m1.energy_db_mean < -10.0
    assert m1.energy_db_std is not None and m1.energy_db_std >= 0.0
    assert m1.eye_contact_ratio == pytest.approx(0.8, abs=1e-3)
    assert m1.lip_engagement == pytest.approx(1.5, abs=1e-3)

    # Without telemetry -> visual metrics remain None
    metrics_no_cam, _ = compute_turn_metrics(
        session=session,
        utterances=[u1],
        audio_16k=audio,
        vad_segments=vad_segs,
        telemetry=[],
        turn_duration_s=5.0,
    )
    assert metrics_no_cam["s1"].eye_contact_ratio is None
    assert metrics_no_cam["s1"].lip_engagement is None

    # Canonical JSON serialization must succeed with no NaN/Infinity
    payload = TurnFinalPayload(
        session_id="metrics-sess",
        turn_id="t1",
        duration_s=5.0,
        response_latency_s=1.0,
        utterances=[u1],
        student_metrics=metrics,
        silent_students=silent,
    )
    encoded = canonical_json(payload)
    assert "NaN" not in encoded and "Infinity" not in encoded
