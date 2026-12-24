"""Offline tests for Pass 2 Confidence-Gated Audio-Visual Late Fusion."""

from __future__ import annotations

import math

import numpy as np
import pytest

from whisperlivekit.pace.auth import canonical_json
from whisperlivekit.pace.av_fusion import AudioVisualFusion
from whisperlivekit.pace.live_turn import SanitizedFaceTelemetry, VisualTelemetrySample
from whisperlivekit.pace.schemas import TurnFinalPayload, TurnUtterance
from whisperlivekit.pace.segmentation import AudioSegment
from whisperlivekit.pace.voiceprint import SAMPLE_RATE, FakeSpeakerEmbedder, enroll_student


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


def _enrolled_pair():
    embedder = FakeSpeakerEmbedder(dim=256, seed=21)
    alice_sig = _make_voice(3.5, f0_hz=115.0, formants=(420.0, 1150.0))
    bob_sig = _make_voice(3.5, f0_hz=235.0, formants=(850.0, 2250.0))
    res_a = enroll_student("s1", alice_sig, embedder, vad_fn=lambda a: [(0, a.size)])
    res_b = enroll_student("s2", bob_sig, embedder, vad_fn=lambda a: [(0, a.size)])
    centroids = {"s1": res_a.centroid, "s2": res_b.centroid}
    names = {"s1": "Alice", "s2": "Bob"}
    return embedder, centroids, names


def test_av_fusion_gating_alphas_080_045_100_and_timebases():
    embedder, centroids, names = _enrolled_pair()
    fusion = AudioVisualFusion()

    # 1. Long confident audio (>= 1.5s) + visible face -> alpha = 0.80
    alice_long = _make_voice(2.2, f0_hz=115.0, formants=(420.0, 1150.0))
    # Telemetry sits in ±150ms boundary (e.g. -100ms before 0.2s segment -> 100ms)
    tel_long = [
        VisualTelemetrySample(
            t_ms=100,
            server_ms=1,
            faces=(
                SanitizedFaceTelemetry("s1", True, 2.5, 1.0),
                SanitizedFaceTelemetry("s2", True, 0.0, 0.0),
            ),
        )
    ]
    res_long = fusion.fuse(
        audio_16k=alice_long,
        segments=[AudioSegment(start=0.2, end=2.2)],
        telemetry=tel_long,
        embedder=embedder,
        enrolled_centroids=centroids,
        student_names=names,
    )
    assert len(res_long.segments) == 1
    assert res_long.segments[0].student_id == "s1"
    assert res_long.segments[0].fusion_alpha == pytest.approx(0.80)

    # 2. Short segment (< 1.5s) + ambiguous/noisy audio + 1 active lip -> alpha = 0.45 swings winner
    # Mix Alice and Bob equally so audio is uncertain, while Bob's lips move actively
    alice_short = _make_voice(0.8, f0_hz=115.0, formants=(420.0, 1150.0))
    bob_short = _make_voice(0.8, f0_hz=235.0, formants=(850.0, 2250.0))
    mixed_short = (0.5 * alice_short + 0.5 * bob_short).astype(np.float32)
    tel_short = [
        VisualTelemetrySample(
            t_ms=400,
            server_ms=2,
            faces=(
                SanitizedFaceTelemetry("s1", True, 0.0, 0.0),
                SanitizedFaceTelemetry("s2", True, 2.5, 1.0),
            ),
        )
    ]
    res_short = fusion.fuse(
        audio_16k=mixed_short,
        segments=[AudioSegment(start=0.0, end=0.8)],
        telemetry=tel_short,
        embedder=embedder,
        enrolled_centroids=centroids,
        student_names=names,
    )
    assert len(res_short.segments) == 1
    assert res_short.segments[0].fusion_alpha == pytest.approx(0.45)
    assert res_short.segments[0].student_id == "s2"

    # 3. Camera off (face_visible=False) or empty telemetry -> alpha = 1.0 (100% Audio)
    tel_cam_off = [
        VisualTelemetrySample(
            t_ms=500,
            server_ms=5,
            faces=(SanitizedFaceTelemetry("s1", False, 5.0, 0.0),),
        )
    ]
    res_cam_off = fusion.fuse(
        audio_16k=alice_long,
        segments=[AudioSegment(start=0.0, end=2.0)],
        telemetry=tel_cam_off,
        embedder=embedder,
        enrolled_centroids=centroids,
        student_names=names,
    )
    assert res_cam_off.segments[0].fusion_alpha == pytest.approx(1.0)
    assert res_cam_off.segments[0].student_id == "s1"

    # 4. Epoch-scaled t_ms falls back to server_ms alignment
    tel_epoch = [
        VisualTelemetrySample(
            t_ms=1_700_000_000_500,
            server_ms=500,
            faces=(SanitizedFaceTelemetry("s1", True, 2.2, 1.0),),
        )
    ]
    res_epoch = fusion.fuse(
        audio_16k=alice_long,
        segments=[AudioSegment(start=0.45, end=2.2)],
        telemetry=tel_epoch,
        embedder=embedder,
        enrolled_centroids=centroids,
        student_names=names,
        turn_duration_s=2.2,
    )
    assert res_epoch.segments[0].fusion_alpha == pytest.approx(0.80)


def test_av_fusion_external_noise_and_empty_enrollment_safety():
    embedder, centroids, names = _enrolled_pair()
    fusion = AudioVisualFusion(noise_audio_threshold=0.55)

    # Unenrolled high-frequency noise (distinct from Alice/Bob) with visible faces & 0/2 mouths moving
    noise = _make_voice(1.5, f0_hz=410.0, formants=(1800.0, 3400.0))
    tel_quiet_faces = [
        VisualTelemetrySample(
            t_ms=500,
            server_ms=10,
            faces=(
                SanitizedFaceTelemetry("s1", True, 0.05, 1.0),
                SanitizedFaceTelemetry("s2", True, 0.02, 1.0),
            ),
        )
    ]
    res_noise = fusion.fuse(
        audio_16k=noise,
        segments=[AudioSegment(start=0.0, end=1.5)],
        telemetry=tel_quiet_faces,
        embedder=embedder,
        enrolled_centroids=centroids,
        student_names=names,
    )
    assert res_noise.segments == []
    assert len(res_noise.external_noise_segments) == 1
    assert res_noise.external_noise_segments[0].reason == "external_noise"

    # Empty enrollment safety: MUST NOT drop speech as external_noise when centroids == {}
    res_empty = fusion.fuse(
        audio_16k=noise,
        segments=[AudioSegment(start=0.0, end=1.5)],
        telemetry=tel_quiet_faces,
        embedder=embedder,
        enrolled_centroids={},
        student_names={"s1": "Alice"},
    )
    assert res_empty.external_noise_segments == []
    assert len(res_empty.segments) == 1
    assert res_empty.segments[0].student_id is None

    # No-embedder safety: MUST NOT drop speech as external_noise when audio was not scored
    res_no_embedder = fusion.fuse(
        audio_16k=noise,
        segments=[AudioSegment(start=0.0, end=1.5)],
        telemetry=tel_quiet_faces,
        embedder=None,
        enrolled_centroids=centroids,
        student_names=names,
    )
    assert res_no_embedder.external_noise_segments == []
    assert len(res_no_embedder.segments) == 1
    assert res_no_embedder.segments[0].student_id is None


def test_av_fusion_overlap_short_slice_and_nan_sanitization():
    embedder, centroids, names = _enrolled_pair()
    fusion = AudioVisualFusion()

    alice = _make_voice(1.8, f0_hz=115.0, formants=(420.0, 1150.0))
    bob = _make_voice(1.8, f0_hz=235.0, formants=(850.0, 2250.0))
    both = (0.5 * alice + 0.5 * bob).astype(np.float32)

    tel_both = [
        VisualTelemetrySample(
            t_ms=500,
            server_ms=5,
            faces=(
                SanitizedFaceTelemetry("s1", True, 2.3, 1.0),
                SanitizedFaceTelemetry("s2", True, 2.1, 1.0),
            ),
        )
    ]
    res_ovl = fusion.fuse(
        audio_16k=both,
        segments=[AudioSegment(start=0.0, end=1.2, is_overlap=False)],
        telemetry=tel_both,
        embedder=embedder,
        enrolled_centroids=centroids,
        student_names=names,
    )
    assert len(res_ovl.segments) == 1
    seg = res_ovl.segments[0]
    assert seg.is_overlap is True
    assert set(seg.overlap_speakers) == {"s1", "s2"}
    assert res_ovl.overlap_duration_s == pytest.approx(1.2)

    # <400-sample slice + NaN/Inf in audio and telemetry must not crash or fail canonical_json
    dirty_audio = alice.copy()
    dirty_audio[0] = float("nan")
    dirty_audio[1] = float("inf")
    dirty_tel = [
        VisualTelemetrySample(
            t_ms=10,
            server_ms=1,
            faces=(SanitizedFaceTelemetry("s1", True, float("nan"), float("inf")),),
        )
    ]
    res_short = fusion.fuse(
        audio_16k=dirty_audio,
        segments=[AudioSegment(start=0.05, end=0.06)],  # 160 samples < 400
        telemetry=dirty_tel,
        embedder=embedder,
        enrolled_centroids=centroids,
        student_names=names,
    )
    assert len(res_short.segments) == 1
    s0 = res_short.segments[0]
    payload = TurnFinalPayload(
        session_id="s",
        turn_id="t",
        duration_s=1.8,
        response_latency_s=0.0,
        utterances=[
            TurnUtterance(
                student_id=s0.student_id,
                student_name=s0.student_name,
                text="ok",
                start=s0.start,
                end=s0.end,
                confidence=s0.confidence,
                is_overlap=s0.is_overlap,
                overlap_speakers=s0.overlap_speakers,
                fusion_alpha=s0.fusion_alpha,
            )
        ],
        overlap_duration_s=res_short.overlap_duration_s,
    )
    encoded = canonical_json(payload)
    assert "NaN" not in encoded and "Infinity" not in encoded
