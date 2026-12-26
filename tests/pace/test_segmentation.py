"""Offline tests for Pass 2 TurnSegmenter backends (Pyannote powerset + Silero change-point)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from whisperlivekit.pace.segmentation import (
    AudioSegment,
    PyannoteSegmenter,
    SileroChangePointSegmenter,
    TurnSegmenter,
    create_segmenter,
)
from whisperlivekit.pace.voiceprint import SAMPLE_RATE, FakeSpeakerEmbedder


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
        sig += gain * np.sin(2.0 * math.pi * freq * t + 0.17 * k)
    envelope = 0.65 + 0.35 * np.sin(2.0 * math.pi * 4.0 * t)
    sig *= envelope
    sig /= max(float(np.max(np.abs(sig))), 1e-6)
    return (sig * amplitude).astype(np.float32)


def test_audio_segment_validation_and_create_segmenter_factory(monkeypatch):
    seg = AudioSegment(start=-1.0, end=2.5, confidence=float("nan"))
    assert seg.start == 0.0
    assert seg.end == 2.5
    assert seg.duration_s == 2.5
    assert seg.confidence == 1.0

    with pytest.raises(ValueError):
        create_segmenter("invalid-backend")

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="unavailable"):
        create_segmenter("pyannote", require_gpu_for_pyannote=True)

    auto_seg = create_segmenter("auto", embedder=FakeSpeakerEmbedder(dim=128, seed=1))
    assert isinstance(auto_seg, SileroChangePointSegmenter)
    assert isinstance(auto_seg, TurnSegmenter)
    assert auto_seg.name == "silero"

    silero_seg = create_segmenter("silero", embedder=None)
    assert isinstance(silero_seg, SileroChangePointSegmenter)

    # Check PyannoteSegmenter.is_available failure branches
    ok, reason = PyannoteSegmenter.is_available()
    assert ok is False
    assert "pyannote.audio" in reason

    import importlib.util

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    ok2, reason2 = PyannoteSegmenter.is_available()
    assert ok2 is False
    assert "HF_TOKEN" in reason2

    monkeypatch.setenv("HF_TOKEN", "hf_dummy_test")
    ok3, reason3 = PyannoteSegmenter.is_available(require_gpu=False)
    assert ok3 is True
    assert reason3 == "ok"


def test_pyannote_segmenter_powerset_decoding_turn_change_overlap_and_gap_merge():
    # 40 frames over 4.0s -> 0.1s per frame
    # Frames 0..11: speaker 0 (class 1) with a 1-frame silence gap at frame 5 (< min_gap_s=0.15)
    # Frames 12..14: silence (class 0, 0.3s >= min_gap_s)
    # Frames 15..24: speaker 1 (class 2)
    # Frames 25..31: overlap {0, 1} (class 4)
    # Frame 33: tiny 1-frame blip (0.1s < min_segment_s=0.25) -> filtered out
    # Frames 34..39: silence
    probs = np.zeros((40, 7), dtype=np.float32)
    probs[:, 0] = 0.01
    for t in range(0, 12):
        if t == 5:
            probs[t, 0] = 0.94
        else:
            probs[t, 1] = 0.94
    for t in range(12, 15):
        probs[t, 0] = 0.94
    for t in range(15, 25):
        probs[t, 2] = 0.94
    for t in range(25, 32):
        probs[t, 4] = 0.94
    probs[32, 0] = 0.94
    probs[33, 3] = 0.94  # blip
    for t in range(34, 40):
        probs[t, 0] = 0.94

    def fake_loader():
        def _infer(audio_dict):
            assert "waveform" in audio_dict
            assert audio_dict["sample_rate"] == SAMPLE_RATE
            return SimpleNamespace(
                data=probs,
                sliding_window=SimpleNamespace(start=0.0, step=0.1, duration=4.0),
            )

        return _infer

    segmenter = create_segmenter(
        "pyannote",
        model_loader=fake_loader,
        min_gap_s=0.15,
        min_segment_s=0.25,
    )
    assert isinstance(segmenter, PyannoteSegmenter)
    audio = _make_voice(4.0, f0_hz=140.0, formants=(500.0, 1500.0))
    segs = segmenter.segment(audio)

    assert len(segs) == 3
    assert segs[0].start == pytest.approx(0.0, abs=0.02)
    assert segs[0].end == pytest.approx(1.2, abs=0.02)
    assert segs[0].is_overlap is False
    assert segs[0].speaker_label == "spk0"

    assert segs[1].start == pytest.approx(1.5, abs=0.02)
    assert segs[1].end == pytest.approx(2.5, abs=0.02)
    assert segs[1].is_overlap is False
    assert segs[1].speaker_label == "spk1"

    assert segs[2].start == pytest.approx(2.5, abs=0.02)
    assert segs[2].end == pytest.approx(3.2, abs=0.02)
    assert segs[2].is_overlap is True
    assert segs[2].speaker_label == "spk0,spk1"


def test_pyannote_segmenter_multi_window_aggregation():
    # Simulate 2 overlapping windows of 10s (100 frames each, step=5s) over a 15s clip.
    win0 = np.zeros((100, 7), dtype=np.float32)
    win1 = np.zeros((100, 7), dtype=np.float32)
    win0[:, 0] = 0.01
    win1[:, 0] = 0.01
    # Win0 [0..10s]: 0..4s spk0 (cls 1), 4..8s spk1 (cls 2), 8..10s overlap {0,1} (cls 4)
    win0[0:40, 1] = 0.94
    win0[40:80, 2] = 0.94
    win0[80:100, 4] = 0.94
    # Win1 [5..15s] (with permuted local IDs): 5..8s spk2 (cls 3), 8..10s overlap {1,2} (cls 6), 10..15s spk1 (cls 2)
    win1[0:30, 3] = 0.94
    win1[30:50, 6] = 0.94
    win1[50:100, 2] = 0.94

    stacked = np.stack([win0, win1], axis=0)

    segmenter = PyannoteSegmenter(
        model_loader=lambda: (
            lambda _: SimpleNamespace(
                data=stacked,
                sliding_window=SimpleNamespace(start=0.0, step=5.0, duration=10.0),
            )
        ),
        min_gap_s=0.15,
        min_segment_s=0.25,
    )
    audio = _make_voice(15.0, f0_hz=140.0, formants=(500.0, 1500.0))
    segs = segmenter.segment(audio)
    assert len(segs) >= 3
    assert any(s.is_overlap and 7.5 <= s.start <= 8.5 and 9.5 <= s.end <= 10.5 for s in segs)


def test_silero_segmenter_empty_silence_and_short_region():
    embedder = FakeSpeakerEmbedder(dim=128, seed=7)
    segmenter = SileroChangePointSegmenter(embedder=embedder, min_segment_s=0.5)

    assert segmenter.segment(np.zeros(0, dtype=np.float32)) == []
    assert segmenter.segment(np.ones(200, dtype=np.float32) * 0.2) == []
    assert segmenter.segment(np.zeros(SAMPLE_RATE * 2, dtype=np.float32)) == []

    # Region < 2 * min_segment_s (0.8s < 1.0s) preserved without embed() ValueError
    short_voice = _make_voice(0.8, f0_hz=130.0, formants=(450.0, 1300.0))
    segs = SileroChangePointSegmenter(
        embedder=embedder,
        vad_fn=lambda a: [(0, a.size)],
        min_segment_s=0.5,
    ).segment(short_voice)
    assert len(segs) == 1
    assert segs[0].duration_s == pytest.approx(0.8, abs=0.01)


def test_silero_segmenter_single_two_and_three_speaker_splits():
    embedder = FakeSpeakerEmbedder(dim=256, seed=11)
    voice_a = _make_voice(2.5, f0_hz=115.0, formants=(400.0, 1100.0))
    voice_b = _make_voice(2.5, f0_hz=230.0, formants=(850.0, 2200.0))
    voice_c = _make_voice(2.5, f0_hz=320.0, formants=(1200.0, 2900.0))

    # 1. Single speaker -> 1 segment (no spurious split)
    single = _make_voice(3.5, f0_hz=115.0, formants=(400.0, 1100.0))
    seg_single = SileroChangePointSegmenter(
        embedder=embedder,
        vad_fn=lambda a: [(0, a.size)],
        change_threshold=0.35,
        min_segment_s=0.5,
    ).segment(single)
    assert len(seg_single) == 1

    # 2. Two speakers -> 2 segments split near t = 2.5s
    two_spk = np.concatenate([voice_a, voice_b])
    seg_two = SileroChangePointSegmenter(
        embedder=embedder,
        vad_fn=lambda a: [(0, a.size)],
        change_threshold=0.35,
        min_segment_s=0.5,
    ).segment(two_spk)
    assert len(seg_two) == 2
    assert seg_two[0].end == pytest.approx(2.5, abs=0.3)
    assert seg_two[1].start == pytest.approx(seg_two[0].end, abs=1e-6)

    # 3. Three speakers -> 3 segments split near t = 2.5s and t = 5.0s (greedy NMS prevents double split)
    three_spk = np.concatenate([voice_a, voice_b, voice_c])
    seg_three = SileroChangePointSegmenter(
        embedder=embedder,
        vad_fn=lambda a: [(0, a.size)],
        change_threshold=0.35,
        min_segment_s=0.8,
    ).segment(three_spk)
    assert len(seg_three) == 3
    assert seg_three[0].end == pytest.approx(2.5, abs=0.3)
    assert seg_three[1].end == pytest.approx(5.0, abs=0.3)


def test_silero_segmenter_with_real_bundled_silero_vad_onnx():
    embedder = FakeSpeakerEmbedder(dim=128, seed=19)
    silence = np.zeros(int(0.5 * SAMPLE_RATE), dtype=np.float32)
    voice_a = _make_voice(2.2, f0_hz=120.0, formants=(430.0, 1200.0), amplitude=0.35)
    voice_b = _make_voice(2.2, f0_hz=235.0, formants=(880.0, 2300.0), amplitude=0.35)
    clip = np.concatenate([silence, voice_a, silence, voice_b, silence])

    segmenter = SileroChangePointSegmenter(embedder=embedder, min_segment_s=0.5)
    segs = segmenter.segment(clip)
    assert len(segs) >= 1
    assert all(s.duration_s > 0.0 for s in segs)
    assert all(0.0 <= s.start <= s.end <= len(clip) / float(SAMPLE_RATE) for s in segs)


def test_silero_segmenter_sorts_unsorted_vad_regions_before_merging():
    voice = _make_voice(3.0, f0_hz=130.0, formants=(450.0, 1300.0))
    segmenter = SileroChangePointSegmenter(
        embedder=None,
        vad_fn=lambda _a: [(32000, 48000), (0, 16000)],
        min_segment_s=0.5,
    )
    segs = segmenter.segment(voice)
    assert len(segs) == 2
    assert segs[0].start == pytest.approx(0.0)
    assert segs[0].end == pytest.approx(1.0)
    assert segs[1].start == pytest.approx(2.0)
    assert segs[1].end == pytest.approx(3.0)


def test_pyannote_multi_window_jittered_speaker_change_is_detected():
    # 4 overlapping 10s windows (step=2.5s, 100 frames each -> 0.1s/frame) over 17.5s.
    # True transition from spk0 -> spk1 is at ~8.0s, jittered ±1..2 frames across windows!
    win_dur = 10.0
    step = 2.5
    starts = [0.0, 2.5, 5.0, 7.5]
    jitter_times = [7.8, 8.0, 8.1, 7.9]  # each window disagrees on the exact frame
    windows = []
    for w_start, t_cut in zip(starts, jitter_times):
        probs = np.zeros((100, 7), dtype=np.float32)
        probs[:, 0] = 0.01
        for f in range(100):
            t = w_start + (f + 0.5) * 0.1
            if t < t_cut:
                probs[f, 1] = 0.94
            else:
                probs[f, 2] = 0.94
        windows.append(probs)

    stacked = np.stack(windows, axis=0)
    segmenter = PyannoteSegmenter(
        model_loader=lambda: (
            lambda _: SimpleNamespace(
                data=stacked,
                sliding_window=SimpleNamespace(start=0.0, step=step, duration=win_dur),
            )
        ),
        min_gap_s=0.15,
        min_segment_s=0.25,
    )
    audio = _make_voice(17.5, f0_hz=140.0, formants=(500.0, 1500.0))
    segs = segmenter.segment(audio)
    assert len(segs) == 2
    assert 7.5 <= segs[0].end <= 8.4
    assert segs[1].start == pytest.approx(segs[0].end, abs=0.05)
