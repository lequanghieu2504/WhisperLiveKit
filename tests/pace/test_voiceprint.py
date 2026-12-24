"""Offline unit tests for voiceprint normalization, VAD, enrollment QC, EMA, and WeSpeaker I/O."""

import io
import math
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from whisperlivekit.pace.voiceprint import (
    SAMPLE_RATE,
    EnrollmentError,
    FakeSpeakerEmbedder,
    WeSpeakerOnnxEmbedder,
    cosine_similarity,
    decode_audio_to_16k_mono,
    enroll_student,
    extract_speech_segments,
    l2_normalize,
    maybe_adapt_ema,
    rms_normalize,
)


def _make_voiced_signal(
    duration_s: float,
    f0_hz: float = 130.0,
    formants_hz: tuple[float, float] = (520.0, 1450.0),
    amplitude: float = 0.25,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Create a speech-like multi-harmonic formant signal modulated at ~4 Hz syllabic rate."""
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = np.zeros(n, dtype=np.float32)
    for k in range(1, 10):
        freq = k * f0_hz
        gain = 1.0 / (k**0.7)
        for f_center in formants_hz:
            gain += 0.8 * math.exp(-((freq - f_center) ** 2) / (2.0 * (250.0**2)))
        sig += gain * np.sin(2.0 * math.pi * freq * t + 0.17 * k)
    envelope = 0.65 + 0.35 * np.sin(2.0 * math.pi * 4.0 * t)
    sig = sig * envelope
    sig = sig / max(float(np.max(np.abs(sig))), 1e-6)
    return (sig * amplitude).astype(np.float32)


def test_rms_normalize_normal_silence_and_nan_safety():
    tone = _make_voiced_signal(1.0, f0_hz=140.0, amplitude=0.02)
    normed = rms_normalize(tone, target_dbfs=-20.0)
    assert normed.dtype == np.float32
    rms = float(np.sqrt(np.mean(np.square(normed, dtype=np.float64))))
    assert math.isclose(rms, 0.1, rel_tol=1e-2)
    assert np.all(np.isfinite(normed))

    # Empty and pure silence stay zero without NaN/Inf
    assert rms_normalize(np.array([], dtype=np.float32)).size == 0
    zeros = np.zeros(1600, dtype=np.float32)
    out_zeros = rms_normalize(zeros)
    assert np.all(out_zeros == 0.0)
    assert np.all(np.isfinite(out_zeros))

    # Near-zero noise (< 1e-6) is zeroed instead of exploding
    tiny = np.full(1600, 1e-8, dtype=np.float32)
    assert np.all(rms_normalize(tiny) == 0.0)

    # NaN / Inf inputs are sanitized cleanly
    dirty = np.array([0.1, np.nan, np.inf, -np.inf, -0.1] * 100, dtype=np.float32)
    clean = rms_normalize(dirty)
    assert np.all(np.isfinite(clean))
    assert np.all(np.abs(clean) <= 1.0)


def test_fake_speaker_embedder_consistency_and_separation():
    embedder = FakeSpeakerEmbedder(dim=256, seed=7)
    spk_a_1 = _make_voiced_signal(3.0, f0_hz=120.0, formants_hz=(450.0, 1200.0))
    spk_a_2 = _make_voiced_signal(3.5, f0_hz=122.0, formants_hz=(460.0, 1220.0))
    spk_b = _make_voiced_signal(3.0, f0_hz=235.0, formants_hz=(850.0, 2400.0))

    emb_a1 = embedder.embed(spk_a_1)
    emb_a2 = embedder.embed(spk_a_2)
    emb_b = embedder.embed(spk_b)

    assert emb_a1.shape == (256,)
    assert math.isclose(float(np.linalg.norm(emb_a1)), 1.0, abs_tol=1e-5)
    assert cosine_similarity(emb_a1, emb_a2) > 0.85
    assert cosine_similarity(emb_a1, emb_b) < 0.50

    with pytest.raises(ValueError, match="400"):
        embedder.embed(np.ones(399, dtype=np.float32))


def test_silero_vad_offline_silence_and_eof_tail_closure(monkeypatch):
    # Real bundled Silero VAD ONNX returns empty segments for silence
    silence = np.zeros(SAMPLE_RATE * 2, dtype=np.float32)
    assert extract_speech_segments(silence, sample_rate=SAMPLE_RATE) == []

    # Test EOF tail closure & non-512 padding when VAD remains triggered at end of clip
    class AlwaysSpeechModel:
        def reset_states(self):
            pass

        def __call__(self, x, sr):
            return SimpleNamespace(item=lambda: 0.95)

    import whisperlivekit.pace.voiceprint as vp_mod
    import whisperlivekit.silero_vad_iterator as sv_mod

    monkeypatch.setattr(vp_mod, "_get_silero_vad_backend", lambda: ("jit", AlwaysSpeechModel()))
    monkeypatch.setattr(sv_mod, "OnnxWrapper", lambda session: AlwaysSpeechModel())

    odd_len = SAMPLE_RATE * 2 + 123  # not divisible by 512
    audio = np.ones(odd_len, dtype=np.float32) * 0.1
    segments = extract_speech_segments(audio, sample_rate=SAMPLE_RATE)
    assert segments == [(0, odd_len)]


def test_enroll_student_multi_window_qc_and_similar_pairs():
    embedder = FakeSpeakerEmbedder(dim=256, seed=123)
    spk_a = _make_voiced_signal(4.5, f0_hz=125.0, formants_hz=(480.0, 1300.0), amplitude=0.2)
    spk_a_dup = _make_voiced_signal(3.5, f0_hz=126.0, formants_hz=(485.0, 1310.0), amplitude=0.2)
    spk_b = _make_voiced_signal(4.5, f0_hz=230.0, formants_hz=(850.0, 2350.0), amplitude=0.2)

    def full_vad(arr):
        return [(0, len(arr))]

    res_a = enroll_student("sv1", spk_a, embedder, vad_fn=full_vad)
    assert res_a.embeddings_count == 2  # [0..3s] and [1.5..4.5s]
    assert math.isclose(res_a.speech_duration_s, 4.5, abs_tol=1e-3)
    assert math.isclose(float(np.linalg.norm(res_a.centroid)), 1.0, abs_tol=1e-5)
    assert res_a.quality_warnings == []
    assert res_a.similar_pairs == []

    # Re-enrolling same student_id skips self-comparison; distinct spk_b does not collide
    res_b = enroll_student(
        "sv2",
        spk_b,
        embedder,
        existing_centroids={"sv1": res_a.centroid, "sv2": res_a.centroid},
        vad_fn=full_vad,
    )
    assert res_b.similar_pairs == []

    # Enrolling near-duplicate voice triggers similar_pairs > 0.72
    res_dup = enroll_student(
        "sv3",
        spk_a_dup,
        embedder,
        existing_centroids={"sv1": res_a.centroid, "sv2": res_b.centroid},
        vad_fn=full_vad,
    )
    assert any(pid == "sv1" and sim > 0.72 for pid, sim in res_dup.similar_pairs)


def test_enroll_student_rejections_and_quality_warnings():
    embedder = FakeSpeakerEmbedder()
    def full_vad(arr):
        return [(0, len(arr))]

    # 1. Too short speech (< 3.0s)
    short = _make_voiced_signal(2.5, amplitude=0.2)
    with pytest.raises(EnrollmentError, match="Insufficient speech"):
        enroll_student("sv1", short, embedder, vad_fn=full_vad)

    # 2. Too quiet (< -45 dBFS)
    quiet = _make_voiced_signal(3.5, amplitude=0.002)
    with pytest.raises(EnrollmentError, match="too quiet"):
        enroll_student("sv1", quiet, embedder, vad_fn=full_vad)

    # 3. Severely degraded SNR (< 5 dB)
    speech_part = _make_voiced_signal(3.2, amplitude=0.1)
    loud_noise = np.random.default_rng(1).normal(0.0, 0.12, size=SAMPLE_RATE).astype(np.float32)
    combined = np.concatenate([loud_noise, speech_part])
    with pytest.raises(EnrollmentError, match="SNR"):
        enroll_student(
            "sv1",
            combined,
            embedder,
            vad_fn=lambda arr: [(SAMPLE_RATE, len(arr))],
        )

    # 4. Borderline warnings: clipping + moderate low volume / moderate SNR
    clipped = np.clip(_make_voiced_signal(3.2, amplitude=3.5), -1.0, 1.0)
    res_clip = enroll_student("sv1", clipped, embedder, vad_fn=full_vad)
    assert "clipping_detected" in res_clip.quality_warnings

    borderline_quiet = _make_voiced_signal(3.2, amplitude=0.03)  # ~ -41 dBFS RMS
    res_quiet = enroll_student("sv1", borderline_quiet, embedder, vad_fn=full_vad)
    assert "low_input_volume" in res_quiet.quality_warnings

    # Moderate noise (SNR ~7 dB -> passes >=5 dB gate, emits warning <10 dB)
    mod_noise = np.random.default_rng(2).normal(0.0, 0.012, size=SAMPLE_RATE).astype(np.float32)
    mod_combined = np.concatenate([mod_noise, _make_voiced_signal(3.2, amplitude=0.12)])
    res_mod_noise = enroll_student(
        "sv1",
        mod_combined,
        embedder,
        vad_fn=lambda arr: [(SAMPLE_RATE, len(arr))],
    )
    assert "elevated_background_noise" in res_mod_noise.quality_warnings


def test_maybe_adapt_ema_exact_boundaries():
    c = l2_normalize(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    new_v = l2_normalize(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))

    # Reject below exact thresholds
    assert maybe_adapt_ema(c, new_v, duration_s=2.49, is_overlap=False, best_score=0.90, second_best_score=0.50) is None
    assert maybe_adapt_ema(c, new_v, duration_s=3.0, is_overlap=True, best_score=0.90, second_best_score=0.50) is None
    assert maybe_adapt_ema(c, new_v, duration_s=3.0, is_overlap=False, best_score=0.749, second_best_score=0.50) is None
    assert maybe_adapt_ema(c, new_v, duration_s=3.0, is_overlap=False, best_score=0.85, second_best_score=0.71) is None

    # Exact boundary pass (including IEEE-754 0.95 - 0.80 == 0.1499999999999999)
    updated = maybe_adapt_ema(
        c,
        new_v,
        duration_s=2.5,
        is_overlap=False,
        best_score=0.95,
        second_best_score=0.80,
        alpha=0.1,
    )
    assert updated is not None
    assert math.isclose(float(np.linalg.norm(updated)), 1.0, abs_tol=1e-5)
    assert updated[1] > 0.0

    # second_best_score=None defaults to 0.0 -> passes when best_score == 0.75
    updated_single = maybe_adapt_ema(
        c,
        new_v,
        duration_s=2.5,
        is_overlap=False,
        best_score=0.75,
        second_best_score=None,
    )
    assert updated_single is not None


def test_wespeaker_onnx_embedder_fbank_and_dynamic_tensor_io(monkeypatch, tmp_path):
    dummy_onnx = tmp_path / "model.onnx"
    dummy_onnx.write_bytes(b"fake-onnx")

    recorded = {}

    class FakeSession:
        def __init__(self, path, providers=None, sess_options=None):
            recorded["path"] = path
            recorded["providers"] = providers

        def get_inputs(self):
            return [SimpleNamespace(name="feats", shape=["B", "T", 80])]

        def get_outputs(self):
            return [SimpleNamespace(name="embs", shape=["B", 256])]

        def run(self, output_names, input_feed):
            recorded["output_names"] = output_names
            recorded["input_feed"] = input_feed
            vec = np.ones((1, 256), dtype=np.float32) * 2.0
            return [vec]

    fake_ort = SimpleNamespace(
        get_available_providers=lambda: ["CPUExecutionProvider"],
        SessionOptions=lambda: SimpleNamespace(),
        InferenceSession=FakeSession,
    )
    monkeypatch.setitem(__import__("sys").modules, "onnxruntime", fake_ort)

    embedder = WeSpeakerOnnxEmbedder(model_id_or_path=str(dummy_onnx), device="auto")
    sig = _make_voiced_signal(1.0, amplitude=0.2)
    feats = embedder.extract_fbank(sig)
    assert feats.ndim == 3 and feats.shape[0] == 1 and feats.shape[2] == 80
    assert np.allclose(feats.mean(axis=1), 0.0, atol=1e-5)

    emb = embedder.embed(sig)
    assert recorded["providers"] == ["CPUExecutionProvider"]
    assert recorded["output_names"] == ["embs"]
    assert "feats" in recorded["input_feed"]
    assert recorded["input_feed"]["feats"].shape == feats.shape
    assert emb.shape == (256,)
    assert math.isclose(float(np.linalg.norm(emb)), 1.0, abs_tol=1e-5)


def test_decode_audio_to_16k_mono_wav_and_pcm():
    # 44.1kHz stereo WAV -> 16kHz mono float32
    orig_sr = 44100
    t = np.arange(orig_sr, dtype=np.float32) / float(orig_sr)
    mono = 0.25 * np.sin(2.0 * math.pi * 440.0 * t)
    stereo = np.stack([mono, mono], axis=1)
    buf = io.BytesIO()
    sf.write(buf, stereo, orig_sr, format="WAV")
    decoded_wav = decode_audio_to_16k_mono(buf.getvalue(), format_hint="wav")
    assert abs(len(decoded_wav) - SAMPLE_RATE) <= 10
    assert decoded_wav.dtype == np.float32

    # Raw s16le PCM
    pcm_samples = (np.sin(2.0 * math.pi * 220.0 * np.arange(1600) / 16000.0) * 16000).astype(
        np.int16
    )
    decoded_pcm = decode_audio_to_16k_mono(pcm_samples.tobytes(), format_hint="pcm")
    assert decoded_pcm.shape == (1600,)
    assert np.max(np.abs(decoded_pcm)) <= 1.0


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_maybe_adapt_ema_rejects_non_finite_scalars_and_vectors(bad_val):
    c = l2_normalize(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    new_v = l2_normalize(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))

    assert maybe_adapt_ema(c, new_v, duration_s=bad_val, is_overlap=False, best_score=0.9, second_best_score=0.1) is None
    assert maybe_adapt_ema(c, new_v, duration_s=3.0, is_overlap=False, best_score=bad_val, second_best_score=0.1) is None
    assert maybe_adapt_ema(c, new_v, duration_s=3.0, is_overlap=False, best_score=0.9, second_best_score=bad_val) is None

    bad_centroid = np.array([1.0, bad_val, 0.0, 0.0], dtype=np.float32)
    bad_new = np.array([0.0, 1.0, bad_val, 0.0], dtype=np.float32)
    assert maybe_adapt_ema(bad_centroid, new_v, duration_s=3.0, is_overlap=False, best_score=0.9, second_best_score=0.1) is None
    assert maybe_adapt_ema(c, bad_new, duration_s=3.0, is_overlap=False, best_score=0.9, second_best_score=0.1) is None

    with pytest.raises(ValueError, match="alpha"):
        maybe_adapt_ema(c, new_v, duration_s=3.0, is_overlap=False, best_score=0.9, second_best_score=0.1, alpha=bad_val)


@pytest.mark.parametrize(
    "corrupt_bytes",
    [
        b"RIFF\x00\x00\x00\x00WAVEfmt_corrupt!",
        b"fLaC\x00\x00\x00\x00corrupt_flac_bytes",
        b"OggS\x00\x02\x00\x00corrupt_ogg_data",
        b"\x1a\x45\xdf\xa3corrupt_webm_bytes",
        b"ID3\x03\x00\x00\x00corrupt_mp3_data!",
        b"\x00\x00\x00\x18ftypmp42corrupt_m4a!",
    ],
)
def test_decode_audio_to_16k_mono_rejects_corrupt_containers_without_pcm_fallback(corrupt_bytes):
    assert len(corrupt_bytes) % 2 == 0
    with pytest.raises(ValueError):
        decode_audio_to_16k_mono(corrupt_bytes, format_hint=None)


def test_decode_audio_to_16k_mono_normalizes_explicit_container_errors_to_value_error():
    with pytest.raises(ValueError, match="Failed to decode wav audio"):
        decode_audio_to_16k_mono(b"RIFF\x00\x00\x00\x00WAVEfmt_corrupt!", format_hint="wav")
    with pytest.raises(ValueError, match="Failed to decode flac audio"):
        decode_audio_to_16k_mono(b"fLaC\x00\x00\x00\x00corrupt_flac_bytes", format_hint="flac")


def test_enroll_student_merges_overlapping_custom_vad_intervals():
    embedder = FakeSpeakerEmbedder(dim=256, seed=99)
    # 2.99s audio (47840 samples) must NOT pass 3.0s gate via overlapping VAD intervals
    short_audio = _make_voiced_signal(2.99, f0_hz=135.0, amplitude=0.2)
    with pytest.raises(EnrollmentError, match="Insufficient speech"):
        enroll_student(
            "sv_ov",
            short_audio,
            embedder,
            vad_fn=lambda a: [(16000, len(a) + 500), (0, 32000)],
        )

    # Unsorted/overlapping/adjacent intervals on 3.5s audio merge to exact 3.5s
    valid_audio = _make_voiced_signal(3.5, f0_hz=135.0, amplitude=0.2)
    res = enroll_student(
        "sv_merged",
        valid_audio,
        embedder,
        vad_fn=lambda a: [(32000, len(a)), (16000, 32000), (0, 24000)],
    )
    assert math.isclose(res.speech_duration_s, 3.5, abs_tol=1e-4)
