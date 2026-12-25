"""Tests for PACE fields and CLI parsing in config.py and parse_args.py."""

from dataclasses import fields

import pytest

from whisperlivekit.config import PACE_SEGMENTATION_BACKENDS, WhisperLiveKitConfig
from whisperlivekit.parse_args import parse_args


def test_pace_fields_appended_at_end_with_expected_defaults():
    field_names = [f.name for f in fields(WhisperLiveKitConfig)]
    expected_tail = [
        "max_sessions_per_client",
        "pace",
        "pace_dev_no_auth",
        "pace_shared_secret",
        "pace_embedding_model",
        "pace_segmentation_backend",
        "pace_tts_url",
        "pace_session_ttl_seconds",
        "pace_asr_model_size",
        "pace_tts_api_key",
        "pace_tts_model",
        "pace_tts_source_sample_rate",
        "pace_tts_output_sample_rate",
    ]
    assert field_names[-len(expected_tail) :] == expected_tail

    cfg = WhisperLiveKitConfig()
    assert cfg.pace is False
    assert cfg.pace_dev_no_auth is False
    assert cfg.pace_shared_secret is None
    assert cfg.pace_embedding_model == "onnx-community/wespeaker-voxceleb-resnet34-LM"
    assert cfg.pace_segmentation_backend == "auto"
    assert cfg.pace_tts_url is None
    assert cfg.pace_session_ttl_seconds == 3600
    assert cfg.pace_asr_model_size is None
    assert cfg.pace_tts_api_key is None
    assert cfg.pace_tts_model == "vieneu-v3-turbo"
    assert cfg.pace_tts_source_sample_rate == 48000
    assert cfg.pace_tts_output_sample_rate == 24000


def test_parse_args_maps_all_pace_flags():
    cfg = parse_args(
        [
            "--pace",
            "--pace-dev-no-auth",
            "--pace-shared-secret",
            "top-secret",
            "--pace-embedding-model",
            "/tmp/local/wespeaker.onnx",
            "--pace-segmentation-backend",
            "silero",
            "--pace-tts-url",
            "http://127.0.0.1:9001",
            "--pace-session-ttl",
            "900",
            "--pace-asr-model-size",
            "small",
            "--pace-tts-api-key",
            "tts-secret",
            "--pace-tts-model",
            "custom-tts",
            "--pace-tts-source-rate",
            "48000",
            "--pace-tts-output-rate",
            "24000",
        ]
    )
    assert cfg.pace is True
    assert cfg.pace_dev_no_auth is True
    assert cfg.pace_shared_secret == "top-secret"
    assert cfg.pace_embedding_model == "/tmp/local/wespeaker.onnx"
    assert cfg.pace_segmentation_backend == "silero"
    assert cfg.pace_tts_url == "http://127.0.0.1:9001"
    assert cfg.pace_session_ttl_seconds == 900
    assert cfg.pace_asr_model_size == "small"
    assert cfg.pace_tts_api_key == "tts-secret"
    assert cfg.pace_tts_model == "custom-tts"
    assert cfg.pace_tts_source_sample_rate == 48000
    assert cfg.pace_tts_output_sample_rate == 24000


@pytest.mark.parametrize("backend", ["auto", "faster-whisper", "cohere", "funasr"])
def test_pace_validation_runs_regardless_of_asr_backend(backend):
    kwargs = {"backend": backend}
    if backend in ("cohere", "funasr"):
        kwargs["lan"] = "en"
        kwargs["backend_policy"] = "localagreement"

    with pytest.raises(ValueError, match="pace_segmentation_backend"):
        WhisperLiveKitConfig(**kwargs, pace_segmentation_backend="unknown")

    for bad_ttl in (0, -5, True):
        with pytest.raises(ValueError, match="pace_session_ttl_seconds"):
            WhisperLiveKitConfig(**kwargs, pace_session_ttl_seconds=bad_ttl)

    with pytest.raises(ValueError, match="pace_tts_source_sample_rate"):
        WhisperLiveKitConfig(**kwargs, pace_tts_source_sample_rate=0)
    with pytest.raises(ValueError, match="pace_tts_output_sample_rate"):
        WhisperLiveKitConfig(**kwargs, pace_tts_output_sample_rate=True)
    with pytest.raises(ValueError, match="pace_tts_source_sample_rate must be >="):
        WhisperLiveKitConfig(
            **kwargs,
            pace_tts_source_sample_rate=16000,
            pace_tts_output_sample_rate=24000,
        )


def test_pace_segmentation_backends_tuple_values():
    assert PACE_SEGMENTATION_BACKENDS == ("auto", "pyannote", "silero")
    for seg_backend in PACE_SEGMENTATION_BACKENDS:
        cfg = WhisperLiveKitConfig(pace_segmentation_backend=seg_backend)
        assert cfg.pace_segmentation_backend == seg_backend
