"""PACE defense/interview multi-speaker ASR and audio-visual fusion integration package."""

from whisperlivekit.pace.auth import (
    AuthError,
    TokenClaims,
    canonical_json,
    issue_gpu_token,
    resolve_shared_secret,
    sign_turn_final,
    verify_gpu_token,
)
from whisperlivekit.pace.av_fusion import (
    AudioVisualFusion,
    FusedSegment,
    FusionResult,
)
from whisperlivekit.pace.fluency_metrics import (
    compute_response_latency_s,
    compute_turn_metrics,
)
from whisperlivekit.pace.live_turn import (
    TurnPhase,
    TurnState,
    build_turn_prompt,
)
from whisperlivekit.pace.mic_integrity_guard import (
    MicGuardDecision,
    MicIntegrityGuard,
    MicWindowFeatures,
    StudentMicMonitor,
    build_mic_window_features,
    compute_rms_db,
    compute_speech_activity_and_zcr,
)
from whisperlivekit.pace.router import pace_router
from whisperlivekit.pace.segmentation import (
    AudioSegment,
    PyannoteSegmenter,
    SileroChangePointSegmenter,
    TurnSegmenter,
    create_segmenter,
)
from whisperlivekit.pace.session_store import (
    DefenseSession,
    SessionAlreadyExistsError,
    SessionNotFoundError,
    SessionStore,
    StudentNotFoundError,
    StudentProfile,
)
from whisperlivekit.pace.speaker_refiner import (
    refine_with_in_turn_anchors,
    smooth_short_bursts,
)
from whisperlivekit.pace.tts_proxy import (
    PcmDownsampler,
    sanitize_text_for_speech,
    tts_router,
)
from whisperlivekit.pace.turn_refiner import TurnRefiner
from whisperlivekit.pace.voiceprint import (
    EnrollmentError,
    EnrollmentResult,
    FakeSpeakerEmbedder,
    SpeakerEmbedder,
    WeSpeakerOnnxEmbedder,
    cosine_similarity,
    decode_audio_to_16k_mono,
    enroll_student,
    extract_speech_segments,
    maybe_adapt_ema,
    rms_normalize,
    score_student_prototypes,
)

__all__ = [
    "AudioSegment",
    "AudioVisualFusion",
    "AuthError",
    "DefenseSession",
    "EnrollmentError",
    "EnrollmentResult",
    "FakeSpeakerEmbedder",
    "FusedSegment",
    "FusionResult",
    "MicGuardDecision",
    "MicIntegrityGuard",
    "MicWindowFeatures",
    "PcmDownsampler",
    "PyannoteSegmenter",
    "SessionAlreadyExistsError",
    "SessionNotFoundError",
    "SessionStore",
    "SileroChangePointSegmenter",
    "SpeakerEmbedder",
    "StudentMicMonitor",
    "StudentNotFoundError",
    "StudentProfile",
    "TokenClaims",
    "TurnPhase",
    "TurnRefiner",
    "TurnSegmenter",
    "TurnState",
    "WeSpeakerOnnxEmbedder",
    "build_mic_window_features",
    "build_turn_prompt",
    "canonical_json",
    "compute_response_latency_s",
    "compute_rms_db",
    "compute_speech_activity_and_zcr",
    "compute_turn_metrics",
    "cosine_similarity",
    "create_segmenter",
    "decode_audio_to_16k_mono",
    "enroll_student",
    "extract_speech_segments",
    "issue_gpu_token",
    "maybe_adapt_ema",
    "pace_router",
    "refine_with_in_turn_anchors",
    "resolve_shared_secret",
    "rms_normalize",
    "sanitize_text_for_speech",
    "score_student_prototypes",
    "sign_turn_final",
    "smooth_short_bursts",
    "tts_router",
    "verify_gpu_token",
]
