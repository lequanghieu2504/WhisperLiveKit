"""Pydantic v2 REST and WebSocket contracts for PACE defense integration."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StrictInt

# ---------------------------------------------------------------------------
# REST Contracts
# ---------------------------------------------------------------------------


class StudentInput(BaseModel):
    """Student descriptor supplied when creating a defense session."""

    student_id: str = Field(..., min_length=1)
    student_name: str = Field(..., min_length=1)


class CreateSessionRequest(BaseModel):
    """Request payload for ``POST /api/v1/pace/sessions``."""

    session_id: Optional[str] = None
    students: list[StudentInput] = Field(default_factory=list)
    domain_terms: list[str] = Field(default_factory=list)
    language: str = "auto"
    ttl_seconds: Optional[StrictInt] = Field(default=None, ge=1)


class StudentStatusResponse(BaseModel):
    """Per-student enrollment summary returned in session status."""

    student_id: str
    student_name: str
    enrolled: bool = False
    embeddings_count: int = 0
    speech_duration_s: float = 0.0


class SessionResponse(BaseModel):
    """Session state returned by session CRUD endpoints."""

    session_id: str
    students: list[StudentStatusResponse] = Field(default_factory=list)
    domain_terms: list[str] = Field(default_factory=list)
    language: str = "auto"
    created_at: float
    expires_at: float
    ttl_seconds: int


class SimilarPair(BaseModel):
    """Pair of enrolled students whose voiceprint centroids exceed similarity threshold."""

    student_id_a: str
    student_id_b: str
    similarity: float


class Phase0BleedWarning(BaseModel):
    """Phase 0 Active Bleed warning when enrollment speech leaks strongly into a peer mic."""

    speaking_student: str
    affected_mic_student: str
    bleed_snr_db: float
    alert_type: str = "WARNING_PROXIMITY_PHASE0"
    message: str


class EnrollResponse(BaseModel):
    """Response payload for ``POST /api/v1/pace/sessions/{id}/enroll``."""

    session_id: str
    student_id: str
    enrolled: bool
    speech_duration_s: float
    embeddings_count: int
    raw_rms_dbfs: float
    noise_floor_dbfs: Optional[float] = None
    snr_db: Optional[float] = None
    clipping_ratio: float = 0.0
    quality_warnings: list[str] = Field(default_factory=list)
    similar_pairs: list[SimilarPair] = Field(default_factory=list)
    bleed_warnings: list[Phase0BleedWarning] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# WebSocket Inbound Messages
# ---------------------------------------------------------------------------


class StartTurnMessage(BaseModel):
    """Client JSON message initiating a new defense turn."""

    type: Literal["start_turn"] = "start_turn"
    turn_id: Optional[str] = None
    student_id: Optional[str] = None
    question: str = ""
    extra_context: str = ""
    language: Optional[str] = None


class MicLevelMessage(BaseModel):
    """Optional lightweight client JSON frame reporting live mic RMS/noise floor."""

    type: Literal["mic_level"] = "mic_level"
    student_id: Optional[str] = None
    rms_dbfs: float
    noise_floor_dbfs: Optional[float] = None


class FaceTelemetry(BaseModel):
    """Per-student 10fps MediaPipe visual telemetry sample."""

    student_id: str = Field(..., min_length=1)
    face_visible: bool = True
    lip_modulation: float = Field(default=0.0, ge=0.0)
    gaze_forward: float | bool = False


class VisualTelemetryMessage(BaseModel):
    """Client JSON frame carrying synchronized 10fps visual telemetry."""

    type: Literal["visual_telemetry"] = "visual_telemetry"
    t_ms: StrictInt = Field(..., ge=0)
    faces: list[FaceTelemetry] = Field(default_factory=list)


class EndTurnMessage(BaseModel):
    """Client JSON message ending the active turn and triggering Pass 2."""

    type: Literal["end_turn"] = "end_turn"
    turn_id: Optional[str] = None


class CancelTurnMessage(BaseModel):
    """Client JSON message aborting the active turn without Pass 2 output."""

    type: Literal["cancel_turn"] = "cancel_turn"
    turn_id: Optional[str] = None


# ---------------------------------------------------------------------------
# WebSocket Outbound Messages
# ---------------------------------------------------------------------------


class LiveUpdateMessage(BaseModel):
    """Pass 1 streaming ASR + tentative speaker update pushed to the client."""

    type: Literal["live_update"] = "live_update"
    session_id: str = ""
    turn_id: str
    text: str
    unstable_text: str = ""
    speaker_id: Optional[str] = None
    speaker_name: Optional[str] = None
    confidence: float = 0.0
    timestamp: float = 0.0


class WordTimestamp(BaseModel):
    """Word-level ASR alignment and probability inside ``turn_final``."""

    word: str
    start: float
    end: float
    prob: float


class TurnUtterance(BaseModel):
    """Refined Pass 2 utterance attributed via Audio-Visual Late Fusion."""

    student_id: Optional[str] = None
    student_name: Optional[str] = None
    text: str
    start: float
    end: float
    confidence: float
    is_overlap: bool = False
    overlap_speakers: list[str] = Field(default_factory=list)
    fusion_alpha: float = 0.8
    words: list[WordTimestamp] = Field(default_factory=list)


class PauseEvent(BaseModel):
    """Detected intra-speaker pause interval inside a student's turn."""

    start: float
    end: float
    duration_s: float
    is_long: bool = False


class FillerEvent(BaseModel):
    """Text-level filler phrase or immediate word repetition."""

    text: str
    start: float
    end: float
    source: Literal["text", "repetition"] = "text"


class VoicedHesitationEvent(BaseModel):
    """Audio-level hesitation from VAD-vs-ASR gap or stretched short word."""

    start: float
    end: float
    duration_s: float
    reason: Literal["untranscribed_vad", "stretched_word"] = "untranscribed_vad"


class StudentMetrics(BaseModel):
    """Per-student turn metrics (Chặng 3 baseline + Chặng 4 delivery metrics)."""

    model_config = ConfigDict(extra="allow")

    student_name: Optional[str] = None
    speaking_duration_s: float = 0.0
    share_ratio: float = 0.0
    utterance_count: int = 0
    word_count: int = 0
    overlap_count: int = 0
    avg_confidence: float = 0.0
    wpm: float = 0.0
    articulation_wpm: float = 0.0
    pause_count: int = 0
    long_pause_count: int = 0
    total_pause_s: float = 0.0
    longest_pause_s: float = 0.0
    pauses: list[PauseEvent] = Field(default_factory=list)
    filler_count: int = 0
    fillers: list[FillerEvent] = Field(default_factory=list)
    voiced_hesitation_count: int = 0
    voiced_hesitations: list[VoicedHesitationEvent] = Field(default_factory=list)
    energy_db_mean: Optional[float] = None
    energy_db_std: Optional[float] = None
    eye_contact_ratio: Optional[float] = None
    lip_engagement: Optional[float] = None


class TtsStreamRequest(BaseModel):
    """Request payload for ``POST /api/v1/tts/stream``."""

    text: str = Field(..., min_length=1, max_length=2000)
    voice: str = Field(default="Thiện Minh", min_length=1, max_length=100)
    model: Optional[str] = None
    speed: Optional[float] = Field(default=None, ge=0.5, le=2.0)


class ExternalNoiseSegment(BaseModel):
    """Segment rejected as non-student / external noise by Audio-Visual gating."""

    start: float
    end: float
    confidence: float = 0.0
    reason: str = "external_noise"


class MicIntegrityAlert(BaseModel):
    """Debounced mic integrity alert produced by mic_integrity.onnx during exam monitoring."""

    student_id: str
    student_name: Optional[str] = None
    alert_type: str
    label: str
    confidence: float
    message: str
    timestamp: float = 0.0
    turn_id: Optional[str] = None
    probabilities: dict[str, float] = Field(default_factory=dict)


class MicIntegrityAlertMessage(BaseModel):
    """Realtime WebSocket event pushed when MicIntegrityGuard triggers a debounced alert."""

    type: Literal["mic_integrity_alert"] = "mic_integrity_alert"
    session_id: str = ""
    turn_id: Optional[str] = None
    student_id: str
    student_name: Optional[str] = None
    alert_type: str
    label: str
    confidence: float
    message: str
    timestamp: float = 0.0
    probabilities: dict[str, float] = Field(default_factory=dict)


class TurnFinalPayload(BaseModel):
    """Canonical ``payload`` object inside ``turn_final`` signed with HMAC-SHA256."""

    session_id: str
    turn_id: str
    duration_s: float
    response_latency_s: float
    utterances: list[TurnUtterance] = Field(default_factory=list)
    student_metrics: dict[str, StudentMetrics] = Field(default_factory=dict)
    silent_students: list[str] = Field(default_factory=list)
    overlap_duration_s: float = 0.0
    external_noise_segments: list[ExternalNoiseSegment] = Field(default_factory=list)
    mic_integrity_alerts: list[MicIntegrityAlert] = Field(default_factory=list)
    pass2_latency_ms: float = 0.0


class TurnFinalMessage(BaseModel):
    """Signed Pass 2 result delivered to PACE-FE / PACE-BE."""

    type: Literal["turn_final"] = "turn_final"
    payload: TurnFinalPayload
    signature: str
