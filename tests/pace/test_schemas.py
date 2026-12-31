"""Tests for REST & WS Pydantic schemas including exact turn_final contract."""

import pytest
from pydantic import ValidationError

from whisperlivekit.pace.schemas import (
    CancelTurnMessage,
    CreateSessionRequest,
    EndTurnMessage,
    EnrollResponse,
    ExternalNoiseSegment,
    FaceTelemetry,
    LiveUpdateMessage,
    MicIntegrityAlert,
    MicIntegrityAlertMessage,
    MicLevelMessage,
    Phase0BleedWarning,
    SessionResponse,
    SimilarPair,
    StartTurnMessage,
    StudentInput,
    StudentMetrics,
    StudentStatusResponse,
    TurnFinalMessage,
    TurnFinalPayload,
    TurnUtterance,
    VisualTelemetryMessage,
    WordTimestamp,
)


def test_turn_final_exact_contract_and_student_metrics_extensibility():
    msg = TurnFinalMessage(
        payload=TurnFinalPayload(
            session_id="sess-01",
            turn_id="turn-01",
            duration_s=6.4,
            response_latency_s=0.42,
            utterances=[
                TurnUtterance(
                    student_id="sv1",
                    student_name="Nguyen Van A",
                    text="Em xin trinh bay.",
                    start=0.5,
                    end=2.8,
                    confidence=0.91,
                    is_overlap=False,
                    overlap_speakers=[],
                    fusion_alpha=0.8,
                    words=[WordTimestamp(word="Em", start=0.5, end=0.7, prob=0.95)],
                )
            ],
            student_metrics={
                "sv1": StudentMetrics(
                    speaking_duration_s=2.3,
                    utterance_count=1,
                    word_count=4,
                    overlap_count=0,
                    avg_confidence=0.91,
                    wpm=120.5,
                    filler_count=0,
                )
            },
            silent_students=["sv2"],
            overlap_duration_s=0.0,
            external_noise_segments=[
                ExternalNoiseSegment(start=3.1, end=3.5, confidence=0.18, reason="external_noise")
            ],
            pass2_latency_ms=312.4,
        ),
        signature="deadbeef",
    )

    dumped = msg.model_dump(mode="json")
    assert dumped["type"] == "turn_final"
    assert dumped["signature"] == "deadbeef"

    payload = dumped["payload"]
    assert set(payload.keys()) == {
        "session_id",
        "turn_id",
        "duration_s",
        "response_latency_s",
        "utterances",
        "student_metrics",
        "silent_students",
        "overlap_duration_s",
        "external_noise_segments",
        "mic_integrity_alerts",
        "pass2_latency_ms",
    }
    utt = payload["utterances"][0]
    assert set(utt.keys()) == {
        "student_id",
        "student_name",
        "text",
        "start",
        "end",
        "confidence",
        "is_overlap",
        "overlap_speakers",
        "fusion_alpha",
        "words",
    }
    assert set(utt["words"][0].keys()) == {"word", "start", "end", "prob"}
    assert payload["student_metrics"]["sv1"]["wpm"] == 120.5
    assert payload["student_metrics"]["sv1"]["speaking_duration_s"] == 2.3


def test_rest_and_ws_models_roundtrip_and_validation():
    req = CreateSessionRequest(
        students=[StudentInput(student_id="sv1", student_name="An")],
        domain_terms=["microservices", "CQRS"],
        language="vi",
        ttl_seconds=1800,
    )
    assert req.students[0].student_id == "sv1"

    sess_resp = SessionResponse(
        session_id="s1",
        students=[StudentStatusResponse(student_id="sv1", student_name="An", enrolled=True, embeddings_count=3, speech_duration_s=4.5)],
        domain_terms=["microservices"],
        language="vi",
        created_at=100.0,
        expires_at=1900.0,
        ttl_seconds=1800,
    )
    assert sess_resp.students[0].enrolled is True

    enroll_resp = EnrollResponse(
        session_id="s1",
        student_id="sv1",
        enrolled=True,
        speech_duration_s=4.5,
        embeddings_count=2,
        raw_rms_dbfs=-22.5,
        noise_floor_dbfs=-48.0,
        snr_db=25.5,
        clipping_ratio=0.0,
        quality_warnings=[],
        similar_pairs=[SimilarPair(student_id_a="sv1", student_id_b="sv2", similarity=0.78)],
    )
    assert enroll_resp.similar_pairs[0].similarity == 0.78

    start = StartTurnMessage(turn_id="t1", question="Explain CAP theorem", extra_context="Distributed systems")
    assert start.type == "start_turn"

    vis = VisualTelemetryMessage(
        t_ms=250,
        faces=[FaceTelemetry(student_id="sv1", face_visible=True, lip_modulation=0.75, gaze_forward=True)],
    )
    assert vis.type == "visual_telemetry"
    assert vis.faces[0].lip_modulation == 0.75

    assert EndTurnMessage().type == "end_turn"
    assert CancelTurnMessage().type == "cancel_turn"
    assert LiveUpdateMessage(turn_id="t1", text="Xin chao").type == "live_update"

    bleed_warn = Phase0BleedWarning(
        speaking_student="sv1",
        affected_mic_student="sv2",
        bleed_snr_db=14.5,
        message="Ngồi quá gần",
    )
    assert bleed_warn.alert_type == "WARNING_PROXIMITY_PHASE0"

    mic_lvl = MicLevelMessage(student_id="sv1", rms_dbfs=-22.0, noise_floor_dbfs=-45.0)
    assert mic_lvl.type == "mic_level"

    alert = MicIntegrityAlert(
        student_id="sv1",
        student_name="An",
        alert_type="ALERT_UNKNOWN_SPEAKER",
        label="UNKNOWN_VOICE",
        confidence=0.91,
        message="Phát hiện giọng lạ",
        timestamp=1.5,
        turn_id="t1",
    )
    alert_ws = MicIntegrityAlertMessage(
        session_id="s1",
        turn_id="t1",
        student_id=alert.student_id,
        student_name=alert.student_name,
        alert_type=alert.alert_type,
        label=alert.label,
        confidence=alert.confidence,
        message=alert.message,
        timestamp=alert.timestamp,
    )
    assert alert_ws.type == "mic_integrity_alert"

    with pytest.raises(ValidationError):
        VisualTelemetryMessage(type="visual_telemetry", t_ms=-1, faces=[])
    with pytest.raises(ValidationError):
        FaceTelemetry(student_id="", lip_modulation=0.1)


@pytest.mark.parametrize("bool_json", ["true", "false"])
def test_strict_int_fields_reject_booleans(bool_json):
    with pytest.raises(ValidationError):
        CreateSessionRequest.model_validate_json(f'{{"ttl_seconds": {bool_json}}}')
    with pytest.raises(ValidationError):
        VisualTelemetryMessage.model_validate_json(f'{{"t_ms": {bool_json}, "faces": []}}')

    assert CreateSessionRequest.model_validate_json('{"ttl_seconds": 120}').ttl_seconds == 120
    assert VisualTelemetryMessage.model_validate_json('{"t_ms": 0, "faces": []}').t_ms == 0
