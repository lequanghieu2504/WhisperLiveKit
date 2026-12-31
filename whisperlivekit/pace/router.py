"""FastAPI REST and WebSocket router for PACE defense integration."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import ValidationError
from starlette.datastructures import UploadFile

from whisperlivekit.api_auth import websocket_token
from whisperlivekit.config import WhisperLiveKitConfig
from whisperlivekit.pace.auth import AuthError, TokenClaims, verify_gpu_token
from whisperlivekit.pace.live_turn import TurnPhase, TurnState
from whisperlivekit.pace.mic_integrity_guard import (
    MicGuardDecision,
    MicIntegrityGuard,
    StudentMicMonitor,
    build_mic_window_features,
    compute_rms_db,
)
from whisperlivekit.pace.schemas import (
    CancelTurnMessage,
    CreateSessionRequest,
    EndTurnMessage,
    EnrollResponse,
    MicIntegrityAlert,
    MicIntegrityAlertMessage,
    MicLevelMessage,
    Phase0BleedWarning,
    SessionResponse,
    SimilarPair,
    StartTurnMessage,
    VisualTelemetryMessage,
)
from whisperlivekit.pace.session_store import (
    DefenseSession,
    SessionAlreadyExistsError,
    SessionNotFoundError,
    SessionStore,
    StudentNotFoundError,
)
from whisperlivekit.pace.turn_refiner import TurnRefiner
from whisperlivekit.pace.voiceprint import (
    EnrollmentError,
    SpeakerEmbedder,
    WeSpeakerOnnxEmbedder,
    analyze_mic_check,
    decode_audio_to_16k_mono,
    enroll_student,
)
from whisperlivekit.session_limits import deny_upgrade

logger = logging.getLogger(__name__)

MAX_ENROLL_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
WS_HEARTBEAT_INTERVAL_S = 15.0
WS_FINALIZING_PROGRESS_INTERVAL_S = 2.0
TURN_WARN_DURATION_S = 120.0

_MIME_TO_FORMAT = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/vnd.wave": "wav",
    "audio/flac": "flac",
    "audio/x-flac": "flac",
    "audio/ogg": "ogg",
    "application/ogg": "ogg",
    "audio/opus": "opus",
    "audio/webm": "webm",
    "video/webm": "webm",
    "audio/mp4": "m4a",
    "audio/m4a": "m4a",
    "audio/x-m4a": "m4a",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/pcm": "pcm",
    "audio/l16": "pcm",
    "audio/x-raw": "pcm",
}

pace_router = APIRouter(prefix="/api/v1/pace", tags=["pace"])
_TESTER_HTML_PATH = Path(__file__).resolve().parent / "live_mic_tester.html"


@pace_router.get("/tester", response_class=HTMLResponse, include_in_schema=False)
async def pace_live_mic_tester() -> HTMLResponse:
    """Serve the built-in zero-dependency PACE live-mic browser tester."""
    if not _TESTER_HTML_PATH.is_file():
        raise HTTPException(status_code=404, detail="PACE live mic tester HTML is missing.")
    return HTMLResponse(_TESTER_HTML_PATH.read_text(encoding="utf-8"))


@pace_router.get("/status")
async def pace_runtime_status(request: Request) -> dict[str, Any]:
    """Expose non-secret runtime diagnostics (active segmenter, embedder providers, latency)."""
    cfg = _get_config(request)
    state = getattr(getattr(request, "app", None), "state", None)
    refiner = getattr(state, "pace_turn_refiner", None) if state is not None else None
    embedder = getattr(state, "pace_embedder", None) if state is not None else None
    store = getattr(state, "pace_session_store", None) if state is not None else None
    seg_active = (
        getattr(getattr(refiner, "segmenter", None), "name", None)
        if refiner is not None
        else None
    )
    seg_fallback = (
        getattr(refiner, "last_segmenter_fallback_reason", None)
        if refiner is not None
        else None
    )
    emb_providers = list(getattr(embedder, "active_providers", []) or []) if embedder is not None else []
    emb_ema_raw = getattr(embedder, "ema_embed_ms", None) if embedder is not None else None
    emb_ema_ms = round(float(emb_ema_raw), 2) if isinstance(emb_ema_raw, (int, float)) else None
    mic_guard = getattr(state, "pace_mic_guard", None) if state is not None else None
    return {
        "status": "ok",
        "asr_model": getattr(cfg, "model_size", None),
        "segmenter_configured": getattr(cfg, "pace_segmentation_backend", "auto"),
        "segmenter_active": seg_active,
        "segmenter_fallback_reason": seg_fallback,
        "embedding_model": getattr(cfg, "pace_embedding_model", None),
        "embedder_providers": emb_providers,
        "embedder_ema_ms": emb_ema_ms,
        "mic_integrity_loaded": bool(getattr(mic_guard, "is_loaded", False)),
        "mic_integrity_model": (
            getattr(getattr(mic_guard, "onnx_path", None), "name", "mic_integrity.onnx")
            if mic_guard is not None
            else "mic_integrity.onnx"
        ),
        "mic_integrity_embedding_repo": getattr(mic_guard, "speaker_embedding_repo", None),
        "active_sessions": store.count() if isinstance(store, SessionStore) else 0,
    }


@pace_router.post("/mic-check")
async def pace_mic_check(request: Request) -> dict[str, Any]:
    """Quick 3s room/microphone SNR, RMS, and clipping diagnostic pre-flight check."""
    cfg = _get_config(request)
    _verify_http_auth(
        request,
        cfg,
        required_scopes=("pace:session", "pace:enroll"),
    )
    content_type = request.headers.get("content-type") or ""
    mime = content_type.split(";", 1)[0].strip().lower()
    if mime.startswith("multipart/form-data"):
        form = await request.form()
        upload = form.get("file")
        if not isinstance(upload, UploadFile) and not hasattr(upload, "read"):
            raise HTTPException(status_code=400, detail="Missing required multipart 'file'.")
        raw_fmt = form.get("format") or request.query_params.get("format")
        explicit_fmt = raw_fmt if isinstance(raw_fmt, str) else None
        format_hint = _infer_format_hint(
            explicit_fmt,
            filename=getattr(upload, "filename", None),
            content_type=getattr(upload, "content_type", None),
        )
        raw_bytes = await _read_upload_limited(upload, MAX_ENROLL_UPLOAD_BYTES)
    else:
        explicit_fmt = request.query_params.get("format")
        format_hint = _infer_format_hint(explicit_fmt, content_type=content_type)
        raw_bytes = await _read_raw_body_limited(request, MAX_ENROLL_UPLOAD_BYTES)

    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Mic check audio payload is empty.")
    try:
        audio_16k = await asyncio.to_thread(
            decode_audio_to_16k_mono,
            raw_bytes,
            format_hint=format_hint,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return await asyncio.to_thread(analyze_mic_check, audio_16k)


def _get_config(connection: Request | WebSocket) -> WhisperLiveKitConfig:
    state = getattr(getattr(connection, "app", None), "state", None)
    cfg = getattr(state, "config", None)
    if isinstance(cfg, WhisperLiveKitConfig):
        return cfg
    cfg = WhisperLiveKitConfig()
    if state is not None:
        state.config = cfg
    return cfg


def _get_session_store(
    connection: Request | WebSocket,
    cfg: Optional[WhisperLiveKitConfig] = None,
) -> SessionStore:
    state = getattr(getattr(connection, "app", None), "state", None)
    store = getattr(state, "pace_session_store", None) if state is not None else None
    if isinstance(store, SessionStore):
        return store
    resolved_cfg = cfg or _get_config(connection)
    store = SessionStore(default_ttl_seconds=resolved_cfg.pace_session_ttl_seconds)
    if state is not None:
        state.pace_session_store = store
    return store


def _get_embedder(
    connection: Request | WebSocket,
    cfg: Optional[WhisperLiveKitConfig] = None,
) -> SpeakerEmbedder:
    state = getattr(getattr(connection, "app", None), "state", None)
    embedder = getattr(state, "pace_embedder", None) if state is not None else None
    if embedder is not None:
        return embedder
    resolved_cfg = cfg or _get_config(connection)
    embedder = WeSpeakerOnnxEmbedder(model_id_or_path=resolved_cfg.pace_embedding_model)
    if state is not None:
        state.pace_embedder = embedder
    return embedder


def _get_transcription_engine(connection: Request | WebSocket) -> Optional[Any]:
    state = getattr(getattr(connection, "app", None), "state", None)
    return getattr(state, "transcription_engine", None) if state is not None else None


def _get_turn_refiner(
    connection: Request | WebSocket,
    cfg: Optional[WhisperLiveKitConfig] = None,
) -> TurnRefiner:
    state = getattr(getattr(connection, "app", None), "state", None)
    refiner = getattr(state, "pace_turn_refiner", None) if state is not None else None
    if refiner is not None:
        return refiner
    resolved_cfg = cfg or _get_config(connection)
    refiner = TurnRefiner(
        config=resolved_cfg,
        transcription_engine=_get_transcription_engine(connection),
        embedder=_get_embedder(connection, resolved_cfg),
    )
    if state is not None:
        state.pace_turn_refiner = refiner
    return refiner


def _get_mic_guard(
    connection: Request | WebSocket,
    cfg: Optional[WhisperLiveKitConfig] = None,
) -> MicIntegrityGuard:
    state = getattr(getattr(connection, "app", None), "state", None)
    guard = getattr(state, "pace_mic_guard", None) if state is not None else None
    if guard is not None:
        return guard
    try:
        guard = MicIntegrityGuard()
    except Exception as exc:
        logger.warning("PACE MicIntegrityGuard lazy fallback: %s", exc)
        guard = MicIntegrityGuard(lazy=True)
    if state is not None:
        state.pace_mic_guard = guard
    return guard


def _parse_optional_peer_rms_json(raw_val: Any) -> Optional[dict[str, float]]:
    if not raw_val or not isinstance(raw_val, str):
        return None
    stripped = raw_val.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid peer_mic_rms_db JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise HTTPException(status_code=400, detail="peer_mic_rms_db must be a JSON object mapping student_id -> dBFS.")
    out: dict[str, float] = {}
    for k, v in parsed.items():
        try:
            out[str(k)] = float(v)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid dBFS value for peer {k!r} in peer_mic_rms_db.") from exc
    return out


def _extract_bearer_token(request: Request) -> Optional[str]:
    auth_header = request.headers.get("authorization") or ""
    scheme, _, value = auth_header.partition(" ")
    if scheme.lower() == "bearer":
        stripped = value.strip()
        return stripped or None
    return None


def _verify_http_auth(
    request: Request,
    cfg: WhisperLiveKitConfig,
    *,
    required_scopes: tuple[str, ...],
    session_id: Optional[str] = None,
) -> TokenClaims:
    token = _extract_bearer_token(request)
    try:
        claims = verify_gpu_token(
            token,
            secret=cfg.pace_shared_secret,
            required_scope="",
            session_id=session_id,
            dev_no_auth=cfg.pace_dev_no_auth,
        )
    except AuthError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc

    if required_scopes and not any(claims.has_scope(scope) for scope in required_scopes):
        raise HTTPException(
            status_code=401,
            detail=f"gpuToken lacks required scope ({' or '.join(required_scopes)}).",
        )
    return claims


def _session_to_response(session: DefenseSession, store: SessionStore) -> SessionResponse:
    """Convert monotonic store timestamps into Unix epoch seconds for REST responses."""
    resp = session.to_response()
    epoch_offset = time.time() - float(store._clock())
    resp.created_at = round(resp.created_at + epoch_offset, 6)
    resp.expires_at = round(resp.expires_at + epoch_offset, 6)
    return resp


def _infer_format_hint(
    explicit_format: Optional[str],
    filename: Optional[str] = None,
    content_type: Optional[str] = None,
) -> Optional[str]:
    if explicit_format and str(explicit_format).strip():
        return str(explicit_format).strip().lower().lstrip(".")
    if filename:
        suffix = Path(filename).suffix.strip().lower().lstrip(".")
        if suffix:
            return suffix
    if content_type:
        mime = content_type.split(";", 1)[0].strip().lower()
        if mime in _MIME_TO_FORMAT:
            return _MIME_TO_FORMAT[mime]
    return None


async def _read_upload_limited(upload: UploadFile, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Enrollment audio exceeds maximum size ({max_bytes} bytes).",
            )
        chunks.append(chunk)
    return b"".join(chunks)


async def _read_raw_body_limited(request: Request, max_bytes: int) -> bytes:
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Enrollment audio exceeds maximum size ({max_bytes} bytes).",
                )
        except ValueError:
            pass
    raw_bytes = await request.body()
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Enrollment audio exceeds maximum size ({max_bytes} bytes).",
        )
    return raw_bytes


@pace_router.post("/sessions", status_code=201, response_model=SessionResponse)
async def create_session(body: CreateSessionRequest, request: Request) -> SessionResponse:
    """Create a new PACE defense session with registered students and domain terms."""
    cfg = _get_config(request)
    normalized_sid: Optional[str] = None
    if body.session_id is not None:
        normalized_sid = body.session_id.strip()
        if not normalized_sid:
            raise HTTPException(status_code=400, detail="session_id must not be empty.")
    claims = _verify_http_auth(
        request,
        cfg,
        required_scopes=("pace:session",),
        session_id=normalized_sid,
    )
    if claims.session_id is not None and normalized_sid is None:
        raise HTTPException(
            status_code=401,
            detail="Session-bound token cannot create an unbound session",
        )
    store = _get_session_store(request, cfg)
    try:
        session = store.create_session(
            students=body.students,
            domain_terms=body.domain_terms,
            language=body.language,
            session_id=normalized_sid,
            ttl_seconds=body.ttl_seconds,
        )
    except SessionAlreadyExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _session_to_response(session, store)


@pace_router.get("/sessions/{session_id}", response_model=SessionResponse)
async def get_session(session_id: str, request: Request) -> SessionResponse:
    """Fetch current defense session status, enrollment metadata, and refreshed TTL."""
    cfg = _get_config(request)
    _verify_http_auth(
        request,
        cfg,
        required_scopes=("pace:session",),
        session_id=session_id,
    )
    store = _get_session_store(request, cfg)
    try:
        session = store.get_session(session_id, touch=True)
    except SessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return _session_to_response(session, store)


@pace_router.delete("/sessions/{session_id}")
async def delete_session(session_id: str, request: Request) -> dict[str, str]:
    """Delete an active defense session and release its in-memory state."""
    cfg = _get_config(request)
    _verify_http_auth(
        request,
        cfg,
        required_scopes=("pace:session",),
        session_id=session_id,
    )
    store = _get_session_store(request, cfg)
    if not store.delete_session(session_id):
        raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found or expired.")
    return {"status": "deleted", "session_id": session_id}


@pace_router.post("/sessions/{session_id}/enroll", response_model=EnrollResponse)
async def enroll_session_student(session_id: str, request: Request) -> EnrollResponse:
    """Enroll a student's voiceprint from multipart upload or raw audio body."""
    cfg = _get_config(request)
    _verify_http_auth(
        request,
        cfg,
        required_scopes=("pace:session", "pace:enroll"),
        session_id=session_id,
    )
    store = _get_session_store(request, cfg)
    embedder = _get_embedder(request, cfg)

    content_type = request.headers.get("content-type") or ""
    mime = content_type.split(";", 1)[0].strip().lower()
    explicit_peer_rms: Optional[dict[str, float]] = None

    if mime.startswith("multipart/form-data"):
        form = await request.form()
        raw_student_id = form.get("student_id") or request.query_params.get("student_id")
        student_id = raw_student_id.strip() if isinstance(raw_student_id, str) else ""
        if not student_id:
            raise HTTPException(status_code=400, detail="Missing required field 'student_id'.")

        raw_append = form.get("append") or request.query_params.get("append") or ""
        append_mode = str(raw_append).strip().lower() in ("true", "1", "yes")
        explicit_peer_rms = _parse_optional_peer_rms_json(
            form.get("peer_mic_rms_db") or request.query_params.get("peer_mic_rms_db")
        )

        try:
            store.get_student(session_id, student_id, touch=True)
        except (SessionNotFoundError, StudentNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        upload = form.get("file")
        if not isinstance(upload, UploadFile) and not hasattr(upload, "read"):
            raise HTTPException(status_code=400, detail="Missing required multipart 'file'.")

        raw_fmt = form.get("format") or request.query_params.get("format")
        explicit_fmt = raw_fmt if isinstance(raw_fmt, str) else None
        format_hint = _infer_format_hint(
            explicit_fmt,
            filename=getattr(upload, "filename", None),
            content_type=getattr(upload, "content_type", None),
        )
        raw_bytes = await _read_upload_limited(upload, MAX_ENROLL_UPLOAD_BYTES)
    else:
        raw_student_id = request.query_params.get("student_id") or ""
        student_id = raw_student_id.strip()
        if not student_id:
            raise HTTPException(status_code=400, detail="Missing required query parameter 'student_id'.")

        raw_append = request.query_params.get("append") or ""
        append_mode = str(raw_append).strip().lower() in ("true", "1", "yes")
        explicit_peer_rms = _parse_optional_peer_rms_json(
            request.query_params.get("peer_mic_rms_db")
        )

        try:
            store.get_student(session_id, student_id, touch=True)
        except (SessionNotFoundError, StudentNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        explicit_fmt = request.query_params.get("format")
        format_hint = _infer_format_hint(explicit_fmt, content_type=content_type)
        raw_bytes = await _read_raw_body_limited(request, MAX_ENROLL_UPLOAD_BYTES)

    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Enrollment audio payload is empty.")

    try:
        audio_16k = await asyncio.to_thread(
            decode_audio_to_16k_mono,
            raw_bytes,
            format_hint=format_hint,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    existing_centroids = store.get_enrolled_centroids(session_id)
    try:
        result = await asyncio.to_thread(
            enroll_student,
            student_id,
            audio_16k,
            embedder,
            existing_centroids,
        )
    except EnrollmentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        if append_mode:
            updated_profile = store.append_student_enrollment(
                session_id,
                student_id,
                result.centroid,
                result.embeddings_count,
                result.speech_duration_s,
                exemplars=result.exemplars,
                noise_floor_dbfs=result.noise_floor_dbfs,
                raw_rms_dbfs=result.raw_rms_dbfs,
            )
            combined_centroid = updated_profile.centroid
            total_speech_s = updated_profile.speech_duration_s
            total_embeddings = updated_profile.embeddings_count
            updated_similar_pairs: list[tuple[str, float]] = []
            if combined_centroid is not None:
                from whisperlivekit.pace.voiceprint import (
                    SIMILAR_PAIR_THRESHOLD,
                    cosine_similarity,
                )

                for other_id, other_c in sorted(store.get_enrolled_centroids(session_id).items()):
                    if other_id == student_id:
                        continue
                    sim = cosine_similarity(combined_centroid, other_c)
                    if sim > SIMILAR_PAIR_THRESHOLD:
                        updated_similar_pairs.append((other_id, sim))
        else:
            store.update_student_enrollment(
                session_id,
                student_id,
                result.centroid,
                result.embeddings_count,
                result.speech_duration_s,
                exemplars=result.exemplars,
                noise_floor_dbfs=result.noise_floor_dbfs,
                raw_rms_dbfs=result.raw_rms_dbfs,
            )
            total_speech_s = result.speech_duration_s
            total_embeddings = result.embeddings_count
            updated_similar_pairs = result.similar_pairs
        session = store.get_session(session_id, touch=False)
    except (SessionNotFoundError, StudentNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    mic_guard = _get_mic_guard(request, cfg)
    mic_guard.reset_student(f"{session_id}:{student_id}")

    rms_map, nf_map = session.snapshot_phase0_mic_levels(
        student_id,
        result.raw_rms_dbfs,
        explicit_peer_rms=explicit_peer_rms,
    )
    raw_bleed_warnings = MicIntegrityGuard.check_phase0_active_bleed(
        speaking_student_id=student_id,
        mic_rms_db_by_student=rms_map,
        noise_floor_db_by_student=nf_map,
    )
    bleed_warnings = [
        Phase0BleedWarning(
            speaking_student=str(w["speaking_student"]),
            affected_mic_student=str(w["affected_mic_student"]),
            bleed_snr_db=float(w["bleed_snr_db"]),
            alert_type=str(w["alert_type"]),
            message=str(w["message"]),
        )
        for w in raw_bleed_warnings
    ]
    if bleed_warnings:
        student_names = session.student_names()
        listeners = session.snapshot_ws_listeners()
        now_wall = round(time.time(), 3)
        for bw in bleed_warnings:
            alert_event = MicIntegrityAlertMessage(
                session_id=session_id,
                turn_id=None,
                student_id=bw.affected_mic_student,
                student_name=student_names.get(bw.affected_mic_student),
                alert_type=bw.alert_type,
                label="PEER_BLEED",
                confidence=1.0,
                message=bw.message,
                timestamp=now_wall,
                probabilities={},
            ).model_dump(mode="json")
            for send_cb in listeners:
                try:
                    await send_cb(alert_event)
                except Exception:
                    pass

    return EnrollResponse(
        session_id=session_id,
        student_id=student_id,
        enrolled=True,
        speech_duration_s=total_speech_s,
        embeddings_count=total_embeddings,
        raw_rms_dbfs=result.raw_rms_dbfs,
        noise_floor_dbfs=result.noise_floor_dbfs,
        snr_db=result.snr_db,
        clipping_ratio=result.clipping_ratio,
        quality_warnings=result.quality_warnings,
        similar_pairs=[
            SimilarPair(
                student_id_a=student_id,
                student_id_b=other_id,
                similarity=sim,
            )
            for other_id, sim in updated_similar_pairs
        ],
        bleed_warnings=bleed_warnings,
    )


async def _send_ws_error(websocket: WebSocket, code: str, detail: str) -> None:
    await websocket.send_json({"type": "error", "code": code, "detail": detail})


@pace_router.websocket("/sessions/{session_id}/ws")
async def pace_turn_websocket(websocket: WebSocket, session_id: str) -> None:
    """Multi-turn WebSocket endpoint for Pass 1 streaming and Pass 2 turn finalization."""
    cfg = _get_config(websocket)
    token = websocket_token(websocket)
    try:
        verify_gpu_token(
            token,
            secret=cfg.pace_shared_secret,
            required_scope="pace:session",
            session_id=session_id,
            dev_no_auth=cfg.pace_dev_no_auth,
        )
    except AuthError as exc:
        await deny_upgrade(
            websocket,
            status_code=401,
            reason=str(exc),
            close_code=4401,
        )
        return

    store = _get_session_store(websocket, cfg)
    try:
        session = store.get_session(session_id, touch=True)
    except SessionNotFoundError as exc:
        await deny_upgrade(
            websocket,
            status_code=404,
            reason=str(exc),
            close_code=4404,
        )
        return

    raw_query_student = (websocket.query_params.get("student_id") or "").strip()
    bound_student_id: Optional[str] = raw_query_student or None
    if bound_student_id is not None:
        try:
            store.get_student(session_id, bound_student_id, touch=False)
        except StudentNotFoundError as exc:
            await deny_upgrade(
                websocket,
                status_code=404,
                reason=str(exc),
                close_code=4404,
            )
            return

    embedder = _get_embedder(websocket, cfg)
    transcription_engine = _get_transcription_engine(websocket)
    refiner = _get_turn_refiner(websocket, cfg)
    mic_guard = _get_mic_guard(websocket, cfg)
    mic_monitor = StudentMicMonitor()
    listener_id = uuid.uuid4().hex

    await websocket.accept()
    active_turn: Optional[TurnState] = None
    long_turn_warned = False
    ws_send_lock = asyncio.Lock()
    pass1_task: Optional[asyncio.Task[None]] = None
    pass1_wake: Optional[asyncio.Event] = None
    use_async_pass1 = False

    async def _send_json_locked(data: dict[str, Any]) -> None:
        async with ws_send_lock:
            await websocket.send_json(data)

    session.register_ws_listener(listener_id, _send_json_locked)

    def _evaluate_mic_window_sync(
        win_16k: Any,
        owner_id: str,
        curr_session: DefenseSession,
    ) -> Optional[MicGuardDecision]:
        rms_val = compute_rms_db(win_16k)
        nf_val = curr_session.record_mic_level(owner_id, rms_val)
        if embedder is None or mic_guard is None or not mic_guard.is_loaded:
            return None
        centroids = curr_session.enrolled_centroids()
        if owner_id not in centroids:
            return None
        peers = curr_session.snapshot_peer_mic_levels(owner_id)
        feats = build_mic_window_features(
            win_16k,
            owner_student_id=owner_id,
            embedder=embedder,
            enrolled_centroids=centroids,
            self_noise_floor_db=nf_val,
            peer_mic_levels=peers,
            self_rms_db=rms_val,
        )
        if feats is None:
            return None
        return mic_guard.predict(feats, student_id=f"{session_id}:{owner_id}")

    async def _process_mic_integrity_bytes(
        pcm_bytes: bytes,
        owner_id: str,
        curr_turn: Optional[TurnState],
    ) -> None:
        windows = mic_monitor.push_pcm_s16le(pcm_bytes)
        if not windows:
            return
        student_names = session.student_names()
        for win in windows:
            try:
                decision = await asyncio.to_thread(
                    _evaluate_mic_window_sync,
                    win,
                    owner_id,
                    session,
                )
            except Exception as exc:
                logger.warning("PACE MicIntegrityGuard evaluation failed: %s", exc)
                continue
            if decision is None or decision.debounced_alert_type == "NONE":
                continue
            turn_active = curr_turn is not None and curr_turn.phase == TurnPhase.ACTIVE
            ts_val = (
                round(float(curr_turn.duration_s), 4)
                if turn_active and curr_turn is not None
                else round(time.time(), 3)
            )
            tid_val = curr_turn.turn_id if (turn_active and curr_turn is not None) else None
            alert_obj = MicIntegrityAlert(
                student_id=owner_id,
                student_name=student_names.get(owner_id, owner_id),
                alert_type=decision.debounced_alert_type,
                label=decision.label,
                confidence=decision.confidence,
                message=decision.message,
                timestamp=ts_val,
                turn_id=tid_val,
                probabilities=decision.probabilities,
            )
            if turn_active and curr_turn is not None:
                curr_turn.record_mic_integrity_alert(alert_obj)
            alert_ws = MicIntegrityAlertMessage(
                session_id=session_id,
                turn_id=tid_val,
                student_id=alert_obj.student_id,
                student_name=alert_obj.student_name,
                alert_type=alert_obj.alert_type,
                label=alert_obj.label,
                confidence=alert_obj.confidence,
                message=alert_obj.message,
                timestamp=alert_obj.timestamp,
                probabilities=alert_obj.probabilities,
            )
            await _send_json_locked(alert_ws.model_dump(mode="json"))

    async def _heartbeat_loop() -> None:
        while True:
            await asyncio.sleep(WS_HEARTBEAT_INTERVAL_S)
            await _send_json_locked({"type": "heartbeat", "ts": round(time.time(), 3)})

    heartbeat_task = asyncio.create_task(_heartbeat_loop())

    async def _stop_pass1_worker() -> None:
        nonlocal pass1_task, pass1_wake, use_async_pass1
        task = pass1_task
        pass1_task = None
        pass1_wake = None
        use_async_pass1 = False
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            raw_bytes = message.get("bytes")
            if raw_bytes is not None:
                if active_turn is None or active_turn.phase != TurnPhase.ACTIVE:
                    if bound_student_id is not None:
                        await _process_mic_integrity_bytes(raw_bytes, bound_student_id, None)
                        continue
                    await _send_json_locked({
                        "type": "error",
                        "code": "no_active_turn",
                        "detail": "No active turn; send start_turn before streaming audio.",
                    })
                    continue
                try:
                    if use_async_pass1 and pass1_wake is not None:
                        if active_turn.ingest_audio_fast(raw_bytes, session):
                            pass1_wake.set()
                        live_msg = None
                    else:
                        live_msg = await active_turn.process_audio_chunk(raw_bytes, session)
                except ValueError as exc:
                    await _send_json_locked({"type": "error", "code": "audio_buffer_error", "detail": str(exc)})
                    continue
                if live_msg is not None:
                    await _send_json_locked(live_msg.model_dump(mode="json"))
                effective_owner = active_turn.owner_student_id or bound_student_id
                if effective_owner is not None:
                    await _process_mic_integrity_bytes(raw_bytes, effective_owner, active_turn)
                if not long_turn_warned and active_turn.duration_s >= TURN_WARN_DURATION_S:
                    long_turn_warned = True
                    await _send_json_locked({
                        "type": "turn_warning",
                        "code": "long_turn",
                        "duration_s": round(active_turn.duration_s, 1),
                        "detail": "Lượt nói đã vượt 120s — nên chốt lượt để Pass 2 xử lý nhanh và ổn định qua tunnel.",
                    })
                continue

            raw_text = message.get("text")
            if raw_text is None:
                continue

            try:
                payload = json.loads(raw_text)
            except json.JSONDecodeError as exc:
                await _send_ws_error(websocket, "invalid_json", f"Malformed JSON frame: {exc}")
                continue

            if not isinstance(payload, dict):
                await _send_ws_error(websocket, "invalid_message", "WebSocket JSON message must be an object.")
                continue

            msg_type = payload.get("type")
            if msg_type == "ping":
                await _send_json_locked({"type": "pong", "ts": round(time.time(), 3)})
                continue
            if msg_type == "mic_level":
                try:
                    lvl_msg = MicLevelMessage.model_validate(payload)
                except ValidationError as exc:
                    await _send_ws_error(websocket, "validation_error", str(exc))
                    continue
                target_sid = (lvl_msg.student_id or "").strip() or bound_student_id
                if not target_sid:
                    await _send_ws_error(
                        websocket,
                        "missing_student_id",
                        "mic_level requires student_id in query params or message payload.",
                    )
                    continue
                try:
                    session.record_mic_level(
                        target_sid,
                        lvl_msg.rms_dbfs,
                        noise_floor_dbfs=lvl_msg.noise_floor_dbfs,
                    )
                except StudentNotFoundError as exc:
                    await _send_ws_error(websocket, "student_not_found", str(exc))
                continue
            if msg_type == "start_turn":
                try:
                    start_msg = StartTurnMessage.model_validate(payload)
                except ValidationError as exc:
                    await _send_ws_error(websocket, "validation_error", str(exc))
                    continue
                if active_turn is not None and active_turn.phase == TurnPhase.ACTIVE:
                    await _send_ws_error(
                        websocket,
                        "turn_already_active",
                        f"Turn {active_turn.turn_id!r} is already active.",
                    )
                    continue
                try:
                    session = store.get_session(session_id, touch=True)
                except SessionNotFoundError as exc:
                    await _send_ws_error(websocket, "session_expired", str(exc))
                    await websocket.close(code=4404, reason=str(exc))
                    return

                turn_owner_id = (
                    start_msg.student_id.strip()
                    if isinstance(start_msg.student_id, str) and start_msg.student_id.strip()
                    else bound_student_id
                )
                if turn_owner_id is not None:
                    try:
                        store.get_student(session_id, turn_owner_id, touch=False)
                    except StudentNotFoundError as exc:
                        await _send_ws_error(websocket, "student_not_found", str(exc))
                        continue
                    if turn_owner_id != bound_student_id:
                        mic_monitor.reset()

                start_lang = (
                    start_msg.language.strip()
                    if isinstance(start_msg.language, str) and start_msg.language.strip()
                    else None
                )
                sess_lang = (
                    session.language.strip()
                    if isinstance(session.language, str) and session.language.strip()
                    else None
                )
                if start_lang is not None:
                    effective_lang: Optional[str] = start_lang
                elif sess_lang is not None and sess_lang != "auto":
                    effective_lang = sess_lang
                else:
                    effective_lang = None

                raw_asr = getattr(transcription_engine, "asr", None)
                is_faster_whisper = raw_asr is not None and raw_asr.__class__.__name__ == "FasterWhisperASR"
                asr_min_new_samples = int(0.3 * 16000) if is_faster_whisper else 0
                try:
                    active_turn = TurnState(
                        session_id=session_id,
                        turn_id=start_msg.turn_id,
                        owner_student_id=turn_owner_id,
                        question=start_msg.question,
                        extra_context=start_msg.extra_context,
                        language=effective_lang,
                        domain_terms=session.domain_terms,
                        transcription_engine=transcription_engine,
                        embedder=embedder,
                        asr_min_new_samples=asr_min_new_samples,
                    )
                except ValueError as exc:
                    await _send_json_locked({"type": "error", "code": "validation_error", "detail": str(exc)})
                    continue
                long_turn_warned = False

                if is_faster_whisper:
                    await _stop_pass1_worker()
                    turn_ref = active_turn
                    wake_event = asyncio.Event()
                    pass1_wake = wake_event
                    use_async_pass1 = True

                    async def _pass1_worker() -> None:
                        while turn_ref.phase == TurnPhase.ACTIVE:
                            await wake_event.wait()
                            wake_event.clear()
                            while turn_ref.phase == TurnPhase.ACTIVE:
                                try:
                                    upd = await turn_ref.flush_pass1_coalesced(session)
                                except asyncio.CancelledError:
                                    raise
                                except Exception as exc:
                                    logger.warning("PACE Pass 1 worker error: %s", exc)
                                    break
                                if upd is not None and turn_ref.phase == TurnPhase.ACTIVE:
                                    await _send_json_locked(upd.model_dump(mode="json"))
                                if not wake_event.is_set():
                                    break
                                wake_event.clear()

                    pass1_task = asyncio.create_task(_pass1_worker())

            elif msg_type == "visual_telemetry":
                try:
                    telemetry_msg = VisualTelemetryMessage.model_validate(payload)
                except ValidationError as exc:
                    await _send_ws_error(websocket, "validation_error", str(exc))
                    continue
                if active_turn is None or active_turn.phase != TurnPhase.ACTIVE:
                    await _send_ws_error(
                        websocket,
                        "no_active_turn",
                        "No active turn for visual_telemetry.",
                    )
                    continue
                active_turn.ingest_visual_telemetry(telemetry_msg)

            elif msg_type == "end_turn":
                try:
                    end_msg = EndTurnMessage.model_validate(payload)
                except ValidationError as exc:
                    await _send_ws_error(websocket, "validation_error", str(exc))
                    continue
                if active_turn is None or active_turn.phase != TurnPhase.ACTIVE:
                    await _send_ws_error(websocket, "no_active_turn", "No active turn to end.")
                    continue
                if end_msg.turn_id is not None and end_msg.turn_id != active_turn.turn_id:
                    await _send_ws_error(
                        websocket,
                        "turn_id_mismatch",
                        f"Expected turn_id {active_turn.turn_id!r}, got {end_msg.turn_id!r}.",
                    )
                    continue
                try:
                    session = store.get_session(session_id, touch=True)
                except SessionNotFoundError:
                    pass
                await _stop_pass1_worker()
                refiner = _get_turn_refiner(websocket, cfg) or refiner
                ending_turn = active_turn
                finalize_t0 = time.perf_counter()

                async def _finalizing_progress_loop(tid: str = ending_turn.turn_id, start_t: float = finalize_t0) -> None:
                    while True:
                        await asyncio.sleep(WS_FINALIZING_PROGRESS_INTERVAL_S)
                        await _send_json_locked({
                            "type": "finalizing_progress",
                            "turn_id": tid,
                            "elapsed_ms": round((time.perf_counter() - start_t) * 1000.0, 1),
                        })

                progress_task = asyncio.create_task(_finalizing_progress_loop())
                try:
                    turn_final = await ending_turn.end_turn(
                        session,
                        refiner=refiner,
                        secret=cfg.pace_shared_secret,
                        dev_no_auth=cfg.pace_dev_no_auth,
                    )
                except Exception as exc:
                    logger.exception(
                        "PACE Pass 2 end_turn failed (session_id=%s, turn_id=%s)",
                        session_id,
                        ending_turn.turn_id,
                    )
                    active_turn = None
                    await _send_json_locked({
                        "type": "error",
                        "code": "turn_refiner_error",
                        "detail": f"{type(exc).__name__}: {exc}",
                    })
                    continue
                finally:
                    progress_task.cancel()
                    try:
                        await progress_task
                    except asyncio.CancelledError:
                        pass
                    except Exception:
                        pass
                active_turn = None
                await _send_json_locked(turn_final.model_dump(mode="json"))

            elif msg_type == "cancel_turn":
                try:
                    cancel_msg = CancelTurnMessage.model_validate(payload)
                except ValidationError as exc:
                    await _send_ws_error(websocket, "validation_error", str(exc))
                    continue
                if active_turn is None or active_turn.phase != TurnPhase.ACTIVE:
                    await _send_ws_error(websocket, "no_active_turn", "No active turn to cancel.")
                    continue
                if cancel_msg.turn_id is not None and cancel_msg.turn_id != active_turn.turn_id:
                    await _send_ws_error(
                        websocket,
                        "turn_id_mismatch",
                        f"Expected turn_id {active_turn.turn_id!r}, got {cancel_msg.turn_id!r}.",
                    )
                    continue
                await _stop_pass1_worker()
                active_turn.cancel_turn()
                active_turn = None

            else:
                await _send_ws_error(
                    websocket,
                    "unknown_message_type",
                    f"Unsupported message type: {msg_type!r}.",
                )
    except WebSocketDisconnect:
        logger.info("PACE WebSocket disconnected (session_id=%s)", session_id)
    finally:
        session.unregister_ws_listener(listener_id)
        heartbeat_task.cancel()
        try:
            await heartbeat_task
        except asyncio.CancelledError:
            pass
        except Exception:
            pass
        await _stop_pass1_worker()
        if active_turn is not None and active_turn.phase == TurnPhase.ACTIVE:
            active_turn.cancel_turn()
