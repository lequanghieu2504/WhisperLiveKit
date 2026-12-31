"""Self-contained Drop-in Mic Integrity Guard (v3 Gain-Invariant) for WhisperLiveKit-PACE.

Provides:
- ``MicIntegrityGuard``: CPU ONNX Runtime classifier (`mic_integrity.onnx`) with thread-safe
  per-student 2-window production debounce and Phase 0 Active Bleed Test.
- ``build_mic_window_features``: Exact 12-feature Gain-Invariant extractor synced 1:1 with the
  exam-room training simulator (`simulate_exam_room.py`) and PACE `voiceprint.py`.
- ``StudentMicMonitor``: Per-connection 1.5s sliding-window PCM buffer (1.0s hop) for continuous
  exam-long monitoring (both outside and inside speech turns).
"""

from __future__ import annotations

import json
import math
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    from whisperlivekit.pace.voiceprint import SpeakerEmbedder

SAMPLE_RATE: int = 16000


def _cosine_sim(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None:
        return 0.0
    a_1d = np.asarray(a, dtype=np.float32).reshape(-1)
    b_1d = np.asarray(b, dtype=np.float32).reshape(-1)
    if a_1d.size == 0 or a_1d.shape != b_1d.shape:
        return 0.0
    na = float(np.linalg.norm(a_1d))
    nb = float(np.linalg.norm(b_1d))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.clip(float(np.dot(a_1d, b_1d)) / (na * nb), -1.0, 1.0))

MIC_WINDOW_SECONDS: float = 1.5
MIC_HOP_SECONDS: float = 1.0
MIC_WINDOW_SAMPLES: int = int(round(MIC_WINDOW_SECONDS * SAMPLE_RATE))  # 24000 @ 16kHz
MIC_HOP_SAMPLES: int = int(round(MIC_HOP_SECONDS * SAMPLE_RATE))        # 16000 @ 16kHz
DEFAULT_NOISE_FLOOR_DBFS: float = -45.0
PEER_ACTIVE_SNR_THRESHOLD_DB: float = 8.0
_EPS: float = 1e-8

LABELS: List[str] = [
    "OWNER_OK",         # 0: Đúng chủ máy nói bình thường
    "PEER_BLEED",       # 1: Lọt giọng SV khác trong phòng -> cảnh báo ngồi quá gần
    "UNKNOWN_VOICE",    # 2: Giọng lạ không thuộc phòng thi -> cảnh báo bất thường/gian lận
    "NOISE_UNCERTAIN",  # 3: Nhiễu nền / tạp âm / tín hiệu chưa đủ tin cậy -> bỏ qua
]
ID_TO_LABEL: Dict[int, str] = {idx: label for idx, label in enumerate(LABELS)}

# 12 Gain-Invariant features expected by `mic_integrity.onnx` (v3)
FEATURE_NAMES: List[str] = [
    "sim_owner",
    "max_sim_peer",
    "second_sim_peer",
    "margin_owner_peer",
    "sim_peer_gap",
    "enroll_sim_owner_peer",
    "self_snr_db",
    "speech_activity_ratio",
    "zero_crossing_rate",
    "energy_ratio_self_peer_db",
    "peer_vad_active_count",
    "matched_vs_max_peer_diff_db",
]

ALERT_MAP: Dict[str, Tuple[str, str]] = {
    "OWNER_OK": ("NONE", "Đúng giọng chủ máy."),
    "PEER_BLEED": (
        "WARNING_PROXIMITY",
        "Cảnh báo: Phát hiện lọt giọng từ sinh viên khác — các sinh viên đang ngồi quá gần nhau.",
    ),
    "UNKNOWN_VOICE": (
        "ALERT_UNKNOWN_SPEAKER",
        "Cảnh báo: Phát hiện giọng nói lạ không thuộc danh sách phòng thi xuất hiện vào mic.",
    ),
    "NOISE_UNCERTAIN": ("NONE", "Nhiễu nền hoặc tín hiệu quá ngắn — bỏ qua."),
}


@dataclass
class MicWindowFeatures:
    """1.5s window features for one student mic (compatible with PACE voiceprint.py)."""

    sim_owner: float
    max_sim_peer: float
    second_sim_peer: float
    margin_owner_peer: float
    sim_peer_gap: float
    enroll_sim_owner_peer: float
    self_snr_db: float
    speech_activity_ratio: float
    zero_crossing_rate: float
    energy_ratio_self_peer_db: float
    peer_vad_active_count: float
    matched_vs_max_peer_diff_db: float

    def to_vector(self) -> List[float]:
        return [float(getattr(self, name)) for name in FEATURE_NAMES]


@dataclass
class MicGuardDecision:
    label: str
    confidence: float
    alert_type: str
    debounced_alert_type: str
    message: str
    probabilities: Dict[str, float]


def compute_rms_db(audio_16k: np.ndarray) -> float:
    """Compute RMS level in dBFS matching `simulate_exam_room.rms_db()`."""
    arr = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return -120.0
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    val = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64)) + _EPS))
    return float(20.0 * np.log10(max(val, 1e-6)))


def compute_speech_activity_and_zcr(
    audio_16k: np.ndarray,
    noise_floor_db: float = DEFAULT_NOISE_FLOOR_DBFS,
    sr: int = SAMPLE_RATE,
) -> Tuple[float, float]:
    """Compute 25ms/10ms speech activity ratio and zero-crossing rate matching training."""
    arr = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    frame_len = int(sr * 0.025)
    hop = int(sr * 0.010)
    if arr.size < frame_len or frame_len <= 1 or hop <= 0:
        return 0.0, 0.0
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)

    frames = np.lib.stride_tricks.sliding_window_view(arr, frame_len)[::hop]
    frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1) + _EPS)
    frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-6))
    active = float(np.mean(frame_db > (float(noise_floor_db) + 6.0)))

    # Centered edge-padded ZCR (matches librosa.feature.zero_crossing_rate default)
    pad = frame_len // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    zcr_frames = np.lib.stride_tricks.sliding_window_view(padded, frame_len)[::hop]
    crossings = np.signbit(zcr_frames[:, 1:]) != np.signbit(zcr_frames[:, :-1])
    zcr = float(np.mean(np.sum(crossings, axis=1) / float(frame_len)))
    return active, zcr


def build_mic_window_features(
    window_16k: np.ndarray,
    *,
    owner_student_id: str,
    embedder: "SpeakerEmbedder | Any",
    enrolled_centroids: Mapping[str, np.ndarray],
    self_noise_floor_db: float = DEFAULT_NOISE_FLOOR_DBFS,
    peer_mic_levels: Optional[Mapping[str, Tuple[float, float]]] = None,
    self_rms_db: Optional[float] = None,
    sr: int = SAMPLE_RATE,
) -> Optional[MicWindowFeatures]:
    """Extract the exact 12 Gain-Invariant features for one 1.5s student mic window.

    Returns ``None`` if ``owner_student_id`` has not enrolled a voiceprint yet or if the
    window is too short for speaker embedding.
    """
    owner_centroid = enrolled_centroids.get(owner_student_id)
    if owner_centroid is None:
        return None
    arr = np.asarray(window_16k, dtype=np.float32).reshape(-1)
    if arr.size < 400:
        return None

    rms_val = float(self_rms_db) if self_rms_db is not None else compute_rms_db(arr)
    nf_val = float(self_noise_floor_db) if math.isfinite(self_noise_floor_db) else DEFAULT_NOISE_FLOOR_DBFS
    self_snr = rms_val - nf_val
    vad_ratio, zcr = compute_speech_activity_and_zcr(arr, nf_val, sr=sr)

    # Silent / near-zero digital window safeguard
    if float(np.max(np.abs(arr))) < 1e-5:
        emb: Optional[np.ndarray] = None
    else:
        emb = embedder.embed(arr)

    sim_owner = _cosine_sim(emb, owner_centroid) if emb is not None else 0.0

    peer_ids = [sid for sid in enrolled_centroids.keys() if sid != owner_student_id]
    if peer_ids:
        peer_sims = [
            (sid, _cosine_sim(emb, enrolled_centroids[sid]) if emb is not None else 0.0)
            for sid in peer_ids
        ]
        peer_sims.sort(key=lambda item: item[1], reverse=True)
        best_peer_id: Optional[str] = peer_sims[0][0]
        max_sim_peer = float(peer_sims[0][1])
        second_sim_peer = float(peer_sims[1][1]) if len(peer_sims) > 1 else 0.0
        enroll_sim_owner_peer = float(
            _cosine_sim(owner_centroid, enrolled_centroids[best_peer_id])
        )
    else:
        best_peer_id = None
        max_sim_peer = 0.0
        second_sim_peer = 0.0
        enroll_sim_owner_peer = 0.0

    peers_map = dict(peer_mic_levels or {})
    peers_map.pop(owner_student_id, None)
    if peers_map:
        max_peer_rms = max(float(p_rms) for p_rms, _p_nf in peers_map.values())
        if best_peer_id is not None and best_peer_id in peers_map:
            matched_peer_rms = float(peers_map[best_peer_id][0])
        else:
            matched_peer_rms = max_peer_rms
        peer_vad_active_count = float(
            sum(
                1
                for p_rms, p_nf in peers_map.values()
                if (float(p_rms) - float(p_nf)) > PEER_ACTIVE_SNR_THRESHOLD_DB
            )
        )
    else:
        max_peer_rms = nf_val
        matched_peer_rms = nf_val
        peer_vad_active_count = 0.0

    return MicWindowFeatures(
        sim_owner=sim_owner,
        max_sim_peer=max_sim_peer,
        second_sim_peer=second_sim_peer,
        margin_owner_peer=sim_owner - max_sim_peer,
        sim_peer_gap=max_sim_peer - second_sim_peer,
        enroll_sim_owner_peer=enroll_sim_owner_peer,
        self_snr_db=self_snr,
        speech_activity_ratio=vad_ratio,
        zero_crossing_rate=zcr,
        energy_ratio_self_peer_db=rms_val - max_peer_rms,
        peer_vad_active_count=peer_vad_active_count,
        matched_vs_max_peer_diff_db=matched_peer_rms - max_peer_rms,
    )


class MicIntegrityGuard:
    """Thread-safe CPU ONNX Runtime guard with per-student 2-window production debounce."""

    def __init__(
        self,
        onnx_path: Optional[str | Path] = None,
        debounce_windows: int = 2,
        min_alert_confidence: float = 0.60,
        *,
        lazy: bool = False,
        predict_raw_fn: Optional[Callable[[np.ndarray], Tuple[int, np.ndarray]]] = None,
    ) -> None:
        if onnx_path is None:
            onnx_path = Path(__file__).resolve().parent / "mic_integrity.onnx"
        self.onnx_path = Path(onnx_path)
        self.metadata_path = self.onnx_path.with_name("metadata.json")
        self.metadata: Dict[str, Any] = {}
        if self.metadata_path.is_file():
            try:
                self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            except Exception:
                self.metadata = {}
        self.speaker_embedding_repo: Optional[str] = (
            str(self.metadata["speaker_embedding_repo"])
            if "speaker_embedding_repo" in self.metadata
            else None
        )
        self.debounce_windows = max(1, int(debounce_windows))
        self.min_alert_confidence = float(min_alert_confidence)
        self._predict_raw_fn = predict_raw_fn
        self._lock = threading.Lock()
        self._history: Dict[str, deque] = {}
        self.sess = None
        self.input_name: Optional[str] = None
        if not lazy and self._predict_raw_fn is None:
            self.load()

    @property
    def is_loaded(self) -> bool:
        return self.sess is not None or self._predict_raw_fn is not None

    def load(self) -> None:
        """Load the CPU ONNX Runtime session if not already initialized."""
        if self.is_loaded:
            return
        with self._lock:
            if self.is_loaded:
                return
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = 1
            sess = ort.InferenceSession(
                str(self.onnx_path),
                providers=["CPUExecutionProvider"],
                sess_options=opts,
            )
            self.input_name = sess.get_inputs()[0].name
            self.sess = sess

    def reset_student(self, student_id: str) -> None:
        with self._lock:
            self._history.pop(student_id, None)

    def _infer_raw(self, vec: np.ndarray) -> Tuple[int, np.ndarray]:
        if self._predict_raw_fn is not None:
            return self._predict_raw_fn(vec)
        self.load()
        assert self.sess is not None and self.input_name is not None
        outputs = self.sess.run(None, {self.input_name: vec})
        pred_id = int(np.asarray(outputs[0]).reshape(-1)[0])
        raw_prob_out = outputs[1]
        # LightGBM ONNX ZipMap off -> ndarray [1, 4]; ZipMap on -> list[dict[int, float]]
        if isinstance(raw_prob_out, list) and raw_prob_out and isinstance(raw_prob_out[0], dict):
            prob_dict = raw_prob_out[0]
            probs_raw = np.asarray(
                [float(prob_dict.get(i, 0.0)) for i in range(len(LABELS))],
                dtype=np.float32,
            )
        else:
            probs_raw = np.asarray(raw_prob_out, dtype=np.float32).reshape(-1)
        return pred_id, probs_raw

    def predict(
        self,
        features: MicWindowFeatures | Dict[str, float],
        student_id: Optional[str] = None,
    ) -> MicGuardDecision:
        if isinstance(features, MicWindowFeatures):
            vec = np.asarray([features.to_vector()], dtype=np.float32)
        else:
            vec = np.asarray([[float(features[name]) for name in FEATURE_NAMES]], dtype=np.float32)

        pred_id, probs_raw = self._infer_raw(vec)

        label = ID_TO_LABEL[pred_id]
        confidence = float(probs_raw[pred_id]) if pred_id < len(probs_raw) else 1.0
        alert_type, message = ALERT_MAP[label]
        probs = {
            LABELS[i]: round(float(probs_raw[i]), 4)
            for i in range(min(len(LABELS), len(probs_raw)))
        }

        # Production debounce: require N consecutive windows with the same alert label
        debounced_alert = "NONE"
        if student_id is not None:
            with self._lock:
                hist = self._history.setdefault(student_id, deque(maxlen=self.debounce_windows))
                hist.append((label, confidence))
                if (
                    alert_type != "NONE"
                    and len(hist) == self.debounce_windows
                    and all(lbl == label and c >= self.min_alert_confidence for lbl, c in hist)
                ):
                    debounced_alert = alert_type
        elif alert_type != "NONE" and confidence >= self.min_alert_confidence:
            debounced_alert = alert_type

        return MicGuardDecision(
            label=label,
            confidence=round(confidence, 4),
            alert_type=alert_type,
            debounced_alert_type=debounced_alert,
            message=message,
            probabilities=probs,
        )

    @staticmethod
    def check_phase0_active_bleed(
        speaking_student_id: str,
        mic_rms_db_by_student: Dict[str, float],
        noise_floor_db_by_student: Dict[str, float],
        bleed_snr_threshold_db: float = 10.0,
    ) -> List[Dict[str, str | float]]:
        """Phase 0 Active Bleed Test: call while `speaking_student_id` reads their enrollment prompt."""
        warnings: List[Dict[str, str | float]] = []
        for other_id, rms_val in mic_rms_db_by_student.items():
            if other_id == speaking_student_id:
                continue
            nf = noise_floor_db_by_student.get(other_id, DEFAULT_NOISE_FLOOR_DBFS)
            bleed_snr = float(rms_val - nf)
            if bleed_snr >= bleed_snr_threshold_db:
                warnings.append(
                    {
                        "speaking_student": speaking_student_id,
                        "affected_mic_student": other_id,
                        "bleed_snr_db": round(bleed_snr, 2),
                        "alert_type": "WARNING_PROXIMITY_PHASE0",
                        "message": (
                            f"Pha 0: Giọng của {speaking_student_id} lọt mạnh sang mic {other_id} "
                            f"(+{bleed_snr:.1f} dB trên nền) — vui lòng ngồi giãn khoảng cách hoặc giảm mic gain."
                        ),
                    }
                )
        return warnings


class StudentMicMonitor:
    """Sliding 1.5s PCM buffer (1.0s hop) for continuous per-student WebSocket monitoring."""

    def __init__(
        self,
        window_samples: int = MIC_WINDOW_SAMPLES,
        hop_samples: int = MIC_HOP_SAMPLES,
    ) -> None:
        self.window_samples = max(400, int(window_samples))
        self.hop_samples = max(160, int(hop_samples))
        self._pending_odd_byte = b""
        self._buffer = np.zeros(0, dtype=np.float32)
        self._samples_since_emit = 0
        self._first_window_emitted = False

    def reset(self) -> None:
        self._pending_odd_byte = b""
        self._buffer = np.zeros(0, dtype=np.float32)
        self._samples_since_emit = 0
        self._first_window_emitted = False

    def push_pcm_s16le(self, raw_bytes: bytes) -> List[np.ndarray]:
        """Append 16kHz s16le mono PCM bytes and return zero or more 1.5s float32 windows."""
        if not raw_bytes:
            return []
        combined = self._pending_odd_byte + raw_bytes if self._pending_odd_byte else raw_bytes
        if len(combined) % 2 == 1:
            self._pending_odd_byte = combined[-1:]
            usable = combined[:-1]
        else:
            self._pending_odd_byte = b""
            usable = combined
        if not usable:
            return []

        chunk = np.frombuffer(usable, dtype="<i2").astype(np.float32) / 32768.0
        return self.push_samples(chunk)

    def push_samples(self, samples_16k: np.ndarray) -> List[np.ndarray]:
        """Append 16kHz float32 samples and yield ready 1.5s sliding windows."""
        arr = np.asarray(samples_16k, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return []

        if self._buffer.size == 0:
            self._buffer = arr.copy()
        else:
            self._buffer = np.concatenate((self._buffer, arr))

        self._samples_since_emit += int(arr.size)
        windows: List[np.ndarray] = []

        if not self._first_window_emitted and self._buffer.size >= self.window_samples:
            # Consume initial window(s) aligned from start
            pos = self.window_samples
            windows.append(self._buffer[:pos].copy())
            self._first_window_emitted = True
            while pos + self.hop_samples <= self._buffer.size:
                pos += self.hop_samples
                windows.append(self._buffer[pos - self.window_samples : pos].copy())
            self._samples_since_emit = int(self._buffer.size - pos)
        elif self._first_window_emitted:
            while (
                self._samples_since_emit >= self.hop_samples
                and self._buffer.size >= self.window_samples
            ):
                deficit = self._samples_since_emit - self.hop_samples
                end_idx = self._buffer.size - deficit
                start_idx = end_idx - self.window_samples
                if start_idx >= 0:
                    windows.append(self._buffer[start_idx:end_idx].copy())
                self._samples_since_emit -= self.hop_samples

        # Keep bounded tail (at most window_samples + hop_samples)
        max_keep = self.window_samples + self.hop_samples
        if self._buffer.size > max_keep:
            self._buffer = self._buffer[-max_keep:].copy()

        return windows
