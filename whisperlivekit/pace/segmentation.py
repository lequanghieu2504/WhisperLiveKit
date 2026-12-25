"""Pass 2 turn segmentation: Pyannote powerset decoding and Silero + Embedding change-point fallback."""

from __future__ import annotations

import importlib.util
import inspect
import logging
import math
import os
import threading
from dataclasses import dataclass
from typing import Any, Callable, Optional, Protocol, Sequence, runtime_checkable

import numpy as np

from whisperlivekit.config import PACE_SEGMENTATION_BACKENDS
from whisperlivekit.pace.voiceprint import (
    SAMPLE_RATE,
    SpeakerEmbedder,
    _resample_to_16k_mono,
    cosine_similarity,
    extract_speech_segments,
)

logger = logging.getLogger(__name__)

# pyannote/segmentation-3.0 7-class powerset mapping (max 3 local speakers, up to 2 simultaneous)
_PYANNOTE_POWERSET_3SPK: tuple[tuple[int, ...], ...] = (
    (),
    (0,),
    (1,),
    (2,),
    (0, 1),
    (0, 2),
    (1, 2),
)


def _finite_clamp(
    value: Any,
    *,
    default: float = 0.0,
    low: Optional[float] = None,
    high: Optional[float] = None,
) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    if low is not None and num < low:
        num = low
    if high is not None and num > high:
        num = high
    return num


@dataclass(frozen=True)
class AudioSegment:
    """Speech sub-segment produced by a Pass 2 ``TurnSegmenter``."""

    start: float
    end: float
    is_overlap: bool = False
    speaker_label: Optional[str] = None
    confidence: float = 1.0

    def __post_init__(self) -> None:
        clean_start = _finite_clamp(self.start, default=0.0, low=0.0)
        clean_end = _finite_clamp(self.end, default=clean_start, low=clean_start)
        clean_conf = _finite_clamp(self.confidence, default=1.0, low=0.0, high=1.0)
        object.__setattr__(self, "start", clean_start)
        object.__setattr__(self, "end", clean_end)
        object.__setattr__(self, "is_overlap", bool(self.is_overlap))
        object.__setattr__(self, "confidence", clean_conf)

    @property
    def duration_s(self) -> float:
        """Duration of this segment in seconds."""
        return max(0.0, self.end - self.start)


@runtime_checkable
class TurnSegmenter(Protocol):
    """Protocol implemented by Pass 2 speech/speaker-change segmenters."""

    name: str

    def segment(
        self,
        audio_16k: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
    ) -> list[AudioSegment]:
        """Partition a turn waveform into speech/turn segments."""
        ...


def _prepare_16k_audio(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=-1, dtype=np.float32)
    else:
        arr = arr.reshape(-1)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    if sample_rate != SAMPLE_RATE:
        arr = _resample_to_16k_mono(arr, sample_rate)
    return arr.astype(np.float32, copy=False)


def _scores_to_probs(scores: np.ndarray) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=20.0, neginf=-20.0)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return np.zeros((0, 0), dtype=np.float64)
    row_sums = np.sum(arr, axis=-1, keepdims=True)
    is_prob_like = (
        np.all(arr >= -1e-6)
        and np.all(arr <= 1.0 + 1e-6)
        and np.allclose(row_sums, 1.0, atol=1e-2)
    )
    if is_prob_like:
        probs = np.clip(arr, 0.0, 1.0)
        denom = np.maximum(np.sum(probs, axis=-1, keepdims=True), 1e-12)
        return probs / denom
    # Logits or log-probs -> softmax along class dimension
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exp_vals = np.exp(np.clip(shifted, -50.0, 50.0))
    return exp_vals / np.maximum(np.sum(exp_vals, axis=-1, keepdims=True), 1e-12)


def _build_powerset_map(num_classes: int, model: Any = None) -> tuple[tuple[int, ...], ...]:
    if num_classes == 7:
        return _PYANNOTE_POWERSET_3SPK
    specs = getattr(model, "specifications", None)
    powerset_max = getattr(specs, "powerset_max_classes", None)
    classes = getattr(specs, "classes", None)
    if isinstance(classes, (list, tuple)) and classes and powerset_max is not None:
        from itertools import combinations

        n_spk = len(classes)
        mapping: list[tuple[int, ...]] = [()]
        for k in range(1, int(powerset_max) + 1):
            for comb in combinations(range(n_spk), k):
                mapping.append(comb)
        if len(mapping) == num_classes:
            return tuple(mapping)
    # Generic fallback: class 0 is silence, 1..N-1 are individual speakers
    return tuple([()] + [(i - 1,) for i in range(1, num_classes)])


def _merge_and_filter_segments(
    raw_segments: Sequence[AudioSegment],
    *,
    min_gap_s: float,
    min_segment_s: float,
    duration_s: float,
) -> list[AudioSegment]:
    if not raw_segments:
        return []

    merged: list[AudioSegment] = []
    for seg in raw_segments:
        clamped = AudioSegment(
            start=max(0.0, min(seg.start, duration_s)),
            end=max(0.0, min(seg.end, duration_s)),
            is_overlap=seg.is_overlap,
            speaker_label=seg.speaker_label,
            confidence=seg.confidence,
        )
        if clamped.duration_s <= 0.0:
            continue
        if (
            merged
            and clamped.start - merged[-1].end < min_gap_s
            and merged[-1].is_overlap == clamped.is_overlap
            and merged[-1].speaker_label == clamped.speaker_label
        ):
            prev = merged[-1]
            total_dur = prev.duration_s + clamped.duration_s
            weighted_conf = (
                (prev.confidence * prev.duration_s + clamped.confidence * clamped.duration_s)
                / max(total_dur, 1e-9)
            )
            merged[-1] = AudioSegment(
                start=prev.start,
                end=max(prev.end, clamped.end),
                is_overlap=prev.is_overlap,
                speaker_label=prev.speaker_label,
                confidence=weighted_conf,
            )
        else:
            merged.append(clamped)

    filtered = [seg for seg in merged if seg.duration_s + 1e-9 >= min_segment_s]
    return filtered


def _ensure_torchaudio_pyannote_compat() -> None:
    """Restore attributes removed in torchaudio 2.9+ so pyannote.audio 3.x can import."""
    try:
        import torchaudio
    except Exception:
        return
    if not hasattr(torchaudio, "AudioMetaData"):
        @dataclass
        class AudioMetaData:
            sample_rate: int = SAMPLE_RATE
            num_frames: int = 0
            num_channels: int = 1
            bits_per_sample: int = 16
            encoding: str = "PCM_S"

        torchaudio.AudioMetaData = AudioMetaData  # type: ignore[attr-defined]
    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda: ["soundfile"]  # type: ignore[attr-defined]
    if not hasattr(torchaudio, "get_audio_backend"):
        torchaudio.get_audio_backend = lambda: "soundfile"  # type: ignore[attr-defined]
    if not hasattr(torchaudio, "set_audio_backend"):
        torchaudio.set_audio_backend = lambda _backend: None  # type: ignore[attr-defined]


class PyannoteSegmenter:
    """Turn segmenter backed by ``pyannote/segmentation-3.0`` powerset decoding."""

    name = "pyannote"

    def __init__(
        self,
        model_id: str = "pyannote/segmentation-3.0",
        *,
        hf_token: Optional[str] = None,
        device: str = "auto",
        min_segment_s: float = 0.25,
        min_gap_s: float = 0.15,
        window_duration_s: float = 10.0,
        window_step_s: float = 2.5,
        model_loader: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.model_id = model_id
        self.hf_token = hf_token
        self.device = device
        self.min_segment_s = max(0.0, float(min_segment_s))
        self.min_gap_s = max(0.0, float(min_gap_s))
        self.window_duration_s = max(0.5, float(window_duration_s))
        self.window_step_s = max(0.1, float(window_step_s))
        self._model_loader = model_loader
        self._lock = threading.Lock()
        self._inference: Optional[Any] = None
        self._raw_model: Optional[Any] = None

    @staticmethod
    def _resolve_token(hf_token: Optional[str] = None) -> Optional[str]:
        if hf_token and str(hf_token).strip():
            return str(hf_token).strip()
        for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            val = os.environ.get(env_key)
            if val and val.strip():
                return val.strip()
        return None

    @classmethod
    def is_available(
        cls,
        *,
        hf_token: Optional[str] = None,
        require_gpu: bool = True,
    ) -> tuple[bool, str]:
        """Check whether ``pyannote.audio``, an HF token, and optional CUDA GPU are ready."""
        try:
            spec = importlib.util.find_spec("pyannote.audio")
        except ModuleNotFoundError:
            spec = None
        if spec is None:
            return False, "pyannote.audio is not installed"
        if cls._resolve_token(hf_token) is None:
            return False, "HF_TOKEN is not set"
        if require_gpu:
            try:
                import torch

                if not torch.cuda.is_available():
                    return False, "CUDA GPU is not available"
            except Exception as exc:  # pragma: no cover - defensive
                return False, f"CUDA check failed: {exc}"
        return True, "ok"

    def _ensure_loaded(self) -> Any:
        if self._inference is not None:
            return self._inference
        with self._lock:
            if self._inference is not None:
                return self._inference
            if self._model_loader is not None:
                loaded = self._model_loader()
                self._inference = loaded
                self._raw_model = loaded
                return loaded

            token = self._resolve_token(self.hf_token)
            if token is None:
                raise RuntimeError(
                    "HF_TOKEN (or HUGGING_FACE_HUB_TOKEN) is required to load pyannote/segmentation-3.0."
                )

            import torch
            _ensure_torchaudio_pyannote_compat()
            from pyannote.audio import Inference, Model

            from_pretrained_sig = inspect.signature(Model.from_pretrained)
            kwargs: dict[str, Any] = {}
            if "token" in from_pretrained_sig.parameters:
                kwargs["token"] = token
            else:
                kwargs["use_auth_token"] = token
            model = Model.from_pretrained(self.model_id, **kwargs)

            target_device = self.device
            if target_device == "auto":
                target_device = "cuda" if torch.cuda.is_available() else "cpu"
            if hasattr(model, "to"):
                model = model.to(torch.device(target_device))

            self._raw_model = model
            self._inference = Inference(
                model,
                window="sliding",
                duration=self.window_duration_s,
                step=self.window_step_s,
                device=torch.device(target_device),
            )
            return self._inference

    def _invoke_model(self, runner: Any, audio_16k: np.ndarray, sample_rate: int) -> Any:
        import torch

        waveform = torch.from_numpy(audio_16k.astype(np.float32, copy=False)).unsqueeze(0)
        payload = {"waveform": waveform, "sample_rate": sample_rate}
        try:
            return runner(payload)
        except TypeError:
            # Support simple test callables taking (audio_16k, sample_rate) or (audio_16k,)
            sig = inspect.signature(runner)
            if len(sig.parameters) >= 2:
                return runner(audio_16k, sample_rate)
            return runner(audio_16k)

    def _decode_single_window(
        self,
        scores_2d: np.ndarray,
        duration_s: float,
        *,
        window_start_s: float = 0.0,
        frame_step_s: Optional[float] = None,
    ) -> list[AudioSegment]:
        probs = _scores_to_probs(scores_2d)
        n_frames, n_classes = probs.shape
        if n_frames == 0:
            return []

        powerset_map = _build_powerset_map(n_classes, self._raw_model)
        dt = float(frame_step_s) if frame_step_s and frame_step_s > 0 else duration_s / float(n_frames)
        if dt <= 0.0:
            return []

        raw: list[AudioSegment] = []
        active_state: Optional[tuple[bool, Optional[str]]] = None
        run_start_idx = 0
        run_confs: list[float] = []

        for t in range(n_frames):
            cls_idx = int(np.argmax(probs[t]))
            active_speakers = powerset_map[cls_idx]
            if not active_speakers:
                state: Optional[tuple[bool, Optional[str]]] = None
            else:
                is_ovl = len(active_speakers) >= 2
                label = ",".join(f"spk{spk}" for spk in active_speakers)
                state = (is_ovl, label)

            conf = float(probs[t, cls_idx])
            if state != active_state:
                if active_state is not None and run_confs:
                    seg_start = window_start_s + run_start_idx * dt
                    seg_end = window_start_s + t * dt
                    raw.append(
                        AudioSegment(
                            start=seg_start,
                            end=seg_end,
                            is_overlap=active_state[0],
                            speaker_label=active_state[1],
                            confidence=sum(run_confs) / float(len(run_confs)),
                        )
                    )
                active_state = state
                run_start_idx = t
                run_confs = [conf] if state is not None else []
            elif state is not None:
                run_confs.append(conf)

        if active_state is not None and run_confs:
            seg_start = window_start_s + run_start_idx * dt
            seg_end = min(duration_s, window_start_s + n_frames * dt)
            raw.append(
                AudioSegment(
                    start=seg_start,
                    end=seg_end,
                    is_overlap=active_state[0],
                    speaker_label=active_state[1],
                    confidence=sum(run_confs) / float(len(run_confs)),
                )
            )

        return _merge_and_filter_segments(
            raw,
            min_gap_s=self.min_gap_s,
            min_segment_s=self.min_segment_s,
            duration_s=duration_s,
        )

    def _decode_multi_window(
        self,
        scores_3d: np.ndarray,
        duration_s: float,
        *,
        window_starts: Sequence[float],
        window_dur_s: float,
    ) -> list[AudioSegment]:
        num_wins, frames_per_win, num_classes = scores_3d.shape
        if num_wins == 0 or frames_per_win == 0 or num_classes == 0:
            return []
        if num_wins == 1:
            return self._decode_single_window(
                scores_3d[0],
                duration_s,
                window_start_s=window_starts[0] if window_starts else 0.0,
                frame_step_s=min(window_dur_s, duration_s) / float(frames_per_win),
            )

        frame_dt = window_dur_s / float(frames_per_win)
        total_frames = max(1, int(math.ceil(duration_s / frame_dt)))
        powerset_map = _build_powerset_map(num_classes, self._raw_model)

        speech_sum = np.zeros(total_frames, dtype=np.float64)
        overlap_sum = np.zeros(total_frames, dtype=np.float64)
        conf_sum = np.zeros(total_frames, dtype=np.float64)
        change_votes = np.zeros(total_frames, dtype=np.float64)
        counts = np.zeros(total_frames, dtype=np.float64)

        for w_idx in range(num_wins):
            probs = _scores_to_probs(scores_3d[w_idx])
            w_start = window_starts[w_idx] if w_idx < len(window_starts) else w_idx * self.window_step_s
            prev_active: Optional[tuple[int, ...]] = None
            for f_idx in range(frames_per_win):
                t_center = w_start + (f_idx + 0.5) * frame_dt
                g_idx = int(t_center / frame_dt)
                if g_idx < 0 or g_idx >= total_frames:
                    continue
                p_silence = float(probs[f_idx, 0])
                p_speech = max(0.0, min(1.0, 1.0 - p_silence))
                p_overlap = sum(
                    float(probs[f_idx, c])
                    for c, spks in enumerate(powerset_map)
                    if len(spks) >= 2
                )
                cls_idx = int(np.argmax(probs[f_idx]))
                active = powerset_map[cls_idx]
                speech_sum[g_idx] += p_speech
                overlap_sum[g_idx] += p_overlap
                conf_sum[g_idx] += float(probs[f_idx, cls_idx])
                counts[g_idx] += 1.0
                if (
                    prev_active is not None
                    and active
                    and prev_active != active
                    and len(prev_active) == 1
                    and len(active) == 1
                ):
                    change_votes[g_idx] += 1.0
                if active:
                    prev_active = active

        valid = counts > 0.0
        p_speech_g = np.zeros(total_frames, dtype=np.float64)
        p_overlap_g = np.zeros(total_frames, dtype=np.float64)
        conf_g = np.zeros(total_frames, dtype=np.float64)
        p_speech_g[valid] = speech_sum[valid] / counts[valid]
        p_overlap_g[valid] = overlap_sum[valid] / counts[valid]
        conf_g[valid] = conf_sum[valid] / counts[valid]
        is_change = np.zeros(total_frames, dtype=bool)
        radius = max(1, int(round(0.10 / frame_dt)))
        change_density = np.zeros(total_frames, dtype=np.float64)
        for g in range(total_frames):
            if not valid[g]:
                continue
            lo = max(0, g - radius)
            hi = min(total_frames, g + radius + 1)
            change_density[g] = float(np.sum(change_votes[lo:hi])) / max(counts[g], 1.0)

        min_sep = max(1, int(round(self.min_segment_s / frame_dt)))
        above = np.flatnonzero(change_density >= 0.35)
        if above.size > 0:
            clusters: list[list[int]] = [[int(above[0])]]
            for idx in above[1:]:
                idx_int = int(idx)
                if idx_int - clusters[-1][-1] <= min_sep:
                    clusters[-1].append(idx_int)
                else:
                    clusters.append([idx_int])
            for cluster in clusters:
                best_g = max(cluster, key=lambda g_idx: (change_density[g_idx], -g_idx))
                is_change[best_g] = True

        raw: list[AudioSegment] = []
        speaker_turn_idx = 0
        active_mode: Optional[tuple[bool, int]] = None  # (is_overlap, turn_idx)
        run_start = 0
        run_confs: list[float] = []

        for g in range(total_frames):
            speaking = bool(p_speech_g[g] >= 0.5)
            ovl = bool(speaking and p_overlap_g[g] >= 0.5)
            if speaking and is_change[g] and active_mode is not None:
                speaker_turn_idx += 1
            state: Optional[tuple[bool, int]] = (ovl, speaker_turn_idx) if speaking else None
            if state != active_mode:
                if active_mode is not None and run_confs:
                    raw.append(
                        AudioSegment(
                            start=run_start * frame_dt,
                            end=min(duration_s, g * frame_dt),
                            is_overlap=active_mode[0],
                            speaker_label=f"turn{active_mode[1]}",
                            confidence=sum(run_confs) / float(len(run_confs)),
                        )
                    )
                if active_mode is None and state is not None and raw:
                    speaker_turn_idx += 1
                    state = (ovl, speaker_turn_idx)
                active_mode = state
                run_start = g
                run_confs = [float(conf_g[g])] if state is not None else []
            elif state is not None:
                run_confs.append(float(conf_g[g]))

        if active_mode is not None and run_confs:
            raw.append(
                AudioSegment(
                    start=run_start * frame_dt,
                    end=min(duration_s, total_frames * frame_dt),
                    is_overlap=active_mode[0],
                    speaker_label=f"turn{active_mode[1]}",
                    confidence=sum(run_confs) / float(len(run_confs)),
                )
            )

        return _merge_and_filter_segments(
            raw,
            min_gap_s=self.min_gap_s,
            min_segment_s=self.min_segment_s,
            duration_s=duration_s,
        )

    def _decode_output(self, output: Any, duration_s: float) -> list[AudioSegment]:
        frame_step_s: Optional[float] = None
        window_start_s = 0.0
        window_dur_s = self.window_duration_s
        window_starts: list[float] = []

        if isinstance(output, dict):
            frame_step_s = output.get("frame_step")
            window_start_s = float(output.get("window_start", 0.0))
            data = output.get("scores")
            if data is None:
                data = output.get("logits")
            if data is None:
                data = output.get("data")
        elif hasattr(output, "data"):
            data = output.data
            sw = getattr(output, "sliding_window", None)
            if sw is not None:
                window_start_s = float(getattr(sw, "start", 0.0))
                sw_step = getattr(sw, "step", None)
                sw_dur = getattr(sw, "duration", None)
                if sw_dur is not None:
                    window_dur_s = float(sw_dur)
                if sw_step is not None:
                    arr_tmp = np.asarray(data)
                    if arr_tmp.ndim == 3:
                        window_starts = [
                            window_start_s + i * float(sw_step) for i in range(arr_tmp.shape[0])
                        ]
                    else:
                        frame_step_s = float(sw_step)
        else:
            data = output

        if hasattr(data, "detach"):
            data = data.detach().cpu().numpy()
        arr = np.asarray(data, dtype=np.float64)

        if arr.ndim == 3:
            if arr.shape[0] == 1:
                return self._decode_single_window(
                    arr[0],
                    duration_s,
                    window_start_s=window_start_s,
                    frame_step_s=frame_step_s,
                )
            if not window_starts:
                window_starts = [i * self.window_step_s for i in range(arr.shape[0])]
            return self._decode_multi_window(
                arr,
                duration_s,
                window_starts=window_starts,
                window_dur_s=window_dur_s,
            )
        if arr.ndim == 2:
            return self._decode_single_window(
                arr,
                duration_s,
                window_start_s=window_start_s,
                frame_step_s=frame_step_s,
            )
        raise ValueError(f"Unsupported pyannote output shape: {arr.shape}")

    def segment(
        self,
        audio_16k: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
    ) -> list[AudioSegment]:
        arr = _prepare_16k_audio(audio_16k, sample_rate)
        if arr.size < 400:
            return []
        rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
        if not math.isfinite(rms) or rms < 1e-6:
            return []

        duration_s = arr.size / float(SAMPLE_RATE)
        runner = self._ensure_loaded()
        output = self._invoke_model(runner, arr, SAMPLE_RATE)
        return self._decode_output(output, duration_s)


class SileroChangePointSegmenter:
    """Offline/CPU fallback segmenter combining Silero VAD and speaker embedding change points."""

    name = "silero"

    def __init__(
        self,
        embedder: Optional[SpeakerEmbedder] = None,
        *,
        vad_fn: Optional[Callable[[np.ndarray], list[tuple[int, int]]]] = None,
        vad_threshold: float = 0.5,
        min_silence_duration_ms: int = 250,
        speech_pad_ms: int = 50,
        window_s: float = 1.5,
        hop_s: float = 0.25,
        change_threshold: float = 0.35,
        min_segment_s: float = 0.5,
    ) -> None:
        self.embedder = embedder
        self.vad_fn = vad_fn
        self.vad_threshold = float(vad_threshold)
        self.min_silence_duration_ms = int(min_silence_duration_ms)
        self.speech_pad_ms = int(speech_pad_ms)
        self.window_s = max(0.2, float(window_s))
        self.hop_s = max(0.05, float(hop_s))
        self.change_threshold = float(change_threshold)
        self.min_segment_s = max(0.05, float(min_segment_s))

    def _get_vad_regions(self, arr: np.ndarray) -> list[tuple[int, int]]:
        n_samples = int(arr.size)
        if self.vad_fn is not None:
            raw_regions = self.vad_fn(arr)
        else:
            raw_regions = extract_speech_segments(
                arr,
                sample_rate=SAMPLE_RATE,
                threshold=self.vad_threshold,
                min_silence_duration_ms=self.min_silence_duration_ms,
                speech_pad_ms=self.speech_pad_ms,
            )

        normalized: list[tuple[int, int]] = []
        for s_raw, e_raw in raw_regions:
            s = max(0, min(n_samples, int(s_raw)))
            e = max(0, min(n_samples, int(e_raw)))
            if e <= s:
                continue
            normalized.append((s, e))
        normalized.sort()

        cleaned: list[tuple[int, int]] = []
        for s, e in normalized:
            if cleaned and s <= cleaned[-1][1]:
                prev_s, prev_e = cleaned[-1]
                cleaned[-1] = (prev_s, max(prev_e, e))
            else:
                cleaned.append((s, e))
        return cleaned

    def _split_region_by_change_points(
        self,
        arr: np.ndarray,
        s_samp: int,
        e_samp: int,
    ) -> list[AudioSegment]:
        assert self.embedder is not None
        min_seg_samp = max(400, int(round(self.min_segment_s * SAMPLE_RATE)))
        half_win_samp = max(400, int(round(0.5 * self.window_s * SAMPLE_RATE)))
        hop_samp = max(160, int(round(self.hop_s * SAMPLE_RATE)))

        if (e_samp - s_samp) < 2 * min_seg_samp:
            return [
                AudioSegment(
                    start=s_samp / float(SAMPLE_RATE),
                    end=e_samp / float(SAMPLE_RATE),
                    confidence=1.0,
                )
            ]

        candidates: list[tuple[int, float]] = []
        for t in range(s_samp + min_seg_samp, e_samp - min_seg_samp + 1, hop_samp):
            left = arr[max(s_samp, t - half_win_samp) : t]
            right = arr[t : min(e_samp, t + half_win_samp)]
            if left.size < 400 or right.size < 400:
                continue
            left_rms = float(np.sqrt(np.mean(np.square(left, dtype=np.float64))))
            right_rms = float(np.sqrt(np.mean(np.square(right, dtype=np.float64))))
            if left_rms < 1e-6 or right_rms < 1e-6:
                continue
            emb_l = self.embedder.embed(left)
            emb_r = self.embedder.embed(right)
            sim = cosine_similarity(emb_l, emb_r)
            dist = max(0.0, min(2.0, 1.0 - sim))
            candidates.append((t, dist))

        if not candidates:
            return [
                AudioSegment(
                    start=s_samp / float(SAMPLE_RATE),
                    end=e_samp / float(SAMPLE_RATE),
                    confidence=1.0,
                )
            ]

        # Local-peak detection with plateau deduplication
        peaks: list[tuple[int, float]] = []
        n_cand = len(candidates)
        i = 0
        while i < n_cand:
            t_i, d_i = candidates[i]
            j = i
            while j + 1 < n_cand and abs(candidates[j + 1][1] - d_i) <= 1e-9:
                j += 1
            left_ok = i == 0 or d_i > candidates[i - 1][1] + 1e-9
            right_ok = j == n_cand - 1 or d_i > candidates[j + 1][1] + 1e-9
            if d_i >= self.change_threshold and left_ok and right_ok:
                mid_idx = (i + j) // 2
                peaks.append(candidates[mid_idx])
            i = j + 1

        # Greedy NMS enforcing minimum segment duration
        accepted_boundaries = [s_samp, e_samp]
        for t_peak, _dist in sorted(peaks, key=lambda item: item[1], reverse=True):
            if all(abs(t_peak - b) >= min_seg_samp for b in accepted_boundaries):
                accepted_boundaries.append(t_peak)

        accepted_boundaries.sort()
        segments: list[AudioSegment] = []
        for idx in range(len(accepted_boundaries) - 1):
            b0, b1 = accepted_boundaries[idx], accepted_boundaries[idx + 1]
            if b1 > b0:
                segments.append(
                    AudioSegment(
                        start=b0 / float(SAMPLE_RATE),
                        end=b1 / float(SAMPLE_RATE),
                        confidence=1.0,
                    )
                )
        return segments

    def segment(
        self,
        audio_16k: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
    ) -> list[AudioSegment]:
        arr = _prepare_16k_audio(audio_16k, sample_rate)
        if arr.size < 400:
            return []
        rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
        if not math.isfinite(rms) or rms < 1e-6:
            return []

        regions = self._get_vad_regions(arr)
        if not regions:
            return []

        if self.embedder is None:
            return [
                AudioSegment(
                    start=s / float(SAMPLE_RATE),
                    end=e / float(SAMPLE_RATE),
                    confidence=1.0,
                )
                for s, e in regions
            ]

        out: list[AudioSegment] = []
        for s_samp, e_samp in regions:
            out.extend(self._split_region_by_change_points(arr, s_samp, e_samp))
        out.sort(key=lambda seg: (seg.start, seg.end))
        return out


def create_segmenter(
    backend: str = "auto",
    embedder: Optional[SpeakerEmbedder] = None,
    *,
    hf_token: Optional[str] = None,
    require_gpu_for_pyannote: bool = True,
    vad_fn: Optional[Callable[[np.ndarray], list[tuple[int, int]]]] = None,
    **kwargs: Any,
) -> TurnSegmenter:
    """Create the configured Pass 2 ``TurnSegmenter`` with automatic Silero fallback."""
    if backend not in PACE_SEGMENTATION_BACKENDS:
        allowed = ", ".join(PACE_SEGMENTATION_BACKENDS)
        raise ValueError(
            f"Unsupported pace segmentation backend {backend!r}. Expected one of: {allowed}."
        )

    pyannote_keys = {
        "model_id",
        "device",
        "min_segment_s",
        "min_gap_s",
        "window_duration_s",
        "window_step_s",
        "model_loader",
    }
    silero_keys = {
        "vad_threshold",
        "min_silence_duration_ms",
        "speech_pad_ms",
        "window_s",
        "hop_s",
        "change_threshold",
        "min_segment_s",
    }
    pyannote_kwargs = {k: v for k, v in kwargs.items() if k in pyannote_keys}
    silero_kwargs = {k: v for k, v in kwargs.items() if k in silero_keys}
    has_model_loader = pyannote_kwargs.get("model_loader") is not None

    if backend == "silero":
        return SileroChangePointSegmenter(
            embedder=embedder,
            vad_fn=vad_fn,
            **silero_kwargs,
        )

    if backend == "pyannote":
        if not has_model_loader:
            ok, reason = PyannoteSegmenter.is_available(
                hf_token=hf_token,
                require_gpu=require_gpu_for_pyannote,
            )
            if not ok:
                raise RuntimeError(
                    f"Pyannote segmentation backend requested but unavailable: {reason}"
                )
        return PyannoteSegmenter(hf_token=hf_token, **pyannote_kwargs)

    # backend == "auto"
    if has_model_loader:
        return PyannoteSegmenter(hf_token=hf_token, **pyannote_kwargs)

    ok, reason = PyannoteSegmenter.is_available(
        hf_token=hf_token,
        require_gpu=require_gpu_for_pyannote,
    )
    if ok:
        return PyannoteSegmenter(hf_token=hf_token, **pyannote_kwargs)

    logger.info("Using SileroChangePointSegmenter fallback (%s)", reason)
    return SileroChangePointSegmenter(
        embedder=embedder,
        vad_fn=vad_fn,
        **silero_kwargs,
    )
