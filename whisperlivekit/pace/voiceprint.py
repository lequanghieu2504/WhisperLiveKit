"""Voiceprint extraction, enrollment quality control, and controlled EMA adaptation."""

from __future__ import annotations

import io
import math
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional, Protocol, Sequence, runtime_checkable

import numpy as np
import torch
import torchaudio

SAMPLE_RATE = 16000
DEFAULT_EMBEDDING_MODEL = "onnx-community/wespeaker-voxceleb-resnet34-LM"

MIN_ENROLL_SPEECH_SECONDS = 3.0
ENROLL_WINDOW_SECONDS = 3.0
ENROLL_HOP_SECONDS = 1.5
SIMILAR_PAIR_THRESHOLD = 0.72

MIN_RAW_RMS_DBFS = -45.0
WARN_LOW_RMS_DBFS = -38.0
MIN_SNR_DB = 5.0
WARN_LOW_SNR_DB = 10.0
WARN_CLIPPING_RATIO = 0.02

EMA_MIN_DURATION_S = 2.5
EMA_MIN_BEST_SCORE = 0.75
EMA_MIN_MARGIN = 0.15

MAX_ENROLL_EXEMPLARS = 12
MAX_SESSION_EXEMPLARS = 6

_VAD_LOCK = threading.Lock()
_CACHED_VAD_BACKEND: Optional[tuple[str, object]] = None


class EnrollmentError(ValueError):
    """Raised when enrollment audio fails mandatory speech, volume, or SNR checks."""


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return an L2-normalized 1D float32 vector (or zeros if norm is near zero)."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm < 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / norm).astype(np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute bounded cosine similarity ``[-1.0, 1.0]`` between two 1D embeddings."""
    a_1d = np.asarray(a, dtype=np.float32).reshape(-1)
    b_1d = np.asarray(b, dtype=np.float32).reshape(-1)
    if a_1d.shape != b_1d.shape or a_1d.size == 0:
        raise ValueError(f"Incompatible embedding shapes: {a_1d.shape} vs {b_1d.shape}")
    norm_a = float(np.linalg.norm(a_1d))
    norm_b = float(np.linalg.norm(b_1d))
    if norm_a < 1e-12 or norm_b < 1e-12:
        return 0.0
    sim = float(np.dot(a_1d, b_1d) / (norm_a * norm_b))
    return max(-1.0, min(1.0, sim))


def rms_normalize(audio: np.ndarray, target_dbfs: float = -20.0) -> np.ndarray:
    """Normalize a 1D waveform to ``target_dbfs`` without NaN/Inf on silence."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
    if not math.isfinite(rms) or rms < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    target_rms = 10.0 ** (target_dbfs / 20.0)
    scaled = arr * (target_rms / rms)
    return np.clip(scaled, -1.0, 1.0).astype(np.float32)


@runtime_checkable
class SpeakerEmbedder(Protocol):
    """Protocol implemented by real ONNX and deterministic fake speaker embedders."""

    dim: int

    def embed(self, audio_16k: np.ndarray) -> np.ndarray:
        """Compute an L2-normalized speaker embedding from 16kHz mono float32 audio."""
        ...


class WeSpeakerOnnxEmbedder:
    """WeSpeaker ResNet34-LM speaker embedder running on ONNX Runtime (CUDA/CPU)."""

    def __init__(
        self,
        model_id_or_path: str = DEFAULT_EMBEDDING_MODEL,
        device: str = "auto",
        providers: Optional[list[str]] = None,
        dim: int = 256,
    ) -> None:
        self.model_id_or_path = model_id_or_path
        self.device = device
        self.providers = providers
        self.dim = dim
        self._lock = threading.Lock()
        self._session = None
        self._input_name: Optional[str] = None
        self._output_name: Optional[str] = None
        self._expects_waveform: bool = False
        self.active_providers: list[str] = []
        self.ema_embed_ms: Optional[float] = None

    def _select_providers(self) -> list[str]:
        import onnxruntime as ort

        available = list(ort.get_available_providers())
        if self.providers is not None:
            requested = list(self.providers)
        elif self.device == "cpu":
            requested = ["CPUExecutionProvider"]
        elif self.device in ("auto", "cuda"):
            requested = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            raise ValueError(f"Unsupported device {self.device!r}; expected 'auto', 'cpu', or 'cuda'.")

        selected = [p for p in requested if p in available]
        if selected:
            return selected
        if "CPUExecutionProvider" in available:
            return ["CPUExecutionProvider"]
        return available[:1]

    def _resolve_onnx_path(self) -> str:
        candidate = Path(self.model_id_or_path)
        if candidate.is_file():
            return str(candidate)
        if candidate.is_dir():
            for rel in (
                "onnx/model.onnx",
                "model.onnx",
                "voxceleb_resnet293_LM.onnx",
                "voxceleb_resnet34_LM.onnx",
            ):
                p = candidate / rel
                if p.is_file():
                    return str(p)
            onnx_files = sorted(candidate.rglob("*.onnx"))
            if onnx_files:
                return str(onnx_files[0])
            raise FileNotFoundError(f"No .onnx model file found in directory {candidate}")

        from huggingface_hub import HfApi, hf_hub_download

        for filename in (
            "onnx/model.onnx",
            "voxceleb_resnet293_LM.onnx",
            "voxceleb_resnet34_LM.onnx",
            "model.onnx",
        ):
            try:
                return hf_hub_download(repo_id=self.model_id_or_path, filename=filename)
            except Exception:
                continue

        repo_files = HfApi().list_repo_files(repo_id=self.model_id_or_path)
        onnx_candidates = [f for f in repo_files if f.endswith(".onnx")]
        if not onnx_candidates:
            raise FileNotFoundError(f"No .onnx files found in HuggingFace repo {self.model_id_or_path!r}")
        preferred = sorted(
            onnx_candidates,
            key=lambda f: (0 if f.endswith("model.onnx") else 1, len(f), f),
        )[0]
        return hf_hub_download(repo_id=self.model_id_or_path, filename=preferred)

    def load(self) -> None:
        """Lazily create the ONNX Runtime session if not already loaded."""
        if self._session is not None:
            return
        with self._lock:
            if self._session is not None:
                return
            import onnxruntime as ort

            onnx_path = self._resolve_onnx_path()
            providers = self._select_providers()
            opts = ort.SessionOptions()
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = 2
            sess = ort.InferenceSession(onnx_path, providers=providers, sess_options=opts)

            inp = sess.get_inputs()[0]
            out = sess.get_outputs()[0]
            self._input_name = inp.name
            self._output_name = out.name
            self._expects_waveform = len(inp.shape) == 2
            if len(out.shape) >= 2 and isinstance(out.shape[-1], int) and out.shape[-1] > 0:
                self.dim = int(out.shape[-1])
            get_providers = getattr(sess, "get_providers", None)
            if callable(get_providers):
                try:
                    self.active_providers = list(get_providers())
                except Exception:
                    self.active_providers = list(providers)
            else:
                self.active_providers = list(providers)
            self._session = sess

    @staticmethod
    def extract_fbank(audio_16k: np.ndarray) -> np.ndarray:
        """Extract utterance-CMVN 80-dim Kaldi FBank features shaped ``(1, T, 80)``."""
        arr = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        if arr.size < 400:
            raise ValueError(f"Audio too short for Kaldi FBank ({arr.size} < 400 samples @ 16kHz).")
        normed = rms_normalize(arr, target_dbfs=-20.0)
        wav_t = torch.from_numpy((normed * 32768.0).astype(np.float32)).unsqueeze(0)
        feats = torchaudio.compliance.kaldi.fbank(
            wav_t,
            num_mel_bins=80,
            frame_length=25.0,
            frame_shift=10.0,
            dither=0.0,
            sample_frequency=float(SAMPLE_RATE),
            use_energy=False,
            window_type="hamming",
            snip_edges=True,
        )
        feats = feats - feats.mean(dim=0, keepdim=True)
        return feats.unsqueeze(0).numpy().astype(np.float32)

    def embed(self, audio_16k: np.ndarray) -> np.ndarray:
        """Compute an L2-normalized 256-dim embedding for 16kHz mono audio."""
        arr = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        if arr.size < 400:
            raise ValueError(f"Audio too short for speaker embedding ({arr.size} < 400 samples).")
        self.load()
        assert self._session is not None and self._input_name is not None and self._output_name is not None

        if self._expects_waveform:
            model_input = rms_normalize(arr, target_dbfs=-20.0)[None, :].astype(np.float32)
        else:
            model_input = self.extract_fbank(arr)

        t0 = time.perf_counter()
        outputs = self._session.run([self._output_name], {self._input_name: model_input})
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if self.ema_embed_ms is None:
            self.ema_embed_ms = elapsed_ms
        else:
            self.ema_embed_ms = 0.7 * self.ema_embed_ms + 0.3 * elapsed_ms
        emb = np.asarray(outputs[0], dtype=np.float32)
        if emb.ndim > 1:
            emb = emb[0]
        return l2_normalize(emb)


class FakeSpeakerEmbedder:
    """Deterministic offline spectral/harmonic embedder for unit and integration tests."""

    def __init__(self, dim: int = 256, seed: int = 42) -> None:
        self.dim = dim
        self.seed = seed
        rng = np.random.default_rng(seed)
        self._num_bins = 72  # ~31 Hz..2250 Hz (72 FFT bins at 512/16kHz)
        if dim >= self._num_bins:
            q, _ = np.linalg.qr(rng.standard_normal((dim, self._num_bins)))
            self._proj = q.T.astype(np.float32)
        else:
            q, _ = np.linalg.qr(rng.standard_normal((self._num_bins, dim)))
            self._proj = q.astype(np.float32)

    def embed(self, audio_16k: np.ndarray) -> np.ndarray:
        arr = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        if arr.size < 400:
            raise ValueError(f"Audio too short for FakeSpeakerEmbedder ({arr.size} < 400 samples).")

        normed = rms_normalize(arr, target_dbfs=-20.0)
        if float(np.sqrt(np.mean(np.square(normed, dtype=np.float64)))) < 1e-6:
            return np.zeros(self.dim, dtype=np.float32)

        win_len = 512
        hop_len = 256
        if normed.size < win_len:
            padded = np.pad(normed, (0, win_len - normed.size), mode="constant")
            frames = padded[None, :]
        else:
            starts = range(0, normed.size - win_len + 1, hop_len)
            frames = np.stack([normed[s : s + win_len] for s in starts], axis=0)

        hann = np.hanning(win_len).astype(np.float32)[None, :]
        spec = np.abs(np.fft.rfft(frames * hann, n=win_len))  # (F, 257)
        usable = spec[:, 1 : 1 + self._num_bins]
        log_spec = np.log1p(usable * 80.0).mean(axis=0)
        centered = log_spec - float(log_spec.mean())
        emb = centered @ self._proj
        return l2_normalize(emb)


def _get_silero_vad_backend() -> tuple[str, object]:
    global _CACHED_VAD_BACKEND
    if _CACHED_VAD_BACKEND is not None:
        return _CACHED_VAD_BACKEND
    with _VAD_LOCK:
        if _CACHED_VAD_BACKEND is not None:
            return _CACHED_VAD_BACKEND
        from whisperlivekit.silero_vad_iterator import is_onnx_available, load_jit_vad, load_onnx_session

        if is_onnx_available():
            _CACHED_VAD_BACKEND = ("onnx", load_onnx_session(force_onnx_cpu=True))
        else:
            _CACHED_VAD_BACKEND = ("jit", load_jit_vad())
        return _CACHED_VAD_BACKEND


def extract_speech_segments(
    audio_16k: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    threshold: float = 0.5,
    min_silence_duration_ms: int = 100,
    speech_pad_ms: int = 30,
) -> list[tuple[int, int]]:
    """Run bundled Silero VAD offline and return merged ``(start_sample, end_sample)`` intervals."""
    from whisperlivekit.silero_vad_iterator import FixedVADIterator, OnnxWrapper

    if sample_rate not in (8000, 16000):
        raise ValueError(f"Unsupported sample_rate {sample_rate}; expected 8000 or 16000.")

    arr = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    n_samples = int(arr.size)
    if n_samples == 0:
        return []
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)

    backend_kind, backend_obj = _get_silero_vad_backend()
    if backend_kind == "onnx":
        model = OnnxWrapper(backend_obj)
    else:
        model = backend_obj
        if hasattr(model, "reset_states"):
            model.reset_states()

    vad = FixedVADIterator(
        model,
        threshold=threshold,
        sampling_rate=sample_rate,
        min_silence_duration_ms=min_silence_duration_ms,
        speech_pad_ms=speech_pad_ms,
    )

    chunk_size = 512 if sample_rate == 16000 else 256
    pad_len = (-n_samples) % chunk_size
    padded = np.pad(arr, (0, pad_len), mode="constant") if pad_len else arr

    events: list[dict] = []
    if sample_rate == 16000:
        events = vad(padded, return_seconds=False)
    else:
        for i in range(0, len(padded), chunk_size):
            ev = super(FixedVADIterator, vad).__call__(padded[i : i + chunk_size], return_seconds=False)
            if ev is not None:
                events.append(ev)

    raw_segments: list[tuple[int, int]] = []
    open_start: Optional[int] = None
    for ev in events:
        if "start" in ev and open_start is None:
            open_start = int(ev["start"])
        elif "end" in ev and open_start is not None:
            raw_segments.append((open_start, int(ev["end"])))
            open_start = None

    if open_start is not None or vad.triggered:
        start_idx = 0 if open_start is None else open_start
        raw_segments.append((start_idx, n_samples))

    clamped: list[tuple[int, int]] = []
    for start_idx, end_idx in raw_segments:
        s = max(0, min(n_samples, start_idx))
        e = max(0, min(n_samples, end_idx))
        if e > s:
            if clamped and s <= clamped[-1][1]:
                clamped[-1] = (clamped[-1][0], max(clamped[-1][1], e))
            else:
                clamped.append((s, e))

    return clamped


def _resample_to_16k_mono(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1) if arr.shape[1] <= 8 else arr.mean(axis=0)
    arr = arr.reshape(-1)
    if arr.size == 0 or orig_sr == SAMPLE_RATE:
        return arr.astype(np.float32)
    from scipy.signal import resample_poly

    gcd = math.gcd(int(orig_sr), SAMPLE_RATE)
    up = SAMPLE_RATE // gcd
    down = int(orig_sr) // gcd
    return resample_poly(arr, up, down).astype(np.float32)


_CONTAINER_MAGIC_PREFIXES = (
    b"RIFF",
    b"fLaC",
    b"OggS",
    b"\x1a\x45\xdf\xa3",
    b"ID3",
)


def _has_container_magic(data: bytes) -> bool:
    return data.startswith(_CONTAINER_MAGIC_PREFIXES) or (
        len(data) >= 8 and data[4:8] == b"ftyp"
    )


def decode_audio_to_16k_mono(data: bytes, format_hint: Optional[str] = None) -> np.ndarray:
    """Decode WAV, FLAC, OGG, WebM/Opus, or raw s16le PCM bytes into 16kHz mono float32."""
    if not data:
        return np.zeros(0, dtype=np.float32)

    fmt = (format_hint or "").strip().lower().lstrip(".")
    if fmt in ("pcm", "s16le", "pcm_s16le", "raw"):
        usable = len(data) - (len(data) % 2)
        return np.frombuffer(data[:usable], dtype=np.int16).astype(np.float32) / 32768.0

    # Try soundfile for WAV/FLAC/OGG or explicit container hints
    if fmt in ("wav", "wave", "flac", "ogg", "") and (
        fmt != "" or data.startswith((b"RIFF", b"fLaC", b"OggS"))
    ):
        try:
            import soundfile as sf

            audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
            return _resample_to_16k_mono(audio, int(sr))
        except Exception as exc:
            if fmt in ("wav", "wave", "flac"):
                raise ValueError(f"Failed to decode {fmt} audio: {exc}") from exc

    # Try PyAV for WebM/Opus or general container formats
    try:
        import av

        with av.open(io.BytesIO(data), format=fmt or None) as container:
            resampler = av.audio.resampler.AudioResampler(
                format="fltp",
                layout="mono",
                rate=SAMPLE_RATE,
            )
            chunks: list[np.ndarray] = []
            for frame in container.decode(audio=0):
                for resampled in resampler.resample(frame):
                    chunks.append(resampled.to_ndarray().reshape(-1))
            for flushed in resampler.resample(None):
                chunks.append(flushed.to_ndarray().reshape(-1))
            if chunks:
                return np.concatenate(chunks).astype(np.float32)
    except Exception:
        pass

    # Subprocess ffmpeg fallback if available for exotic WebM/Opus streams
    if fmt in ("webm", "opus", "mp4", "m4a") or data.startswith(b"\x1a\x45\xdf\xa3"):
        try:
            suffix = f".{fmt}" if fmt else ".webm"
            with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
                tmp.write(data)
                tmp.flush()
                proc = subprocess.run(
                    [
                        "ffmpeg",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-i",
                        tmp.name,
                        "-ac",
                        "1",
                        "-ar",
                        str(SAMPLE_RATE),
                        "-f",
                        "s16le",
                        "pipe:1",
                    ],
                    capture_output=True,
                    check=True,
                    timeout=15,
                )
            return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
        except Exception as exc:
            raise ValueError(f"Failed to decode audio container ({fmt or 'auto'}).") from exc

    # Last-resort raw PCM s16le if no container header matched
    if fmt == "" and len(data) % 2 == 0 and not _has_container_magic(data):
        return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0

    raise ValueError(f"Unsupported or unreadable audio format: {format_hint!r}")


class EnrollmentResult:
    """Result of multi-window speaker enrollment and audio quality validation."""

    def __init__(
        self,
        *,
        student_id: str,
        centroid: np.ndarray,
        embeddings_count: int,
        speech_duration_s: float,
        raw_rms_dbfs: float,
        noise_floor_dbfs: Optional[float],
        snr_db: Optional[float],
        clipping_ratio: float,
        quality_warnings: list[str],
        similar_pairs: list[tuple[str, float]],
        exemplars: Optional[list[np.ndarray]] = None,
    ) -> None:
        self.student_id = student_id
        self.centroid = centroid
        self.embeddings_count = embeddings_count
        self.speech_duration_s = speech_duration_s
        self.raw_rms_dbfs = raw_rms_dbfs
        self.noise_floor_dbfs = noise_floor_dbfs
        self.snr_db = snr_db
        self.clipping_ratio = clipping_ratio
        self.quality_warnings = quality_warnings
        self.similar_pairs = similar_pairs
        self.exemplars = list(exemplars or [])


def enroll_student(
    student_id: str,
    audio_16k: np.ndarray,
    embedder: SpeakerEmbedder,
    existing_centroids: Optional[dict[str, np.ndarray]] = None,
    *,
    vad_fn: Optional[Callable[[np.ndarray], list[tuple[int, int]]]] = None,
    min_speech_s: float = MIN_ENROLL_SPEECH_SECONDS,
    similarity_threshold: float = SIMILAR_PAIR_THRESHOLD,
    window_s: float = ENROLL_WINDOW_SECONDS,
    hop_s: float = ENROLL_HOP_SECONDS,
) -> EnrollmentResult:
    """Enroll a student from 16kHz mono float32 audio with VAD QC and multi-window centroiding."""
    raw = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if raw.size == 0:
        raise EnrollmentError("Enrollment audio is empty.")
    if not np.all(np.isfinite(raw)):
        raw = np.nan_to_num(raw, nan=0.0, posinf=1.0, neginf=-1.0)

    clipping_ratio = float(np.mean(np.abs(raw) >= 0.99))

    raw_segments = vad_fn(raw) if vad_fn is not None else extract_speech_segments(raw, sample_rate=SAMPLE_RATE)
    clamped_segments: list[tuple[int, int]] = []
    for start_idx, end_idx in raw_segments:
        s = max(0, min(raw.size, int(start_idx)))
        e = max(0, min(raw.size, int(end_idx)))
        if e > s:
            clamped_segments.append((s, e))
    clamped_segments.sort(key=lambda seg: (seg[0], seg[1]))

    merged_segments: list[tuple[int, int]] = []
    for s, e in clamped_segments:
        if merged_segments and s <= merged_segments[-1][1]:
            merged_segments[-1] = (merged_segments[-1][0], max(merged_segments[-1][1], e))
        else:
            merged_segments.append((s, e))

    speech_mask = np.zeros(raw.size, dtype=bool)
    speech_chunks: list[np.ndarray] = []
    for s, e in merged_segments:
        speech_mask[s:e] = True
        speech_chunks.append(raw[s:e])

    speech_audio = np.concatenate(speech_chunks).astype(np.float32) if speech_chunks else np.zeros(0, dtype=np.float32)
    speech_duration_s = float(speech_audio.size / SAMPLE_RATE)

    eval_signal = speech_audio if speech_audio.size > 0 else raw
    speech_rms = float(np.sqrt(np.mean(np.square(eval_signal, dtype=np.float64))))
    raw_rms_dbfs = 20.0 * math.log10(max(speech_rms, 1e-12))

    noise_samples = raw[~speech_mask]
    noise_floor_dbfs: Optional[float] = None
    snr_db: Optional[float] = None
    if noise_samples.size >= int(0.2 * SAMPLE_RATE):
        noise_rms = float(np.sqrt(np.mean(np.square(noise_samples, dtype=np.float64))))
        noise_floor_dbfs = 20.0 * math.log10(max(noise_rms, 1e-12))
        snr_db = raw_rms_dbfs - noise_floor_dbfs

    if raw_rms_dbfs < MIN_RAW_RMS_DBFS:
        raise EnrollmentError(
            f"Enrollment audio is too quiet ({raw_rms_dbfs:.1f} dBFS < {MIN_RAW_RMS_DBFS:.1f} dBFS)."
        )
    if speech_duration_s < min_speech_s:
        raise EnrollmentError(
            f"Insufficient speech detected ({speech_duration_s:.2f}s < {min_speech_s:.2f}s required)."
        )
    if snr_db is not None and snr_db < MIN_SNR_DB:
        raise EnrollmentError(
            f"Enrollment audio SNR is too low ({snr_db:.1f} dB < {MIN_SNR_DB:.1f} dB)."
        )

    quality_warnings: list[str] = []
    if clipping_ratio > WARN_CLIPPING_RATIO:
        quality_warnings.append("clipping_detected")
    if raw_rms_dbfs < WARN_LOW_RMS_DBFS:
        quality_warnings.append("low_input_volume")
    if snr_db is not None and snr_db < WARN_LOW_SNR_DB:
        quality_warnings.append("elevated_background_noise")

    normed_speech = rms_normalize(speech_audio, target_dbfs=-20.0)
    win_samples = max(400, int(round(window_s * SAMPLE_RATE)))
    hop_samples = max(1, int(round(hop_s * SAMPLE_RATE)))

    windows: list[np.ndarray] = []
    if normed_speech.size < win_samples:
        windows.append(normed_speech)
    else:
        start = 0
        while start + win_samples <= normed_speech.size:
            windows.append(normed_speech[start : start + win_samples])
            start += hop_samples
        last_end = (start - hop_samples) + win_samples
        tail_uncovered = normed_speech.size - last_end
        if tail_uncovered >= min(hop_samples, win_samples // 4):
            windows.append(normed_speech[-win_samples:])

    embeddings = [l2_normalize(embedder.embed(win)) for win in windows]
    centroid = l2_normalize(np.mean(np.stack(embeddings, axis=0), axis=0))

    if len(embeddings) > MAX_ENROLL_EXEMPLARS:
        idxs = np.linspace(0, len(embeddings) - 1, MAX_ENROLL_EXEMPLARS, dtype=int)
        kept_exemplars = [embeddings[int(i)].copy() for i in idxs]
    else:
        kept_exemplars = [e.copy() for e in embeddings]

    similar_pairs: list[tuple[str, float]] = []
    if existing_centroids:
        for other_id, other_centroid in sorted(existing_centroids.items()):
            if other_id == student_id:
                continue
            sim = cosine_similarity(centroid, other_centroid)
            if sim > similarity_threshold:
                similar_pairs.append((other_id, sim))

    return EnrollmentResult(
        student_id=student_id,
        centroid=centroid,
        embeddings_count=len(embeddings),
        speech_duration_s=speech_duration_s,
        raw_rms_dbfs=raw_rms_dbfs,
        noise_floor_dbfs=noise_floor_dbfs,
        snr_db=snr_db,
        clipping_ratio=clipping_ratio,
        quality_warnings=quality_warnings,
        similar_pairs=similar_pairs,
        exemplars=kept_exemplars,
    )


def score_student_prototypes(
    embedding: np.ndarray,
    centroid: np.ndarray,
    exemplars: Sequence[np.ndarray] = (),
    *,
    centroid_weight: float = 0.65,
) -> float:
    """Score an embedding against a student's centroid and optional multi-prototype exemplars."""
    c_sim = cosine_similarity(embedding, centroid)
    if not exemplars:
        return c_sim
    ex_sims: list[float] = []
    for ex in exemplars:
        try:
            ex_sims.append(cosine_similarity(embedding, ex))
        except ValueError:
            continue
    if not ex_sims:
        return c_sim
    w = max(0.0, min(1.0, float(centroid_weight)))
    return float(w * c_sim + (1.0 - w) * max(ex_sims))


def maybe_adapt_ema(
    centroid: np.ndarray,
    new_emb: np.ndarray,
    duration_s: float,
    is_overlap: bool,
    best_score: float,
    second_best_score: Optional[float] = None,
    alpha: float = 0.1,
) -> Optional[np.ndarray]:
    """Perform controlled EMA voiceprint adaptation only when all 4 safety gates pass."""
    if not math.isfinite(alpha) or not 0.0 < alpha <= 1.0:
        raise ValueError(f"EMA alpha must be finite and in (0, 1], got {alpha}.")
    if (
        not math.isfinite(duration_s)
        or not math.isfinite(best_score)
        or (second_best_score is not None and not math.isfinite(second_best_score))
    ):
        return None
    centroid_arr = np.asarray(centroid, dtype=np.float32).reshape(-1)
    new_emb_arr = np.asarray(new_emb, dtype=np.float32).reshape(-1)
    if (
        centroid_arr.size == 0
        or centroid_arr.shape != new_emb_arr.shape
        or not np.all(np.isfinite(centroid_arr))
        or not np.all(np.isfinite(new_emb_arr))
    ):
        return None
    if duration_s < EMA_MIN_DURATION_S:
        return None
    if is_overlap:
        return None
    if best_score < EMA_MIN_BEST_SCORE:
        return None

    other = 0.0 if second_best_score is None else float(second_best_score)
    margin = float(best_score) - other
    if margin + 1e-9 < EMA_MIN_MARGIN:
        return None

    base = l2_normalize(centroid_arr)
    incoming = l2_normalize(new_emb_arr)
    updated = (1.0 - alpha) * base + alpha * incoming
    return l2_normalize(updated)


def analyze_mic_check(
    audio_16k: np.ndarray,
    *,
    vad_fn: Optional[Callable[[np.ndarray], list[tuple[int, int]]]] = None,
) -> dict[str, Any]:
    """Quick room/mic pre-flight diagnostics returning RMS, SNR, clipping, status, and advice."""
    raw = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if raw.size == 0:
        return {
            "status": "too_quiet",
            "speech_duration_s": 0.0,
            "raw_rms_dbfs": -120.0,
            "noise_floor_dbfs": None,
            "snr_db": None,
            "clipping_ratio": 0.0,
            "advice": "Chưa thu được tín hiệu micro — hãy kiểm tra quyền truy cập mic.",
        }
    if not np.all(np.isfinite(raw)):
        raw = np.nan_to_num(raw, nan=0.0, posinf=1.0, neginf=-1.0)

    clipping_ratio = float(np.mean(np.abs(raw) >= 0.99))
    raw_segments = vad_fn(raw) if vad_fn is not None else extract_speech_segments(raw, sample_rate=SAMPLE_RATE)
    clamped: list[tuple[int, int]] = []
    for s_raw, e_raw in raw_segments:
        s = max(0, min(raw.size, int(s_raw)))
        e = max(0, min(raw.size, int(e_raw)))
        if e > s:
            clamped.append((s, e))
    clamped.sort()
    merged: list[tuple[int, int]] = []
    for s, e in clamped:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    speech_mask = np.zeros(raw.size, dtype=bool)
    speech_chunks: list[np.ndarray] = []
    for s, e in merged:
        speech_mask[s:e] = True
        speech_chunks.append(raw[s:e])

    speech_audio = np.concatenate(speech_chunks).astype(np.float32) if speech_chunks else np.zeros(0, dtype=np.float32)
    speech_duration_s = float(speech_audio.size / SAMPLE_RATE)

    eval_sig = speech_audio if speech_audio.size > 0 else raw
    speech_rms = float(np.sqrt(np.mean(np.square(eval_sig, dtype=np.float64))))
    raw_rms_dbfs = 20.0 * math.log10(max(speech_rms, 1e-12))

    noise_samples = raw[~speech_mask]
    noise_floor_dbfs: Optional[float] = None
    snr_db: Optional[float] = None
    if noise_samples.size >= int(0.15 * SAMPLE_RATE):
        noise_rms = float(np.sqrt(np.mean(np.square(noise_samples, dtype=np.float64))))
        noise_floor_dbfs = 20.0 * math.log10(max(noise_rms, 1e-12))
        snr_db = raw_rms_dbfs - noise_floor_dbfs

    if raw_rms_dbfs < MIN_RAW_RMS_DBFS:
        status = "too_quiet"
        advice = "Mic quá nhỏ — ngồi gần micro hơn hoặc tăng âm lượng đầu vào."
    elif clipping_ratio > WARN_CLIPPING_RATIO:
        status = "clipping"
        advice = "Âm thanh bị vỡ tiếng — lùi xa mic một chút hoặc giảm gain micro."
    elif snr_db is not None and snr_db < WARN_LOW_SNR_DB:
        status = "noisy"
        advice = (
            "Phòng rất ồn (SNR < 5 dB) — khó tách giọng chính xác, nên giảm tiếng ồn nền."
            if snr_db < MIN_SNR_DB
            else "Có tiếng ồn nền — nên bật camera để AV Fusion lọc nhiễu tốt hơn."
        )
    else:
        status = "good"
        advice = "Tín hiệu phòng & micro đạt chuẩn — sẵn sàng thu giọng mẫu và bảo vệ!"

    return {
        "status": status,
        "speech_duration_s": round(speech_duration_s, 2),
        "raw_rms_dbfs": round(raw_rms_dbfs, 1),
        "noise_floor_dbfs": round(noise_floor_dbfs, 1) if noise_floor_dbfs is not None else None,
        "snr_db": round(snr_db, 1) if snr_db is not None else None,
        "clipping_ratio": round(clipping_ratio, 4),
        "advice": advice,
    }
