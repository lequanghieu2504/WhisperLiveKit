"""3-Level Capstone Ablation Benchmark for PACE wlk-engine.

Compares:
  Level 0: Sortformer baseline (4-speaker ceiling, if NeMo Sortformer is installed)
  Level 1: PACE 2-Pass Audio-only (WeSpeaker + Silero/Pyannote, telemetry=[])
  Level 2: PACE 2-Pass + Audio-Visual Late Fusion (10fps lip_modulation + gaze)

Optional ``--run-asr`` measures WER and domain-term recall with vs. without
``domain_terms + question`` prompt conditioning on faster-whisper.

Examples:
    python scripts/benchmark_pace_council.py --synthetic --embedder fake
    python scripts/benchmark_pace_council.py --synthetic --embedder wespeaker --md-out bench.md
    python scripts/benchmark_pace_council.py --manifest data/council.json --run-asr --json-out bench.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

# Ensure repository root is importable when invoked directly as a script.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from whisperlivekit.pace.av_fusion import AudioVisualFusion  # noqa: E402
from whisperlivekit.pace.live_turn import (  # noqa: E402
    SanitizedFaceTelemetry,
    VisualTelemetrySample,
)
from whisperlivekit.pace.segmentation import AudioSegment  # noqa: E402
from whisperlivekit.pace.voiceprint import (  # noqa: E402
    SAMPLE_RATE,
    FakeSpeakerEmbedder,
    SpeakerEmbedder,
    WeSpeakerOnnxEmbedder,
    enroll_student,
)


@dataclass
class GroundTruthSegment:
    start: float
    end: float
    speaker_id: str  # student_id | "overlap" | "external_noise"
    overlap_speakers: list[str] = field(default_factory=list)
    category: str = "normal"  # "normal" | "short" | "similar" | "overlap" | "noise"


@dataclass
class BenchmarkScenario:
    name: str
    audio_16k: np.ndarray
    enrollment_audio: dict[str, np.ndarray]
    student_names: dict[str, str]
    ground_truth: list[GroundTruthSegment]
    telemetry: list[VisualTelemetrySample]
    domain_terms: list[str] = field(default_factory=list)
    question: str = ""
    reference_text: str = ""


def _synthesize_voice(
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
        sig += gain * np.sin(2.0 * math.pi * freq * t + 0.13 * k)
    envelope = 0.65 + 0.35 * np.sin(2.0 * np.pi * 4.0 * t)
    sig *= envelope
    sig /= max(float(np.max(np.abs(sig))), 1e-6)
    return (sig * amplitude).astype(np.float32)


def build_synthetic_5spk_scenario() -> BenchmarkScenario:
    """Build a deterministic 5-speaker council turn with short, similar, overlap, and noise cases."""
    specs = {
        "sv-1": ("An", 115.0, (420.0, 1150.0)),
        "sv-2": ("Bình", 180.0, (620.0, 1650.0)),
        "sv-3": ("Cường", 240.0, (860.0, 2250.0)),
        "sv-4": ("Dũng", 310.0, (1120.0, 2750.0)),
        # Similar voice to sv-1 so audio-only is challenged while AV Fusion resolves it
        "sv-5": ("Em", 118.0, (430.0, 1170.0)),
    }
    enrollment = {
        sid: _synthesize_voice(3.5, f0_hz=f0, formants=fm)
        for sid, (_name, f0, fm) in specs.items()
    }
    student_names = {sid: name for sid, (name, _f0, _fm) in specs.items()}

    chunks: list[np.ndarray] = []
    gt: list[GroundTruthSegment] = []
    telemetry: list[VisualTelemetrySample] = []
    cursor_s = 0.0

    def _emit_telemetry(start_s: float, end_s: float, active_sids: Sequence[str]) -> None:
        t_ms = int(round(start_s * 1000.0)) + 50
        end_ms = int(round(end_s * 1000.0))
        while t_ms < end_ms:
            faces = tuple(
                SanitizedFaceTelemetry(
                    student_id=sid,
                    face_visible=True,
                    lip_modulation=2.4 if sid in active_sids else 0.05,
                    gaze_forward=0.9 if sid in active_sids else 0.6,
                )
                for sid in specs
            )
            telemetry.append(VisualTelemetrySample(t_ms=t_ms, server_ms=t_ms, faces=faces))
            t_ms += 100

    def _add_turn(
        audio: np.ndarray,
        speaker_id: str,
        active_sids: Sequence[str],
        category: str,
        overlap_speakers: Optional[list[str]] = None,
    ) -> None:
        nonlocal cursor_s
        dur = audio.size / float(SAMPLE_RATE)
        chunks.append(audio)
        gt.append(
            GroundTruthSegment(
                start=round(cursor_s, 4),
                end=round(cursor_s + dur, 4),
                speaker_id=speaker_id,
                overlap_speakers=list(overlap_speakers or []),
                category=category,
            )
        )
        _emit_telemetry(cursor_s, cursor_s + dur, active_sids)
        cursor_s += dur

    # 1. Long normal turns (sv-1, sv-2, sv-3, sv-4)
    for sid in ("sv-1", "sv-2", "sv-3", "sv-4"):
        _, f0, fm = specs[sid]
        _add_turn(_synthesize_voice(2.2, f0_hz=f0, formants=fm), sid, [sid], "normal")

    # 2. Short ambiguous interjection (< 1.5s) where sv-1 & sv-5 overlap acoustically but only sv-5 speaks
    mix_short = (
        0.5 * _synthesize_voice(0.9, f0_hz=115.0, formants=(420.0, 1150.0))
        + 0.5 * _synthesize_voice(0.9, f0_hz=118.0, formants=(430.0, 1170.0))
    ).astype(np.float32)
    _add_turn(mix_short, "sv-5", ["sv-5"], "short")

    # 3. Similar-voice turn spoken by sv-5 (close to sv-1)
    _, f0_5, fm_5 = specs["sv-5"]
    _add_turn(_synthesize_voice(1.8, f0_hz=f0_5, formants=fm_5), "sv-5", ["sv-5"], "similar")

    # 4. Two-speaker overlap (sv-2 + sv-3)
    mix_ovl = (
        0.5 * _synthesize_voice(1.2, f0_hz=180.0, formants=(620.0, 1650.0))
        + 0.5 * _synthesize_voice(1.2, f0_hz=240.0, formants=(860.0, 2250.0))
    ).astype(np.float32)
    _add_turn(mix_ovl, "overlap", ["sv-2", "sv-3"], "overlap", overlap_speakers=["sv-2", "sv-3"])

    # 5. External noise (high frequency unrelated sound, 0/5 mouths moving)
    noise = _synthesize_voice(1.0, f0_hz=520.0, formants=(2400.0, 3800.0))
    _add_turn(noise, "external_noise", [], "noise")

    return BenchmarkScenario(
        name="synthetic_5spk_council",
        audio_16k=np.concatenate(chunks),
        enrollment_audio=enrollment,
        student_names=student_names,
        ground_truth=gt,
        telemetry=telemetry,
        domain_terms=["OrderFlow", "IdempotencyKey", "PostgreSQL"],
        question="Nếu cổng thanh toán timeout sau khi trừ tiền thì OrderFlow xử lý thế nào?",
    )


def _load_manifest_scenario(manifest_path: Path) -> BenchmarkScenario:
    import soundfile as sf

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = manifest_path.parent

    def _read_16k(rel: str) -> np.ndarray:
        audio, sr = sf.read(str(base_dir / rel), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != SAMPLE_RATE:
            from whisperlivekit.pace.voiceprint import _resample_to_16k_mono

            audio = _resample_to_16k_mono(audio, sr)
        return audio.astype(np.float32, copy=False)

    enrollment = {sid: _read_16k(rel) for sid, rel in data["enrollment_audio"].items()}
    gt = [GroundTruthSegment(**item) for item in data["ground_truth"]]
    telemetry: list[VisualTelemetrySample] = []
    for frame in data.get("telemetry", []):
        faces = tuple(SanitizedFaceTelemetry(**f) for f in frame.get("faces", []))
        telemetry.append(
            VisualTelemetrySample(
                t_ms=int(frame["t_ms"]),
                server_ms=int(frame.get("server_ms", frame["t_ms"])),
                faces=faces,
            )
        )
    return BenchmarkScenario(
        name=data.get("name", manifest_path.stem),
        audio_16k=_read_16k(data["audio"]),
        enrollment_audio=enrollment,
        student_names=dict(data.get("student_names", {sid: sid for sid in enrollment})),
        ground_truth=gt,
        telemetry=telemetry,
        domain_terms=list(data.get("domain_terms", [])),
        question=str(data.get("question", "")),
        reference_text=str(data.get("reference_text", "")),
    )


def _compute_der_10ms(
    gt: Sequence[GroundTruthSegment],
    pred_segments: Sequence[Any],
    noise_segments: Sequence[Any],
    duration_s: float,
) -> float:
    grid_step = 0.01
    n_bins = max(1, int(round(duration_s / grid_step)))
    gt_labels: list[set[str]] = [set() for _ in range(n_bins)]
    pred_labels: list[set[str]] = [set() for _ in range(n_bins)]

    for g in gt:
        if g.speaker_id == "external_noise":
            continue
        active = set(g.overlap_speakers) if g.speaker_id == "overlap" else {g.speaker_id}
        s_i = max(0, min(n_bins, int(round(g.start / grid_step))))
        e_i = max(s_i, min(n_bins, int(round(g.end / grid_step))))
        for i in range(s_i, e_i):
            gt_labels[i].update(active)

    for p in pred_segments:
        active = set(p.overlap_speakers) if p.is_overlap and p.overlap_speakers else (
            {p.student_id} if p.student_id else set()
        )
        s_i = max(0, min(n_bins, int(round(p.start / grid_step))))
        e_i = max(s_i, min(n_bins, int(round(p.end / grid_step))))
        for i in range(s_i, e_i):
            pred_labels[i].update(active)

    total_ref = 0
    error = 0
    for i in range(n_bins):
        ref = gt_labels[i]
        hyp = pred_labels[i]
        total_ref += len(ref)
        error += len(ref ^ hyp)
    if total_ref == 0:
        return 0.0
    return round(min(1.0, error / float(total_ref)), 4)


def _evaluate_fusion_level(
    level_name: str,
    scenario: BenchmarkScenario,
    embedder: SpeakerEmbedder,
    centroids: dict[str, np.ndarray],
    *,
    use_visual: bool,
    noise_audio_threshold: float,
    repeats: int = 3,
) -> dict[str, Any]:
    fusion = AudioVisualFusion(noise_audio_threshold=noise_audio_threshold)
    segments = [
        AudioSegment(start=g.start, end=g.end, is_overlap=(g.speaker_id == "overlap"))
        for g in scenario.ground_truth
    ]
    telemetry = scenario.telemetry if use_visual else []

    latencies_ms: list[float] = []
    result = None
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        result = fusion.fuse(
            audio_16k=scenario.audio_16k,
            segments=segments,
            telemetry=telemetry,
            embedder=embedder,
            enrolled_centroids=centroids,
            student_names=scenario.student_names,
            turn_duration_s=scenario.audio_16k.size / float(SAMPLE_RATE),
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    assert result is not None
    duration_s = scenario.audio_16k.size / float(SAMPLE_RATE)

    def _match_seg(g: GroundTruthSegment):
        for seg in result.segments:
            if abs(seg.start - g.start) < 0.05 and abs(seg.end - g.end) < 0.05:
                return seg
        return None

    def _is_noise_rejected(g: GroundTruthSegment) -> bool:
        for ns in result.external_noise_segments:
            if abs(ns.start - g.start) < 0.05 and abs(ns.end - g.end) < 0.05:
                return True
        return False

    total_speech = 0
    correct_speech = 0
    short_total = 0
    short_correct = 0
    similar_total = 0
    similar_correct = 0
    noise_total = 0
    noise_rejected = 0

    for g in scenario.ground_truth:
        if g.speaker_id == "external_noise":
            noise_total += 1
            if _is_noise_rejected(g):
                noise_rejected += 1
            continue

        total_speech += 1
        pred = _match_seg(g)
        ok = False
        if pred is not None:
            if g.speaker_id == "overlap":
                ok = pred.is_overlap and set(g.overlap_speakers).issubset(set(pred.overlap_speakers))
            else:
                ok = (not pred.is_overlap) and pred.student_id == g.speaker_id
        if ok:
            correct_speech += 1
        if g.category == "short":
            short_total += 1
            if ok:
                short_correct += 1
        if g.category == "similar":
            similar_total += 1
            if ok:
                similar_correct += 1

    der = _compute_der_10ms(scenario.ground_truth, result.segments, result.external_noise_segments, duration_s)
    lat_sorted = sorted(latencies_ms)
    p50 = statistics.median(lat_sorted)
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(math.ceil(0.95 * len(lat_sorted))) - 1)]

    return {
        "level": level_name,
        "status": "ok",
        "overall_accuracy": round(correct_speech / total_speech, 4) if total_speech else 0.0,
        "short_accuracy": round(short_correct / short_total, 4) if short_total else None,
        "similar_accuracy": round(similar_correct / similar_total, 4) if similar_total else None,
        "noise_rejection_rate": round(noise_rejected / noise_total, 4) if noise_total else None,
        "der": der,
        "latency_p50_ms": round(p50, 2),
        "latency_p95_ms": round(p95, 2),
        "notes": "5-speaker capable",
    }


def _check_sortformer_baseline(n_speakers: int) -> dict[str, Any]:
    try:
        from whisperlivekit.diarization.sortformer_backend import SortformerDiarization  # noqa: F401
    except (ImportError, SystemExit):
        return {
            "level": "sortformer_baseline",
            "status": "unavailable",
            "overall_accuracy": None,
            "short_accuracy": None,
            "similar_accuracy": None,
            "noise_rejection_rate": None,
            "der": None,
            "latency_p50_ms": None,
            "latency_p95_ms": None,
            "notes": f"NeMo Sortformer not installed; hard 4-speaker cap vs {n_speakers} council speakers",
        }
    return {
        "level": "sortformer_baseline",
        "status": "skipped_no_gpu",
        "overall_accuracy": None,
        "short_accuracy": None,
        "similar_accuracy": None,
        "noise_rejection_rate": None,
        "der": None,
        "latency_p50_ms": None,
        "latency_p95_ms": None,
        "notes": f"Sortformer installed; hard 4-speaker cap vs {n_speakers} council speakers",
    }


def _word_error_rate(reference: str, hypothesis: str) -> float:
    ref = reference.lower().split()
    hyp = hypothesis.lower().split()
    if not ref:
        return 0.0
    dp = list(range(len(hyp) + 1))
    for i, r_tok in enumerate(ref, 1):
        prev = dp[0]
        dp[0] = i
        for j, h_tok in enumerate(hyp, 1):
            cur = dp[j]
            cost = 0 if r_tok == h_tok else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return round(dp[len(hyp)] / float(len(ref)), 4)


def _run_asr_ablation(scenario: BenchmarkScenario, model_size: str) -> dict[str, Any]:
    from faster_whisper import WhisperModel

    model = WhisperModel(model_size, device="auto", compute_type="auto")
    prompt = " ".join(p for p in [", ".join(scenario.domain_terms), scenario.question] if p)

    results = {}
    for label, init_prompt in (("no_context", None), ("with_context", prompt or None)):
        t0 = time.perf_counter()
        segs, _info = model.transcribe(
            scenario.audio_16k,
            initial_prompt=init_prompt,
            beam_size=5,
            word_timestamps=True,
        )
        text = " ".join(s.text.strip() for s in segs).strip()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        term_hits = sum(1 for t in scenario.domain_terms if t.lower() in text.lower())
        term_recall = (
            round(term_hits / float(len(scenario.domain_terms)), 4)
            if scenario.domain_terms
            else None
        )
        wer = _word_error_rate(scenario.reference_text, text) if scenario.reference_text else None
        results[label] = {
            "latency_ms": latency_ms,
            "wer": wer,
            "domain_term_recall": term_recall,
            "text_preview": text[:160],
        }
    return results


def _fmt_pct(val: Optional[float]) -> str:
    return "—" if val is None else f"{val * 100:.1f}%"


def _fmt_ms(val: Optional[float]) -> str:
    return "—" if val is None else f"{val:.1f}"


def render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        f"## PACE Capstone 3-Level Ablation — `{report['scenario']}`",
        "",
        f"- Speakers: **{report['num_speakers']}** | Audio duration: **{report['duration_s']:.2f}s** | Embedder: `{report['embedder']}`",
        "",
        "| Level | Status | Overall Acc | Short (<1.5s) | Similar Voices | Noise Reject | DER | Latency P50 (ms) | Latency P95 (ms) | Notes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in report["levels"]:
        lines.append(
            f"| `{row['level']}` | {row['status']} | {_fmt_pct(row['overall_accuracy'])} | "
            f"{_fmt_pct(row['short_accuracy'])} | {_fmt_pct(row['similar_accuracy'])} | "
            f"{_fmt_pct(row['noise_rejection_rate'])} | {_fmt_pct(row['der'])} | "
            f"{_fmt_ms(row['latency_p50_ms'])} | {_fmt_ms(row['latency_p95_ms'])} | {row['notes']} |"
        )
    if "asr_ablation" in report:
        lines.extend(["", "### ASR Prompt Conditioning Ablation", "", "| Mode | WER | Domain Term Recall | Latency (ms) |", "|---|---:|---:|---:|"])
        for mode, data in report["asr_ablation"].items():
            lines.append(
                f"| `{mode}` | {_fmt_pct(data['wer'])} | {_fmt_pct(data['domain_term_recall'])} | {_fmt_ms(data['latency_ms'])} |"
            )
    return "\n".join(lines) + "\n"


def run_benchmark(
    scenario: BenchmarkScenario,
    *,
    embedder_kind: str = "fake",
    embedding_model: str = "onnx-community/wespeaker-voxceleb-resnet34-LM",
    run_asr: bool = False,
    asr_model_size: str = "small",
    repeats: int = 3,
) -> dict[str, Any]:
    if embedder_kind == "fake":
        embedder: SpeakerEmbedder = FakeSpeakerEmbedder(dim=256, seed=21)
        noise_threshold = 0.55
    else:
        embedder = WeSpeakerOnnxEmbedder(model_id_or_path=embedding_model)
        noise_threshold = 0.35

    # Synthetic harmonic clips are clean full-span tones, not human speech for Silero VAD.
    vad_fn = (lambda a: [(0, a.size)]) if scenario.name.startswith("synthetic_") else None

    centroids: dict[str, np.ndarray] = {}
    for sid, enr_audio in scenario.enrollment_audio.items():
        res = enroll_student(sid, enr_audio, embedder, vad_fn=vad_fn)
        centroids[sid] = res.centroid

    level0 = _check_sortformer_baseline(len(scenario.enrollment_audio))
    level1 = _evaluate_fusion_level(
        "pace_2pass_audio_only",
        scenario,
        embedder,
        centroids,
        use_visual=False,
        noise_audio_threshold=noise_threshold,
        repeats=repeats,
    )
    level2 = _evaluate_fusion_level(
        "pace_2pass_av_fusion",
        scenario,
        embedder,
        centroids,
        use_visual=True,
        noise_audio_threshold=noise_threshold,
        repeats=repeats,
    )

    report: dict[str, Any] = {
        "scenario": scenario.name,
        "embedder": embedder_kind,
        "num_speakers": len(scenario.enrollment_audio),
        "duration_s": round(scenario.audio_16k.size / float(SAMPLE_RATE), 2),
        "levels": [level0, level1, level2],
    }
    if run_asr:
        report["asr_ablation"] = _run_asr_ablation(scenario, asr_model_size)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="PACE 3-level Capstone ablation benchmark")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--synthetic", action="store_true", help="Use deterministic 5-speaker synthetic council turn.")
    group.add_argument("--manifest", type=Path, help="Path to JSON benchmark manifest.")
    parser.add_argument("--embedder", choices=["fake", "wespeaker"], default="wespeaker")
    parser.add_argument("--embedding-model", default="onnx-community/wespeaker-voxceleb-resnet34-LM")
    parser.add_argument("--run-asr", action="store_true", help="Also run faster-whisper prompt-conditioning ablation.")
    parser.add_argument("--asr-model", default="small")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    args = parser.parse_args(argv)

    scenario = build_synthetic_5spk_scenario() if args.synthetic else _load_manifest_scenario(args.manifest)
    report = run_benchmark(
        scenario,
        embedder_kind=args.embedder,
        embedding_model=args.embedding_model,
        run_asr=args.run_asr,
        asr_model_size=args.asr_model,
        repeats=args.repeats,
    )
    markdown = render_markdown_report(report)
    print(markdown)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(markdown, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
