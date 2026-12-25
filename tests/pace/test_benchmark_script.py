"""Offline tests for the 3-level Capstone ablation benchmark harness."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def test_benchmark_pace_council_synthetic_fake(tmp_path: Path):
    json_out = tmp_path / "bench.json"
    md_out = tmp_path / "bench.md"
    script = Path(__file__).resolve().parent.parent.parent / "scripts" / "benchmark_pace_council.py"

    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--synthetic",
            "--embedder",
            "fake",
            "--repeats",
            "2",
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "PACE Capstone 3-Level Ablation" in proc.stdout
    assert json_out.exists()
    assert md_out.exists()

    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["num_speakers"] == 5
    levels = {row["level"]: row for row in report["levels"]}
    assert "sortformer_baseline" in levels
    assert "pace_2pass_audio_only" in levels
    assert "pace_2pass_av_fusion" in levels

    audio_only = levels["pace_2pass_audio_only"]
    av_fusion = levels["pace_2pass_av_fusion"]

    assert av_fusion["overall_accuracy"] >= audio_only["overall_accuracy"]
    assert av_fusion["noise_rejection_rate"] == 1.0
    assert (audio_only["noise_rejection_rate"] or 0.0) < 1.0
    assert av_fusion["der"] <= audio_only["der"]
    assert av_fusion["latency_p50_ms"] >= 0.0
    assert av_fusion["latency_p95_ms"] >= av_fusion["latency_p50_ms"]
