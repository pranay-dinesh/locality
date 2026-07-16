from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from locality.cli import app
from locality.pause_resume_lab import (
    PAUSE_RESUME_REPORT_JSON,
    PAUSE_RESUME_REPORT_MD,
    PAUSE_RESUME_RESULTS_TSV,
    run_pause_resume_lab,
)


def test_pause_resume_lab_falsifies_compressed_pause_assumption(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    fixture_dir = repo_root / "data" / "agent_trace_examples" / "pause_resume_lab"
    out_dir = tmp_path / "pause-resume-report"

    report = run_pause_resume_lab(trace_path=fixture_dir, out_dir=out_dir)

    assert report.request_count == 9
    assert report.routed_request_count == 9
    assert len(report.resume_events) == 1
    assert report.resume_events[0].request_id == "pause-0008"
    assert report.resume_events[0].cacheable_prefix_tokens == 1800
    assert report.recommendation["status"] == "resume-aware-candidate"

    real = report.results["real-pauses"]
    compressed = report.results["compressed-pauses"]
    lease_real = real["agent-locality-lease"]
    lease_compressed = compressed["agent-locality-lease"]
    resume_real = real["resume-aware-locality-lease"]

    assert lease_real.estimated_resume_warm_prefix_tokens == 0
    assert lease_real.estimated_resume_cold_prefix_recompute_tokens == 1800
    assert lease_compressed.estimated_resume_warm_prefix_tokens == 1800
    assert lease_compressed.estimated_resume_cold_prefix_recompute_tokens == 0
    assert resume_real.resume_aware_route_count == 1
    assert resume_real.estimated_resume_warm_prefix_tokens == 1800
    assert resume_real.estimated_resume_cold_prefix_recompute_tokens == 0

    summary = json.loads((out_dir / PAUSE_RESUME_REPORT_JSON).read_text(encoding="utf-8"))
    assert summary["schema"] == "locality-pause-resume-lab-v1"
    assert summary["recommendation"]["observed"] == {
        "lease_compressed_resume_warm_prefix_tokens": 1800,
        "lease_real_resume_warm_prefix_tokens": 0,
        "resume_aware_real_resume_cold_prefix_recompute_tokens": 0,
        "resume_aware_real_resume_warm_prefix_tokens": 1800,
        "resume_request_count": 1,
    }
    assert summary["privacy"]["stored_prompt_text"] is False
    assert (out_dir / PAUSE_RESUME_REPORT_MD).exists()
    assert (out_dir / PAUSE_RESUME_RESULTS_TSV).exists()


def test_pause_resume_lab_cli_writes_reports(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    fixture_dir = repo_root / "data" / "agent_trace_examples" / "pause_resume_lab"
    out_dir = tmp_path / "cli-pause-resume-report"

    result = CliRunner().invoke(
        app,
        [
            "pause-resume-lab",
            "--trace",
            str(fixture_dir),
            "--out",
            str(out_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Pause/Resume Evidence Lab" in result.output
    assert "Status: resume-aware-candidate" in result.output
    assert (out_dir / PAUSE_RESUME_REPORT_JSON).exists()
    assert (out_dir / PAUSE_RESUME_REPORT_MD).exists()
    assert (out_dir / PAUSE_RESUME_RESULTS_TSV).exists()
