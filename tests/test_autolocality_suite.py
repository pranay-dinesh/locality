from __future__ import annotations

import csv
import json
from pathlib import Path

from typer.testing import CliRunner

from locality.autolocality_suite import run_autolocality_suite
from locality.cli import app


def test_autolocality_suite_writes_results_and_failure_modes(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    suite_dir = repo_root / "data" / "agent_trace_examples" / "policy_discovery_suite"
    out_dir = tmp_path / "autolocality-suite"

    report = run_autolocality_suite(
        trace_dir=suite_dir,
        out_dir=out_dir,
        lease_ms_candidates=(0, 50, 100, 250, 400, 500, 1000),
        min_prefix_tokens_candidates=(0, 512, 1200, 1600, 2000),
    )

    winners = {
        scenario.name: scenario.best_policy["policy"]["policy_name"]
        for scenario in report.scenarios
    }
    assert winners == {
        "lease_phase_shift": "phase-locality-lease",
        "no_locality_many_sessions": "round-robin",
        "response_cache_heavy": "round-robin",
        "sticky_single_session": "session-affinity",
    }
    assert report.winner_counts == {
        "phase-locality-lease": 1,
        "round-robin": 2,
        "session-affinity": 1,
    }

    summary = json.loads(
        (out_dir / "autolocality_suite_report.json").read_text(encoding="utf-8")
    )
    assert summary["schema"] == "locality-autolocality-suite-v1"
    assert summary["scenario_count"] == 4
    assert summary["recommendation"]["scenario_winners"]["lease_phase_shift"].startswith(
        "phase-locality-lease@"
    )
    lease_summary = next(
        item for item in summary["scenarios"] if item["name"] == "lease_phase_shift"
    )
    assert lease_summary["context_phase_signals"]["phase_count"] == 2
    assert lease_summary["context_phase_signals"]["phase_shift_count"] == 1
    assert lease_summary["context_phase_signals"]["phase_entry_prefix_tokens"] == 3600
    assert summary["privacy"]["stored_prompt_text"] is False

    with (out_dir / "suite_results.tsv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert {row["scenario"] for row in rows} == set(winners)
    lease_row = next(row for row in rows if row["scenario"] == "lease_phase_shift")
    assert lease_row["winner_policy_name"] == "phase-locality-lease"
    assert lease_row["context_phase_shift_count"] == "1"
    assert lease_row["phase_entry_prefix_tokens"] == "3600"
    assert lease_row["best_baseline_label"] in {
        "round-robin",
        "session-affinity",
        "prefix-aware-load-fallback",
    }

    suite_markdown = (out_dir / "autolocality_suite_report.md").read_text(
        encoding="utf-8"
    )
    assert "Phase-Entry Prefix" in suite_markdown
    failure_modes = (out_dir / "failure_modes.md").read_text(encoding="utf-8")
    assert "AutoLocality Failure Modes" in failure_modes
    assert "No-Routing-Change Cases" in failure_modes
    assert "`response_cache_heavy`: round-robin won" in failure_modes
    assert "phase-locality candidate" in failure_modes
    assert (out_dir / "scenarios" / "lease_phase_shift" / "best_policy.json").exists()


def test_autolocality_suite_cli_writes_reports(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    suite_dir = repo_root / "data" / "agent_trace_examples" / "policy_discovery_suite"
    out_dir = tmp_path / "cli-autolocality-suite"

    result = CliRunner().invoke(
        app,
        [
            "autolocality-suite",
            "--trace-dir",
            str(suite_dir),
            "--out",
            str(out_dir),
            "--lease-ms",
            "250",
            "--lease-ms",
            "500",
            "--min-prefix-tokens",
            "0",
            "--min-prefix-tokens",
            "1600",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "AutoLocality Suite" in result.output
    assert "phase-locality-lease won" in result.output
    assert "AutoLocality suite artifacts" in result.output
    assert (out_dir / "autolocality_suite_report.json").exists()
    assert (out_dir / "autolocality_suite_report.md").exists()
    assert (out_dir / "suite_results.tsv").exists()
    assert (out_dir / "failure_modes.md").exists()
