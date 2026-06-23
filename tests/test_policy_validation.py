from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from locality.cli import app
from locality.policy_autotune import run_policy_autotune
from locality.policy_replay import run_policy_sweep
from locality.policy_validation import run_policy_validation_ledger


def test_policy_validation_ledger_confirms_replay_prediction(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    trace_dir = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab"
    validation_path = (
        repo_root
        / "data"
        / "agent_trace_examples"
        / "policy_validation_ledger"
        / "agent_locality_lease_comparison_summary.json"
    )
    prediction = run_policy_sweep(
        trace_path=trace_dir,
        out_dir=tmp_path / "prediction",
        lease_ms_candidates=(0, 50, 100, 250, 400, 500, 1000),
    )

    ledger = run_policy_validation_ledger(
        prediction_path=prediction.out_dir / "policy_sweep_report.json",
        validation_path=validation_path,
        out_dir=tmp_path / "ledger",
    )

    assert ledger.predicted_policy == "agent-locality-lease"
    assert ledger.predicted_lease_ms == 250
    assert ledger.observed_winner is not None
    assert ledger.observed_winner.policy == "agent-locality-lease"
    assert ledger.observed_winner.lease_ms == 250
    assert ledger.verdict == "confirmed"

    summary = json.loads(
        (tmp_path / "ledger" / "policy_validation_ledger.json").read_text(
            encoding="utf-8"
        )
    )
    assert summary["schema"] == "locality-policy-validation-ledger-v1"
    assert summary["prediction"]["label"] == "agent-locality-lease@250ms"
    assert summary["observed_winner"]["label"] == "agent-locality-lease@250ms"
    assert summary["privacy"]["stored_prompt_text"] is False

    markdown = (tmp_path / "ledger" / "policy_validation_ledger.md").read_text(
        encoding="utf-8"
    )
    assert "**confirmed**" in markdown
    assert "| agent-locality-lease@250ms | 1 | 0 | 0.750 |" in markdown


def test_policy_validation_ledger_cli_writes_report(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    trace_dir = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab"
    validation_path = (
        repo_root
        / "data"
        / "agent_trace_examples"
        / "policy_validation_ledger"
        / "agent_locality_lease_comparison_summary.json"
    )
    prediction = run_policy_sweep(
        trace_path=trace_dir,
        out_dir=tmp_path / "prediction",
        lease_ms_candidates=(0, 50, 100, 250, 400, 500, 1000),
    )
    out_dir = tmp_path / "cli-ledger"

    result = CliRunner().invoke(
        app,
        [
            "policy-validation-ledger",
            "--prediction",
            str(prediction.out_dir / "policy_sweep_report.json"),
            "--validation",
            str(validation_path),
            "--out",
            str(out_dir),
        ],
    )

    assert result.exit_code == 0
    assert "Policy Validation Ledger" in result.output
    assert "Verdict: confirmed" in result.output
    assert (out_dir / "policy_validation_ledger.json").exists()
    assert (out_dir / "policy_validation_ledger.md").exists()


def test_policy_validation_ledger_accepts_autotune_prediction(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    trace_dir = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab"
    validation_path = (
        repo_root
        / "data"
        / "agent_trace_examples"
        / "policy_validation_ledger"
        / "agent_locality_lease_comparison_summary.json"
    )
    prediction = run_policy_autotune(
        trace_path=trace_dir,
        out_dir=tmp_path / "autotune-prediction",
        lease_ms_candidates=(250, 500),
        min_prefix_tokens_candidates=(1200, 1600, 2000),
    )

    ledger = run_policy_validation_ledger(
        prediction_path=prediction.out_dir / "policy_autotune_report.json",
        validation_path=validation_path,
        out_dir=tmp_path / "autotune-ledger",
    )

    assert ledger.predicted_policy == "agent-locality-lease"
    assert ledger.predicted_lease_ms == 250
    assert ledger.verdict == "confirmed"
