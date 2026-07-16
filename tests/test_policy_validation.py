from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from locality.autolocality_suite import run_autolocality_suite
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
    assert summary["prediction_path"] == "<redacted-prediction-path>"
    assert summary["validation_path"] == "<redacted-validation-evidence>"
    assert summary["prediction"]["label"] == "agent-locality-lease@250ms"
    assert summary["observed_winner"]["label"] == "agent-locality-lease@250ms"
    assert summary["validation_metrics"]["predicted_observation"]["label"] == (
        "agent-locality-lease@250ms"
    )
    deltas = {
        item["baseline_label"]: item
        for item in summary["validation_metrics"]["baseline_deltas"]
    }
    assert deltas["round-robin"]["locality_hit_ratio_delta"] == 0.25
    assert deltas["round-robin"]["warm_ttft_p50_ms_delta"] == -9.7
    assert deltas["session-affinity"]["worker_distribution_imbalance_delta"] == -8
    assert summary["privacy"]["stored_prompt_text"] is False

    markdown = (tmp_path / "ledger" / "policy_validation_ledger.md").read_text(
        encoding="utf-8"
    )
    assert "**confirmed**" in markdown
    assert "<redacted-prediction-path>" in markdown
    assert "<redacted-validation-evidence>" in markdown
    assert "| agent-locality-lease@250ms | 1 | 0 | 0.750 |" in markdown
    assert "| round-robin | 0.250 | -9.700 | -17.800 | 16.300 | -11 | 0 |" in markdown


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
    assert ledger.prediction_context_phase_signals is not None
    assert ledger.prediction_context_phase_signals["phase_count"] == 2
    assert ledger.verdict == "confirmed"
    summary = json.loads(
        (
            tmp_path / "autotune-ledger" / "policy_validation_ledger.json"
        ).read_text(encoding="utf-8")
    )
    assert summary["prediction_context_phase_signals"]["phase_shift_count"] == 1
    markdown = (
        tmp_path / "autotune-ledger" / "policy_validation_ledger.md"
    ).read_text(encoding="utf-8")
    assert "Prediction Context Phase Signals" in markdown


def test_policy_validation_ledger_accepts_autolocality_best_policy(
    tmp_path: Path,
) -> None:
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
        out_dir=tmp_path / "best-policy-prediction",
        lease_ms_candidates=(250, 500),
        min_prefix_tokens_candidates=(1200, 1600, 2000),
    )

    ledger = run_policy_validation_ledger(
        prediction_path=prediction.out_dir / "best_policy.json",
        validation_path=validation_path,
        out_dir=tmp_path / "best-policy-ledger",
    )

    assert ledger.predicted_policy == "agent-locality-lease"
    assert ledger.predicted_lease_ms == 250
    assert ledger.prediction_context_phase_signals is not None
    assert ledger.verdict == "confirmed"
    summary = json.loads(
        (
            tmp_path / "best-policy-ledger" / "policy_validation_ledger.json"
        ).read_text(encoding="utf-8")
    )
    assert summary["prediction"]["label"] == "agent-locality-lease@250ms"
    assert summary["prediction_context_phase_signals"]["compaction_opportunity_tokens"] == 420


def test_policy_validation_ledger_confirms_planned_resume_aware_refinement(
    tmp_path: Path,
) -> None:
    prediction_path = tmp_path / "best_policy.json"
    prediction_path.write_text(
        json.dumps(
            {
                "schema": "locality-autolocality-best-policy-v1",
                "policy": {
                    "policy_name": "phase-locality-lease",
                    "replay_policy": "agent-locality-lease",
                    "lease_ms": 250,
                    "min_prefix_tokens": 256,
                    "label": "phase-locality-lease@250ms/min_prefix=256",
                },
                "context_phase_signals": {
                    "phase_count": 2,
                    "phase_shift_count": 1,
                    "phase_entry_prefix_tokens": 1200,
                },
                "pause_resume_validation": {
                    "schema": "locality-autolocality-pause-resume-validation-v1",
                    "status": "resume-aware-candidate",
                    "include_in_live_plan": True,
                    "candidate": {
                        "policy_name": "resume-aware-locality-lease",
                        "replay_policy": "resume-aware-locality-lease",
                        "lease_ms": 250,
                        "min_prefix_tokens": 256,
                        "label": "resume-aware-locality-lease@250ms/min_prefix=256",
                    },
                    "why": "Real pauses degraded ordinary leases in offline replay.",
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    validation_path = tmp_path / "comparison_summary.json"
    validation_path.write_text(
        json.dumps(
            {
                "schema": "locality-agent-locality-lease-comparison-v1",
                "summaries": {
                    "agent-locality-lease": {
                        "policy": "agent-locality-lease",
                        "lease_ms": 250,
                        "agent_locality_min_prefix_tokens": 256,
                        "session_worker_switch_count": 2,
                        "upstream_counts": {"worker-a": 5, "worker-b": 3},
                        "expected_worker_prefix_hit_ratio": 0.7,
                        "ttft_p95_ms": 90.0,
                        "warm_ttft_p50_ms": 42.0,
                        "useful_tokens_per_sec": 95.0,
                    },
                    "resume-aware-locality-lease": {
                        "policy": "resume-aware-locality-lease",
                        "lease_ms": 250,
                        "agent_locality_min_prefix_tokens": 256,
                        "session_worker_switch_count": 1,
                        "upstream_counts": {"worker-a": 4, "worker-b": 4},
                        "expected_worker_prefix_hit_ratio": 0.9,
                        "ttft_p95_ms": 72.0,
                        "warm_ttft_p50_ms": 33.0,
                        "useful_tokens_per_sec": 121.0,
                    },
                    "round-robin": {
                        "policy": "round-robin",
                        "session_worker_switch_count": 8,
                        "upstream_counts": {"worker-a": 4, "worker-b": 4},
                        "expected_worker_prefix_hit_ratio": 0.4,
                        "ttft_p95_ms": 105.0,
                        "warm_ttft_p50_ms": 50.0,
                        "useful_tokens_per_sec": 80.0,
                    },
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    ledger = run_policy_validation_ledger(
        prediction_path=prediction_path,
        validation_path=validation_path,
        out_dir=tmp_path / "resume-aware-ledger",
    )

    assert ledger.predicted_policy == "agent-locality-lease"
    assert ledger.predicted_lease_ms == 250
    assert ledger.planned_refinement is not None
    assert ledger.planned_refinement.policy == "resume-aware-locality-lease"
    assert ledger.observed_winner is not None
    assert ledger.observed_winner.policy == "resume-aware-locality-lease"
    assert ledger.observed_winner.min_prefix_tokens == 256
    assert ledger.verdict == "confirmed_refinement"

    summary = json.loads(
        (
            tmp_path / "resume-aware-ledger" / "policy_validation_ledger.json"
        ).read_text(encoding="utf-8")
    )
    assert summary["planned_refinement"]["label"] == (
        "resume-aware-locality-lease@250ms/min_prefix=256"
    )
    assert summary["observed_winner"]["label"] == (
        "resume-aware-locality-lease@250ms/min_prefix=256"
    )
    assert summary["validation_metrics"]["delta_direction"] == (
        "selected_minus_baseline"
    )
    assert summary["validation_metrics"]["selected_observation"]["label"] == (
        "resume-aware-locality-lease@250ms/min_prefix=256"
    )
    deltas = {
        item["baseline_label"]: item
        for item in summary["validation_metrics"]["baseline_deltas"]
    }
    assert deltas["agent-locality-lease@250ms"]["locality_hit_ratio_delta"] == 0.2
    assert deltas["agent-locality-lease@250ms"]["warm_ttft_p50_ms_delta"] == -9.0

    markdown = (
        tmp_path / "resume-aware-ledger" / "policy_validation_ledger.md"
    ).read_text(encoding="utf-8")
    assert "**confirmed_refinement**" in markdown
    assert "Planned refinement: `resume-aware-locality-lease@250ms/min_prefix=256`" in markdown
    assert "Direction: `selected_minus_baseline`." in markdown


def test_policy_validation_ledger_rejects_raw_text_validation_evidence(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    trace_dir = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab"
    validation_fixture = (
        repo_root
        / "data"
        / "agent_trace_examples"
        / "policy_validation_ledger"
        / "agent_locality_lease_comparison_summary.json"
    )
    prediction = run_policy_autotune(
        trace_path=trace_dir,
        out_dir=tmp_path / "unsafe-prediction",
        lease_ms_candidates=(250, 500),
        min_prefix_tokens_candidates=(1200, 1600, 2000),
    )
    unsafe_validation = json.loads(validation_fixture.read_text(encoding="utf-8"))
    unsafe_validation["messages"] = [{"role": "user", "content": "raw private text"}]
    unsafe_path = tmp_path / "unsafe_validation.json"
    unsafe_path.write_text(json.dumps(unsafe_validation, indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match="raw text"):
        run_policy_validation_ledger(
            prediction_path=prediction.out_dir / "best_policy.json",
            validation_path=unsafe_path,
            out_dir=tmp_path / "unsafe-ledger",
        )


def test_policy_validation_ledger_accepts_autolocality_suite_scenario(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    suite_dir = repo_root / "data" / "agent_trace_examples" / "policy_discovery_suite"
    validation_path = (
        repo_root
        / "data"
        / "agent_trace_examples"
        / "policy_validation_ledger"
        / "agent_locality_lease_comparison_summary.json"
    )
    suite = run_autolocality_suite(
        trace_dir=suite_dir,
        out_dir=tmp_path / "suite-prediction",
        lease_ms_candidates=(0, 50, 100, 250, 400, 500, 1000),
        min_prefix_tokens_candidates=(0, 512, 1200, 1600, 2000),
    )

    ledger = run_policy_validation_ledger(
        prediction_path=suite.out_dir / "autolocality_suite_report.json",
        validation_path=validation_path,
        out_dir=tmp_path / "suite-ledger",
        prediction_scenario="lease_phase_shift",
    )

    assert ledger.prediction_scenario == "lease_phase_shift"
    assert ledger.predicted_policy == "agent-locality-lease"
    assert ledger.predicted_lease_ms == 250
    assert ledger.prediction_context_phase_signals is not None
    assert ledger.prediction_context_phase_signals["phase_shift_count"] == 1
    assert ledger.verdict == "confirmed"
    markdown = (
        tmp_path / "suite-ledger" / "policy_validation_ledger.md"
    ).read_text(encoding="utf-8")
    assert "Prediction scenario: `lease_phase_shift`" in markdown


def test_policy_validation_ledger_cli_requires_scenario_for_suite(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    suite_dir = repo_root / "data" / "agent_trace_examples" / "policy_discovery_suite"
    validation_path = (
        repo_root
        / "data"
        / "agent_trace_examples"
        / "policy_validation_ledger"
        / "agent_locality_lease_comparison_summary.json"
    )
    suite = run_autolocality_suite(
        trace_dir=suite_dir,
        out_dir=tmp_path / "cli-suite-prediction",
        lease_ms_candidates=(250, 500),
        min_prefix_tokens_candidates=(0, 1600),
    )

    missing = CliRunner().invoke(
        app,
        [
            "policy-validation-ledger",
            "--prediction",
            str(suite.out_dir / "autolocality_suite_report.json"),
            "--validation",
            str(validation_path),
            "--out",
            str(tmp_path / "missing-scenario-ledger"),
        ],
    )

    assert missing.exit_code == 1
    assert "require" in missing.output
    assert "--scenario" in missing.output

    selected = CliRunner().invoke(
        app,
        [
            "policy-validation-ledger",
            "--prediction",
            str(suite.out_dir / "autolocality_suite_report.json"),
            "--validation",
            str(validation_path),
            "--out",
            str(tmp_path / "selected-scenario-ledger"),
            "--scenario",
            "lease_phase_shift",
        ],
    )

    assert selected.exit_code == 0, selected.output
    assert "Verdict: confirmed" in selected.output
