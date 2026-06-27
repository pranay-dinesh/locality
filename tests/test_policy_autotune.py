from __future__ import annotations

import csv
import json
from pathlib import Path

from typer.testing import CliRunner

from locality.cli import app
from locality.policy_autotune import run_policy_autotune


def test_policy_autotune_discovers_phase_locality_parameters(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    trace_dir = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab"
    out_dir = tmp_path / "autotune"

    report = run_policy_autotune(
        trace_path=trace_dir,
        out_dir=out_dir,
        lease_ms_candidates=(0, 50, 100, 250, 400, 500, 1000),
        min_prefix_tokens_candidates=(0, 512, 1200, 1600, 2000),
    )

    assert report.winner.policy_name == "phase-locality-lease"
    assert report.winner.replay_policy == "agent-locality-lease"
    assert report.winner.lease_ms == 250
    assert report.winner.min_prefix_tokens == 1600
    assert report.winner.result.estimated_locality_cache_value_tokens == 7200
    assert report.winner.result.worker_distribution_imbalance == 0
    assert report.winner.locality_retention_ratio == 1.0
    assert report.recommendation["policy_name"] == "phase-locality-lease"
    assert report.recommendation["preferred_policy"] == "agent-locality-lease"
    assert report.context_phase_signals["phase_count"] == 2
    assert report.context_phase_signals["phase_shift_count"] == 1
    assert report.context_phase_signals["phase_entry_prefix_tokens"] == 3600
    assert report.context_phase_signals["cache_hot_followup_prefix_tokens"] == 9000
    assert report.context_phase_signals["prefill_bound_proxy_row_count"] == 6
    assert report.context_phase_signals["response_cache_saved_tokens_proxy"] == 2324
    assert report.pause_resume_validation["status"] == "insufficient-pause-evidence"
    assert report.pause_resume_validation["include_in_live_plan"] is False

    summary = json.loads((out_dir / "policy_autotune_report.json").read_text(encoding="utf-8"))
    assert summary["schema"] == "locality-policy-autotune-v1"
    assert summary["winner"]["label"] == "phase-locality-lease@250ms/min_prefix=1600"
    assert summary["best_baseline"]["label"] == "session-affinity"
    assert summary["winner_baseline_deltas"]["best_baseline"][
        "estimated_locality_cache_value_tokens_delta"
    ] == 0
    assert summary["context_phase_signals"]["phase_count"] == 2
    assert summary["context_phase_signals"]["phase_shift_count"] == 1
    assert summary["pause_resume_validation"]["status"] == "insufficient-pause-evidence"
    assert summary["artifacts"]["results_tsv"] == "results.tsv"
    assert summary["artifacts"]["pause_resume_lab"] == "pause_resume_lab/"
    assert summary["privacy"]["stored_prompt_text"] is False

    markdown = (out_dir / "policy_autotune_report.md").read_text(encoding="utf-8")
    assert "**Winner:** `phase-locality-lease@250ms/min_prefix=1600`" in markdown
    assert "AutoLocality Offline Experiment" in markdown
    assert "Context Phase Signals" in markdown
    assert "Pause/Resume Validation" in markdown
    assert "Machine-Readable Artifacts" in markdown

    progress = json.loads((out_dir / "progress.json").read_text(encoding="utf-8"))
    assert progress["schema"] == "locality-autolocality-progress-v1"
    assert progress["status"] == "complete"
    assert progress["search_space"]["candidate_count"] == len(report.candidates)
    assert progress["winner_label"] == "phase-locality-lease@250ms/min_prefix=1600"
    assert progress["context_phase_signals"]["cache_hot_followup_prefix_tokens"] == 9000
    assert progress["pause_resume_validation"]["include_in_live_plan"] is False

    best_policy = json.loads((out_dir / "best_policy.json").read_text(encoding="utf-8"))
    assert best_policy["schema"] == "locality-autolocality-best-policy-v1"
    assert best_policy["mode"] == "offline-hypothesis"
    assert best_policy["validation_required"] is True
    assert best_policy["policy"]["label"] == "phase-locality-lease@250ms/min_prefix=1600"
    assert "prefix-aware-load-fallback" in best_policy["baseline_deltas"]
    assert best_policy["context_phase_signals"]["compaction_opportunity_tokens"] == 420
    assert best_policy["pause_resume_validation"]["status"] == "insufficient-pause-evidence"
    assert (out_dir / "pause_resume_lab" / "pause_resume_lab.json").exists()
    assert (out_dir / "pause_resume_lab" / "pause_resume_results.tsv").exists()

    with (out_dir / "results.tsv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert rows[0]["label"] == "phase-locality-lease@250ms/min_prefix=1600"
    assert rows[0]["policy_family"] == "phase-locality"
    assert rows[0]["locality_tokens_vs_best_baseline"] == "0"


def test_policy_autotune_marks_pause_resume_validation_arm(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    trace_dir = repo_root / "data" / "agent_trace_examples" / "pause_resume_lab"
    out_dir = tmp_path / "autotune-pause-resume"

    report = run_policy_autotune(
        trace_path=trace_dir,
        out_dir=out_dir,
        lease_ms_candidates=(250, 500),
        min_prefix_tokens_candidates=(0, 1000, 1600),
    )

    pause_resume = report.pause_resume_validation
    assert pause_resume["status"] == "resume-aware-candidate"
    assert pause_resume["include_in_live_plan"] is True
    assert pause_resume["candidate"]["replay_policy"] == "resume-aware-locality-lease"
    assert pause_resume["observed"]["lease_real_resume_warm_prefix_tokens"] == 0
    assert pause_resume["observed"]["resume_aware_real_resume_warm_prefix_tokens"] == 1800

    best_policy = json.loads((out_dir / "best_policy.json").read_text(encoding="utf-8"))
    assert best_policy["pause_resume_validation"]["include_in_live_plan"] is True
    assert best_policy["pause_resume_validation"]["candidate"]["policy_name"] == (
        "resume-aware-locality-lease"
    )
    assert (out_dir / "pause_resume_lab" / "pause_resume_lab.md").exists()


def test_policy_autotune_prefers_round_robin_without_locality(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    trace_dir = (
        repo_root
        / "data"
        / "agent_trace_examples"
        / "policy_discovery_suite"
        / "no_locality_many_sessions"
    )

    report = run_policy_autotune(
        trace_path=trace_dir,
        out_dir=tmp_path / "autotune-no-locality",
        lease_ms_candidates=(0, 250, 500),
        min_prefix_tokens_candidates=(0, 512, 1200),
    )

    assert report.winner.policy_name == "round-robin"
    assert report.winner.replay_policy == "round-robin"
    assert report.winner.result.estimated_locality_cache_value_tokens == 0


def test_policy_autotune_cli_writes_report(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    trace_dir = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab"
    out_dir = tmp_path / "cli-autotune"

    result = CliRunner().invoke(
        app,
        [
            "policy-autotune",
            "--trace",
            str(trace_dir),
            "--out",
            str(out_dir),
            "--lease-ms",
            "250",
            "--lease-ms",
            "500",
            "--min-prefix-tokens",
            "1200",
            "--min-prefix-tokens",
            "1600",
            "--min-prefix-tokens",
            "2000",
        ],
    )

    assert result.exit_code == 0
    assert "Policy Autotune" in result.output
    assert "Recommended policy: phase-locality-lease@250ms/min_prefix=1600" in result.output
    assert "Best baseline:" in result.output
    assert "session-affinity" in result.output
    assert "AutoLocality artifacts" in result.output
    assert (out_dir / "policy_autotune_report.json").exists()
    assert (out_dir / "policy_autotune_report.md").exists()
    assert (out_dir / "results.tsv").exists()
    assert (out_dir / "progress.json").exists()
    assert (out_dir / "best_policy.json").exists()
