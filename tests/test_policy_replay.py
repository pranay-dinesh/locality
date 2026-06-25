from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from locality.cli import app
from locality.policy_replay import (
    run_policy_discovery_suite,
    run_policy_replay_lab,
    run_policy_sweep,
)


def test_policy_replay_lab_compares_routing_policies(tmp_path: Path) -> None:
    trace_path = _write_agent_trace(tmp_path)
    out_dir = tmp_path / "report"

    report = run_policy_replay_lab(
        trace_path=trace_path,
        out_dir=out_dir,
        workers=("worker-a", "worker-b"),
    )

    round_robin = report.policies["round-robin"]
    affinity = report.policies["session-affinity"]
    prefix_aware = report.policies["prefix-aware-load-fallback"]
    lease = report.policies["agent-locality-lease"]

    assert report.request_count == 5
    assert report.routed_request_count == 4
    assert report.skipped_non_llm_count == 1
    assert round_robin.worker_counts == {"worker-a": 2, "worker-b": 2}
    assert round_robin.session_worker_switch_count == 1
    assert round_robin.estimated_locality_cache_value_tokens == 100
    assert round_robin.estimated_missed_locality_cache_value_tokens == 100
    assert affinity.session_worker_switch_count == 0
    assert affinity.estimated_locality_cache_value_tokens == 200
    assert prefix_aware.worker_counts == {"worker-a": 2, "worker-b": 2}
    assert prefix_aware.estimated_locality_cache_value_tokens == 100
    assert lease.locality_lease_reuse_count == 2
    assert lease.estimated_locality_cache_value_tokens == 200
    assert lease.estimated_response_cache_saved_tokens == 220
    assert lease.estimated_compaction_saved_tokens == 50
    assert report.recommendation["preferred_policy"] == "session-affinity"
    assert report.recommendation["runner_up_policy"] == "agent-locality-lease"

    summary = json.loads((out_dir / "policy_replay_report.json").read_text(encoding="utf-8"))
    assert summary["schema"] == "locality-policy-replay-lab-v1"
    assert summary["privacy"]["stored_prompt_text"] is False

    serialized_report = json.dumps(summary)
    markdown_report = (out_dir / "policy_replay_report.md").read_text(encoding="utf-8")
    assert "raw prompt text" not in serialized_report
    assert "SECRET TOOL OUTPUT" not in serialized_report
    assert "raw prompt text" not in markdown_report
    assert "SECRET TOOL OUTPUT" not in markdown_report


def test_policy_replay_lab_cli_writes_reports(tmp_path: Path) -> None:
    trace_path = _write_agent_trace(tmp_path)
    out_dir = tmp_path / "cli-report"

    result = CliRunner().invoke(
        app,
        [
            "policy-replay-lab",
            "--trace",
            str(trace_path),
            "--out",
            str(out_dir),
            "--worker",
            "worker-a",
            "--worker",
            "worker-b",
        ],
    )

    assert result.exit_code == 0
    assert "Policy Replay Lab" in result.output
    assert "Recommendation: session-affinity" in result.output
    assert (out_dir / "policy_replay_report.json").exists()
    assert (out_dir / "policy_replay_report.md").exists()


def test_policy_replay_accepts_utf8_bom_jsonl(tmp_path: Path) -> None:
    trace_path = _write_agent_trace(tmp_path)
    trace_text = trace_path.read_text(encoding="utf-8")
    bom_trace = tmp_path / "agent_trace_bom.jsonl"
    bom_trace.write_text(trace_text, encoding="utf-8-sig")
    out_dir = tmp_path / "bom-report"

    report = run_policy_replay_lab(
        trace_path=bom_trace,
        out_dir=out_dir,
        workers=("worker-a", "worker-b"),
    )

    assert report.request_count == 5
    assert report.routed_request_count == 4


def test_policy_sweep_discovers_shortest_balanced_lease(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    fixture_dir = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab"
    out_dir = tmp_path / "sweep-report"

    report = run_policy_sweep(
        trace_path=fixture_dir,
        out_dir=out_dir,
        lease_ms_candidates=(0, 50, 100, 250, 400, 500, 1000),
    )

    assert report.winner.lease_ms == 250
    assert report.winner.result.estimated_locality_cache_value_tokens == 7200
    assert report.winner.result.worker_distribution_imbalance == 0
    assert report.recommendation["preferred_lease_ms"] == 250
    assert report.recommendation["deltas"] == {
        "locality_cache_tokens_vs_round_robin": 3600,
        "locality_cache_multiplier_vs_round_robin": 2.0,
        "session_worker_switches_vs_round_robin": -2,
        "worker_imbalance_vs_session_affinity": -6,
    }

    candidate_by_lease_ms = {candidate.lease_ms: candidate for candidate in report.candidates}
    assert candidate_by_lease_ms[500].result.worker_distribution_imbalance == 6
    assert candidate_by_lease_ms[1000].result.worker_distribution_imbalance == 6

    summary = json.loads((out_dir / "policy_sweep_report.json").read_text(encoding="utf-8"))
    assert summary["schema"] == "locality-policy-sweep-v1"
    assert summary["winner"]["lease_ms"] == 250
    assert "prefix-aware-load-fallback" in summary["baselines"]
    assert summary["privacy"]["stored_prompt_text"] is False

    markdown = (out_dir / "policy_sweep_report.md").read_text(encoding="utf-8")
    assert "**Winner:** `agent-locality-lease` at `250 ms`" in markdown
    assert "| prefix-aware-load-fallback |" in markdown
    assert "| 500 | 0 | worker-a=7, worker-b=1 | 6 | 5 | 7200 | 3600 | 0 |" in markdown


def test_policy_sweep_cli_writes_reports(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    fixture_dir = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab"
    out_dir = tmp_path / "cli-sweep-report"

    result = CliRunner().invoke(
        app,
        [
            "policy-sweep",
            "--trace",
            str(fixture_dir),
            "--out",
            str(out_dir),
            "--lease-ms",
            "50",
            "--lease-ms",
            "250",
            "--lease-ms",
            "500",
        ],
    )

    assert result.exit_code == 0
    assert "Policy Sweep" in result.output
    assert "Discovered lease: 250 ms" in result.output
    assert (out_dir / "policy_sweep_report.json").exists()
    assert (out_dir / "policy_sweep_report.md").exists()


def test_policy_discovery_suite_recommends_different_policies(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    suite_dir = repo_root / "data" / "agent_trace_examples" / "policy_discovery_suite"
    out_dir = tmp_path / "discovery-suite"

    report = run_policy_discovery_suite(
        trace_dir=suite_dir,
        out_dir=out_dir,
        lease_ms_candidates=(0, 50, 100, 250, 400, 500, 1000),
    )

    winners = {
        scenario.name: (
            scenario.winner.policy,
            scenario.winner.lease_ms,
        )
        for scenario in report.scenarios
    }
    assert winners == {
        "lease_phase_shift": ("agent-locality-lease", 250),
        "no_locality_many_sessions": ("round-robin", None),
        "response_cache_heavy": ("round-robin", None),
        "sticky_single_session": ("session-affinity", None),
    }
    assert report.winner_counts == {
        "agent-locality-lease": 1,
        "round-robin": 2,
        "session-affinity": 1,
    }

    summary = json.loads(
        (out_dir / "policy_discovery_suite_report.json").read_text(encoding="utf-8")
    )
    assert summary["schema"] == "locality-policy-discovery-suite-v1"
    assert summary["recommendation"]["scenario_winners"] == {
        "lease_phase_shift": "agent-locality-lease@250ms",
        "no_locality_many_sessions": "round-robin",
        "response_cache_heavy": "round-robin",
        "sticky_single_session": "session-affinity",
    }
    assert summary["privacy"]["stored_prompt_text"] is False

    markdown = (out_dir / "policy_discovery_suite_report.md").read_text(
        encoding="utf-8"
    )
    assert "agent-locality-lease won 1, round-robin won 2" in markdown
    assert "| sticky_single_session | session-affinity |" in markdown


def test_policy_discovery_suite_cli_writes_reports(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    suite_dir = repo_root / "data" / "agent_trace_examples" / "policy_discovery_suite"
    out_dir = tmp_path / "cli-discovery-suite"

    result = CliRunner().invoke(
        app,
        [
            "policy-discovery-suite",
            "--trace-dir",
            str(suite_dir),
            "--out",
            str(out_dir),
        ],
    )

    assert result.exit_code == 0
    assert "Policy Discovery Suite" in result.output
    assert "agent-locality-lease won 1, round-robin won 2" in result.output
    assert (out_dir / "policy_discovery_suite_report.json").exists()
    assert (out_dir / "policy_discovery_suite_report.md").exists()


def test_policy_replay_lab_accepts_openinference_json_export(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    trace_path = repo_root / "data" / "agent_trace_examples" / "openinference_trace.json"
    out_dir = tmp_path / "openinference-replay"

    report = run_policy_replay_lab(
        trace_path=trace_path,
        out_dir=out_dir,
        workers=("worker-a", "worker-b"),
    )

    round_robin = report.policies["round-robin"]
    affinity = report.policies["session-affinity"]

    assert report.request_count == 2
    assert report.skipped_non_llm_count == 1
    assert report.worker_ids == ("worker-a", "worker-b")
    assert round_robin.estimated_locality_cache_value_tokens == 0
    assert affinity.estimated_locality_cache_value_tokens == 1100
    assert report.policies["agent-locality-lease"].estimated_locality_cache_value_tokens == 1100
    assert report.policies["agent-locality-lease"].locality_lease_reuse_count == 1
    assert report.recommendation["preferred_policy"] == "session-affinity"
    assert report.recommendation["runner_up_policy"] == "agent-locality-lease"

    summary = json.loads((out_dir / "policy_replay_report.json").read_text(encoding="utf-8"))
    assert summary["schema"] == "locality-policy-replay-lab-v1"
    assert summary["privacy"]["stored_prompt_text"] is False


def test_policy_replay_lab_cli_accepts_openinference_json_export(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    trace_path = repo_root / "data" / "agent_trace_examples" / "openinference_trace.json"
    out_dir = tmp_path / "cli-openinference-replay"

    result = CliRunner().invoke(
        app,
        [
            "policy-replay-lab",
            "--trace",
            str(trace_path),
            "--out",
            str(out_dir),
            "--worker",
            "worker-a",
            "--worker",
            "worker-b",
        ],
    )

    assert result.exit_code == 0
    assert "Recommendation: session-affinity" in result.output
    assert (out_dir / "policy_replay_report.json").exists()
    assert (out_dir / "policy_replay_report.md").exists()


def test_policy_replay_lab_demo_fixture_has_sharp_winner(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    fixture_dir = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab"

    report = run_policy_replay_lab(trace_path=fixture_dir, out_dir=tmp_path / "demo-report")

    round_robin = report.policies["round-robin"]
    affinity = report.policies["session-affinity"]
    lease = report.policies["agent-locality-lease"]

    assert report.recommendation["preferred_policy"] == "agent-locality-lease"
    assert report.recommendation["deltas"] == {
        "locality_cache_tokens_vs_round_robin": 3600,
        "locality_cache_multiplier_vs_round_robin": 2.0,
        "session_worker_switches_vs_round_robin": -2,
        "worker_imbalance_vs_session_affinity": -6,
    }
    assert round_robin.estimated_locality_cache_value_tokens == 3600
    assert affinity.estimated_locality_cache_value_tokens == 7200
    assert affinity.worker_distribution_imbalance == 6
    assert lease.estimated_locality_cache_value_tokens == 7200
    assert lease.locality_lease_reuse_count == 4
    assert lease.worker_distribution_imbalance == 0

    markdown = (tmp_path / "demo-report" / "policy_replay_report.md").read_text(
        encoding="utf-8"
    )
    assert "2.00x round-robin" in markdown
    assert "| Worker-count imbalance | 0 | 0 | 6 |" in markdown


def _write_agent_trace(tmp_path: Path) -> Path:
    rows = [
        {
            "workflow_id": "wf-hot",
            "session_id": "sess-hot",
            "session_affinity_key": "sess-hot",
            "step_id": "hot-1",
            "span_kind": "llm",
            "start_time": "2026-06-22T00:00:00Z",
            "request_id": "req-hot-1",
            "upstream_id": "worker-a",
            "upstream_count": 2,
            "prompt_tokens": 200,
            "output_tokens": 20,
            "prefix_hash": "prefix-hot",
            "cacheable_prefix_tokens_estimated": 100,
            "context_compaction_saved_tokens_estimated": 50,
            "context_compaction_opportunity_tokens": 75,
            "agent_locality_lease_ms": 1000,
            "prompt": "raw prompt text should not be copied into reports",
        },
        {
            "workflow_id": "wf-hot",
            "session_id": "sess-hot",
            "session_affinity_key": "sess-hot",
            "step_id": "hot-2",
            "span_kind": "llm",
            "start_time": "2026-06-22T00:00:00.100Z",
            "request_id": "req-hot-2",
            "upstream_id": "worker-b",
            "upstream_count": 2,
            "prompt_tokens": 200,
            "output_tokens": 20,
            "prefix_hash": "prefix-hot",
            "cacheable_prefix_tokens_estimated": 100,
            "agent_locality_lease_ms": 1000,
        },
        {
            "workflow_id": "wf-cold",
            "session_id": "sess-cold",
            "session_affinity_key": "sess-cold",
            "step_id": "cold-1",
            "span_kind": "llm",
            "start_time": "2026-06-22T00:00:00.200Z",
            "request_id": "req-cold-1",
            "upstream_id": "worker-a",
            "upstream_count": 2,
            "prompt_tokens": 40,
            "output_tokens": 8,
            "cacheable_prefix_tokens_estimated": 0,
            "agent_locality_lease_ms": 1000,
        },
        {
            "workflow_id": "wf-hot",
            "session_id": "sess-hot",
            "session_affinity_key": "sess-hot",
            "step_id": "hot-3",
            "span_kind": "llm",
            "start_time": "2026-06-22T00:00:00.300Z",
            "request_id": "req-hot-3",
            "upstream_id": "worker-b",
            "upstream_count": 2,
            "prompt_tokens": 200,
            "output_tokens": 20,
            "prefix_hash": "prefix-hot",
            "cacheable_prefix_tokens_estimated": 100,
            "agent_locality_lease_ms": 1000,
        },
        {
            "workflow_id": "wf-hot",
            "session_id": "sess-hot",
            "session_affinity_key": "sess-hot",
            "step_id": "hot-cache-hit",
            "span_kind": "llm",
            "start_time": "2026-06-22T00:00:00.400Z",
            "request_id": "req-cache-hit",
            "upstream_id": "worker-a",
            "upstream_count": 2,
            "prompt_tokens": 200,
            "output_tokens": 20,
            "prefix_hash": "prefix-hot",
            "cacheable_prefix_tokens_estimated": 100,
            "response_cache_hit": True,
            "gpu_call_required": False,
            "agent_locality_lease_ms": 1000,
        },
        {
            "workflow_id": "wf-tool",
            "session_id": "sess-hot",
            "step_id": "tool",
            "span_kind": "tool",
            "tool_output": "SECRET TOOL OUTPUT",
        },
    ]
    trace_path = tmp_path / "agent_trace.jsonl"
    trace_path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )
    return trace_path
