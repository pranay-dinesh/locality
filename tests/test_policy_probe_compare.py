from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from locality.cli import app
from locality.policy_probe_compare import run_agent_locality_probe_comparison
from locality.policy_proof import run_agent_locality_skewed_proof


def test_agent_locality_probe_compare_writes_report_and_compat_summary(
    tmp_path: Path,
) -> None:
    round_robin = write_policy_dir(
        tmp_path,
        "round-robin",
        switches=8,
        imbalance=1,
        prefix_hit=0.45,
        cold_recompute=16000,
        prefix_value=13000,
        latency_p95=770.0,
        ttft_p95=630.0,
        duration=5.9,
    )
    affinity = write_policy_dir(
        tmp_path,
        "session-affinity",
        switches=0,
        imbalance=5,
        prefix_hit=0.72,
        cold_recompute=8000,
        prefix_value=21000,
        latency_p95=895.0,
        ttft_p95=788.0,
        duration=5.4,
    )
    lease = write_policy_dir(
        tmp_path,
        "agent-locality-lease",
        switches=1,
        imbalance=1,
        prefix_hit=0.64,
        cold_recompute=10600,
        prefix_value=19000,
        latency_p95=548.0,
        ttft_p95=468.0,
        duration=5.0,
        lease_reused=7,
        lease_expired=1,
    )

    comparison = run_agent_locality_probe_comparison(
        summary_specs=[str(round_robin), str(affinity), str(lease)],
        out_dir=tmp_path / "compare",
    )

    assert comparison.recommendation["status"] == "candidate"
    assert comparison.recommendation["policy"] == "agent-locality-lease"
    assert comparison.key_deltas["lease_vs_session_affinity"]["worker_request_imbalance"][
        "delta_pct"
    ] == -80.0
    assert comparison.key_deltas["lease_vs_round_robin"]["session_worker_switch_count"][
        "delta_pct"
    ] == -87.5

    payload = json.loads(
        (tmp_path / "compare" / "agent_locality_probe_comparison.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["schema"] == "locality-agent-locality-probe-comparison-v1"
    assert payload["privacy"]["stored_prompt_text"] is False

    compat = json.loads(
        (tmp_path / "compare" / "agent_locality_lease_comparison_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert compat["summaries"]["agent-locality-lease"]["policy"] == "agent-locality-lease"
    assert compat["lease_vs_session_affinity"]["latency_p95_ms"]["candidate"] == 548.0

    proof = run_agent_locality_skewed_proof(
        evidence_path=tmp_path / "compare",
        out_dir=tmp_path / "proof",
    )
    assert proof.recommendation["policy_label"] == "phase-locality-lease@250ms/min_prefix=256"

    markdown = (
        tmp_path / "compare" / "agent_locality_probe_comparison.md"
    ).read_text(encoding="utf-8")
    assert "Agent Locality Probe Comparison" in markdown
    assert "Compare warmed or order-balanced runs" in markdown


def test_agent_locality_probe_compare_can_select_resume_aware_candidate(
    tmp_path: Path,
) -> None:
    round_robin = write_policy_dir(
        tmp_path,
        "round-robin",
        switches=8,
        imbalance=1,
        prefix_hit=0.45,
        cold_recompute=16000,
        prefix_value=13000,
        latency_p95=770.0,
    )
    affinity = write_policy_dir(
        tmp_path,
        "session-affinity",
        switches=0,
        imbalance=5,
        prefix_hit=0.72,
        cold_recompute=8000,
        prefix_value=21000,
        latency_p95=895.0,
    )
    lease = write_policy_dir(
        tmp_path,
        "agent-locality-lease",
        switches=1,
        imbalance=1,
        prefix_hit=0.64,
        cold_recompute=10600,
        prefix_value=19000,
        latency_p95=548.0,
    )
    resume_aware = write_policy_dir(
        tmp_path,
        "resume-aware-locality-lease",
        switches=1,
        imbalance=1,
        prefix_hit=0.70,
        cold_recompute=7600,
        prefix_value=22000,
        latency_p95=530.0,
    )

    comparison = run_agent_locality_probe_comparison(
        summary_specs=[str(round_robin), str(affinity), str(lease), str(resume_aware)],
        out_dir=tmp_path / "compare-resume-aware",
    )

    assert comparison.recommendation["status"] == "candidate"
    assert comparison.recommendation["policy"] == "resume-aware-locality-lease"
    assert comparison.recommendation["policy_label"] == (
        "resume-aware-locality-lease@250ms/min_prefix=256"
    )
    assert comparison.key_deltas["resume_aware_vs_round_robin"][
        "estimated_cold_prefix_recompute_tokens"
    ]["candidate"] == 7600


def test_agent_locality_probe_compare_cli_accepts_policy_equals_path(
    tmp_path: Path,
) -> None:
    round_robin = write_policy_dir(
        tmp_path,
        "round-robin",
        switches=4,
        imbalance=0,
        prefix_hit=0.45,
    )
    affinity = write_policy_dir(
        tmp_path,
        "session-affinity",
        switches=0,
        imbalance=4,
        prefix_hit=0.72,
    )
    lease = write_policy_dir(
        tmp_path,
        "agent-locality-lease",
        switches=1,
        imbalance=1,
        prefix_hit=0.64,
    )
    out_dir = tmp_path / "cli-compare"

    result = CliRunner().invoke(
        app,
        [
            "agent-locality-compare",
            "--summary",
            f"round-robin={round_robin}",
            "--summary",
            f"session-affinity={affinity}",
            "--summary",
            f"agent-locality-lease={lease}",
            "--out",
            str(out_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Agent Locality Probe Comparison" in result.output
    assert "Recommendation: candidate / agent-locality-lease" in result.output
    assert (out_dir / "agent_locality_probe_comparison.md").exists()


def test_agent_locality_probe_compare_rejects_duplicate_policy(tmp_path: Path) -> None:
    round_robin = write_policy_dir(tmp_path, "round-robin", switches=4, imbalance=0)

    result = CliRunner().invoke(
        app,
        [
            "agent-locality-compare",
            "--summary",
            str(round_robin),
            "--summary",
            f"round-robin={round_robin}",
            "--out",
            str(tmp_path / "compare"),
        ],
    )

    assert result.exit_code == 1
    assert "duplicates: round-robin" in result.output


def write_policy_dir(
    tmp_path: Path,
    policy: str,
    *,
    switches: int,
    imbalance: int,
    prefix_hit: float = 0.6,
    cold_recompute: int = 10000,
    prefix_value: int = 15000,
    latency_p95: float = 600.0,
    ttft_p95: float = 500.0,
    duration: float = 5.0,
    lease_reused: int = 0,
    lease_expired: int = 0,
) -> Path:
    out_dir = tmp_path / policy
    out_dir.mkdir()
    summary = {
        "policy": policy,
        "engine": "ollama",
        "model": "qwen2.5-coder:1.5b",
        "base_urls": ["http://127.0.0.1:11434/v1", "http://127.0.0.1:11435/v1"],
        "workload_shape": "skewed-agent",
        "endpoint_count": 2,
        "session_count": 3,
        "turns": 5,
        "call_count": 11,
        "lease_ms": 250,
        "hot_burst_turns": 3,
        "agent_locality_min_prefix_tokens": 256,
        "expected_worker_prefix_hit_ratio": prefix_hit,
        "upstream_counts": {"worker-00": 6, "worker-01": 5},
        "session_worker_switch_count": switches,
        "worker_request_imbalance": imbalance,
        "max_worker_request_share": max(6 / 11, 5 / 11),
        "estimated_prefill_token_imbalance": imbalance * 2000,
        "estimated_cold_prefix_recompute_tokens": cold_recompute,
        "estimated_worker_prefix_cache_value_tokens": prefix_value,
        "agent_locality_lease_reused_count": lease_reused,
        "agent_locality_lease_expired_count": lease_expired,
        "ttft_p95_ms": ttft_p95,
        "ttft_p50_ms": ttft_p95 / 2.0,
        "warm_ttft_p50_ms": ttft_p95 / 3.0,
        "latency_p95_ms": latency_p95,
        "latency_p50_ms": latency_p95 / 2.0,
        "output_tokens": 500,
        "duration_sec": duration,
        "useful_tokens_per_sec": 100.0,
        "static_context_repetitions": 48,
        "session_kind_by_session": {
            "sess-whale": "whale-agent",
            "sess-normal": "normal-agent",
        },
        "session_upstream_sequences": {
            "sess-whale": ["worker-00", "worker-00", "worker-01"],
            "sess-normal": ["worker-01", "worker-01", "worker-01"],
        },
    }
    (out_dir / "agent_locality_lease_summary.json").write_text(
        json.dumps(summary),
        encoding="utf-8",
    )
    return out_dir
