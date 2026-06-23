from __future__ import annotations

import json
import zipfile
from pathlib import Path

from typer.testing import CliRunner

from locality.cli import app
from locality.policy_proof import run_agent_locality_skewed_proof


def test_agent_locality_skewed_proof_reads_zip_and_writes_artifacts(
    tmp_path: Path,
) -> None:
    zip_path = tmp_path / "evidence.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(
            "runs/example/agent_locality_lease_comparison_summary.json",
            json.dumps(comparison_summary()),
        )

    proof = run_agent_locality_skewed_proof(
        evidence_path=zip_path,
        out_dir=tmp_path / "proof",
        run_url="https://modal.com/apps/example/main/ap-proof",
    )

    assert proof.workload_shape == "skewed-agent"
    assert proof.recommendation["policy_label"] == (
        "phase-locality-lease@250ms/min_prefix=1600"
    )
    assert proof.observations[2].policy == "agent-locality-lease"
    assert proof.observations[2].session_worker_switch_count == 1

    payload = json.loads(
        (tmp_path / "proof" / "agent_locality_skewed_proof.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["schema"] == "locality-agent-locality-skewed-proof-v1"
    assert payload["privacy"]["stored_prompt_text"] is False
    assert payload["key_deltas"]["lease_vs_session_affinity"][
        "worker_request_imbalance"
    ]["delta_pct"] == -66.66666666666666

    markdown = (tmp_path / "proof" / "agent_locality_skewed_proof.md").read_text(
        encoding="utf-8"
    )
    assert "Static affinity is too sticky" in markdown
    assert "worker-00 x3 -> worker-01 x6" in markdown
    assert "locality agent-locality-proof" in markdown


def test_agent_locality_skewed_proof_cli_writes_report(tmp_path: Path) -> None:
    summary_path = tmp_path / "agent_locality_lease_comparison_summary.json"
    summary_path.write_text(json.dumps(comparison_summary()), encoding="utf-8")
    out_dir = tmp_path / "cli-proof"

    result = CliRunner().invoke(
        app,
        [
            "agent-locality-proof",
            "--evidence",
            str(summary_path),
            "--out",
            str(out_dir),
            "--run-url",
            "https://modal.com/apps/example/main/ap-proof",
        ],
    )

    assert result.exit_code == 0
    assert "Agent Locality Skewed Proof" in result.output
    assert "Recommendation: phase-locality-lease@250ms/min_prefix=1600" in result.output
    assert (out_dir / "agent_locality_skewed_proof.json").exists()
    assert (out_dir / "agent_locality_skewed_proof.md").exists()


def test_agent_locality_skewed_proof_accepts_checked_in_fixture(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    fixture_path = (
        repo_root
        / "data"
        / "agent_trace_examples"
        / "agent_locality_skewed_proof"
        / "agent_locality_lease_comparison_summary.json"
    )

    proof = run_agent_locality_skewed_proof(
        evidence_path=fixture_path,
        out_dir=tmp_path / "fixture-proof",
    )

    assert proof.recommendation["policy_label"] == (
        "phase-locality-lease@250ms/min_prefix=1600"
    )
    assert proof.key_deltas["lease_vs_session_affinity"][
        "worker_request_imbalance"
    ]["delta_pct"] == -66.66666666666666


def comparison_summary() -> dict[str, object]:
    return {
        "schema": "locality-modal-agent-locality-lease-comparison-v1",
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "workload_shape": "skewed-agent",
        "sessions": 5,
        "turns": 9,
        "lease_ms": 250,
        "agent_locality_min_prefix_tokens": 1600,
        "static_context_repetitions": 48,
        "caveat": (
            "This Modal runner starts two vLLM worker processes in one L4 "
            "container. Treat results as worker-local prefix-cache routing evidence."
        ),
        "lease_vs_round_robin": {
            "session_worker_switch_count": metric(16, 1, -93.75),
            "estimated_cold_prefix_recompute_tokens": metric(26730, 16038, -40.0),
            "expected_worker_prefix_hit_ratio": metric(
                0.5238095238095238,
                0.7142857142857143,
                36.36363636363636,
            ),
            "duration_sec": metric(12.132, 10.247, -15.537421694691723),
            "estimated_worker_prefix_cache_value_tokens": metric(
                29403,
                40095,
                36.36363636363637,
            ),
        },
        "lease_vs_session_affinity": {
            "worker_request_imbalance": metric(9, 3, -66.66666666666666),
            "estimated_prefill_token_imbalance": metric(
                25857,
                8616,
                -66.67826894071239,
            ),
            "latency_p95_ms": metric(701.186, 589.331, -15.952258031392526),
            "duration_sec": metric(11.019, 10.247, -7.006080406570471),
            "estimated_cold_prefix_recompute_tokens": metric(13365, 16038, 20.0),
            "estimated_worker_prefix_cache_value_tokens": metric(42768, 40095, -6.25),
            "max_worker_request_share": metric(
                0.7142857142857143,
                0.5714285714285714,
                -20.000000000000007,
            ),
        },
        "summaries": {
            "round-robin": policy_summary(
                policy="round-robin",
                upstream_counts={"worker-00": 11, "worker-01": 10},
                switches=16,
                imbalance=1,
                max_share=0.5238095238095238,
                prefix_hit=0.5238095238095238,
                cold_recompute=26730,
                prefix_value=29403,
                prefill_imbalance=2872,
                latency_p50=419.252,
                latency_p95=546.176,
                ttft_p50=37.724,
                ttft_p95=235.266,
                warm_ttft_p50=35.872,
                duration=12.132,
                useful_tokens=44.18067919551599,
                output_tokens=536,
                whale_sequence=["worker-00", "worker-01", "worker-00"],
            ),
            "session-affinity": policy_summary(
                policy="session-affinity",
                upstream_counts={"worker-00": 15, "worker-01": 6},
                switches=0,
                imbalance=9,
                max_share=0.7142857142857143,
                prefix_hit=0.7619047619047619,
                cold_recompute=13365,
                prefix_value=42768,
                prefill_imbalance=25857,
                latency_p50=372.73,
                latency_p95=701.186,
                ttft_p50=36.722,
                ttft_p95=236.169,
                warm_ttft_p50=36.5005,
                duration=11.019,
                useful_tokens=51.27507033306107,
                output_tokens=565,
                whale_sequence=["worker-00"] * 9,
            ),
            "agent-locality-lease": policy_summary(
                policy="agent-locality-lease",
                upstream_counts={"worker-00": 9, "worker-01": 12},
                switches=1,
                imbalance=3,
                max_share=0.5714285714285714,
                prefix_hit=0.7142857142857143,
                cold_recompute=16038,
                prefix_value=40095,
                prefill_imbalance=8616,
                latency_p50=412.637,
                latency_p95=589.331,
                ttft_p50=36.588,
                ttft_p95=238.074,
                warm_ttft_p50=36.181,
                duration=10.247,
                useful_tokens=48.59959012393871,
                output_tokens=498,
                whale_sequence=["worker-00"] * 3 + ["worker-01"] * 6,
            ),
        },
    }


def metric(
    baseline: int | float,
    candidate: int | float,
    delta_pct: float | None,
) -> dict[str, int | float | None]:
    return {
        "baseline": baseline,
        "candidate": candidate,
        "delta_pct": delta_pct,
    }


def policy_summary(
    *,
    policy: str,
    upstream_counts: dict[str, int],
    switches: int,
    imbalance: int,
    max_share: float,
    prefix_hit: float,
    cold_recompute: int,
    prefix_value: int,
    prefill_imbalance: int,
    latency_p50: float,
    latency_p95: float,
    ttft_p50: float,
    ttft_p95: float,
    warm_ttft_p50: float,
    duration: float,
    useful_tokens: float,
    output_tokens: int,
    whale_sequence: list[str],
) -> dict[str, object]:
    return {
        "policy": policy,
        "upstream_counts": upstream_counts,
        "session_worker_switch_count": switches,
        "worker_request_imbalance": imbalance,
        "max_worker_request_share": max_share,
        "expected_worker_prefix_hit_ratio": prefix_hit,
        "estimated_cold_prefix_recompute_tokens": cold_recompute,
        "estimated_worker_prefix_cache_value_tokens": prefix_value,
        "estimated_prefill_token_imbalance": prefill_imbalance,
        "latency_p50_ms": latency_p50,
        "latency_p95_ms": latency_p95,
        "ttft_p50_ms": ttft_p50,
        "ttft_p95_ms": ttft_p95,
        "warm_ttft_p50_ms": warm_ttft_p50,
        "duration_sec": duration,
        "useful_tokens_per_sec": useful_tokens,
        "output_tokens": output_tokens,
        "session_kind_by_session": {
            "sess-whale": "whale-agent",
            "sess-normal": "normal-agent",
        },
        "session_upstream_sequences": {
            "sess-whale": whale_sequence,
            "sess-normal": ["worker-01", "worker-01", "worker-01"],
        },
    }
