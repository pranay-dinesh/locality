from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from locality.cli import app
from locality.policy_repeat_summary import run_agent_locality_repeat_summary


def test_agent_locality_repeat_summary_writes_json_markdown_and_tsv(
    tmp_path: Path,
) -> None:
    first = _summary_with_latency(
        lease_p95=500.0,
        round_robin_p95=650.0,
        affinity_p95=700.0,
        lease_duration=10.0,
        round_robin_duration=12.0,
        affinity_duration=13.0,
    )
    second = _summary_with_latency(
        lease_p95=800.0,
        round_robin_p95=650.0,
        affinity_p95=700.0,
        lease_duration=11.0,
        round_robin_duration=12.0,
        affinity_duration=13.0,
    )
    first_zip = tmp_path / "first.zip"
    with zipfile.ZipFile(first_zip, "w") as archive:
        archive.writestr(
            "runs/first/agent_locality_lease_comparison_summary.json",
            json.dumps(first),
        )
    second_json = tmp_path / "second_summary.json"
    second_json.write_text(json.dumps(second), encoding="utf-8")

    summary = run_agent_locality_repeat_summary(
        evidence_paths=[first_zip, second_json],
        out_dir=tmp_path / "repeat-summary",
    )

    assert summary.recommendation["status"] == "candidate-with-variance"
    assert summary.win_counts["lease_p95_best_count"] == 1
    assert summary.win_counts["lease_duration_best_count"] == 2
    assert (
        summary.routing_mechanics[
            "lease_switches_better_than_round_robin_count"
        ]
        == 2
    )
    assert (
        summary.routing_mechanics[
            "lease_worker_imbalance_better_than_session_affinity_count"
        ]
        == 2
    )

    payload = json.loads(
        (tmp_path / "repeat-summary" / "agent_locality_repeat_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["schema"] == "locality-agent-locality-repeat-summary-v1"
    assert payload["privacy"]["stored_prompt_text"] is False
    assert payload["runs"][0]["lease_vs_session_affinity"]["latency_p95_ms"][
        "delta_pct"
    ] == pytest.approx(-28.57142857142857)
    assert payload["runs"][1]["lease_p95_rank"] == 3

    markdown = (
        tmp_path / "repeat-summary" / "agent_locality_repeat_summary.md"
    ).read_text(encoding="utf-8")
    assert "hypothesis generator" in markdown
    assert "candidate-with-variance" in markdown
    assert "Lease p95 best: 1/2" in markdown

    tsv = (tmp_path / "repeat-summary" / "agent_locality_repeat_results.tsv").read_text(
        encoding="utf-8"
    )
    assert "lease_vs_affinity_latency_p95_delta_pct" in tsv
    assert len(tsv.strip().splitlines()) == 3


def test_agent_locality_repeat_summary_requires_multiple_inputs(tmp_path: Path) -> None:
    summary_path = tmp_path / "one.json"
    summary_path.write_text(json.dumps(_summary_with_latency()), encoding="utf-8")

    with pytest.raises(ValueError, match="at least two evidence inputs"):
        run_agent_locality_repeat_summary(
            evidence_paths=[summary_path],
            out_dir=tmp_path / "repeat-summary",
        )


def test_agent_locality_repeat_summary_cli_writes_report(tmp_path: Path) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_text(
        json.dumps(
            _summary_with_latency(
                lease_p95=500.0,
                round_robin_p95=650.0,
                affinity_p95=700.0,
                lease_duration=10.0,
                round_robin_duration=12.0,
                affinity_duration=13.0,
            )
        ),
        encoding="utf-8",
    )
    second.write_text(
        json.dumps(
            _summary_with_latency(
                lease_p95=800.0,
                round_robin_p95=650.0,
                affinity_p95=700.0,
                lease_duration=11.0,
                round_robin_duration=12.0,
                affinity_duration=13.0,
            )
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "cli-repeat-summary"

    result = CliRunner().invoke(
        app,
        [
            "agent-locality-repeat-summary",
            "--evidence",
            str(first),
            "--evidence",
            str(second),
            "--out",
            str(out_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Agent Locality Repeat Summary" in result.output
    assert "Status: candidate-with-variance" in result.output
    assert "p95 best 1/2" in result.output
    assert (out_dir / "agent_locality_repeat_summary.json").exists()
    assert (out_dir / "agent_locality_repeat_summary.md").exists()
    assert (out_dir / "agent_locality_repeat_results.tsv").exists()


def _summary_with_latency(
    *,
    lease_p95: float = 500.0,
    round_robin_p95: float = 650.0,
    affinity_p95: float = 700.0,
    lease_duration: float = 10.0,
    round_robin_duration: float = 12.0,
    affinity_duration: float = 13.0,
) -> dict[str, object]:
    repo_root = Path(__file__).resolve().parents[1]
    fixture_path = (
        repo_root
        / "data"
        / "agent_trace_examples"
        / "agent_locality_skewed_proof"
        / "agent_locality_lease_comparison_summary.json"
    )
    payload = json.loads(fixture_path.read_text(encoding="utf-8"))
    summaries = payload["summaries"]
    summaries["round-robin"]["latency_p95_ms"] = round_robin_p95
    summaries["session-affinity"]["latency_p95_ms"] = affinity_p95
    summaries["agent-locality-lease"]["latency_p95_ms"] = lease_p95
    summaries["round-robin"]["duration_sec"] = round_robin_duration
    summaries["session-affinity"]["duration_sec"] = affinity_duration
    summaries["agent-locality-lease"]["duration_sec"] = lease_duration
    return payload
