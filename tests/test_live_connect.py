from __future__ import annotations

import json
from pathlib import Path

from locality.live_connect import (
    CURRENT_RECOMMENDATION_SCHEMA,
    LIVE_WINDOW_REPORT_SCHEMA,
    scrape_metrics_snapshot,
    write_live_window_artifacts,
)


def test_live_connect_writes_current_recommendation_from_trace(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    fixture = repo_root / "data" / "agent_trace_examples" / "policy_replay_lab" / "agent_trace.jsonl"
    trace_dir = tmp_path / "packet"
    trace_dir.mkdir()
    (trace_dir / "agent_trace.jsonl").write_text(
        fixture.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    artifacts = write_live_window_artifacts(
        trace_dir=trace_dir,
        out_dir=tmp_path / "connect",
        analysis_window_sec=None,
        min_requests=3,
        lease_ms_candidates=(250, 500),
        min_prefix_tokens_candidates=(1200, 1600, 2000),
    )

    assert artifacts.report_json.exists()
    assert artifacts.report_markdown.exists()
    assert artifacts.recommendation_json.exists()
    assert artifacts.snapshot_dir.exists()
    assert artifacts.report["schema"] == LIVE_WINDOW_REPORT_SCHEMA
    assert artifacts.report["status"] == "ready"
    assert artifacts.report["dry_run_only"] is True
    assert artifacts.report["summary"]["request_count"] > 0
    assert artifacts.report["prefix_and_cache_signals"][
        "observed_cold_prefix_recompute_proxy_tokens"
    ] >= 0
    assert artifacts.recommendation["schema"] == CURRENT_RECOMMENDATION_SCHEMA
    assert artifacts.recommendation["status"] == "ready"
    assert artifacts.recommendation["dry_run_only"] is True
    assert artifacts.recommendation["policy"]["policy_name"] == "phase-locality-lease"
    assert (artifacts.out_dir / "autolocality" / "best_policy.json").exists()
    assert (artifacts.out_dir / "current_window" / "agent_trace.jsonl").exists()

    report = json.loads(artifacts.report_json.read_text(encoding="utf-8"))
    assert report["artifacts"]["autolocality_best_policy"] == "autolocality/best_policy.json"
    assert "Exact per-request KV-cache hits" in report["evidence_boundary"]


def test_live_connect_collecting_before_minimum_requests(tmp_path: Path) -> None:
    trace_dir = tmp_path / "packet"

    artifacts = write_live_window_artifacts(
        trace_dir=trace_dir,
        out_dir=tmp_path / "connect",
        analysis_window_sec=None,
        min_requests=4,
    )

    assert artifacts.report["status"] == "collecting"
    assert artifacts.report["summary"]["request_count"] == 0
    assert artifacts.recommendation["status"] == "collecting"
    assert artifacts.recommendation["policy"] is None
    assert not (artifacts.out_dir / "autolocality" / "best_policy.json").exists()


def test_live_connect_metrics_snapshot_records_names_not_raw_body() -> None:
    snapshot = scrape_metrics_snapshot(None)

    assert snapshot["configured"] is False
    assert snapshot["reachable"] is False
    assert "No metrics URL" in snapshot["source_boundary"]
