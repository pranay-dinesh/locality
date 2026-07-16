from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from locality.cli import app
from locality.context_waste import run_context_waste_scan


def test_context_waste_scan_counts_metrics_and_recommendations(tmp_path: Path) -> None:
    trace = _write_context_waste_trace(tmp_path)
    out = tmp_path / "context-waste"

    report = run_context_waste_scan(trace_path=trace, out_dir=out)

    payload = json.loads((out / "context_waste_report.json").read_text(encoding="utf-8"))
    metrics = {metric["name"]: metric for metric in payload["metrics"]}
    actions = {item["action"] for item in payload["recommendations"]}

    assert report.status == "pass"
    assert metrics["repeated_context_traffic_percent"]["value"] > 50.0
    assert metrics["duplicate_request_tokens"]["value"] == 980.0
    assert metrics["response_cache_saved_tokens"]["value"] == 980.0
    assert metrics["stale_context_tokens"]["value"] == 700.0
    assert metrics["missed_cache_reuse_tokens"]["value"] == 2200.0
    assert metrics["tool_gap_prewarm_tokens"]["value"] == 1500.0
    assert metrics["compaction_opportunity_tokens"]["value"] == 200.0
    assert metrics["estimated_wasted_prefill_ms"]["value"] == 270.0
    assert {"cache", "compact", "clear", "keep sticky", "prewarm", "investigate"}.issubset(
        actions
    )
    assert payload["evidence"]["top_repeated_prefixes"][0]["prefix_id"].startswith("prefix-")


def test_context_waste_artifacts_do_not_leak_raw_metadata(tmp_path: Path) -> None:
    trace = _write_context_waste_trace(tmp_path)
    out = tmp_path / "context-waste"

    run_context_waste_scan(trace_path=trace.resolve(), out_dir=out.resolve())

    serialized = "\n".join(
        [
            (out / "context_waste_report.json").read_text(encoding="utf-8"),
            (out / "context_waste_report.md").read_text(encoding="utf-8"),
        ]
    )
    assert str(tmp_path) not in serialized
    assert "C:\\Users\\Alice\\private-repo" not in serialized
    assert "private-repo" not in serialized
    assert "apply_patch" not in serialized
    assert "delete everything" not in serialized
    assert "<redacted-trace-source>" in serialized


def test_scan_cli_writes_context_waste_report(tmp_path: Path) -> None:
    trace = _write_context_waste_trace(tmp_path)
    out = tmp_path / "scan-out"

    result = CliRunner().invoke(app, ["scan", "--trace", str(trace), "--out", str(out)])

    assert result.exit_code == 0, result.output
    assert "Locality Context Waste" in result.output
    assert "keep sticky" in result.output
    assert (out / "agent_trace_check.json").exists()
    assert (out / "context_waste_report.json").exists()
    assert (out / "context_waste_report.md").exists()


def test_report_cli_reads_existing_context_waste_report(tmp_path: Path) -> None:
    trace = _write_context_waste_trace(tmp_path)
    out = tmp_path / "context-waste"
    run_context_waste_scan(trace_path=trace, out_dir=out)

    result = CliRunner().invoke(app, ["report", "--source", str(out)])

    assert result.exit_code == 0, result.output
    assert "Locality Context Waste" in result.output
    assert "Duplicate Request Tokens" in result.output


def _write_context_waste_trace(tmp_path: Path) -> Path:
    trace = tmp_path / "private-user-home" / "customer-a" / "agent_trace.jsonl"
    trace.parent.mkdir(parents=True)
    rows = [
        {
            "workflow_id": "wf-context",
            "session_id": "sess-context",
            "span_kind": "llm",
            "request_id": "req-1",
            "upstream_id": "worker-a",
            "upstream_count": 2,
            "prompt_tokens": 1000,
            "output_tokens": 100,
            "prefix_hash": "repo-tools-v1",
            "cacheable_prefix_tokens_estimated": 800,
            "prefix_cache_misses": 1,
            "prefill_ms": 100,
            "static_context_position": "stable-prefix",
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
        },
        {
            "workflow_id": "wf-context",
            "session_id": "sess-context",
            "span_kind": "tool",
            "tool_name": "shell",
            "event_type": "tool_call",
            "start_time": "2026-06-17T00:00:01Z",
            "end_time": "2026-06-17T00:00:03Z",
            "file_path": r"C:\Users\Alice\private-repo\src\secret.py",
            "command": "apply_patch delete everything",
        },
        {
            "workflow_id": "wf-context",
            "session_id": "sess-context",
            "span_kind": "llm",
            "request_id": "req-2",
            "upstream_id": "worker-b",
            "upstream_count": 2,
            "prompt_tokens": 1100,
            "output_tokens": 120,
            "prefix_hash": "repo-tools-v1",
            "cacheable_prefix_tokens_estimated": 800,
            "prefix_cache_misses": 1,
            "prefill_ms": 110,
            "context_compaction_opportunity_tokens": 200,
            "static_context_position": "dynamic-before-static",
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
        },
        {
            "workflow_id": "wf-context",
            "session_id": "sess-context",
            "span_kind": "tool",
            "tool_name": "apply_patch",
            "event_type": "file_edit",
            "start_time": "2026-06-17T00:00:04Z",
            "end_time": "2026-06-17T00:00:05Z",
            "file_path": r"C:\Users\Alice\private-repo\src\secret.py",
        },
        {
            "workflow_id": "wf-context",
            "session_id": "sess-context",
            "span_kind": "llm",
            "request_id": "req-3",
            "upstream_id": "worker-b",
            "upstream_count": 2,
            "prompt_tokens": 900,
            "output_tokens": 80,
            "prefix_hash": "repo-tools-v1",
            "cacheable_prefix_tokens_estimated": 700,
            "prefix_cache_hit": False,
            "prefill_ms": 90,
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
        },
        {
            "workflow_id": "wf-context",
            "session_id": "sess-context",
            "span_kind": "llm",
            "request_id": "req-4",
            "upstream_id": "worker-b",
            "upstream_count": 2,
            "prompt_tokens": 900,
            "output_tokens": 80,
            "prefix_hash": "repo-tools-v1",
            "cacheable_prefix_tokens_estimated": 700,
            "prefix_cache_misses": 1,
            "prefill_ms": 70,
            "duplicate_request_observed": True,
            "gpu_call_required": True,
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
        },
        {
            "workflow_id": "wf-context",
            "session_id": "sess-context",
            "span_kind": "llm",
            "request_id": "req-5",
            "upstream_id": "worker-b",
            "upstream_count": 2,
            "prompt_tokens": 900,
            "output_tokens": 80,
            "prefix_hash": "repo-tools-v1",
            "cacheable_prefix_tokens_estimated": 700,
            "response_cache_hit": True,
            "duplicate_request_observed": True,
            "gpu_call_required": False,
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
        },
    ]
    trace.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )
    return trace
