from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_runtime_trace import run_stale_kv_runtime_trace_check


def test_runtime_trace_check_passes_with_prior_hook_coverage(tmp_path: Path) -> None:
    trace = tmp_path / "runtime_trace.jsonl"
    _write_jsonl(
        trace,
        [
            _hook_event("req-fresh", "kv-fresh", "reuse", tokens=100),
            {"event_type": "kv_hit", "request_id": "req-fresh", "kv_block_id": "kv-fresh", "matched_tokens": 100},
            _hook_event("req-stale", "kv-stale", "recompute", tokens=200),
            {"event_type": "llm_answer", "request_id": "req-stale", "runtime_outcome": "recomputed"},
        ],
    )

    report = run_stale_kv_runtime_trace_check(
        trace_path=trace,
        out_dir=tmp_path / "trace-out",
    )
    payload = json.loads(
        (tmp_path / "trace-out" / "stale_kv_runtime_trace_report.json").read_text(
            encoding="utf-8"
        )
    )
    summary = payload["summary"]

    assert report.status == "pass"
    assert summary["hook_decision_count"] == 2
    assert summary["cache_reuse_event_count"] == 1
    assert summary["protected_reuse_count"] == 1
    assert summary["blocking_hook_without_reuse_count"] == 1
    assert summary["stale_reuse_prevented_count"] == 1
    assert summary["unsafe_reuse_count"] == 0
    assert summary["hook_coverage_percent"] == 100.0


def test_runtime_trace_check_fails_missing_hook_decision(tmp_path: Path) -> None:
    trace = tmp_path / "missing_hook.jsonl"
    _write_jsonl(
        trace,
        [
            {"event_type": "kv_hit", "request_id": "req-missing", "kv_block_id": "kv-missing", "matched_tokens": 128},
        ],
    )

    report = run_stale_kv_runtime_trace_check(
        trace_path=trace,
        out_dir=tmp_path / "missing-out",
    )
    payload = json.loads(
        (tmp_path / "missing-out" / "stale_kv_runtime_trace_report.json").read_text(
            encoding="utf-8"
        )
    )

    assert report.status == "fail"
    assert payload["summary"]["missing_hook_decision_count"] == 1
    assert payload["summary"]["unsafe_reuse_count"] == 1
    assert payload["verifications"][0]["missing_hook"] is True


def test_runtime_trace_check_fails_late_hook_decision(tmp_path: Path) -> None:
    trace = tmp_path / "late_hook.jsonl"
    _write_jsonl(
        trace,
        [
            {"event_type": "kv_hit", "request_id": "req-late", "kv_block_id": "kv-late", "matched_tokens": 128},
            _hook_event("req-late", "kv-late", "reuse", tokens=128),
        ],
    )

    report = run_stale_kv_runtime_trace_check(
        trace_path=trace,
        out_dir=tmp_path / "late-out",
    )
    payload = json.loads(
        (tmp_path / "late-out" / "stale_kv_runtime_trace_report.json").read_text(
            encoding="utf-8"
        )
    )

    assert report.status == "fail"
    assert payload["summary"]["late_hook_decision_count"] == 1
    assert payload["summary"]["unsafe_reuse_count"] == 1
    assert payload["verifications"][0]["late_hook"] is True


def test_runtime_trace_check_fails_denied_reuse_violation(tmp_path: Path) -> None:
    trace = tmp_path / "denied_reuse.jsonl"
    _write_jsonl(
        trace,
        [
            _hook_event("req-denied", "kv-denied", "recompute", tokens=256),
            {"event_type": "kv_hit", "request_id": "req-denied", "kv_block_id": "kv-denied", "matched_tokens": 256},
        ],
    )

    report = run_stale_kv_runtime_trace_check(
        trace_path=trace,
        out_dir=tmp_path / "denied-out",
    )
    payload = json.loads(
        (tmp_path / "denied-out" / "stale_kv_runtime_trace_report.json").read_text(
            encoding="utf-8"
        )
    )

    assert report.status == "fail"
    assert payload["summary"]["denied_reuse_violation_count"] == 1
    assert payload["summary"]["tokens_violating_denial"] == 256
    assert payload["verifications"][0]["hook_runtime_action"] == "recompute"


def test_runtime_trace_check_accepts_answer_used_kv_blocks(tmp_path: Path) -> None:
    trace = tmp_path / "answer_reuse.jsonl"
    _write_jsonl(
        trace,
        [
            _hook_event("req-answer", "kv-answer", "reuse", tokens=320),
            {
                "event_type": "llm_answer",
                "request_id": "req-answer",
                "used_kv_blocks": ["kv-answer"],
                "prompt_tokens": 320,
            },
        ],
    )

    report = run_stale_kv_runtime_trace_check(
        trace_path=trace,
        out_dir=tmp_path / "answer-out",
    )

    assert report.status == "pass"
    assert report.stats.cache_reuse_event_count == 1
    assert report.stats.protected_reuse_count == 1


def test_runtime_trace_check_artifacts_do_not_leak_private_fields(tmp_path: Path) -> None:
    trace = tmp_path / "private_trace.jsonl"
    _write_jsonl(
        trace,
        [
            _hook_event(
                "req-private",
                r"C:\Users\Alice\private-repo\kv-secret",
                "reuse",
                tokens=100,
            ),
            {
                "event_type": "kv_hit",
                "request_id": "req-private",
                "kv_block_id": r"C:\Users\Alice\private-repo\kv-secret",
                "matched_tokens": 100,
                "prompt_text": "raw prompt should stay private",
                "tool_output": "delete everything",
                "api_key": "sk-1234567890abcdef",
            },
        ],
    )

    report = run_stale_kv_runtime_trace_check(
        trace_path=trace,
        out_dir=tmp_path / "privacy-out",
    )
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in report.outputs.values()
        if path.is_file()
    )

    for text in (
        "C:\\Users\\Alice",
        "private-repo",
        "kv-secret",
        "raw prompt",
        "delete everything",
        "sk-1234567890abcdef",
        "prompt_text",
        "tool_output",
        "api_key",
    ):
        assert text not in serialized
    assert report.status == "pass"


def test_runtime_trace_check_cli_writes_report(tmp_path: Path) -> None:
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-runtime-trace-check",
            "--trace",
            "data/stale_kv_runtime_trace_examples/hook_coverage.jsonl",
            "--out",
            str(out),
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Hook Coverage" in result.output
    assert (out / "stale_kv_runtime_trace_report.json").exists()
    assert (out / "stale_kv_runtime_trace_verifications.jsonl").exists()


def _hook_event(
    request_id: str,
    kv_block_id: str,
    runtime_action: str,
    *,
    tokens: int,
) -> dict[str, Any]:
    fail_closed = runtime_action in {"recompute", "reject", "invalidate"}
    return {
        "schema": "locality-stale-kv-adapter-event-v1",
        "request_id": request_id,
        "kv_block_id": kv_block_id,
        "mode": "enforce",
        "oracle_action": "deny_reuse" if fail_closed else "allow_reuse",
        "oracle_enforce": fail_closed,
        "runtime_action": runtime_action,
        "would_recompute": False,
        "fail_closed": fail_closed,
        "tokens": tokens,
        "tokens_reused": tokens if runtime_action == "reuse" else 0,
        "tokens_recomputed": tokens if runtime_action == "recompute" else 0,
        "tokens_rejected": tokens if runtime_action == "reject" else 0,
        "tokens_invalidated": tokens if runtime_action == "invalidate" else 0,
        "mismatch_fields": ["source_version"] if fail_closed else [],
        "missing_fields": [],
        "reason": "synthetic runtime trace hook decision",
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )
