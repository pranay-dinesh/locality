from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_runtime_adjustment import run_stale_kv_runtime_adjustment_check


def test_runtime_adjustment_check_verifies_recompute_reject_invalidate(tmp_path: Path) -> None:
    trace = tmp_path / "adjustments.jsonl"
    _write_jsonl(
        trace,
        [
            _hook_event("req-recompute", "kv-recompute", "recompute", tokens=512),
            {
                "event_type": "llm_answer",
                "request_id": "req-recompute",
                "runtime_outcome": "recomputed",
                "recompute_tokens": 512,
            },
            _hook_event("req-reject", "kv-reject", "reject", tokens=256),
            {
                "event_type": "request_rejected",
                "request_id": "req-reject",
                "status_code": 409,
                "runtime_outcome": "rejected",
            },
            _hook_event("req-invalidate", "kv-invalidate", "invalidate", tokens=128),
            {
                "event_type": "kv_evict",
                "request_id": "req-invalidate",
                "kv_block_id": "kv-invalidate",
                "runtime_outcome": "invalidated",
            },
        ],
    )

    report = run_stale_kv_runtime_adjustment_check(
        trace_path=trace,
        out_dir=tmp_path / "adjustment-out",
    )
    payload = json.loads(
        (
            tmp_path
            / "adjustment-out"
            / "stale_kv_runtime_adjustment_report.json"
        ).read_text(encoding="utf-8")
    )
    summary = payload["summary"]

    assert report.status == "pass"
    assert summary["adjustment_required_count"] == 3
    assert summary["adjustment_verified_count"] == 3
    assert summary["adjustment_missing_count"] == 0
    assert summary["denied_reuse_violation_count"] == 0
    assert summary["recompute_verified_count"] == 1
    assert summary["reject_verified_count"] == 1
    assert summary["invalidate_verified_count"] == 1
    assert summary["tokens_adjusted"] == 896


def test_runtime_adjustment_check_fails_missing_recompute_evidence(tmp_path: Path) -> None:
    trace = tmp_path / "missing_recompute.jsonl"
    _write_jsonl(trace, [_hook_event("req-missing", "kv-missing", "recompute", tokens=320)])

    report = run_stale_kv_runtime_adjustment_check(
        trace_path=trace,
        out_dir=tmp_path / "missing-out",
    )
    payload = json.loads(
        (
            tmp_path
            / "missing-out"
            / "stale_kv_runtime_adjustment_report.json"
        ).read_text(encoding="utf-8")
    )

    assert report.status == "fail"
    assert payload["summary"]["adjustment_missing_count"] == 1
    assert payload["summary"]["unsafe_adjustment_count"] == 1
    assert payload["verifications"][0]["missing_adjustment"] is True


def test_runtime_adjustment_check_fails_reuse_after_blocking_action(tmp_path: Path) -> None:
    trace = tmp_path / "reuse_after_denial.jsonl"
    _write_jsonl(
        trace,
        [
            _hook_event("req-denied", "kv-denied", "recompute", tokens=640),
            {
                "event_type": "llm_answer",
                "request_id": "req-denied",
                "runtime_outcome": "recomputed",
                "recompute_tokens": 640,
            },
            {
                "event_type": "kv_hit",
                "request_id": "req-denied",
                "kv_block_id": "kv-denied",
                "matched_tokens": 640,
            },
        ],
    )

    report = run_stale_kv_runtime_adjustment_check(
        trace_path=trace,
        out_dir=tmp_path / "denial-out",
    )
    payload = json.loads(
        (
            tmp_path
            / "denial-out"
            / "stale_kv_runtime_adjustment_report.json"
        ).read_text(encoding="utf-8")
    )

    assert report.status == "fail"
    assert payload["summary"]["denied_reuse_violation_count"] == 1
    assert payload["summary"]["tokens_violating_denial"] == 640
    assert payload["verifications"][0]["denied_reuse_violation"] is True


def test_runtime_adjustment_check_warns_when_no_blocking_actions(tmp_path: Path) -> None:
    trace = tmp_path / "no_blocking.jsonl"
    _write_jsonl(
        trace,
        [
            _hook_event("req-fresh", "kv-fresh", "reuse", tokens=128),
            {"event_type": "kv_hit", "request_id": "req-fresh", "kv_block_id": "kv-fresh"},
        ],
    )

    report = run_stale_kv_runtime_adjustment_check(
        trace_path=trace,
        out_dir=tmp_path / "warn-out",
    )

    assert report.status == "warn"
    assert report.stats.adjustment_required_count == 0


def test_runtime_adjustment_check_artifacts_do_not_leak_private_fields(tmp_path: Path) -> None:
    trace = tmp_path / "private_adjustment.jsonl"
    _write_jsonl(
        trace,
        [
            _hook_event(
                "req-private",
                r"C:\Users\Alice\private-repo\kv-secret",
                "recompute",
                tokens=100,
            ),
            {
                "event_type": "llm_answer",
                "request_id": "req-private",
                "runtime_outcome": "recomputed",
                "recompute_tokens": 100,
                "prompt_text": "raw prompt should stay private",
                "tool_output": "delete everything",
                "api_key": "sk-1234567890abcdef",
            },
        ],
    )

    report = run_stale_kv_runtime_adjustment_check(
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


def test_runtime_adjustment_check_cli_writes_report(tmp_path: Path) -> None:
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-runtime-adjustment-check",
            "--trace",
            "data/stale_kv_runtime_trace_examples/adjustment_evidence.jsonl",
            "--out",
            str(out),
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Adjustments Verified" in result.output
    assert (out / "stale_kv_runtime_adjustment_report.json").exists()
    assert (out / "stale_kv_runtime_adjustment_verifications.jsonl").exists()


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
        "reason": "synthetic runtime adjustment hook decision",
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )
