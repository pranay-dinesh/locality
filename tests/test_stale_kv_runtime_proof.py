from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_runtime_proof import run_stale_kv_runtime_proof_packet


def test_runtime_proof_packet_passes_and_writes_manifest(tmp_path: Path) -> None:
    out = tmp_path / "proof-out"

    report = run_stale_kv_runtime_proof_packet(
        trace_path=Path("data/stale_kv_runtime_trace_examples/runtime_proof.jsonl"),
        out_dir=out,
    )
    payload = json.loads((out / "stale_kv_runtime_proof_packet.json").read_text(encoding="utf-8"))
    claim = json.loads((out / "claim.json").read_text(encoding="utf-8"))
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))

    assert report.status == "pass"
    assert payload["status"] == "pass"
    assert claim["status"] == "pass"
    assert claim["claim"]["pre_reuse_hook_invocation"] == "pass"
    assert claim["claim"]["blocking_action_obedience"] == "pass"
    assert claim["summary"]["hook_coverage_percent"] == 100.0
    assert claim["summary"]["adjustment_verification_percent"] == 100.0
    assert claim["summary"]["unsafe_reuse_count"] == 0
    assert claim["summary"]["adjustment_missing_count"] == 0
    assert manifest["schema"] == "locality-stale-kv-runtime-proof-manifest-v1"
    assert manifest["artifacts"]["json"]["name"] == "stale_kv_runtime_proof_packet.json"
    assert manifest["artifacts"]["claim_json"]["name"] == "claim.json"
    assert manifest["artifacts"]["runtime_trace_json"]["sha256"]
    assert manifest["artifacts"]["runtime_adjustment_json"]["sha256"]


def test_runtime_proof_packet_fails_when_adjustment_is_missing(tmp_path: Path) -> None:
    trace = tmp_path / "missing_adjustment.jsonl"
    _write_jsonl(
        trace,
        [
            _hook_event("req-fresh", "kv-fresh", "reuse", tokens=128),
            {"event_type": "kv_hit", "request_id": "req-fresh", "kv_block_id": "kv-fresh"},
            _hook_event("req-missing", "kv-missing", "recompute", tokens=320),
        ],
    )

    report = run_stale_kv_runtime_proof_packet(
        trace_path=trace,
        out_dir=tmp_path / "missing-out",
    )

    assert report.status == "fail"
    assert report.trace_report.status == "pass"
    assert report.adjustment_report.status == "fail"
    assert report.claim["summary"]["adjustment_missing_count"] == 1
    assert report.claim["summary"]["tokens_missing_adjustment"] == 320


def test_runtime_proof_packet_fails_when_hook_is_missing(tmp_path: Path) -> None:
    trace = tmp_path / "missing_hook.jsonl"
    _write_jsonl(
        trace,
        [
            {
                "event_type": "kv_hit",
                "request_id": "req-missing",
                "kv_block_id": "kv-missing",
                "matched_tokens": 256,
            },
        ],
    )

    report = run_stale_kv_runtime_proof_packet(
        trace_path=trace,
        out_dir=tmp_path / "missing-hook-out",
    )

    assert report.status == "fail"
    assert report.trace_report.status == "fail"
    assert report.claim["summary"]["missing_hook_decision_count"] == 1
    assert report.claim["summary"]["unsafe_reuse_count"] == 1


def test_runtime_proof_cli_writes_packet(tmp_path: Path) -> None:
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-runtime-proof",
            "--trace",
            "data/stale_kv_runtime_trace_examples/runtime_proof.jsonl",
            "--out",
            str(out),
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Runtime Proof" in result.output
    assert "Claim:" in result.output
    assert (out / "stale_kv_runtime_proof_packet.json").exists()
    assert (out / "claim.json").exists()
    assert (out / "manifest.json").exists()


def test_runtime_proof_artifacts_do_not_leak_private_fields(tmp_path: Path) -> None:
    trace = tmp_path / "private_proof.jsonl"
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
            _hook_event("req-recompute", "kv-recompute", "recompute", tokens=80),
            {
                "event_type": "llm_answer",
                "request_id": "req-recompute",
                "runtime_outcome": "recomputed",
                "recompute_tokens": 80,
                "messages": [{"role": "user", "content": "secret"}],
            },
        ],
    )

    report = run_stale_kv_runtime_proof_packet(
        trace_path=trace,
        out_dir=tmp_path / "privacy-out",
    )
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in _all_outputs(report)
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
        "messages",
    ):
        assert text not in serialized
    assert report.status == "pass"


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
        "reason": "synthetic runtime proof hook decision",
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )


def _all_outputs(report: Any) -> tuple[Path, ...]:
    return (
        *report.outputs.values(),
        *report.trace_report.outputs.values(),
        *report.adjustment_report.outputs.values(),
    )
