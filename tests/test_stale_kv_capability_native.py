from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_capability_native import run_stale_kv_capability_native_bridge

DEFAULT_CONTRACT = Path("configs") / "stale_kv" / "freshness_contract.yaml"


def test_capability_native_bridge_normalizes_and_proves_live_logs(tmp_path: Path) -> None:
    native_events = tmp_path / "native.jsonl"
    capability_events = tmp_path / "capability.jsonl"
    _write_jsonl(native_events, _native_pass_events())
    _write_jsonl(capability_events, _capability_pass_events())

    report = run_stale_kv_capability_native_bridge(
        native_events_path=native_events,
        capability_events_path=capability_events,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "bridge-out",
    )
    payload = json.loads(
        (tmp_path / "bridge-out" / "stale_kv_capability_native_report.json").read_text(
            encoding="utf-8"
        )
    )
    trace_text = (tmp_path / "bridge-out" / "stale_kv_capability_native_trace.jsonl").read_text(
        encoding="utf-8"
    )

    assert report.status == "pass"
    assert payload["summary"]["native_event_count"] == 7
    assert payload["summary"]["capability_event_count"] == 3
    assert payload["summary"]["native_kv_write_count"] == 2
    assert payload["summary"]["native_cache_read_count"] == 2
    assert payload["summary"]["native_evict_count"] == 1
    assert payload["summary"]["capability_check_count"] == 3
    assert payload["summary"]["proof_status"] == "pass"
    assert "kv-doc-v1" not in trace_text
    assert "doc-live" not in trace_text
    assert "direct_runtime_cache_hit_event" in trace_text
    assert (tmp_path / "bridge-out" / "proof" / "claim.json").exists()


def test_capability_native_bridge_fails_when_capability_log_missing_read_guard(
    tmp_path: Path,
) -> None:
    native_events = tmp_path / "native_missing_guard.jsonl"
    capability_events = tmp_path / "capability_missing_guard.jsonl"
    _write_jsonl(native_events, [_kv_store(ts=1), _kv_hit(ts=3)])
    _write_jsonl(capability_events, [])

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-capability-native-bridge",
            "--native-events",
            str(native_events),
            "--capability-events",
            str(capability_events),
            "--out",
            str(tmp_path / "missing-cli-out"),
            "--strict",
        ],
    )

    assert result.exit_code == 2
    assert "capability hook events" in result.output


def test_capability_native_bridge_fails_when_proof_rejects_missing_check(
    tmp_path: Path,
) -> None:
    native_events = tmp_path / "native_missing_check.jsonl"
    capability_events = tmp_path / "capability_irrelevant.jsonl"
    _write_jsonl(native_events, [_kv_store(ts=1), _kv_hit(ts=3)])
    _write_jsonl(
        capability_events,
        [
            _capability_check(
                ts=2,
                request_id="req-other",
                kv_block_id="kv-other",
                stored="kvc-v1-999999999999999999999999",
                expected="kvc-v1-999999999999999999999999",
            )
        ],
    )

    report = run_stale_kv_capability_native_bridge(
        native_events_path=native_events,
        capability_events_path=capability_events,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "missing-out",
    )

    assert report.status == "fail"
    assert report.proof_report.status == "fail"
    assert report.proof_report.capability_runtime_report.stats.missing_capability_check_count == 1


def test_capability_native_bridge_cli_writes_report(tmp_path: Path) -> None:
    native_events = tmp_path / "native_cli.jsonl"
    capability_events = tmp_path / "capability_cli.jsonl"
    _write_jsonl(native_events, _native_pass_events())
    _write_jsonl(capability_events, _capability_pass_events())
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-capability-native-bridge",
            "--native-events",
            str(native_events),
            "--capability-events",
            str(capability_events),
            "--out",
            str(out),
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Native Bridge" in result.output
    assert "Nested Proof" in result.output
    assert (out / "stale_kv_capability_native_report.json").exists()
    assert (out / "stale_kv_capability_native_trace.jsonl").exists()
    assert (out / "proof" / "stale_kv_capability_proof_packet.json").exists()


def test_capability_native_bridge_artifacts_do_not_leak_private_fields(tmp_path: Path) -> None:
    native_events = tmp_path / "native_private.jsonl"
    capability_events = tmp_path / "capability_private.jsonl"
    private_kv = r"C:\Users\Alice\private-repo\kv-secret"
    private_source = r"C:\Users\Alice\private-repo\secret.py"
    _write_jsonl(
        native_events,
        [
            {
                **_kv_store(ts=1, kv_block_id=private_kv, source_id=private_source),
                "prompt_text": "raw prompt should stay private",
                "authorization": "Bearer sk-1234567890abcdef",
            },
            {
                **_kv_hit(ts=3, kv_block_id=private_kv),
                "tool_output": "delete everything",
                "messages": [{"role": "user", "content": "secret"}],
            },
        ],
    )
    _write_jsonl(
        capability_events,
        [
            _capability_check(
                ts=2,
                request_id="req-live-fresh",
                kv_block_id=private_kv,
                stored="kvc-v1-111111111111111111111111",
                expected="kvc-v1-111111111111111111111111",
            )
        ],
    )

    report = run_stale_kv_capability_native_bridge(
        native_events_path=native_events,
        capability_events_path=capability_events,
        contract_path=DEFAULT_CONTRACT,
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
        "secret.py",
        "raw prompt should stay private",
        "delete everything",
        "sk-1234567890abcdef",
        "prompt_text",
        "tool_output",
        "messages",
    ):
        assert text not in serialized
    assert report.status == "warn"


def _native_pass_events() -> list[dict[str, Any]]:
    return [
        _kv_store(ts=1, kv_block_id="kv-doc-v1", source_id="doc-live", tokens=256),
        _kv_hit(ts=3, request_id="req-live-fresh", kv_block_id="kv-doc-v1", tokens=256),
        {
            "timestamp_ms": 5,
            "event_type": "llm_answer",
            "request_id": "req-live-stale",
            "kv_block_id": "kv-doc-v1",
            "runtime_outcome": "recomputed",
            "recompute_tokens": 640,
        },
        {
            "timestamp_ms": 6,
            "event_type": "source_mutation",
            "source_id": "doc-live",
            "source_kind": "repo_file",
            "version": "v2",
        },
        {"timestamp_ms": 7, "event_type": "kv_evict", "kv_block_id": "kv-doc-v1", "source_id": "doc-live"},
        _kv_store(
            ts=8,
            kv_block_id="kv-doc-v2",
            source_id="doc-live",
            capability="kvc-v1-333333333333333333333333",
            version="v2",
            tokens=128,
        ),
        _kv_hit(ts=10, request_id="req-live-current", kv_block_id="kv-doc-v2", tokens=128),
    ]


def _capability_pass_events() -> list[dict[str, Any]]:
    return [
        _capability_check(
            ts=2,
            request_id="req-live-fresh",
            kv_block_id="kv-doc-v1",
            stored="kvc-v1-111111111111111111111111",
            expected="kvc-v1-111111111111111111111111",
            tokens=256,
        ),
        _capability_check(
            ts=4,
            request_id="req-live-stale",
            kv_block_id="kv-doc-v1",
            stored="kvc-v1-111111111111111111111111",
            expected="kvc-v1-222222222222222222222222",
            action="deny_reuse",
            runtime_action="recompute",
            match=False,
            cache_read_allowed=False,
            fail_closed=True,
            tokens=640,
        ),
        _capability_check(
            ts=9,
            request_id="req-live-current",
            kv_block_id="kv-doc-v2",
            stored="kvc-v1-333333333333333333333333",
            expected="kvc-v1-333333333333333333333333",
            tokens=128,
        ),
    ]


def _kv_store(
    *,
    ts: int,
    request_id: str = "req-warm",
    kv_block_id: str = "kv-doc-v1",
    source_id: str = "doc-live",
    capability: str = "kvc-v1-111111111111111111111111",
    version: str = "v1",
    tokens: int = 100,
) -> dict[str, Any]:
    return {
        "timestamp_ms": ts,
        "event_type": "kv_store",
        "request_id": request_id,
        "kv_block_id": kv_block_id,
        "tokens": tokens,
        "runtime": "vllm",
        "stored_capability": capability,
        "source_refs": [{"source_id": source_id, "source_kind": "repo_file", "version": version}],
    }


def _kv_hit(
    *,
    ts: int,
    request_id: str = "req-live-fresh",
    kv_block_id: str = "kv-doc-v1",
    tokens: int = 100,
) -> dict[str, Any]:
    return {
        "timestamp_ms": ts,
        "event_type": "kv_hit",
        "request_id": request_id,
        "kv_block_id": kv_block_id,
        "matched_tokens": tokens,
        "runtime": "vllm",
    }


def _capability_check(
    *,
    ts: int,
    request_id: str,
    kv_block_id: str,
    stored: str,
    expected: str,
    action: str = "allow_reuse",
    runtime_action: str = "reuse",
    match: bool = True,
    cache_read_allowed: bool = True,
    fail_closed: bool = False,
    tokens: int = 100,
) -> dict[str, Any]:
    return {
        "timestamp_ms": ts,
        "event_type": "capability_check",
        "schema": "locality-stale-kv-capability-event-v1",
        "request_id": request_id,
        "kv_block_id": kv_block_id,
        "tokens": tokens,
        "capability_action": action,
        "runtime_action": runtime_action,
        "stored_capability": stored,
        "expected_capability": expected,
        "capability_match": match,
        "cache_read_allowed": cache_read_allowed,
        "fail_closed": fail_closed,
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )


def _all_outputs(report: Any) -> tuple[Path, ...]:
    return (
        *report.outputs.values(),
        *report.proof_report.outputs.values(),
        *report.proof_report.capability_runtime_report.outputs.values(),
        *report.proof_report.runtime_proof_report.outputs.values(),
        *report.proof_report.runtime_proof_report.trace_report.outputs.values(),
        *report.proof_report.runtime_proof_report.adjustment_report.outputs.values(),
    )
