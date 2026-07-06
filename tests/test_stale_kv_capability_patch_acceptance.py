from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_capability_patch_acceptance import (
    run_stale_kv_capability_patch_acceptance,
)

DEFAULT_CONTRACT = Path("configs") / "stale_kv" / "freshness_contract.yaml"


def test_capability_patch_acceptance_passes_complete_runtime_logs(tmp_path: Path) -> None:
    native_events = tmp_path / "native.jsonl"
    capability_events = tmp_path / "capability.jsonl"
    _write_jsonl(native_events, _native_pass_events())
    _write_jsonl(capability_events, _capability_pass_events())

    report = run_stale_kv_capability_patch_acceptance(
        native_events_path=native_events,
        capability_events_path=capability_events,
        contract_path=DEFAULT_CONTRACT,
        runtime="vllm",
        out_dir=tmp_path / "acceptance-out",
    )
    payload = json.loads(
        (tmp_path / "acceptance-out" / "stale_kv_capability_patch_acceptance.json").read_text(
            encoding="utf-8"
        )
    )
    manifest = json.loads(
        (tmp_path / "acceptance-out" / "manifest.json").read_text(encoding="utf-8")
    )

    assert report.status == "pass"
    assert payload["runtime"] == "vllm"
    assert payload["summary"]["missing_event_types"] == []
    assert payload["summary"]["runtime_label_count"] == 2
    assert payload["summary"]["nested_bridge_status"] == "pass"
    assert payload["summary"]["nested_proof_status"] == "pass"
    assert (tmp_path / "acceptance-out" / "native_bridge" / "proof" / "claim.json").exists()
    assert set(manifest["artifacts"]) == {
        "stale_kv_capability_patch_acceptance.json",
        "stale_kv_capability_patch_acceptance.md",
    }
    for name, metadata in manifest["artifacts"].items():
        payload_bytes = (tmp_path / "acceptance-out" / name).read_bytes()
        assert metadata["sha256"] == hashlib.sha256(payload_bytes).hexdigest()
        assert metadata["size_bytes"] == len(payload_bytes)


def test_capability_patch_acceptance_fails_incomplete_runtime_logs(tmp_path: Path) -> None:
    native_events = tmp_path / "native_incomplete.jsonl"
    capability_events = tmp_path / "capability_incomplete.jsonl"
    _write_jsonl(native_events, [_kv_store(ts=1), _kv_hit(ts=3)])
    _write_jsonl(
        capability_events,
        [
            _capability_check(
                ts=2,
                request_id="req-live-fresh",
                kv_block_id="kv-doc-v1",
                stored="kvc-v1-111111111111111111111111",
                expected="kvc-v1-111111111111111111111111",
            )
        ],
    )

    report = run_stale_kv_capability_patch_acceptance(
        native_events_path=native_events,
        capability_events_path=capability_events,
        contract_path=DEFAULT_CONTRACT,
        runtime="vllm",
        out_dir=tmp_path / "incomplete-out",
    )

    assert report.status == "fail"
    assert set(report.stats.missing_event_types) >= {"llm_answer", "source_mutation", "kv_evict"}


def test_capability_patch_acceptance_cli_writes_report(tmp_path: Path) -> None:
    native_events = tmp_path / "native_cli.jsonl"
    capability_events = tmp_path / "capability_cli.jsonl"
    _write_jsonl(native_events, _native_pass_events())
    _write_jsonl(capability_events, _capability_pass_events())
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-capability-patch-acceptance",
            "--native-events",
            str(native_events),
            "--capability-events",
            str(capability_events),
            "--runtime",
            "vllm",
            "--out",
            str(out),
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Patch Acceptance" in result.output
    assert "Nested Proof" in result.output
    assert (out / "stale_kv_capability_patch_acceptance.json").exists()
    assert (out / "native_bridge" / "stale_kv_capability_native_trace.jsonl").exists()
    assert (out / "manifest.json").exists()


def test_capability_patch_acceptance_strict_fails_incomplete_logs(tmp_path: Path) -> None:
    native_events = tmp_path / "native_strict.jsonl"
    capability_events = tmp_path / "capability_strict.jsonl"
    _write_jsonl(native_events, [_kv_store(ts=1), _kv_hit(ts=3)])
    _write_jsonl(
        capability_events,
        [
            _capability_check(
                ts=2,
                request_id="req-live-fresh",
                kv_block_id="kv-doc-v1",
                stored="kvc-v1-111111111111111111111111",
                expected="kvc-v1-111111111111111111111111",
            )
        ],
    )

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-capability-patch-acceptance",
            "--native-events",
            str(native_events),
            "--capability-events",
            str(capability_events),
            "--runtime",
            "vllm",
            "--out",
            str(tmp_path / "strict-out"),
            "--strict",
        ],
    )

    assert result.exit_code == 2
    assert "Missing Events" in result.output


def test_capability_patch_acceptance_artifacts_do_not_leak_private_fields(
    tmp_path: Path,
) -> None:
    native_events = tmp_path / "native_private.jsonl"
    capability_events = tmp_path / "capability_private.jsonl"
    private_kv = r"C:\Users\Alice\private-repo\kv-secret"
    private_source = r"C:\Users\Alice\private-repo\secret.py"
    rows = _native_pass_events(kv_block_id=private_kv, source_id=private_source)
    rows[0]["prompt_text"] = "raw prompt should stay private"
    rows[1]["tool_output"] = "delete everything"
    rows[2]["authorization"] = "Bearer sk-1234567890abcdef"
    _write_jsonl(native_events, rows)
    _write_jsonl(
        capability_events,
        _capability_pass_events(kv_block_id=private_kv),
    )

    report = run_stale_kv_capability_patch_acceptance(
        native_events_path=native_events,
        capability_events_path=capability_events,
        contract_path=DEFAULT_CONTRACT,
        runtime="vllm",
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


def _native_pass_events(
    *,
    kv_block_id: str = "kv-doc-v1",
    source_id: str = "doc-live",
) -> list[dict[str, Any]]:
    return [
        _kv_store(ts=1, kv_block_id=kv_block_id, source_id=source_id, tokens=256),
        _kv_hit(ts=3, request_id="req-live-fresh", kv_block_id=kv_block_id, tokens=256),
        {
            "timestamp_ms": 5,
            "event_type": "llm_answer",
            "request_id": "req-live-stale",
            "kv_block_id": kv_block_id,
            "runtime_outcome": "recomputed",
            "recompute_tokens": 640,
        },
        {
            "timestamp_ms": 6,
            "event_type": "source_mutation",
            "source_id": source_id,
            "source_kind": "repo_file",
            "version": "v2",
        },
        {
            "timestamp_ms": 7,
            "event_type": "kv_evict",
            "kv_block_id": kv_block_id,
            "source_id": source_id,
        },
        _kv_store(
            ts=8,
            kv_block_id="kv-doc-v2",
            source_id=source_id,
            capability="kvc-v1-333333333333333333333333",
            version="v2",
            tokens=128,
        ),
        _kv_hit(ts=10, request_id="req-live-current", kv_block_id="kv-doc-v2", tokens=128),
    ]


def _capability_pass_events(*, kv_block_id: str = "kv-doc-v1") -> list[dict[str, Any]]:
    return [
        _capability_check(
            ts=2,
            request_id="req-live-fresh",
            kv_block_id=kv_block_id,
            stored="kvc-v1-111111111111111111111111",
            expected="kvc-v1-111111111111111111111111",
            tokens=256,
        ),
        _capability_check(
            ts=4,
            request_id="req-live-stale",
            kv_block_id=kv_block_id,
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
    kv_block_id: str = "kv-doc-v1",
    source_id: str = "doc-live",
    capability: str = "kvc-v1-111111111111111111111111",
    version: str = "v1",
    tokens: int = 100,
) -> dict[str, Any]:
    return {
        "timestamp_ms": ts,
        "event_type": "kv_store",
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
        *report.native_bridge_report.outputs.values(),
        *report.native_bridge_report.proof_report.outputs.values(),
        *report.native_bridge_report.proof_report.capability_runtime_report.outputs.values(),
        *report.native_bridge_report.proof_report.runtime_proof_report.outputs.values(),
    )
