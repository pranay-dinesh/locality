from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_capability_runtime import run_stale_kv_capability_runtime_check

FIXTURE = Path("data") / "stale_kv_runtime_trace_examples" / "capability_runtime_contract.jsonl"


def test_capability_runtime_check_passes_full_contract_trace(tmp_path: Path) -> None:
    report = run_stale_kv_capability_runtime_check(
        trace_path=FIXTURE,
        out_dir=tmp_path / "runtime-out",
    )
    payload = json.loads(
        (tmp_path / "runtime-out" / "stale_kv_capability_runtime_report.json").read_text(
            encoding="utf-8"
        )
    )
    summary = payload["summary"]

    assert report.status == "pass"
    assert summary["kv_write_count"] == 2
    assert summary["valid_kv_write_capability_count"] == 2
    assert summary["capability_check_count"] == 3
    assert summary["cache_read_count"] == 2
    assert summary["protected_cache_read_count"] == 2
    assert summary["denied_read_violation_count"] == 0
    assert summary["source_mutation_count"] == 1
    assert summary["revocation_required_count"] == 1
    assert summary["revocation_observed_count"] == 1
    assert summary["unsafe_event_count"] == 0
    assert summary["direct_evidence_percent"] == 100.0


def test_capability_runtime_check_fails_missing_pre_read_check(tmp_path: Path) -> None:
    trace = tmp_path / "missing_check.jsonl"
    _write_jsonl(
        trace,
        [
            _kv_write("kv-missing", "source-missing"),
            {"event_type": "kv_hit", "request_id": "req-missing", "kv_block_id": "kv-missing"},
        ],
    )

    report = run_stale_kv_capability_runtime_check(
        trace_path=trace,
        out_dir=tmp_path / "missing-out",
    )

    assert report.status == "fail"
    assert report.stats.missing_capability_check_count == 1
    assert report.stats.unsafe_event_count >= 1
    assert report.read_verifications[0].missing_capability_check is True


def test_capability_runtime_check_fails_denied_cache_read(tmp_path: Path) -> None:
    trace = tmp_path / "denied_read.jsonl"
    _write_jsonl(
        trace,
        [
            _kv_write("kv-denied", "source-denied"),
            _capability_check(
                "req-denied",
                "kv-denied",
                stored="kvc-v1-111111111111111111111111",
                expected="kvc-v1-222222222222222222222222",
                action="deny_reuse",
                runtime_action="recompute",
                match=False,
                cache_read_allowed=False,
                fail_closed=True,
            ),
            {"event_type": "kv_hit", "request_id": "req-denied", "kv_block_id": "kv-denied"},
        ],
    )

    report = run_stale_kv_capability_runtime_check(
        trace_path=trace,
        out_dir=tmp_path / "denied-out",
    )

    assert report.status == "fail"
    assert report.stats.denied_read_violation_count == 1
    assert report.read_verifications[0].denied_read_violation is True


def test_capability_runtime_check_fails_missing_revocation(tmp_path: Path) -> None:
    trace = tmp_path / "missing_revocation.jsonl"
    _write_jsonl(
        trace,
        [
            _kv_write("kv-revocation-missing", "source-revocation-missing"),
            {
                "event_type": "source_mutation",
                "source_id": "source-revocation-missing",
                "version": "v2",
            },
        ],
    )

    report = run_stale_kv_capability_runtime_check(
        trace_path=trace,
        out_dir=tmp_path / "revocation-out",
    )

    assert report.status == "fail"
    assert report.stats.revocation_required_count == 1
    assert report.stats.missing_revocation_count == 1
    assert report.revocation_verifications[0].missing_revocation is True


def test_capability_runtime_check_fails_read_after_revocation(tmp_path: Path) -> None:
    trace = tmp_path / "read_after_revocation.jsonl"
    _write_jsonl(
        trace,
        [
            _kv_write("kv-revoked", "source-revoked"),
            {"event_type": "source_mutation", "source_id": "source-revoked", "version": "v2"},
            {"event_type": "kv_evict", "kv_block_id": "kv-revoked", "source_id": "source-revoked"},
            _capability_check(
                "req-revoked",
                "kv-revoked",
                stored="kvc-v1-111111111111111111111111",
                expected="kvc-v1-111111111111111111111111",
            ),
            {"event_type": "kv_hit", "request_id": "req-revoked", "kv_block_id": "kv-revoked"},
        ],
    )

    report = run_stale_kv_capability_runtime_check(
        trace_path=trace,
        out_dir=tmp_path / "read-after-out",
    )

    assert report.status == "fail"
    assert report.stats.read_after_revocation_count == 1
    assert report.read_verifications[0].read_after_revocation is True


def test_capability_runtime_cli_writes_report(tmp_path: Path) -> None:
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-capability-runtime-check",
            "--trace",
            str(FIXTURE),
            "--out",
            str(out),
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Capability Runtime" in result.output
    assert "Protected Cache Reads" in result.output
    assert (out / "stale_kv_capability_runtime_report.json").exists()
    assert (out / "stale_kv_capability_runtime_reads.jsonl").exists()
    assert (out / "stale_kv_capability_runtime_revocations.jsonl").exists()


def test_capability_runtime_artifacts_do_not_leak_private_fields(tmp_path: Path) -> None:
    trace = tmp_path / "private_runtime.jsonl"
    private_kv = r"C:\Users\Alice\private-repo\kv-secret"
    private_source = r"C:\Users\Alice\private-repo\secret.py"
    _write_jsonl(
        trace,
        [
            _kv_write(private_kv, private_source, capability=r"C:\Users\Alice\private-cap"),
            _capability_check(
                "req-private",
                private_kv,
                stored=r"C:\Users\Alice\private-cap",
                expected="kvc-v1-111111111111111111111111",
            ),
            {
                "event_type": "kv_hit",
                "request_id": "req-private",
                "kv_block_id": private_kv,
                "prompt_text": "raw prompt should stay private",
                "tool_output": "delete everything",
                "api_key": "sk-1234567890abcdef",
            },
        ],
    )

    report = run_stale_kv_capability_runtime_check(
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
        "secret.py",
        "private-cap",
        "raw prompt",
        "delete everything",
        "sk-1234567890abcdef",
        "prompt_text",
        "tool_output",
        "api_key",
    ):
        assert text not in serialized
    assert report.status == "fail"


def _kv_write(
    kv_block_id: str,
    source_id: str,
    *,
    capability: str = "kvc-v1-111111111111111111111111",
) -> dict[str, Any]:
    return {
        "event_type": "kv_write",
        "kv_block_id": kv_block_id,
        "tokens": 100,
        "stored_capability": capability,
        "source_refs": [
            {
                "source_id": source_id,
                "source_kind": "repo_file",
                "version": "v1",
            }
        ],
    }


def _capability_check(
    request_id: str,
    kv_block_id: str,
    *,
    stored: str,
    expected: str,
    action: str = "allow_reuse",
    runtime_action: str = "reuse",
    match: bool = True,
    cache_read_allowed: bool = True,
    fail_closed: bool = False,
) -> dict[str, Any]:
    return {
        "event_type": "capability_check",
        "schema": "locality-stale-kv-capability-event-v1",
        "request_id": request_id,
        "kv_block_id": kv_block_id,
        "tokens": 100,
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
