from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_capability_revocation import run_stale_kv_capability_revocation_check


def test_capability_revocation_revokes_old_blocks_and_allows_current_reads(tmp_path: Path) -> None:
    out = tmp_path / "revocation-out"

    report = run_stale_kv_capability_revocation_check(
        trace_path=Path("data/stale_kv_namespace_examples/capability_revocation.jsonl"),
        out_dir=out,
    )
    payload = json.loads(
        (out / "stale_kv_capability_revocation_report.json").read_text(encoding="utf-8")
    )
    summary = payload["summary"]

    assert report.status == "pass"
    assert summary["kv_write_count"] == 2
    assert summary["source_mutation_count"] == 1
    assert summary["revocation_count"] == 1
    assert summary["cache_read_event_count"] == 2
    assert summary["allowed_read_count"] == 2
    assert summary["post_revocation_read_count"] == 0
    assert summary["unknown_block_read_count"] == 0
    assert summary["tokens_revoked"] == 512


def test_capability_revocation_fails_on_read_after_revocation(tmp_path: Path) -> None:
    trace = tmp_path / "post_revocation_read.jsonl"
    _write_jsonl(
        trace,
        [
            {"event_type": "source_version", "source_id": "doc", "version": "v1"},
            _kv_write("kv-doc-v1", source_id="doc", source_version="v1", tokens=256),
            {"event_type": "source_mutation", "source_id": "doc", "version": "v2"},
            {"event_type": "llm_answer", "request_id": "req-stale", "used_kv_blocks": ["kv-doc-v1"]},
        ],
    )

    report = run_stale_kv_capability_revocation_check(
        trace_path=trace,
        out_dir=tmp_path / "fail-out",
    )

    assert report.status == "fail"
    assert report.stats.revocation_count == 1
    assert report.stats.post_revocation_read_count == 1
    assert report.stats.tokens_read_after_revocation == 256
    assert report.reads[0].revoked_before_read is True


def test_capability_revocation_fails_on_unknown_block_read(tmp_path: Path) -> None:
    trace = tmp_path / "unknown_read.jsonl"
    _write_jsonl(
        trace,
        [
            {
                "event_type": "llm_answer",
                "request_id": "req-unknown",
                "used_kv_blocks": ["kv-missing"],
            }
        ],
    )

    report = run_stale_kv_capability_revocation_check(
        trace_path=trace,
        out_dir=tmp_path / "unknown-out",
    )

    assert report.status == "fail"
    assert report.stats.unknown_block_read_count == 1
    assert report.reads[0].unknown_block is True


def test_capability_revocation_cli_writes_report(tmp_path: Path) -> None:
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-capability-revocation-check",
            "--trace",
            "data/stale_kv_namespace_examples/capability_revocation.jsonl",
            "--out",
            str(out),
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Capability Revocation" in result.output
    assert "Reads After Revocation" in result.output
    assert (out / "stale_kv_capability_revocation_report.json").exists()
    assert (out / "stale_kv_capability_revocations.jsonl").exists()
    assert (out / "stale_kv_capability_revocation_reads.jsonl").exists()


def test_capability_revocation_artifacts_do_not_leak_private_fields(tmp_path: Path) -> None:
    trace = tmp_path / "private_revocation.jsonl"
    private_source = r"C:\Users\Alice\private-repo\secret.py"
    private_kv = r"C:\Users\Alice\private-repo\kv-secret"
    _write_jsonl(
        trace,
        [
            {"event_type": "source_version", "source_id": private_source, "version": "v1-secret"},
            _kv_write(private_kv, source_id=private_source, source_version="v1-secret", tokens=128),
            {
                "event_type": "source_mutation",
                "source_id": private_source,
                "version": "v2-secret",
                "prompt_text": "raw prompt should stay private",
                "tool_output": "delete everything",
                "api_key": "sk-1234567890abcdef",
            },
        ],
    )

    report = run_stale_kv_capability_revocation_check(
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
        "secret.py",
        "kv-secret",
        "raw prompt",
        "delete everything",
        "sk-1234567890abcdef",
        "prompt_text",
        "tool_output",
        "api_key",
    ):
        assert text not in serialized
    assert report.status == "warn"


def _kv_write(
    kv_block_id: str,
    *,
    source_id: str,
    source_version: str,
    tokens: int,
) -> dict[str, Any]:
    return {
        "event_type": "kv_write",
        "kv_block_id": kv_block_id,
        "tokens": tokens,
        "source_refs": [
            {
                "source_id": source_id,
                "source_kind": "repo_file",
                "version": source_version,
            }
        ],
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )
