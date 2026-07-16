from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_lmcache_persistence import (
    run_stale_kv_lmcache_persistence_check,
)

DEFAULT_CONTRACT = Path("configs") / "stale_kv" / "freshness_contract.yaml"
DEFAULT_REQUESTS = (
    Path("data") / "stale_kv_lmcache_examples" / "fresh_then_stale_requests.jsonl"
)


def test_lmcache_persistence_reloads_capability_and_denies_stale_reuse(
    tmp_path: Path,
) -> None:
    report = run_stale_kv_lmcache_persistence_check(
        request_path=DEFAULT_REQUESTS,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "persistence-out",
    )
    payload = json.loads(
        (tmp_path / "persistence-out" / "stale_kv_lmcache_persistence_report.json").read_text(
            encoding="utf-8"
        )
    )
    snapshot = json.loads(
        (tmp_path / "persistence-out" / "lmcache_persistent_store_snapshot.json").read_text(
            encoding="utf-8"
        )
    )
    native_events = [
        json.loads(line)
        for line in (tmp_path / "persistence-out" / "lmcache_persistence_native_events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    manifest = json.loads(
        (tmp_path / "persistence-out" / "manifest.json").read_text(encoding="utf-8")
    )

    assert report.status == "pass"
    assert report.acceptance_report.status == "pass"
    assert payload["summary"]["restart_count"] == 1
    assert payload["summary"]["persisted_block_count"] == 1
    assert payload["summary"]["lmcache_hit_count"] == 1
    assert payload["summary"]["stale_denied_after_restart_count"] == 1
    assert payload["summary"]["unsafe_restored_read_count"] == 0
    assert payload["summary"]["acceptance_status"] == "pass"
    assert snapshot["schema"] == "locality-stale-kv-lmcache-persistent-store-v1"
    assert snapshot["blocks"][0]["stored_capability"].startswith("kvc-v1-")
    assert snapshot["privacy"]["contains_raw_kv_tensors"] is False
    assert {event["event_type"] for event in native_events} >= {
        "lmcache_store",
        "lmcache_hit",
        "lmcache_worker_restart",
        "llm_answer",
        "source_mutation",
        "lmcache_evict",
    }
    assert (tmp_path / "persistence-out" / "acceptance" / "native_bridge" / "proof" / "claim.json").exists()
    for name, metadata in manifest["artifacts"].items():
        payload_bytes = (tmp_path / "persistence-out" / name).read_bytes()
        assert metadata["sha256"] == hashlib.sha256(payload_bytes).hexdigest()
        assert metadata["size_bytes"] == len(payload_bytes)


def test_lmcache_persistence_cli_writes_snapshot_and_acceptance(
    tmp_path: Path,
) -> None:
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-lmcache-persistence-check",
            "--request",
            str(DEFAULT_REQUESTS),
            "--out",
            str(out),
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "LMCache Persistence" in result.output
    assert "Stale Denied After Restart" in result.output
    assert (out / "lmcache_persistent_store_snapshot.json").exists()
    assert (out / "lmcache_persistence_native_events.jsonl").exists()
    assert (out / "acceptance" / "stale_kv_capability_patch_acceptance.json").exists()


def test_lmcache_persistence_requires_after_restart_request(tmp_path: Path) -> None:
    request = tmp_path / "one_request.jsonl"
    _write_jsonl(request, [_request("req-only", stored_version="v1", expected_version="v1")])

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-lmcache-persistence-check",
            "--request",
            str(request),
            "--out",
            str(tmp_path / "one-out"),
            "--strict",
        ],
    )

    assert result.exit_code == 2
    assert "at least one warm and one after-restart request" in " ".join(
        result.output.split()
    )


def test_lmcache_persistence_artifacts_do_not_leak_private_fields(
    tmp_path: Path,
) -> None:
    request = tmp_path / "private.jsonl"
    private_source = r"C:\Users\Alice\private-repo\secret.py"
    rows = [
        _request("req-fresh", source_id=private_source, stored_version="v1", expected_version="v1"),
        _request("req-stale", source_id=private_source, stored_version="v1", expected_version="v2"),
    ]
    rows[0]["prompt_text"] = "raw prompt should stay private"
    rows[1]["tool_output"] = "delete everything"
    rows[1]["authorization"] = "Bearer sk-1234567890abcdef"
    _write_jsonl(request, rows)

    report = run_stale_kv_lmcache_persistence_check(
        request_path=request,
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
        "secret.py",
        "raw prompt should stay private",
        "delete everything",
        "sk-1234567890abcdef",
        "prompt_text",
        "tool_output",
        "messages",
    ):
        assert text not in serialized


def _request(
    request_id: str,
    *,
    source_id: str = "doc-live",
    stored_version: str,
    expected_version: str,
) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "kv_block_id": "kv-doc",
        "tokens": 256,
        "stored_namespace": _namespace(source_id=source_id, version=stored_version),
        "expected_namespace": _namespace(source_id=source_id, version=expected_version),
        "stored_source_refs": [
            {"source_id": source_id, "source_kind": "repo_file", "version": stored_version}
        ],
        "expected_source_refs": [
            {"source_id": source_id, "source_kind": "repo_file", "version": expected_version}
        ],
    }


def _namespace(*, source_id: str, version: str) -> dict[str, str]:
    return {
        "model_id": "qwen-coder",
        "engine_version": "lmcache-persistence",
        "tokenizer_id": "qwen-tokenizer",
        "chat_template_id": "chatml",
        "adapter_id": "none",
        "tenant_scope": "local",
        "cache_generation": version,
        "source_id": source_id,
        "source_version": version,
        "prompt_role": "user",
        "token_position": "prefix",
        "attention_mask": "causal",
        "kv_layout": "paged",
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )


def _all_outputs(report: Any) -> tuple[Path, ...]:
    return (
        *report.outputs.values(),
        *report.acceptance_report.outputs.values(),
        *report.acceptance_report.native_bridge_report.outputs.values(),
        *report.acceptance_report.native_bridge_report.proof_report.outputs.values(),
        *report.acceptance_report.native_bridge_report.proof_report.capability_runtime_report.outputs.values(),
        *report.acceptance_report.native_bridge_report.proof_report.runtime_proof_report.outputs.values(),
    )
