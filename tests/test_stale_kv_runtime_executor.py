from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_namespace import _load_required_namespace_fields
from locality.stale_kv_runtime_bridge import StaleKvRuntimeBridge
from locality.stale_kv_runtime_executor import (
    ReferenceKvCache,
    StaleKvRuntimeExecutor,
    run_stale_kv_runtime_executor_check,
)
from locality.stale_kv_runtime_proof import run_stale_kv_runtime_proof_packet

DEFAULT_CONTRACT = Path("configs") / "stale_kv" / "freshness_contract.yaml"


def test_runtime_executor_applies_recompute_and_reuse(tmp_path: Path) -> None:
    out = tmp_path / "executor-out"

    report = run_stale_kv_runtime_executor_check(
        request_path=Path("data/stale_kv_oracle_examples/runtime_bridge_requests.jsonl"),
        contract_path=DEFAULT_CONTRACT,
        out_dir=out,
        mode="enforce",
        deny_policy="recompute",
    )
    payload = json.loads((out / "stale_kv_runtime_executor_report.json").read_text(encoding="utf-8"))
    summary = payload["summary"]

    assert report.status == "pass"
    assert summary["request_count"] == 2
    assert summary["adapter_reuse_count"] == 1
    assert summary["adapter_recompute_count"] == 1
    assert summary["cache_read_count"] == 1
    assert summary["cache_write_count"] == 1
    assert summary["skip_reuse_count"] == 1
    assert summary["blocked_reuse_obeyed_count"] == 1
    assert summary["unsafe_blocked_read_count"] == 0
    assert summary["tokens_reused"] == 256
    assert summary["tokens_recomputed"] == 640
    assert summary["proof_status"] == "pass"
    assert (out / "proof" / "claim.json").exists()


def test_runtime_executor_applies_invalidate_without_cache_read(tmp_path: Path) -> None:
    report = run_stale_kv_runtime_executor_check(
        request_path=Path("data/stale_kv_oracle_examples/runtime_bridge_requests.jsonl"),
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "invalidate-out",
        mode="enforce",
        deny_policy="invalidate",
    )

    assert report.status == "pass"
    assert report.stats.adapter_invalidate_count == 1
    assert report.stats.cache_evict_count == 1
    assert report.stats.cache_read_count == 1
    assert report.stats.cache_final_block_count == 1
    assert report.stats.unsafe_blocked_read_count == 0
    assert report.proof_report.status == "pass"


def test_runtime_executor_applies_reject_without_cache_read(tmp_path: Path) -> None:
    report = run_stale_kv_runtime_executor_check(
        request_path=Path("data/stale_kv_oracle_examples/runtime_bridge_requests.jsonl"),
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "reject-out",
        mode="enforce",
        deny_policy="reject",
    )

    assert report.status == "pass"
    assert report.stats.adapter_reject_count == 1
    assert report.stats.request_reject_count == 1
    assert report.stats.cache_read_count == 1
    assert report.stats.unsafe_blocked_read_count == 0
    assert report.proof_report.status == "pass"


def test_runtime_executor_class_api_processes_cache_hits(tmp_path: Path) -> None:
    trace = tmp_path / "executor_trace.jsonl"
    bridge = StaleKvRuntimeBridge(
        required_fields=_load_required_namespace_fields(DEFAULT_CONTRACT),
        event_log_path=trace,
        mode="enforce",
        deny_policy="invalidate",
    )
    cache = ReferenceKvCache()
    executor = StaleKvRuntimeExecutor(bridge=bridge, cache=cache)

    fresh = executor.process_cache_hit(_oracle_request(request_id="req-fresh", tokens=128))
    stale = executor.process_cache_hit(
        _oracle_request(
            request_id="req-stale",
            stored_version="v1",
            expected_version="v2",
            tokens=256,
        )
    )
    proof = run_stale_kv_runtime_proof_packet(trace_path=trace, out_dir=tmp_path / "proof")

    assert fresh.runtime_action == "reuse"
    assert fresh.cache_read is True
    assert stale.runtime_action == "invalidate"
    assert stale.cache_read is False
    assert stale.cache_evicted is True
    assert cache.block_count == 1
    assert proof.status == "pass"


def test_runtime_executor_cli_writes_report_trace_and_operations(tmp_path: Path) -> None:
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-runtime-executor-check",
            "--request",
            "data/stale_kv_oracle_examples/runtime_bridge_requests.jsonl",
            "--out",
            str(out),
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Runtime Executor" in result.output
    assert "Unsafe Blocked Reads" in result.output
    assert (out / "stale_kv_runtime_executor_report.json").exists()
    assert (out / "stale_kv_runtime_executor_operations.jsonl").exists()
    assert (out / "stale_kv_runtime_executor_trace.jsonl").exists()
    assert (out / "proof" / "stale_kv_runtime_proof_packet.json").exists()


def test_runtime_executor_artifacts_do_not_leak_private_fields(tmp_path: Path) -> None:
    requests = tmp_path / "private_executor_requests.jsonl"
    private_source = r"C:\Users\Alice\private-repo\secret.py"
    private_kv = r"C:\Users\Alice\private-repo\kv-secret"
    fresh = _oracle_request(
        request_id="req-private-fresh",
        source_id=private_source,
        kv_block_id=private_kv,
        tokens=100,
    )
    fresh["prompt_text"] = "raw prompt should stay private"
    fresh["tool_output"] = "delete everything"
    fresh["api_key"] = "sk-1234567890abcdef"
    stale = _oracle_request(
        request_id="req-private-stale",
        source_id=private_source,
        kv_block_id=private_kv + "-stale",
        stored_version="v1-secret",
        expected_version="v2-secret",
        tokens=200,
    )
    stale["messages"] = [{"role": "user", "content": "secret"}]
    _write_jsonl(requests, [fresh, stale])

    report = run_stale_kv_runtime_executor_check(
        request_path=requests,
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


def _oracle_request(
    *,
    request_id: str,
    source_id: str = "source-runtime-executor-demo",
    kv_block_id: str | None = None,
    stored_version: str = "v1",
    expected_version: str = "v1",
    tokens: int = 100,
) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "kv_block_id": kv_block_id or f"kv-{request_id}",
        "tokens": tokens,
        "stored_namespace": _namespace(),
        "expected_namespace": _namespace(),
        "stored_source_refs": [
            {
                "source_id": source_id,
                "source_kind": "repo_file",
                "version": stored_version,
            }
        ],
        "expected_source_refs": [
            {
                "source_id": source_id,
                "source_kind": "repo_file",
                "version": expected_version,
            }
        ],
    }


def _namespace() -> dict[str, str]:
    return {
        "model_id": "qwen-coder-7b",
        "engine_version": "vllm-demo",
        "tokenizer_id": "qwen-tokenizer-demo",
        "chat_template_id": "chatml-demo",
        "adapter_id": "none",
        "tenant_scope": "tenant-demo",
        "cache_generation": "gen-001",
        "prompt_role": "user",
        "token_position": "0:640",
        "attention_mask": "causal",
        "kv_layout": "paged-v1",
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
        *report.proof_report.trace_report.outputs.values(),
        *report.proof_report.adjustment_report.outputs.values(),
    )
