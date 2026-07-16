from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_namespace import _load_required_namespace_fields
from locality.stale_kv_runtime_bridge import (
    StaleKvRuntimeBridge,
    run_stale_kv_runtime_bridge_check,
)
from locality.stale_kv_runtime_proof import run_stale_kv_runtime_proof_packet

DEFAULT_CONTRACT = Path("configs") / "stale_kv" / "freshness_contract.yaml"


def test_runtime_bridge_check_emits_passing_proof_trace(tmp_path: Path) -> None:
    out = tmp_path / "bridge-out"

    report = run_stale_kv_runtime_bridge_check(
        request_path=Path("data/stale_kv_oracle_examples/runtime_bridge_requests.jsonl"),
        contract_path=DEFAULT_CONTRACT,
        out_dir=out,
        mode="enforce",
        deny_policy="recompute",
    )
    payload = json.loads((out / "stale_kv_runtime_bridge_report.json").read_text(encoding="utf-8"))
    trace_rows = [
        json.loads(line)
        for line in (out / "stale_kv_runtime_bridge_trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    assert report.status == "pass"
    assert payload["summary"]["request_count"] == 2
    assert payload["summary"]["hook_event_count"] == 2
    assert payload["summary"]["runtime_outcome_event_count"] == 2
    assert payload["summary"]["adapter_reuse_count"] == 1
    assert payload["summary"]["adapter_recompute_count"] == 1
    assert payload["summary"]["proof_status"] == "pass"
    assert [row["event_type"] for row in trace_rows if "event_type" in row] == [
        "kv_hit",
        "llm_answer",
    ]
    assert (out / "proof" / "claim.json").exists()


def test_runtime_bridge_class_api_writes_proof_compatible_log(tmp_path: Path) -> None:
    trace = tmp_path / "bridge_trace.jsonl"
    bridge = StaleKvRuntimeBridge(
        required_fields=_load_required_namespace_fields(DEFAULT_CONTRACT),
        event_log_path=trace,
        mode="enforce",
        deny_policy="invalidate",
    )

    fresh = bridge.before_kv_reuse(_oracle_request(request_id="req-fresh", tokens=128))
    bridge.record_runtime_outcome(fresh.event)
    stale = bridge.before_kv_reuse(
        _oracle_request(
            request_id="req-stale",
            stored_version="v1",
            expected_version="v2",
            tokens=256,
        )
    )
    bridge.record_runtime_outcome(stale.event)

    proof = run_stale_kv_runtime_proof_packet(
        trace_path=trace,
        out_dir=tmp_path / "proof",
    )

    assert fresh.event.runtime_action == "reuse"
    assert stale.event.runtime_action == "invalidate"
    assert proof.status == "pass"
    assert proof.claim["summary"]["protected_reuse_count"] == 1
    assert proof.claim["summary"]["adjustment_verified_count"] == 1


def test_runtime_bridge_fails_closed_when_adapter_unreachable(tmp_path: Path) -> None:
    requests = tmp_path / "bridge_requests.jsonl"
    _write_jsonl(requests, [_oracle_request(request_id="req-transport", tokens=512)])

    report = run_stale_kv_runtime_bridge_check(
        request_path=requests,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "transport-out",
        target_url=f"http://127.0.0.1:{_unused_local_port()}",
        mode="enforce",
        deny_policy="reject",
        timeout_seconds=0.2,
    )

    assert report.status == "warn"
    assert report.stats.fail_closed_transport_count == 1
    assert report.stats.adapter_reject_count == 1
    assert report.proof_report.status == "warn"
    assert report.proof_report.adjustment_report.status == "pass"


def test_runtime_bridge_cli_writes_report_and_trace(tmp_path: Path) -> None:
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-runtime-bridge-check",
            "--request",
            "data/stale_kv_oracle_examples/runtime_bridge_requests.jsonl",
            "--out",
            str(out),
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Runtime Bridge" in result.output
    assert "Nested Proof" in result.output
    assert (out / "stale_kv_runtime_bridge_report.json").exists()
    assert (out / "stale_kv_runtime_bridge_trace.jsonl").exists()
    assert (out / "proof" / "stale_kv_runtime_proof_packet.json").exists()


def test_runtime_bridge_artifacts_do_not_leak_private_fields(tmp_path: Path) -> None:
    requests = tmp_path / "private_bridge_requests.jsonl"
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

    report = run_stale_kv_runtime_bridge_check(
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
    source_id: str = "source-runtime-bridge-demo",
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


def _unused_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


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
