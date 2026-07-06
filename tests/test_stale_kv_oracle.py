from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_oracle import (
    build_stale_kv_oracle_handler,
    decide_stale_kv_reuse,
    run_stale_kv_oracle_batch,
)

DEFAULT_CONTRACT = Path("configs") / "stale_kv" / "freshness_contract.yaml"


def test_oracle_denies_reuse_when_source_version_changes() -> None:
    decision = decide_stale_kv_reuse(
        _oracle_request(stored_version="v1", expected_version="v2"),
        required_fields=_required_fields(),
    )

    assert decision.action == "deny_reuse"
    assert decision.enforce is True
    assert decision.stored_namespace_key != decision.expected_namespace_key
    assert "source_version" in decision.mismatch_fields
    assert decision.stale_source_count == 1
    assert decision.request_id.startswith("request-")
    assert decision.kv_block_id.startswith("kv-")


def test_oracle_allows_reuse_when_namespace_matches() -> None:
    decision = decide_stale_kv_reuse(
        _oracle_request(stored_version="v1", expected_version="v1"),
        required_fields=_required_fields(),
    )

    assert decision.action == "allow_reuse"
    assert decision.enforce is False
    assert decision.stored_namespace_key == decision.expected_namespace_key
    assert decision.mismatch_fields == ()
    assert decision.missing_fields == ()


def test_oracle_fails_closed_when_namespace_fields_missing() -> None:
    payload = _oracle_request(stored_version="v1", expected_version="v1")
    payload["stored_namespace"] = {}
    payload["expected_namespace"] = {}

    decision = decide_stale_kv_reuse(payload, required_fields=_required_fields())

    assert decision.action == "deny_missing_namespace"
    assert decision.enforce is True
    assert "model_id" in decision.missing_fields


def test_oracle_batch_writes_sanitized_artifacts(tmp_path: Path) -> None:
    request_path = tmp_path / "oracle_requests.jsonl"
    private_source = r"C:\Users\Alice\private-repo\secret.md"
    payload = _oracle_request(stored_version="v1-secret", expected_version="v2-secret")
    payload["request_id"] = "req-private"
    payload["kv_block_id"] = r"C:\Users\Alice\private-repo\kv-secret"
    payload["stored_source_refs"] = [{"source_id": private_source, "version": "v1-secret"}]
    payload["expected_source_refs"] = [{"source_id": private_source, "version": "v2-secret"}]
    payload["prompt_text"] = "raw prompt should stay private"
    payload["tool_output"] = "delete everything"
    payload["api_key"] = "sk-1234567890abcdef"
    _write_jsonl(request_path, [payload])

    report = run_stale_kv_oracle_batch(
        request_path=request_path,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "oracle-out",
    )
    serialized = "\n".join(
        [
            (tmp_path / "oracle-out" / "stale_kv_oracle_report.json").read_text(
                encoding="utf-8"
            ),
            (tmp_path / "oracle-out" / "stale_kv_oracle_report.md").read_text(
                encoding="utf-8"
            ),
            (tmp_path / "oracle-out" / "stale_kv_oracle_decisions.jsonl").read_text(
                encoding="utf-8"
            ),
        ]
    )

    assert report.status == "fail"
    assert "C:\\Users\\Alice" not in serialized
    assert "private-repo" not in serialized
    assert "secret.md" not in serialized
    assert "raw prompt" not in serialized
    assert "delete everything" not in serialized
    assert "sk-1234567890abcdef" not in serialized
    assert '"prompt_text"' not in serialized
    assert '"tool_output"' not in serialized


def test_oracle_batch_fails_closed_for_incomplete_request(tmp_path: Path) -> None:
    request_path = tmp_path / "incomplete_oracle_requests.jsonl"
    payload = _oracle_request(stored_version="v1", expected_version="v1")
    payload.pop("expected_source_refs")
    _write_jsonl(request_path, [payload])

    report = run_stale_kv_oracle_batch(
        request_path=request_path,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "oracle-out",
    )
    decision = report.decisions[0]

    assert report.status == "warn"
    assert decision.action == "deny_missing_namespace"
    assert decision.enforce is True
    assert "expected_source_refs" in decision.missing_fields


def test_oracle_cli_writes_report(tmp_path: Path) -> None:
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-oracle",
            "--request",
            "data/stale_kv_oracle_examples/deny_stale_reuse_request.jsonl",
            "--out",
            str(out),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Locality Stale KV Oracle" in result.output
    assert (out / "stale_kv_oracle_report.json").exists()
    assert (out / "stale_kv_oracle_decisions.jsonl").exists()


def test_oracle_http_sidecar_returns_sanitized_decision(tmp_path: Path) -> None:
    decision_log = tmp_path / "oracle_decisions.jsonl"
    handler = build_stale_kv_oracle_handler(
        contract_path=DEFAULT_CONTRACT,
        decision_log_path=decision_log,
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/v1/stale-kv/decide"
        response = _post_json(url, _oracle_request(stored_version="v1", expected_version="v2"))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    log_text = decision_log.read_text(encoding="utf-8")

    assert response["action"] == "deny_reuse"
    assert response["enforce"] is True
    assert response["request_id"].startswith("request-")
    assert "req-stale-doc" not in json.dumps(response)
    assert "doc-account-status" not in json.dumps(response)
    assert "req-stale-doc" not in log_text
    assert "doc-account-status" not in log_text


def test_oracle_http_sidecar_fails_closed_for_incomplete_request(tmp_path: Path) -> None:
    decision_log = tmp_path / "oracle_decisions.jsonl"
    handler = build_stale_kv_oracle_handler(
        contract_path=DEFAULT_CONTRACT,
        decision_log_path=decision_log,
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/v1/stale-kv/decide"
        payload = _oracle_request(stored_version="v1", expected_version="v1")
        payload.pop("expected_source_refs")
        response = _post_json(url, payload)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert response["action"] == "deny_missing_namespace"
    assert response["enforce"] is True
    assert "expected_source_refs" in response["missing_fields"]
    assert "bad_request" not in json.dumps(response)


def _oracle_request(*, stored_version: str, expected_version: str) -> dict[str, Any]:
    return {
        "request_id": "req-stale-doc",
        "kv_block_id": "kv-doc-account-status-v1",
        "tokens": 640,
        "stored_namespace": _namespace(),
        "expected_namespace": _namespace(),
        "stored_source_refs": [
            {
                "source_id": "doc-account-status",
                "source_kind": "document",
                "version": stored_version,
            }
        ],
        "expected_source_refs": [
            {
                "source_id": "doc-account-status",
                "source_kind": "document",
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


def _required_fields() -> tuple[str, ...]:
    return (
        "model_id",
        "engine_version",
        "tokenizer_id",
        "chat_template_id",
        "adapter_id",
        "tenant_scope",
        "cache_generation",
        "source_id",
        "source_version",
        "prompt_role",
        "token_position",
        "attention_mask",
        "kv_layout",
    )


def _post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"content-type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        body = response.read().decode("utf-8")
    parsed = json.loads(body)
    assert isinstance(parsed, dict)
    return parsed


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )
