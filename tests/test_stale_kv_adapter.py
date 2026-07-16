from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_adapter import build_stale_kv_adapter_handler, run_stale_kv_adapter_replay

DEFAULT_CONTRACT = Path("configs") / "stale_kv" / "freshness_contract.yaml"


def test_adapter_replay_enforce_maps_denials_to_recompute(tmp_path: Path) -> None:
    request_path = tmp_path / "adapter_requests.jsonl"
    _write_jsonl(
        request_path,
        [
            _oracle_request(request_id="req-fresh", tokens=100),
            _oracle_request(request_id="req-stale", stored_version="v1", expected_version="v2", tokens=200),
            _without_keys(
                _oracle_request(request_id="req-incomplete", tokens=300),
                ("expected_source_refs",),
            ),
        ],
    )

    report = run_stale_kv_adapter_replay(
        request_path=request_path,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "adapter-out",
        mode="enforce",
        deny_policy="recompute",
    )
    payload = json.loads(
        (tmp_path / "adapter-out" / "stale_kv_adapter_replay_report.json").read_text(
            encoding="utf-8"
        )
    )
    events = [
        json.loads(line)
        for line in (tmp_path / "adapter-out" / "stale_kv_adapter_events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]

    assert report.status == "pass"
    assert payload["summary"]["request_count"] == 3
    assert payload["summary"]["allow_reuse_count"] == 1
    assert payload["summary"]["deny_reuse_count"] == 1
    assert payload["summary"]["deny_missing_namespace_count"] == 1
    assert payload["summary"]["oracle_enforced_count"] == 2
    assert payload["summary"]["adapter_reuse_count"] == 1
    assert payload["summary"]["adapter_recompute_count"] == 2
    assert payload["summary"]["fail_closed_action_count"] == 2
    assert payload["summary"]["adapter_violation_count"] == 0
    assert payload["summary"]["tokens_reused"] == 100
    assert payload["summary"]["tokens_recomputed"] == 500
    assert [event["runtime_action"] for event in events] == ["reuse", "recompute", "recompute"]


def test_adapter_replay_observe_records_would_recompute_without_mutation(tmp_path: Path) -> None:
    request_path = tmp_path / "adapter_requests.jsonl"
    _write_jsonl(
        request_path,
        [
            _oracle_request(request_id="req-fresh", tokens=100),
            _oracle_request(request_id="req-stale", stored_version="v1", expected_version="v2", tokens=200),
        ],
    )

    report = run_stale_kv_adapter_replay(
        request_path=request_path,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "adapter-out",
        mode="observe",
    )
    payload = json.loads(
        (tmp_path / "adapter-out" / "stale_kv_adapter_replay_report.json").read_text(
            encoding="utf-8"
        )
    )

    assert report.status == "warn"
    assert payload["summary"]["adapter_observe_reuse_count"] == 2
    assert payload["summary"]["adapter_recompute_count"] == 0
    assert payload["summary"]["would_recompute_count"] == 1
    assert payload["summary"]["fail_closed_action_count"] == 0
    assert payload["summary"]["tokens_reused"] == 300


def test_adapter_replay_cli_writes_report(tmp_path: Path) -> None:
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-adapter-replay",
            "--request",
            "data/stale_kv_oracle_examples/deny_stale_reuse_request.jsonl",
            "--out",
            str(out),
            "--mode",
            "enforce",
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Recompute Actions" in result.output
    assert (out / "stale_kv_adapter_replay_report.json").exists()
    assert (out / "stale_kv_adapter_events.jsonl").exists()


def test_adapter_sidecar_returns_sanitized_runtime_action(tmp_path: Path) -> None:
    event_log = tmp_path / "adapter_events.jsonl"
    handler = build_stale_kv_adapter_handler(
        contract_path=DEFAULT_CONTRACT,
        mode="enforce",
        deny_policy="recompute",
        event_log_path=event_log,
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        health = _get_json(f"http://127.0.0.1:{server.server_port}/health")
        response = _post_json(
            f"http://127.0.0.1:{server.server_port}/v1/stale-kv/adapt",
            _oracle_request(
                request_id="req-stale-sidecar",
                stored_version="v1",
                expected_version="v2",
                tokens=640,
            ),
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    log_text = event_log.read_text(encoding="utf-8")

    assert health["action_endpoint"] == "/v1/stale-kv/adapt"
    assert response["runtime_action"] == "recompute"
    assert response["oracle_action"] == "deny_reuse"
    assert response["fail_closed"] is True
    assert response["tokens_recomputed"] == 640
    assert response["request_id"].startswith("request-")
    assert "req-stale-sidecar" not in json.dumps(response)
    assert "req-stale-sidecar" not in log_text


def test_adapter_sidecar_fails_closed_for_incomplete_request(tmp_path: Path) -> None:
    handler = build_stale_kv_adapter_handler(
        contract_path=DEFAULT_CONTRACT,
        mode="enforce",
        deny_policy="reject",
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        payload = _without_keys(
            _oracle_request(request_id="req-incomplete-sidecar", tokens=320),
            ("expected_source_refs",),
        )
        response = _post_json(
            f"http://127.0.0.1:{server.server_port}/v1/stale-kv/adapt",
            payload,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert response["runtime_action"] == "reject"
    assert response["oracle_action"] == "deny_missing_namespace"
    assert response["fail_closed"] is True
    assert response["tokens_rejected"] == 320
    assert "expected_source_refs" in response["missing_fields"]


def test_adapter_replay_artifacts_do_not_leak_private_fields(tmp_path: Path) -> None:
    request_path = tmp_path / "private_adapter_requests.jsonl"
    payload = _oracle_request(
        request_id="req-private",
        source_id=r"C:\Users\Alice\private-repo\secret.py",
        kv_block_id=r"C:\Users\Alice\private-repo\kv-secret",
        stored_version="v1-secret",
        expected_version="v2-secret",
        tokens=400,
    )
    payload["prompt_text"] = "raw prompt should stay private"
    payload["tool_output"] = "delete everything"
    payload["api_key"] = "sk-1234567890abcdef"
    _write_jsonl(request_path, [payload])

    report = run_stale_kv_adapter_replay(
        request_path=request_path,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "privacy-out",
        mode="enforce",
    )
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in report.outputs.values()
        if path.is_file()
    )

    assert "C:\\Users\\Alice" not in serialized
    assert "private-repo" not in serialized
    assert "secret.py" not in serialized
    assert "raw prompt" not in serialized
    assert "delete everything" not in serialized
    assert "sk-1234567890abcdef" not in serialized
    assert '"prompt_text"' not in serialized
    assert '"tool_output"' not in serialized


def _oracle_request(
    *,
    request_id: str,
    source_id: str = "source-adapter-demo",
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


def _without_keys(payload: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    copied = dict(payload)
    for key in keys:
        copied.pop(key, None)
    return copied


def _get_json(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=5) as response:
        body = response.read().decode("utf-8")
    parsed = json.loads(body)
    assert isinstance(parsed, dict)
    return parsed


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
