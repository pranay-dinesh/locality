from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_adapter import build_stale_kv_adapter_handler
from locality.stale_kv_adapter_client import run_stale_kv_adapter_client_check

DEFAULT_CONTRACT = Path("configs") / "stale_kv" / "freshness_contract.yaml"


def test_adapter_client_check_local_reference_mode_passes(tmp_path: Path) -> None:
    request_path = tmp_path / "adapter_client_requests.jsonl"
    _write_jsonl(
        request_path,
        [
            _oracle_request(request_id="req-client-fresh", tokens=100),
            _oracle_request(
                request_id="req-client-stale",
                stored_version="v1",
                expected_version="v2",
                tokens=200,
            ),
            _without_keys(
                _oracle_request(request_id="req-client-incomplete", tokens=300),
                ("expected_source_refs",),
            ),
        ],
    )

    report = run_stale_kv_adapter_client_check(
        request_path=request_path,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "client-out",
        mode="enforce",
        deny_policy="recompute",
    )
    payload = json.loads(
        (tmp_path / "client-out" / "stale_kv_adapter_client_check_report.json").read_text(
            encoding="utf-8"
        )
    )

    assert report.status == "pass"
    assert payload["summary"]["request_count"] == 3
    assert payload["summary"]["local_decision_count"] == 3
    assert payload["summary"]["remote_request_count"] == 0
    assert payload["summary"]["adapter_reuse_count"] == 1
    assert payload["summary"]["adapter_recompute_count"] == 2
    assert payload["summary"]["fail_closed_action_count"] == 2
    assert payload["summary"]["tokens_recomputed"] == 500


def test_adapter_client_check_calls_live_sidecar(tmp_path: Path) -> None:
    request_path = tmp_path / "adapter_client_requests.jsonl"
    _write_jsonl(
        request_path,
        [
            _oracle_request(request_id="req-remote-fresh", tokens=100),
            _oracle_request(
                request_id="req-remote-stale",
                stored_version="v1",
                expected_version="v2",
                tokens=200,
            ),
        ],
    )
    server, thread = _start_adapter_server()
    try:
        report = run_stale_kv_adapter_client_check(
            request_path=request_path,
            contract_path=DEFAULT_CONTRACT,
            out_dir=tmp_path / "remote-out",
            target_url=f"http://127.0.0.1:{server.server_port}",
            mode="enforce",
            deny_policy="recompute",
        )
    finally:
        _stop_server(server, thread)
    payload = json.loads(
        (
            tmp_path
            / "remote-out"
            / "stale_kv_adapter_client_check_report.json"
        ).read_text(encoding="utf-8")
    )

    assert report.status == "pass"
    assert payload["summary"]["remote_request_count"] == 2
    assert payload["summary"]["local_decision_count"] == 0
    assert payload["summary"]["adapter_reuse_count"] == 1
    assert payload["summary"]["adapter_recompute_count"] == 1


def test_adapter_client_check_fails_closed_when_sidecar_unreachable(tmp_path: Path) -> None:
    request_path = tmp_path / "adapter_client_requests.jsonl"
    _write_jsonl(request_path, [_oracle_request(request_id="req-closed", tokens=512)])

    report = run_stale_kv_adapter_client_check(
        request_path=request_path,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "unreachable-out",
        target_url=f"http://127.0.0.1:{_unused_local_port()}",
        mode="enforce",
        deny_policy="reject",
        timeout_seconds=0.2,
    )
    payload = json.loads(
        (
            tmp_path
            / "unreachable-out"
            / "stale_kv_adapter_client_check_report.json"
        ).read_text(encoding="utf-8")
    )

    assert report.status == "warn"
    assert payload["summary"]["remote_request_count"] == 1
    assert payload["summary"]["fail_closed_transport_count"] == 1
    assert payload["summary"]["adapter_reject_count"] == 1
    assert payload["summary"]["tokens_rejected"] == 512
    assert payload["events"][0]["runtime_action"] == "reject"
    assert payload["events"][0]["fail_closed"] is True


def test_adapter_client_check_redacts_outbound_and_report_artifacts(tmp_path: Path) -> None:
    request_path = tmp_path / "private_adapter_client_requests.jsonl"
    payload = _oracle_request(
        request_id="req-private-client",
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
    server, thread, bodies = _start_capture_adapter_server()
    try:
        report = run_stale_kv_adapter_client_check(
            request_path=request_path,
            contract_path=DEFAULT_CONTRACT,
            out_dir=tmp_path / "privacy-out",
            target_url=f"http://127.0.0.1:{server.server_port}",
            mode="enforce",
        )
    finally:
        _stop_server(server, thread)

    captured_body = bodies[0]
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in report.outputs.values()
        if path.is_file()
    )

    for text in (
        "C:\\Users\\Alice",
        "private-repo",
        "secret.py",
        "raw prompt",
        "delete everything",
        "sk-1234567890abcdef",
        "prompt_text",
        "tool_output",
        "api_key",
    ):
        assert text not in captured_body
        assert text not in serialized
    assert report.status == "pass"


def test_adapter_client_check_cli_writes_report(tmp_path: Path) -> None:
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-adapter-client-check",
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
    assert "Local Decisions" in result.output
    assert (out / "stale_kv_adapter_client_check_report.json").exists()
    assert (out / "stale_kv_adapter_client_events.jsonl").exists()


def _oracle_request(
    *,
    request_id: str,
    source_id: str = "source-adapter-client-demo",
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


def _start_adapter_server() -> tuple[ThreadingHTTPServer, threading.Thread]:
    handler = build_stale_kv_adapter_handler(
        contract_path=DEFAULT_CONTRACT,
        mode="enforce",
        deny_policy="recompute",
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _start_capture_adapter_server() -> tuple[ThreadingHTTPServer, threading.Thread, list[str]]:
    bodies: list[str] = []

    class CaptureAdapterHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("content-length", "0"))
            bodies.append(self.rfile.read(length).decode("utf-8"))
            response = {
                "mode": "enforce",
                "oracle_action": "deny_reuse",
                "oracle_enforce": True,
                "runtime_action": "recompute",
                "would_recompute": False,
                "fail_closed": True,
                "request_id": "request-capture",
                "kv_block_id": "kv-capture",
                "tokens": 400,
                "mismatch_fields": ["source_version"],
                "missing_fields": [],
            }
            body = json.dumps(response).encode("utf-8")
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), CaptureAdapterHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, bodies


def _stop_server(server: ThreadingHTTPServer, thread: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def _unused_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )
