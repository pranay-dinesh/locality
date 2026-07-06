from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_runtime_hook import run_stale_kv_runtime_hook_check

DEFAULT_CONTRACT = Path("configs") / "stale_kv" / "freshness_contract.yaml"


def test_runtime_hook_check_blocks_stale_and_allows_fresh(tmp_path: Path) -> None:
    request_path = tmp_path / "runtime_hook_requests.jsonl"
    _write_jsonl(
        request_path,
        [
            _oracle_request(request_id="req-hook-fresh", tokens=100),
            _oracle_request(
                request_id="req-hook-stale",
                stored_version="v1",
                expected_version="v2",
                tokens=200,
            ),
            _without_keys(
                _oracle_request(request_id="req-hook-incomplete", tokens=300),
                ("expected_source_refs",),
            ),
        ],
    )

    report = run_stale_kv_runtime_hook_check(
        request_path=request_path,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "hook-out",
        mode="enforce",
        deny_policy="recompute",
    )
    payload = json.loads(
        (tmp_path / "hook-out" / "stale_kv_runtime_hook_check_report.json").read_text(
            encoding="utf-8"
        )
    )
    summary = payload["summary"]

    assert report.status == "pass"
    assert summary["request_count"] == 3
    assert summary["local_decision_count"] == 3
    assert summary["reuse_allowed_count"] == 1
    assert summary["reuse_blocked_count"] == 2
    assert summary["stale_reuse_prevented_count"] == 2
    assert summary["unsafe_reuse_count"] == 0
    assert summary["contract_mismatch_count"] == 0
    assert summary["tokens_recomputed"] == 500


def test_runtime_hook_check_observe_mode_warns_on_risky_reuse(tmp_path: Path) -> None:
    request_path = tmp_path / "observe_hook_requests.jsonl"
    _write_jsonl(
        request_path,
        [
            _oracle_request(request_id="req-observe-fresh", tokens=100),
            _oracle_request(
                request_id="req-observe-stale",
                stored_version="v1",
                expected_version="v2",
                tokens=200,
            ),
        ],
    )

    report = run_stale_kv_runtime_hook_check(
        request_path=request_path,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "observe-out",
        mode="observe",
    )
    payload = json.loads(
        (tmp_path / "observe-out" / "stale_kv_runtime_hook_check_report.json").read_text(
            encoding="utf-8"
        )
    )
    summary = payload["summary"]

    assert report.status == "warn"
    assert summary["observe_only_count"] == 2
    assert summary["observed_risky_reuse_count"] == 1
    assert summary["unsafe_reuse_count"] == 0
    assert summary["reuse_blocked_count"] == 0


def test_runtime_hook_check_fails_closed_when_adapter_unreachable(tmp_path: Path) -> None:
    request_path = tmp_path / "unreachable_hook_requests.jsonl"
    _write_jsonl(request_path, [_oracle_request(request_id="req-unreachable", tokens=512)])

    report = run_stale_kv_runtime_hook_check(
        request_path=request_path,
        contract_path=DEFAULT_CONTRACT,
        out_dir=tmp_path / "unreachable-out",
        target_url=f"http://127.0.0.1:{_unused_local_port()}",
        mode="enforce",
        deny_policy="invalidate",
        timeout_seconds=0.2,
    )
    payload = json.loads(
        (
            tmp_path
            / "unreachable-out"
            / "stale_kv_runtime_hook_check_report.json"
        ).read_text(encoding="utf-8")
    )
    summary = payload["summary"]

    assert report.status == "warn"
    assert summary["remote_request_count"] == 1
    assert summary["fail_closed_transport_count"] == 1
    assert summary["reuse_blocked_count"] == 1
    assert summary["fresh_reuse_blocked_count"] == 1
    assert summary["adapter_invalidate_count"] == 1
    assert summary["unsafe_reuse_count"] == 0


def test_runtime_hook_check_fails_when_endpoint_allows_stale_reuse(tmp_path: Path) -> None:
    request_path = tmp_path / "bad_hook_requests.jsonl"
    _write_jsonl(
        request_path,
        [
            _oracle_request(
                request_id="req-bad-stale",
                stored_version="v1",
                expected_version="v2",
                tokens=256,
            )
        ],
    )
    server, thread = _start_bad_reuse_server()
    try:
        report = run_stale_kv_runtime_hook_check(
            request_path=request_path,
            contract_path=DEFAULT_CONTRACT,
            out_dir=tmp_path / "bad-out",
            target_url=f"http://127.0.0.1:{server.server_port}",
            mode="enforce",
        )
    finally:
        _stop_server(server, thread)
    payload = json.loads(
        (tmp_path / "bad-out" / "stale_kv_runtime_hook_check_report.json").read_text(
            encoding="utf-8"
        )
    )
    summary = payload["summary"]

    assert report.status == "fail"
    assert summary["unsafe_reuse_count"] == 1
    assert summary["contract_mismatch_count"] == 1
    assert payload["decisions"][0]["expected_runtime_action"] == "recompute"
    assert payload["decisions"][0]["observed_runtime_action"] == "reuse"


def test_runtime_hook_check_artifacts_do_not_leak_private_fields(tmp_path: Path) -> None:
    request_path = tmp_path / "private_hook_requests.jsonl"
    payload = _oracle_request(
        request_id="req-private-hook",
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

    report = run_stale_kv_runtime_hook_check(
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
        assert text not in serialized
    assert report.status == "pass"


def test_runtime_hook_check_cli_writes_report(tmp_path: Path) -> None:
    out = tmp_path / "cli-out"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-runtime-hook-check",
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
    assert "Unsafe Reuse" in result.output
    assert (out / "stale_kv_runtime_hook_check_report.json").exists()
    assert (out / "stale_kv_runtime_hook_decisions.jsonl").exists()


def _oracle_request(
    *,
    request_id: str,
    source_id: str = "source-runtime-hook-demo",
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


def _start_bad_reuse_server() -> tuple[ThreadingHTTPServer, threading.Thread]:
    class BadReuseHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("content-length", "0"))
            self.rfile.read(length)
            response = {
                "mode": "enforce",
                "oracle_action": "allow_reuse",
                "oracle_enforce": False,
                "runtime_action": "reuse",
                "would_recompute": False,
                "fail_closed": False,
                "request_id": "request-bad-reuse",
                "kv_block_id": "kv-bad-reuse",
                "tokens": 256,
                "mismatch_fields": [],
                "missing_fields": [],
            }
            body = json.dumps(response).encode("utf-8")
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), BadReuseHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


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
