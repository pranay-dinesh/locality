from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from tcs.agent_gateway import (
    GatewayConfig,
    build_gateway_handler,
    transform_chat_payload,
)


class FakeOpenAIHandler(BaseHTTPRequestHandler):
    requests: list[dict[str, Any]] = []

    def do_POST(self) -> None:
        content_length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(content_length)
        payload = json.loads(body.decode("utf-8"))
        self.requests.append(payload)
        response = {
            "id": f"chatcmpl-{len(self.requests)}",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 11,
                "completion_tokens": 2,
                "total_tokens": 13,
            },
        }
        raw = json.dumps(response).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, format: str, *args: Any) -> None:
        return


def test_transform_canonicalizes_and_compacts_safe_history(tmp_path: Path) -> None:
    config = GatewayConfig(
        upstream_base_url="http://127.0.0.1:1/v1",
        trace_dir=tmp_path,
    )
    payload = {
        "model": "unit-model",
        "temperature": 0,
        "messages": [
            {"role": "user", "content": "old question"},
            {"role": "assistant", "content": "old answer"},
            {"role": "system", "content": "stable system"},
            {"role": "developer", "content": "stable developer"},
            {"role": "user", "content": "latest question"},
        ],
        "metadata": {
            "gpualpha": {
                "compact_history": True,
                "compacted_context": "old exchange resolved; keep repo-ready label",
                "session_id": "sess-unit",
                "step_id": "step-unit",
            }
        },
    }

    transform = transform_chat_payload(payload, config=config)

    assert transform.session_id == "sess-unit"
    assert transform.step_id == "step-unit"
    assert [message["role"] for message in transform.payload["messages"]] == [
        "system",
        "system",
        "system",
        "user",
    ]
    assert transform.payload["messages"][-1]["content"] == "latest question"
    assert transform.metadata["context_compaction_applied"] is True
    assert transform.metadata["raw_history_message_count"] == 2
    assert transform.metadata["stored_prompt_text"] is False
    serialized_metadata = json.dumps(transform.metadata).lower()
    assert "old question" not in serialized_metadata
    assert "old answer" not in serialized_metadata


def test_gateway_forwards_canonical_payload_caches_and_traces(tmp_path: Path) -> None:
    FakeOpenAIHandler.requests = []
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAIHandler)
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()

    config = GatewayConfig(
        upstream_base_url=f"http://127.0.0.1:{upstream.server_port}/v1",
        trace_dir=tmp_path,
        engine="vllm",
        worker_id="unit-worker",
    )
    gateway = ThreadingHTTPServer(("127.0.0.1", 0), build_gateway_handler(config_state(config)))
    gateway_thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    gateway_thread.start()
    try:
        payload = {
            "model": "unit-model",
            "temperature": 0,
            "messages": [
                {"role": "user", "content": "old turn"},
                {"role": "system", "content": "stable"},
                {"role": "developer", "content": "developer stable"},
                {"role": "user", "content": "say ok"},
            ],
            "metadata": {"gpualpha": {"session_id": "sess-cache", "step_id": "step-cache"}},
        }

        first = post_json(gateway.server_port, payload)
        second = post_json(gateway.server_port, payload)

        assert first["status"] == 200
        assert second["status"] == 200
        assert first["headers"]["X-GPUalpha-Cache"] == "miss"
        assert second["headers"]["X-GPUalpha-Cache"] == "hit"
        assert len(FakeOpenAIHandler.requests) == 1
        forwarded = FakeOpenAIHandler.requests[0]
        assert [message["role"] for message in forwarded["messages"][:2]] == [
            "system",
            "system",
        ]
        assert forwarded["messages"][-1]["content"] == "say ok"

        agent_rows = read_jsonl(tmp_path / "agent_trace.jsonl")
        request_rows = read_jsonl(tmp_path / "request_dump.jsonl")
        assert len(agent_rows) == 2
        assert len(request_rows) == 2
        assert agent_rows[0]["response_cache_hit"] is False
        assert agent_rows[1]["response_cache_hit"] is True
        assert request_rows[1]["gpu_call_required"] is False
        assert request_rows[0]["payload_metadata"]["stored_prompt_text"] is False
        assert "messages" not in json.dumps(request_rows[0]["payload_metadata"]).lower()
    finally:
        gateway.shutdown()
        gateway.server_close()
        upstream.shutdown()
        upstream.server_close()


def test_gateway_does_not_cache_nondeterministic_temperature(tmp_path: Path) -> None:
    FakeOpenAIHandler.requests = []
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAIHandler)
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()

    config = GatewayConfig(
        upstream_base_url=f"http://127.0.0.1:{upstream.server_port}/v1",
        trace_dir=tmp_path,
    )
    gateway = ThreadingHTTPServer(("127.0.0.1", 0), build_gateway_handler(config_state(config)))
    gateway_thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    gateway_thread.start()
    try:
        payload = {
            "model": "unit-model",
            "temperature": 0.7,
            "messages": [{"role": "user", "content": "say ok"}],
        }

        post_json(gateway.server_port, payload)
        post_json(gateway.server_port, payload)

        assert len(FakeOpenAIHandler.requests) == 2
    finally:
        gateway.shutdown()
        gateway.server_close()
        upstream.shutdown()
        upstream.server_close()


def config_state(config: GatewayConfig) -> Any:
    from tcs.agent_gateway import GatewayState

    return GatewayState(config=config)


def post_json(port: int, payload: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        body = json.loads(response.read().decode("utf-8"))
        return {
            "status": response.status,
            "headers": dict(response.headers.items()),
            "body": body,
        }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
