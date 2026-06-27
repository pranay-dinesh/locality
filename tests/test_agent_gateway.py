from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from locality.agent_gateway import (
    GatewayConfig,
    GatewayUpstream,
    build_gateway_handler,
    transform_chat_payload,
)


class FakeOpenAIHandler(BaseHTTPRequestHandler):
    requests: list[dict[str, Any]] = []
    server_label = "fake"

    def do_POST(self) -> None:
        content_length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(content_length)
        payload = json.loads(body.decode("utf-8"))
        self.requests.append(payload)
        label = str(getattr(self.server, "server_label", self.server_label))
        response = {
            "id": f"chatcmpl-{label}-{len(self.requests)}",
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
            "locality": {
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
            "metadata": {"locality": {"session_id": "sess-cache", "step_id": "step-cache"}},
        }

        first = post_json(gateway.server_port, payload)
        second = post_json(gateway.server_port, payload)

        assert first["status"] == 200
        assert second["status"] == 200
        assert first["headers"]["X-Locality-Cache"] == "miss"
        assert second["headers"]["X-Locality-Cache"] == "hit"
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
        assert request_rows[0]["upstream_id"] == "unit-worker"
        assert request_rows[0]["payload_metadata"]["stored_prompt_text"] is False
        assert "messages" not in json.dumps(request_rows[0]["payload_metadata"]).lower()
    finally:
        gateway.shutdown()
        gateway.server_close()
        upstream.shutdown()
        upstream.server_close()


def test_gateway_round_robin_routes_cache_misses_across_upstreams(tmp_path: Path) -> None:
    upstream_a, upstream_thread_a = start_fake_upstream("a")
    upstream_b, upstream_thread_b = start_fake_upstream("b")
    config = GatewayConfig(
        upstream_base_url="http://unused.invalid/v1",
        trace_dir=tmp_path,
        engine="openai-compatible",
        affinity_policy="round-robin",
        enable_response_cache=False,
        upstreams=(
            GatewayUpstream(
                upstream_id="worker-a",
                base_url=f"http://127.0.0.1:{upstream_a.server_port}/v1",
                worker_id="worker-a",
            ),
            GatewayUpstream(
                upstream_id="worker-b",
                base_url=f"http://127.0.0.1:{upstream_b.server_port}/v1",
                worker_id="worker-b",
            ),
        ),
    )
    gateway = ThreadingHTTPServer(("127.0.0.1", 0), build_gateway_handler(config_state(config)))
    gateway_thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    gateway_thread.start()
    try:
        for index in range(4):
            post_json(
                gateway.server_port,
                build_session_payload(session_id=f"sess-{index}", step_id=f"step-{index}"),
            )

        request_rows = read_jsonl(tmp_path / "request_dump.jsonl")
        assert [row["upstream_id"] for row in request_rows] == [
            "worker-a",
            "worker-b",
            "worker-a",
            "worker-b",
        ]
        assert all(row["affinity_policy"] == "round-robin" for row in request_rows)
        assert all(row["upstream_count"] == 2 for row in request_rows)
    finally:
        gateway.shutdown()
        gateway.server_close()
        upstream_a.shutdown()
        upstream_a.server_close()
        upstream_b.shutdown()
        upstream_b.server_close()
        upstream_thread_a.join(timeout=5)
        upstream_thread_b.join(timeout=5)


def test_gateway_session_affinity_keeps_session_on_one_upstream(tmp_path: Path) -> None:
    upstream_a, upstream_thread_a = start_fake_upstream("a")
    upstream_b, upstream_thread_b = start_fake_upstream("b")
    config = GatewayConfig(
        upstream_base_url="http://unused.invalid/v1",
        trace_dir=tmp_path,
        engine="openai-compatible",
        affinity_policy="session-affinity",
        enable_response_cache=False,
        upstreams=(
            GatewayUpstream(
                upstream_id="worker-a",
                base_url=f"http://127.0.0.1:{upstream_a.server_port}/v1",
                worker_id="worker-a",
            ),
            GatewayUpstream(
                upstream_id="worker-b",
                base_url=f"http://127.0.0.1:{upstream_b.server_port}/v1",
                worker_id="worker-b",
            ),
        ),
    )
    gateway = ThreadingHTTPServer(("127.0.0.1", 0), build_gateway_handler(config_state(config)))
    gateway_thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    gateway_thread.start()
    try:
        for session_id in ["sess-a", "sess-b", "sess-b", "sess-a", "sess-a", "sess-b"]:
            post_json(
                gateway.server_port,
                build_session_payload(session_id=session_id, step_id=f"{session_id}-turn"),
            )

        request_rows = read_jsonl(tmp_path / "request_dump.jsonl")
        assignments: dict[str, set[str]] = {}
        for row in request_rows:
            assignments.setdefault(str(row["session_id"]), set()).add(str(row["upstream_id"]))
        assert all(len(upstreams) == 1 for upstreams in assignments.values())
        assert [row["session_turn_index"] for row in request_rows] == [1, 1, 2, 2, 3, 3]
        assert all(row["affinity_policy"] == "session-affinity" for row in request_rows)
    finally:
        gateway.shutdown()
        gateway.server_close()
        upstream_a.shutdown()
        upstream_a.server_close()
        upstream_b.shutdown()
        upstream_b.server_close()
        upstream_thread_a.join(timeout=5)
        upstream_thread_b.join(timeout=5)


def test_gateway_agent_locality_lease_sticks_within_lease_window(tmp_path: Path) -> None:
    upstream_a, upstream_thread_a = start_fake_upstream("a")
    upstream_b, upstream_thread_b = start_fake_upstream("b")
    config = GatewayConfig(
        upstream_base_url="http://unused.invalid/v1",
        trace_dir=tmp_path,
        engine="openai-compatible",
        affinity_policy="agent-locality-lease",
        enable_response_cache=False,
        upstreams=(
            GatewayUpstream(
                upstream_id="worker-a",
                base_url=f"http://127.0.0.1:{upstream_a.server_port}/v1",
                worker_id="worker-a",
            ),
            GatewayUpstream(
                upstream_id="worker-b",
                base_url=f"http://127.0.0.1:{upstream_b.server_port}/v1",
                worker_id="worker-b",
            ),
        ),
    )
    gateway = ThreadingHTTPServer(("127.0.0.1", 0), build_gateway_handler(config_state(config)))
    gateway_thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    gateway_thread.start()
    try:
        for index, routing_time_ms in enumerate([0, 200, 400], start=1):
            post_json(
                gateway.server_port,
                build_lease_payload(
                    session_id="sess-lease-hot",
                    step_id=f"lease-hot-{index}",
                    routing_time_ms=routing_time_ms,
                    affinity_lease_ms=1_000,
                    user_text="keep this raw user text out of packet metadata",
                ),
            )

        request_rows = read_jsonl(tmp_path / "request_dump.jsonl")
        agent_rows = read_jsonl(tmp_path / "agent_trace.jsonl")
        assert [row["upstream_id"] for row in request_rows] == [
            "worker-a",
            "worker-a",
            "worker-a",
        ]
        assert [row["payload_metadata"]["agent_locality_lease_reused"] for row in request_rows] == [
            False,
            True,
            True,
        ]
        assert request_rows[0]["payload_metadata"]["agent_locality_lease_active"] is True
        assert request_rows[0]["payload_metadata"]["agent_locality_lease_ms"] == 1_000
        assert request_rows[0]["payload_metadata"]["agent_locality_lease_score"] > 0
        assert request_rows[0]["payload_metadata"]["agent_locality_lease_reason"] == (
            "stable_prefix"
        )
        assert agent_rows[1]["agent_locality_lease_reused"] is True
        serialized_trace = json.dumps({"agent": agent_rows, "request": request_rows}).lower()
        assert "keep this raw user text out of packet metadata" not in serialized_trace
        assert '"content": "ok"' not in serialized_trace
    finally:
        gateway.shutdown()
        gateway.server_close()
        upstream_a.shutdown()
        upstream_a.server_close()
        upstream_b.shutdown()
        upstream_b.server_close()
        upstream_thread_a.join(timeout=5)
        upstream_thread_b.join(timeout=5)


def test_gateway_agent_locality_lease_reassigns_after_expiry(tmp_path: Path) -> None:
    upstream_a, upstream_thread_a = start_fake_upstream("a")
    upstream_b, upstream_thread_b = start_fake_upstream("b")
    config = GatewayConfig(
        upstream_base_url="http://unused.invalid/v1",
        trace_dir=tmp_path,
        engine="openai-compatible",
        affinity_policy="agent-locality-lease",
        enable_response_cache=False,
        upstreams=(
            GatewayUpstream(
                upstream_id="worker-a",
                base_url=f"http://127.0.0.1:{upstream_a.server_port}/v1",
                worker_id="worker-a",
            ),
            GatewayUpstream(
                upstream_id="worker-b",
                base_url=f"http://127.0.0.1:{upstream_b.server_port}/v1",
                worker_id="worker-b",
            ),
        ),
    )
    gateway = ThreadingHTTPServer(("127.0.0.1", 0), build_gateway_handler(config_state(config)))
    gateway_thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    gateway_thread.start()
    try:
        for index, routing_time_ms in enumerate([0, 100, 500, 600], start=1):
            post_json(
                gateway.server_port,
                build_lease_payload(
                    session_id="sess-lease-expire",
                    step_id=f"lease-expire-{index}",
                    routing_time_ms=routing_time_ms,
                    affinity_lease_ms=250,
                    user_text=f"lease expiry turn {index}",
                ),
            )

        request_rows = read_jsonl(tmp_path / "request_dump.jsonl")
        assert [row["upstream_id"] for row in request_rows] == [
            "worker-a",
            "worker-a",
            "worker-b",
            "worker-b",
        ]
        assert [
            row["payload_metadata"]["agent_locality_lease_reused"] for row in request_rows
        ] == [False, True, False, True]
        assert request_rows[0]["payload_metadata"]["agent_locality_lease_expires_at_ms"] == 250
        assert request_rows[1]["payload_metadata"]["agent_locality_lease_expires_at_ms"] == 350
        assert request_rows[2]["payload_metadata"]["agent_locality_lease_expires_at_ms"] == 750
        assert all(
            row["payload_metadata"]["agent_locality_lease_reason"] == "stable_prefix"
            for row in request_rows
        )
    finally:
        gateway.shutdown()
        gateway.server_close()
        upstream_a.shutdown()
        upstream_a.server_close()
        upstream_b.shutdown()
        upstream_b.server_close()
        upstream_thread_a.join(timeout=5)
        upstream_thread_b.join(timeout=5)


def test_gateway_resume_aware_lease_routes_post_pause_to_seen_prefix(
    tmp_path: Path,
) -> None:
    upstream_a, upstream_thread_a = start_fake_upstream("a")
    upstream_b, upstream_thread_b = start_fake_upstream("b")
    config = GatewayConfig(
        upstream_base_url="http://unused.invalid/v1",
        trace_dir=tmp_path,
        engine="openai-compatible",
        affinity_policy="resume-aware-locality-lease",
        enable_response_cache=False,
        upstreams=(
            GatewayUpstream(
                upstream_id="worker-a",
                base_url=f"http://127.0.0.1:{upstream_a.server_port}/v1",
                worker_id="worker-a",
            ),
            GatewayUpstream(
                upstream_id="worker-b",
                base_url=f"http://127.0.0.1:{upstream_b.server_port}/v1",
                worker_id="worker-b",
            ),
        ),
    )
    gateway = ThreadingHTTPServer(("127.0.0.1", 0), build_gateway_handler(config_state(config)))
    gateway_thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    gateway_thread.start()
    try:
        for session_id, step_id, routing_time_ms in [
            ("sess-resume", "resume-hot-1", 0),
            ("sess-resume", "resume-hot-2", 100),
            ("sess-background-1", "background-1", 400),
            ("sess-background-2", "background-2", 500),
            ("sess-resume", "resume-after-tool", 600),
        ]:
            post_json(
                gateway.server_port,
                build_lease_payload(
                    session_id=session_id,
                    step_id=step_id,
                    routing_time_ms=routing_time_ms,
                    affinity_lease_ms=250,
                    user_text=f"{step_id} raw text should not leak",
                ),
            )

        request_rows = read_jsonl(tmp_path / "request_dump.jsonl")
        agent_rows = read_jsonl(tmp_path / "agent_trace.jsonl")
        assert [row["upstream_id"] for row in request_rows] == [
            "worker-a",
            "worker-a",
            "worker-b",
            "worker-a",
            "worker-a",
        ]
        last_metadata = request_rows[-1]["payload_metadata"]
        assert last_metadata["agent_locality_lease_active"] is True
        assert last_metadata["agent_locality_lease_reused"] is False
        assert last_metadata["agent_locality_resume_aware_route"] is True
        assert last_metadata["agent_locality_resume_aware_reason"] == (
            "session_prefix_seen_before"
        )
        assert agent_rows[-1]["agent_locality_resume_aware_route"] is True
        assert agent_rows[-1]["agent_locality_resume_aware_reason"] == (
            "session_prefix_seen_before"
        )
    finally:
        gateway.shutdown()
        gateway.server_close()
        upstream_a.shutdown()
        upstream_a.server_close()
        upstream_b.shutdown()
        upstream_b.server_close()
        upstream_thread_a.join(timeout=5)
        upstream_thread_b.join(timeout=5)


def test_gateway_agent_locality_lease_respects_min_prefix_threshold(tmp_path: Path) -> None:
    upstream_a, upstream_thread_a = start_fake_upstream("a")
    upstream_b, upstream_thread_b = start_fake_upstream("b")
    config = GatewayConfig(
        upstream_base_url="http://unused.invalid/v1",
        trace_dir=tmp_path,
        engine="openai-compatible",
        affinity_policy="agent-locality-lease",
        enable_response_cache=False,
        upstreams=(
            GatewayUpstream(
                upstream_id="worker-a",
                base_url=f"http://127.0.0.1:{upstream_a.server_port}/v1",
                worker_id="worker-a",
            ),
            GatewayUpstream(
                upstream_id="worker-b",
                base_url=f"http://127.0.0.1:{upstream_b.server_port}/v1",
                worker_id="worker-b",
            ),
        ),
    )
    gateway = ThreadingHTTPServer(("127.0.0.1", 0), build_gateway_handler(config_state(config)))
    gateway_thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    gateway_thread.start()
    try:
        for index, routing_time_ms in enumerate([0, 100, 200], start=1):
            post_json(
                gateway.server_port,
                build_lease_payload(
                    session_id="sess-lease-small-prefix",
                    step_id=f"lease-small-prefix-{index}",
                    routing_time_ms=routing_time_ms,
                    affinity_lease_ms=1_000,
                    min_prefix_tokens=1_000_000,
                    user_text=f"lease threshold turn {index}",
                ),
            )

        request_rows = read_jsonl(tmp_path / "request_dump.jsonl")
        agent_rows = read_jsonl(tmp_path / "agent_trace.jsonl")
        assert [row["upstream_id"] for row in request_rows] == [
            "worker-a",
            "worker-b",
            "worker-a",
        ]
        assert all(
            row["payload_metadata"]["agent_locality_lease_active"] is False
            for row in request_rows
        )
        assert all(
            row["payload_metadata"]["agent_locality_lease_score"] == 0
            for row in request_rows
        )
        assert all(
            row["payload_metadata"]["agent_locality_lease_reason"]
            == "below_min_prefix_tokens"
            for row in request_rows
        )
        assert all(
            row["payload_metadata"]["agent_locality_min_prefix_tokens"] == 1_000_000
            for row in request_rows
        )
        assert all(row["agent_locality_min_prefix_tokens"] == 1_000_000 for row in agent_rows)
    finally:
        gateway.shutdown()
        gateway.server_close()
        upstream_a.shutdown()
        upstream_a.server_close()
        upstream_b.shutdown()
        upstream_b.server_close()
        upstream_thread_a.join(timeout=5)
        upstream_thread_b.join(timeout=5)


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
    from locality.agent_gateway import GatewayState

    return GatewayState(config=config)


def start_fake_upstream(label: str) -> tuple[ThreadingHTTPServer, threading.Thread]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAIHandler)
    server.server_label = label  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def build_session_payload(*, session_id: str, step_id: str) -> dict[str, Any]:
    return {
        "model": "unit-model",
        "temperature": 0,
        "messages": [
            {"role": "system", "content": "stable"},
            {"role": "user", "content": f"say ok for {session_id}"},
        ],
        "metadata": {
            "locality": {
                "session_id": session_id,
                "session_affinity_key": session_id,
                "step_id": step_id,
            }
        },
    }


def build_lease_payload(
    *,
    session_id: str,
    step_id: str,
    routing_time_ms: int,
    affinity_lease_ms: int,
    min_prefix_tokens: int | None = None,
    user_text: str,
) -> dict[str, Any]:
    locality_metadata: dict[str, Any] = {
        "session_id": session_id,
        "session_affinity_key": session_id,
        "step_id": step_id,
        "affinity_lease_ms": affinity_lease_ms,
        "routing_time_ms": routing_time_ms,
    }
    if min_prefix_tokens is not None:
        locality_metadata["min_prefix_tokens"] = min_prefix_tokens
    return {
        "model": "unit-model",
        "temperature": 0,
        "messages": [
            {"role": "system", "content": "stable cacheable lease prefix"},
            {"role": "user", "content": user_text},
        ],
        "metadata": {
            "locality": locality_metadata
        },
    }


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
