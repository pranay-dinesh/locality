from __future__ import annotations

import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import Any


def _load_lease_module() -> ModuleType:
    repo_root = Path(__file__).resolve().parents[1]
    module_path = repo_root / "scripts" / "run_agent_gateway_lease_probe.py"
    spec = importlib.util.spec_from_file_location("run_agent_gateway_lease_probe", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


lease_probe = _load_lease_module()


class FakeOpenAIHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        content_length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(content_length)
        label = str(getattr(self.server, "server_label", "fake"))
        response = {
            "id": f"chatcmpl-lease-{label}",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 17,
                "completion_tokens": 2,
                "total_tokens": 19,
            },
        }
        body = json.dumps(response).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        return


def test_lease_probe_compares_static_and_lease_routing(tmp_path: Path) -> None:
    upstream_a, thread_a = start_fake_upstream("a")
    upstream_b, thread_b = start_fake_upstream("b")
    try:
        round_robin = run_policy(
            tmp_path=tmp_path,
            policy="round-robin",
            upstream_a_base_url=f"http://127.0.0.1:{upstream_a.server_port}/v1",
            upstream_b_base_url=f"http://127.0.0.1:{upstream_b.server_port}/v1",
        )
        affinity = run_policy(
            tmp_path=tmp_path,
            policy="session-affinity",
            upstream_a_base_url=f"http://127.0.0.1:{upstream_a.server_port}/v1",
            upstream_b_base_url=f"http://127.0.0.1:{upstream_b.server_port}/v1",
        )
        lease = run_policy(
            tmp_path=tmp_path,
            policy="agent-locality-lease",
            upstream_a_base_url=f"http://127.0.0.1:{upstream_a.server_port}/v1",
            upstream_b_base_url=f"http://127.0.0.1:{upstream_b.server_port}/v1",
        )
    finally:
        upstream_a.shutdown()
        upstream_a.server_close()
        upstream_b.shutdown()
        upstream_b.server_close()
        thread_a.join(timeout=5)
        thread_b.join(timeout=5)

    assert round_robin.summary["session_worker_switch_count"] == 4
    assert affinity.summary["session_worker_switch_count"] == 0
    assert lease.summary["session_worker_switch_count"] == 2
    assert lease.summary["agent_locality_lease_active_count"] == 4
    assert lease.summary["agent_locality_lease_reused_count"] == 2
    assert lease.summary["agent_locality_no_lease_count"] == 2
    assert lease.summary["upstream_counts"] == {"worker-a": 3, "worker-b": 3}
    assert lease.summary["session_upstream_sequences"]["sess-lease-hot"] == [
        "worker-a",
        "worker-a",
        "worker-b",
        "worker-b",
    ]
    assert lease.summary["session_upstream_sequences"]["sess-lease-cold"] == [
        "worker-b",
        "worker-a",
    ]


def run_policy(
    *,
    tmp_path: Path,
    policy: str,
    upstream_a_base_url: str,
    upstream_b_base_url: str,
) -> Any:
    return lease_probe.run_lease_policy(
        policy=policy,
        upstream_a_base_url=upstream_a_base_url,
        upstream_b_base_url=upstream_b_base_url,
        model="unit-model",
        engine="openai-compatible",
        trace_dir=tmp_path / policy.replace("-", "_"),
        report_dir=tmp_path / f"{policy.replace('-', '_')}_report",
        host="127.0.0.1",
        port=0,
        timeout_sec=5.0,
        run_import_check=False,
    )


def start_fake_upstream(label: str) -> tuple[ThreadingHTTPServer, threading.Thread]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAIHandler)
    server.server_label = label  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread
