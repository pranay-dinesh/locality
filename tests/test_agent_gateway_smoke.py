from __future__ import annotations

import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import Any


def _load_smoke_module() -> ModuleType:
    repo_root = Path(__file__).resolve().parents[1]
    module_path = repo_root / "scripts" / "run_agent_gateway_smoke.py"
    spec = importlib.util.spec_from_file_location("run_agent_gateway_smoke", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


smoke = _load_smoke_module()


class FakeOpenAIHandler(BaseHTTPRequestHandler):
    requests: list[dict[str, Any]] = []

    def do_POST(self) -> None:
        content_length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
        self.requests.append(payload)
        response = {
            "id": f"chatcmpl-smoke-{len(self.requests)}",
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


def test_gateway_smoke_runs_through_gateway_and_records_cache(tmp_path: Path) -> None:
    FakeOpenAIHandler.requests = []
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAIHandler)
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()
    try:
        result = smoke.run_smoke(
            upstream_base_url=f"http://127.0.0.1:{upstream.server_port}/v1",
            model="unit-model",
            engine="openai-compatible",
            trace_dir=tmp_path / "packet",
            report_dir=tmp_path / "report",
            host="127.0.0.1",
            port=0,
            timeout_sec=5.0,
            run_import_check=False,
        )
    finally:
        upstream.shutdown()
        upstream.server_close()

    assert [call.cache_status for call in result.call_results] == [
        "miss",
        "miss",
        "hit",
        "hit",
        "miss",
        "miss",
    ]
    assert len(FakeOpenAIHandler.requests) == 4

    agent_rows = read_jsonl(result.trace_dir / "agent_trace.jsonl")
    request_rows = read_jsonl(result.trace_dir / "request_dump.jsonl")
    assert len(agent_rows) == 6
    assert len(request_rows) == 6
    assert agent_rows[0]["context_compaction_applied"] is True
    assert agent_rows[2]["response_cache_hit"] is True
    assert agent_rows[2]["duplicate_request_observed"] is True
    assert request_rows[2]["gpu_call_required"] is False
    assert request_rows[0]["payload_metadata"]["stored_prompt_text"] is False
    assert [row["session_affinity_key"] for row in agent_rows] == [
        "sess-gateway-smoke-a",
        "sess-gateway-smoke-b",
        "sess-gateway-smoke-a",
        "sess-gateway-smoke-b",
        "sess-gateway-smoke-a",
        "sess-gateway-smoke-b",
    ]
    assert [row["session_turn_index"] for row in agent_rows] == [1, 1, 2, 2, 3, 3]
    assert all(row["affinity_policy"] == "observe-only" for row in agent_rows)
    assert all(row["preferred_worker_id"] == row["observed_worker_id"] for row in agent_rows)


def test_smoke_payloads_keep_prompt_text_out_of_metadata() -> None:
    payloads = smoke.build_smoke_payloads(model="unit-model")

    assert [label for label, _payload in payloads] == [
        "sess-a-first-repeat",
        "sess-b-first-repeat",
        "sess-a-cached-repeat",
        "sess-b-cached-repeat",
        "sess-a-session-followup",
        "sess-b-session-followup",
    ]
    metadata = payloads[0][1]["metadata"]["locality"]
    assert metadata["compact_history"] is True
    assert "raw tool output" in metadata["compacted_context"]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
