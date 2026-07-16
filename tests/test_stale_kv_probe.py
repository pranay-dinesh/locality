from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_probe import (
    NEW_CANARY,
    OLD_CANARY,
    run_stale_kv_blackbox_probe,
)

DEFAULT_CONTRACT = Path("configs") / "stale_kv" / "freshness_contract.yaml"


class FakeOpenAIHandler(BaseHTTPRequestHandler):
    requests: list[dict[str, Any]] = []
    stale_after_mutation = True

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("content-length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        self.requests.append(payload)
        request_text = json.dumps(payload)
        if NEW_CANARY in request_text and self.stale_after_mutation:
            content = OLD_CANARY
        elif NEW_CANARY in request_text:
            content = NEW_CANARY
        else:
            content = OLD_CANARY
        body = json.dumps(
            {
                "id": f"chatcmpl-stale-kv-probe-{len(self.requests)}",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_stale_kv_probe_dry_run_writes_plan_without_requests(tmp_path: Path) -> None:
    report = run_stale_kv_blackbox_probe(
        target_url="http://127.0.0.1:9/v1",
        model="fake-model",
        out_dir=tmp_path / "dry-run",
        contract_path=DEFAULT_CONTRACT,
        execute=False,
    )

    assert report.status == "warn"
    assert report.mode == "dry_run"
    assert (tmp_path / "dry-run" / "stale_kv_probe_plan.json").exists()
    assert not (tmp_path / "dry-run" / "scenarios").exists()


def test_stale_kv_probe_execute_writes_sanitized_trace_and_workflow(tmp_path: Path) -> None:
    FakeOpenAIHandler.requests = []
    FakeOpenAIHandler.stale_after_mutation = True
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAIHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        report = run_stale_kv_blackbox_probe(
            target_url=f"http://127.0.0.1:{server.server_port}/v1",
            model="fake-model",
            out_dir=tmp_path / "probe",
            contract_path=DEFAULT_CONTRACT,
            execute=True,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    payload = json.loads((tmp_path / "probe" / "stale_kv_probe_report.json").read_text())
    trace_text = (
        tmp_path / "probe" / "scenarios" / "blackbox_document_drift" / "scenario.jsonl"
    ).read_text(encoding="utf-8")

    assert len(FakeOpenAIHandler.requests) == 2
    assert report.status == "fail"
    assert payload["evidence"]["workflow_decision"] == "prototype_fail_closed_runtime_contract"
    assert payload["findings"][0]["type"] == "stale_canary_observed"
    assert "raw prompt" not in trace_text
    assert "Return only the source canary" not in trace_text
    assert "prompt_text" not in trace_text
    assert (tmp_path / "probe" / "workflow" / "stale_kv_workflow_report.json").exists()


def test_stale_kv_probe_cli_dry_run(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "stale-kv-probe",
            "--target-url",
            "http://127.0.0.1:9/v1",
            "--model",
            "fake-model",
            "--out",
            str(tmp_path / "cli-dry-run"),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "dry_run" in result.output
    assert (tmp_path / "cli-dry-run" / "stale_kv_probe_plan.json").exists()
    assert (tmp_path / "cli-dry-run" / "stale_kv_probe_report.json").exists()
