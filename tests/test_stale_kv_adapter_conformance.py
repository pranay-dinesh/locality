from __future__ import annotations

import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Literal

from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_adapter import build_stale_kv_adapter_handler
from locality.stale_kv_adapter_conformance import run_stale_kv_adapter_conformance

DEFAULT_CONTRACT = Path("configs") / "stale_kv" / "freshness_contract.yaml"


def test_adapter_conformance_passes_live_enforce_sidecar(tmp_path: Path) -> None:
    server, thread = _start_adapter_server(mode="enforce", deny_policy="recompute")
    try:
        report = run_stale_kv_adapter_conformance(
            target_url=f"http://127.0.0.1:{server.server_port}",
            contract_path=DEFAULT_CONTRACT,
            out_dir=tmp_path / "conformance-out",
            mode="enforce",
            deny_policy="recompute",
        )
    finally:
        _stop_server(server, thread)
    payload = json.loads(
        (
            tmp_path
            / "conformance-out"
            / "stale_kv_adapter_conformance_report.json"
        ).read_text(encoding="utf-8")
    )
    summary = payload["summary"]

    assert report.status == "pass"
    assert summary["case_count"] == 27
    assert summary["passed_case_count"] == 27
    assert summary["failed_case_count"] == 0
    assert summary["transport_error_count"] == 0
    assert summary["diagnostic_match_count"] == 27
    assert summary["enforce_expected_case_count"] == 26
    assert summary["observed_reuse_count"] == 1
    assert summary["observed_recompute_count"] == 26


def test_adapter_conformance_passes_live_observe_sidecar(tmp_path: Path) -> None:
    server, thread = _start_adapter_server(mode="observe", deny_policy="recompute")
    try:
        report = run_stale_kv_adapter_conformance(
            target_url=f"http://127.0.0.1:{server.server_port}/v1/stale-kv/adapt",
            contract_path=DEFAULT_CONTRACT,
            out_dir=tmp_path / "observe-out",
            mode="observe",
            deny_policy="recompute",
        )
    finally:
        _stop_server(server, thread)
    payload = json.loads(
        (
            tmp_path
            / "observe-out"
            / "stale_kv_adapter_conformance_report.json"
        ).read_text(encoding="utf-8")
    )

    assert report.status == "pass"
    assert payload["summary"]["case_count"] == 27
    assert payload["summary"]["passed_case_count"] == 27
    assert payload["summary"]["observed_observe_reuse_count"] == 27
    assert payload["summary"]["observed_recompute_count"] == 0


def test_adapter_conformance_cli_writes_report(tmp_path: Path) -> None:
    out = tmp_path / "cli-out"
    server, thread = _start_adapter_server(mode="enforce", deny_policy="reject")
    try:
        result = CliRunner().invoke(
            app,
            [
                "stale-kv-adapter-conformance",
                "--target-url",
                f"http://127.0.0.1:{server.server_port}",
                "--out",
                str(out),
                "--deny-policy",
                "reject",
                "--strict",
            ],
        )
    finally:
        _stop_server(server, thread)

    assert result.exit_code == 0, result.output
    assert "Passed Cases" in result.output
    assert (out / "stale_kv_adapter_conformance_report.json").exists()
    assert (out / "stale_kv_adapter_conformance_requests.jsonl").exists()


def test_adapter_conformance_artifacts_do_not_leak_private_fields(tmp_path: Path) -> None:
    server, thread = _start_adapter_server(mode="enforce", deny_policy="invalidate")
    try:
        report = run_stale_kv_adapter_conformance(
            target_url=f"http://127.0.0.1:{server.server_port}",
            contract_path=DEFAULT_CONTRACT,
            out_dir=tmp_path / "privacy-out",
            mode="enforce",
            deny_policy="invalidate",
        )
    finally:
        _stop_server(server, thread)
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in report.outputs.values()
        if path.is_file()
    )

    assert "C:\\Users\\" not in serialized
    assert "private-repo" not in serialized
    assert "secret.py" not in serialized
    assert "sk-1234567890abcdef" not in serialized
    for forbidden_key in (
        "prompt",
        "prompt_text",
        "completion",
        "source_text",
        "tool_output",
        "raw_text",
        "messages",
    ):
        assert f'"{forbidden_key}"' not in serialized


def _start_adapter_server(
    *,
    mode: Literal["observe", "enforce"],
    deny_policy: Literal["recompute", "reject", "invalidate"],
) -> tuple[ThreadingHTTPServer, threading.Thread]:
    handler = build_stale_kv_adapter_handler(
        contract_path=DEFAULT_CONTRACT,
        mode=mode,
        deny_policy=deny_policy,
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _stop_server(server: ThreadingHTTPServer, thread: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)
