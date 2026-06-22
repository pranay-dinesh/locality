from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

from locality.agent_gateway import GatewayConfig, GatewayState, build_gateway_handler


DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_OLLAMA_MODEL = "qwen2.5-coder:1.5b"


@dataclass(frozen=True)
class SmokeCallResult:
    label: str
    status_code: int
    cache_status: str
    response_id: str | None


@dataclass(frozen=True)
class SmokeRunResult:
    trace_dir: Path
    report_dir: Path
    call_results: list[SmokeCallResult]
    import_check_returncode: int | None


def build_smoke_payloads(*, model: str) -> list[tuple[str, dict[str, Any]]]:
    stable_messages = [
        {
            "role": "system",
            "content": (
                "You are serving a Locality local gateway smoke. Return short, "
                "generic labels only."
            ),
        },
        {
            "role": "developer",
            "content": (
                "Stable developer context: preserve safe readiness labels; do "
                "not include raw tool output, secrets, logs, code, or customer data."
            ),
        },
    ]

    session_a = build_session_smoke_payloads(
        model=model,
        session_label="a",
        stable_messages=stable_messages,
    )
    session_b = build_session_smoke_payloads(
        model=model,
        session_label="b",
        stable_messages=stable_messages,
    )
    return [
        session_a[0],
        session_b[0],
        session_a[1],
        session_b[1],
        session_a[2],
        session_b[2],
    ]


def build_session_smoke_payloads(
    *,
    model: str,
    session_label: str,
    stable_messages: list[dict[str, str]],
) -> list[tuple[str, dict[str, Any]]]:
    session_id = f"sess-gateway-smoke-{session_label}"
    workflow_id = f"wf-gateway-smoke-{session_label}"
    compactable_history: list[dict[str, str]] = []
    for index in range(1, 7):
        compactable_history.extend(
            [
                {
                    "role": "user",
                    "content": (
                        f"Earlier sanitized observation block {index}: repository map, "
                        "readiness criteria, cache locality label, safe issue note, "
                        "verification status, and generic latency category."
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        f"Earlier sanitized result block {index}: retained only "
                        "safe counters, pass/warn labels, generic routing hints, "
                        "and no raw tool output, code, secrets, logs, or customer data."
                    ),
                },
            ]
        )
    repeated_payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 32,
        "messages": [
            *stable_messages,
            *compactable_history,
            {
                "role": "user",
                "content": (
                    "Return exactly three labels: gateway, cache, trace. "
                    f"Session label: {session_label}."
                ),
            },
        ],
        "metadata": {
            "locality": {
                "session_id": session_id,
                "session_affinity_key": session_id,
                "workflow_id": workflow_id,
                "step_id": f"{session_label}-repeat-deterministic",
                "compact_history": True,
                "compacted_context": (
                    "Prior sanitized repo-readiness turn resolved; keep only "
                    "safe readiness counters and no raw tool output."
                ),
            }
        },
    }
    cached_payload = json.loads(json.dumps(repeated_payload))
    cached_payload["metadata"]["locality"]["step_id"] = f"{session_label}-cached-repeat"
    followup_payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 32,
        "messages": [
            *stable_messages,
            {
                "role": "user",
                "content": (
                    "Return exactly three labels: session, prefix, ready. "
                    f"Session label: {session_label}."
                ),
            },
        ],
        "metadata": {
            "locality": {
                "session_id": session_id,
                "session_affinity_key": session_id,
                "workflow_id": workflow_id,
                "step_id": f"{session_label}-session-followup",
            }
        },
    }
    return [
        (f"sess-{session_label}-first-repeat", repeated_payload),
        (f"sess-{session_label}-cached-repeat", cached_payload),
        (f"sess-{session_label}-session-followup", followup_payload),
    ]


def run_smoke(
    *,
    upstream_base_url: str,
    model: str,
    engine: str,
    trace_dir: Path,
    report_dir: Path,
    host: str,
    port: int,
    timeout_sec: float,
    run_import_check: bool,
) -> SmokeRunResult:
    config = GatewayConfig(
        upstream_base_url=upstream_base_url,
        trace_dir=trace_dir,
        engine=engine,
        gpu_pool="local-agent-gateway-smoke",
        worker_id=f"{engine}-smoke-upstream",
        request_timeout_sec=timeout_sec,
    )
    state = GatewayState(config=config)
    gateway = ThreadingHTTPServer((host, port), build_gateway_handler(state))
    gateway_thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    gateway_thread.start()
    call_results: list[SmokeCallResult] = []
    try:
        gateway_url = f"http://{host}:{gateway.server_port}/v1/chat/completions"
        for label, payload in build_smoke_payloads(model=model):
            call_results.append(
                post_chat_completion(
                    gateway_url=gateway_url,
                    payload=payload,
                    label=label,
                    timeout_sec=timeout_sec,
                )
            )
    finally:
        gateway.shutdown()
        gateway.server_close()
        gateway_thread.join(timeout=5)

    import_check_returncode = None
    if run_import_check:
        report_dir.parent.mkdir(parents=True, exist_ok=True)
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "locality.cli",
                "advisor",
                "import-check",
                "--source",
                str(trace_dir),
                "--strict-readiness",
                "--out",
                str(report_dir),
            ],
            check=False,
        )
        import_check_returncode = completed.returncode
        if completed.returncode != 0:
            raise RuntimeError(f"import-check failed with exit code {completed.returncode}")

    return SmokeRunResult(
        trace_dir=trace_dir,
        report_dir=report_dir,
        call_results=call_results,
        import_check_returncode=import_check_returncode,
    )


def post_chat_completion(
    *,
    gateway_url: str,
    payload: dict[str, Any],
    label: str,
    timeout_sec: float,
) -> SmokeCallResult:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        gateway_url,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_sec) as response:
            response_body = response.read()
            response_payload = json.loads(response_body.decode("utf-8"))
            response_id = response_payload.get("id") if isinstance(response_payload, dict) else None
            return SmokeCallResult(
                label=label,
                status_code=int(response.status),
                cache_status=response.headers.get("X-Locality-Cache", "unknown"),
                response_id=response_id if isinstance(response_id, str) else None,
            )
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Could not reach the gateway or upstream while running {label}. "
            f"Start an OpenAI-compatible server at the configured upstream URL first. "
            f"Original error: {exc}"
        ) from exc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a reproducible local smoke through the Locality Gateway "
            "against an OpenAI-compatible upstream."
        )
    )
    parser.add_argument("--upstream-base-url", default=DEFAULT_OLLAMA_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--engine", default="ollama")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="Gateway bind port. Default 0 asks the OS for a free local port.",
    )
    parser.add_argument("--timeout-sec", type=float, default=120.0)
    parser.add_argument("--trace-dir", type=Path, default=None)
    parser.add_argument("--report-dir", type=Path, default=None)
    parser.add_argument("--skip-import-check", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    trace_dir = args.trace_dir or Path("runs") / f"agent_gateway_smoke_{timestamp}"
    report_dir = args.report_dir or Path("reports") / f"{trace_dir.name}_import"
    try:
        result = run_smoke(
            upstream_base_url=args.upstream_base_url,
            model=args.model,
            engine=args.engine,
            trace_dir=trace_dir,
            report_dir=report_dir,
            host=args.host,
            port=args.port,
            timeout_sec=args.timeout_sec,
            run_import_check=not args.skip_import_check,
        )
    except Exception as exc:
        print(f"Gateway smoke failed: {exc}", file=sys.stderr)
        return 1

    for call in result.call_results:
        print(
            f"{call.label}: status={call.status_code} "
            f"cache={call.cache_status} response_id={call.response_id or 'n/a'}"
        )
    print(f"Wrote gateway packet: {result.trace_dir}")
    if result.import_check_returncode is not None:
        print(f"Import check report: {result.report_dir}")
    else:
        print("Skipped import check.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
