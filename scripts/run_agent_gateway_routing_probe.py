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
from typing import Any, Iterable, Literal

from tcs.agent_gateway import (
    GatewayConfig,
    GatewayState,
    GatewayUpstream,
    build_gateway_handler,
)


DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_OLLAMA_MODEL = "qwen2.5-coder:1.5b"
RoutingPolicy = Literal["round-robin", "session-affinity"]
ROUTING_POLICIES: tuple[RoutingPolicy, ...] = ("round-robin", "session-affinity")


@dataclass(frozen=True)
class RoutingCallResult:
    label: str
    session_id: str
    status_code: int
    upstream_id: str
    worker_id: str


@dataclass(frozen=True)
class RoutingPolicyResult:
    policy: RoutingPolicy
    trace_dir: Path
    report_dir: Path
    call_results: list[RoutingCallResult]
    summary: dict[str, Any]
    import_check_returncode: int | None


def build_routing_payloads(*, model: str) -> list[tuple[str, dict[str, Any]]]:
    session_a = build_session_payloads(model=model, session_label="a")
    session_b = build_session_payloads(model=model, session_label="b")
    return [
        session_a[0],
        session_b[0],
        session_b[1],
        session_a[1],
        session_a[2],
        session_b[2],
    ]


def build_session_payloads(
    *,
    model: str,
    session_label: str,
) -> list[tuple[str, dict[str, Any]]]:
    session_id = f"sess-routing-{session_label}"
    stable_messages = [
        {
            "role": "system",
            "content": (
                "You are serving a GPUalpha local routing probe. Return short, "
                "generic labels only."
            ),
        },
        {
            "role": "developer",
            "content": (
                "Stable developer context: keep safe session-local labels and "
                "avoid raw tool output, secrets, logs, code, or customer data."
            ),
        },
    ]
    payloads: list[tuple[str, dict[str, Any]]] = []
    for turn_index, user_text in enumerate(
        [
            "Return labels: route, session, first.",
            "Return labels: route, session, second.",
            "Return labels: route, session, third.",
        ],
        start=1,
    ):
        payloads.append(
            (
                f"sess-{session_label}-turn-{turn_index}",
                {
                    "model": model,
                    "temperature": 0,
                    "max_tokens": 32,
                    "messages": [
                        *stable_messages,
                        {
                            "role": "user",
                            "content": f"{user_text} Session label: {session_label}.",
                        },
                    ],
                    "metadata": {
                        "gpualpha": {
                            "session_id": session_id,
                            "session_affinity_key": session_id,
                            "workflow_id": f"wf-routing-{session_label}",
                            "step_id": f"{session_label}-turn-{turn_index}",
                        }
                    },
                },
            )
        )
    return payloads


def run_routing_policy(
    *,
    policy: RoutingPolicy,
    upstream_a_base_url: str,
    upstream_b_base_url: str,
    model: str,
    engine: str,
    trace_dir: Path,
    report_dir: Path,
    host: str,
    port: int,
    timeout_sec: float,
    run_import_check: bool,
) -> RoutingPolicyResult:
    config = GatewayConfig(
        upstream_base_url=upstream_a_base_url,
        trace_dir=trace_dir,
        engine=engine,
        gpu_pool=f"local-agent-routing-{policy}",
        worker_id="worker-a",
        affinity_policy=policy,
        upstreams=(
            GatewayUpstream(
                upstream_id="worker-a",
                base_url=upstream_a_base_url,
                worker_id="worker-a",
            ),
            GatewayUpstream(
                upstream_id="worker-b",
                base_url=upstream_b_base_url,
                worker_id="worker-b",
            ),
        ),
        enable_response_cache=False,
        request_timeout_sec=timeout_sec,
    )
    state = GatewayState(config=config)
    gateway = ThreadingHTTPServer((host, port), build_gateway_handler(state))
    gateway_thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    gateway_thread.start()
    call_results: list[RoutingCallResult] = []
    try:
        gateway_url = f"http://{host}:{gateway.server_port}/v1/chat/completions"
        for label, payload in build_routing_payloads(model=model):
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
                "tcs.cli",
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
            raise RuntimeError(f"{policy} import-check failed with exit code {completed.returncode}")

    return RoutingPolicyResult(
        policy=policy,
        trace_dir=trace_dir,
        report_dir=report_dir,
        call_results=call_results,
        summary=summarize_routing_trace(trace_dir),
        import_check_returncode=import_check_returncode,
    )


def post_chat_completion(
    *,
    gateway_url: str,
    payload: dict[str, Any],
    label: str,
    timeout_sec: float,
) -> RoutingCallResult:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        gateway_url,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_sec) as response:
            response.read()
            gpualpha = payload.get("metadata", {}).get("gpualpha", {})
            session_id = gpualpha.get("session_id") if isinstance(gpualpha, dict) else None
            return RoutingCallResult(
                label=label,
                session_id=session_id if isinstance(session_id, str) else "unknown-session",
                status_code=int(response.status),
                upstream_id=response.headers.get("X-GPUalpha-Upstream", "unknown"),
                worker_id=response.headers.get("X-GPUalpha-Worker", "unknown"),
            )
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Could not reach the gateway or upstream while running {label}. "
            f"Original error: {exc}"
        ) from exc


def summarize_routing_trace(trace_dir: Path) -> dict[str, Any]:
    rows = read_jsonl(trace_dir / "request_dump.jsonl")
    sequence_by_session: dict[str, list[str]] = {}
    for row in rows:
        session_id = str(row.get("session_id", "unknown-session"))
        upstream_id = str(row.get("upstream_id", "unknown-upstream"))
        sequence_by_session.setdefault(session_id, []).append(upstream_id)

    switches_by_session = {
        session_id: count_switches(sequence)
        for session_id, sequence in sequence_by_session.items()
    }
    return {
        "request_count": len(rows),
        "session_count": len(sequence_by_session),
        "session_upstream_sequences": sequence_by_session,
        "session_worker_switch_count": sum(switches_by_session.values()),
        "session_worker_switches_by_session": switches_by_session,
        "upstream_counts": count_values(str(row.get("upstream_id", "unknown")) for row in rows),
    }


def count_switches(values: list[str]) -> int:
    return sum(1 for previous, current in zip(values, values[1:]) if previous != current)


def count_values(values: Iterable[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare round-robin and session-affinity routing labels through "
            "the local GPUalpha Agent GPU Gateway."
        )
    )
    parser.add_argument("--upstream-a-base-url", default=DEFAULT_OLLAMA_BASE_URL)
    parser.add_argument("--upstream-b-base-url", default=DEFAULT_OLLAMA_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--engine", default="ollama")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--timeout-sec", type=float, default=120.0)
    parser.add_argument("--run-root", type=Path, default=None)
    parser.add_argument("--report-root", type=Path, default=Path("reports"))
    parser.add_argument("--skip-import-check", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_root = args.run_root or Path("runs") / f"agent_gateway_routing_probe_{timestamp}"
    run_root.mkdir(parents=True, exist_ok=True)
    results: list[RoutingPolicyResult] = []
    try:
        for policy in ROUTING_POLICIES:
            trace_dir = run_root / policy.replace("-", "_")
            report_dir = args.report_root / f"{run_root.name}_{policy.replace('-', '_')}_import"
            results.append(
                run_routing_policy(
                    policy=policy,
                    upstream_a_base_url=args.upstream_a_base_url,
                    upstream_b_base_url=args.upstream_b_base_url,
                    model=args.model,
                    engine=args.engine,
                    trace_dir=trace_dir,
                    report_dir=report_dir,
                    host=args.host,
                    port=args.port,
                    timeout_sec=args.timeout_sec,
                    run_import_check=not args.skip_import_check,
                )
            )
    except Exception as exc:
        print(f"Gateway routing probe failed: {exc}", file=sys.stderr)
        return 1

    summary = {
        "run_root": str(run_root),
        "model": args.model,
        "engine": args.engine,
        "upstream_a_base_url": args.upstream_a_base_url,
        "upstream_b_base_url": args.upstream_b_base_url,
        "policies": {
            result.policy: {
                "trace_dir": str(result.trace_dir),
                "report_dir": str(result.report_dir),
                **result.summary,
            }
            for result in results
        },
    }
    summary_path = run_root / "routing_probe_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    for result in results:
        print(
            f"{result.policy}: switches={result.summary['session_worker_switch_count']} "
            f"upstreams={result.summary['upstream_counts']} trace={result.trace_dir}"
        )
    print(f"Wrote routing summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
