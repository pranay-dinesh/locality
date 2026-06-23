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

from locality.agent_gateway import (
    GatewayConfig,
    GatewayState,
    GatewayUpstream,
    build_gateway_handler,
)


DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_OLLAMA_MODEL = "qwen2.5-coder:1.5b"
LeasePolicy = Literal["round-robin", "session-affinity", "agent-locality-lease"]
LEASE_POLICIES: tuple[LeasePolicy, ...] = (
    "round-robin",
    "session-affinity",
    "agent-locality-lease",
)


@dataclass(frozen=True)
class LeaseCallResult:
    label: str
    session_id: str
    status_code: int
    upstream_id: str
    worker_id: str


@dataclass(frozen=True)
class LeasePolicyResult:
    policy: LeasePolicy
    trace_dir: Path
    report_dir: Path
    call_results: list[LeaseCallResult]
    summary: dict[str, Any]
    import_check_returncode: int | None


def build_lease_payloads(
    *,
    model: str,
    min_prefix_tokens: int = 0,
) -> list[tuple[str, dict[str, Any]]]:
    hot_session = "sess-lease-hot"
    cold_session = "sess-lease-cold"
    return [
        build_hot_payload(
            model=model,
            session_id=hot_session,
            label="hot-turn-1",
            routing_time_ms=0,
            min_prefix_tokens=min_prefix_tokens,
        ),
        build_hot_payload(
            model=model,
            session_id=hot_session,
            label="hot-turn-2",
            routing_time_ms=100,
            min_prefix_tokens=min_prefix_tokens,
        ),
        build_cold_payload(
            model=model,
            session_id=cold_session,
            label="cold-turn-1",
            routing_time_ms=0,
            min_prefix_tokens=min_prefix_tokens,
        ),
        build_cold_payload(
            model=model,
            session_id=cold_session,
            label="cold-turn-2",
            routing_time_ms=100,
            min_prefix_tokens=min_prefix_tokens,
        ),
        build_hot_payload(
            model=model,
            session_id=hot_session,
            label="hot-turn-3-after-expiry",
            routing_time_ms=700,
            min_prefix_tokens=min_prefix_tokens,
        ),
        build_hot_payload(
            model=model,
            session_id=hot_session,
            label="hot-turn-4-renewed",
            routing_time_ms=800,
            min_prefix_tokens=min_prefix_tokens,
        ),
    ]


def build_hot_payload(
    *,
    model: str,
    session_id: str,
    label: str,
    routing_time_ms: int,
    min_prefix_tokens: int = 0,
) -> tuple[str, dict[str, Any]]:
    turn_number = label.rsplit("-", 1)[-1]
    locality_metadata: dict[str, Any] = {
        "session_id": session_id,
        "session_affinity_key": session_id,
        "workflow_id": "wf-agent-locality-lease-hot",
        "step_id": f"hot-{turn_number}",
        "affinity_lease_ms": 300,
        "routing_time_ms": routing_time_ms,
        "tool_wait_expected_ms": 600,
    }
    if min_prefix_tokens > 0:
        locality_metadata["min_prefix_tokens"] = min_prefix_tokens
    return (
        label,
        {
            "model": model,
            "temperature": 0,
            "max_tokens": 32,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are serving a Locality agent-locality lease probe. "
                        "Return terse sanitized labels only."
                    ),
                },
                {
                    "role": "developer",
                    "content": (
                        "Stable cacheable context: avoid raw tool output, secrets, "
                        "logs, code, or customer data."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Return a safe lease probe label for {label}.",
                },
            ],
            "metadata": {
                "locality": locality_metadata
            },
        },
    )


def build_cold_payload(
    *,
    model: str,
    session_id: str,
    label: str,
    routing_time_ms: int,
    min_prefix_tokens: int = 0,
) -> tuple[str, dict[str, Any]]:
    turn_number = label.rsplit("-", 1)[-1]
    locality_metadata: dict[str, Any] = {
        "session_id": session_id,
        "session_affinity_key": session_id,
        "workflow_id": "wf-agent-locality-lease-cold",
        "step_id": f"cold-{turn_number}",
        "affinity_lease_ms": 300,
        "routing_time_ms": routing_time_ms,
    }
    if min_prefix_tokens > 0:
        locality_metadata["min_prefix_tokens"] = min_prefix_tokens
    return (
        label,
        {
            "model": model,
            "temperature": 0,
            "max_tokens": 32,
            "messages": [
                {
                    "role": "user",
                    "content": f"Return a safe no-lease probe label for {label}.",
                },
            ],
            "metadata": {
                "locality": locality_metadata
            },
        },
    )


def run_lease_policy(
    *,
    policy: LeasePolicy,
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
    min_prefix_tokens: int = 0,
) -> LeasePolicyResult:
    config = GatewayConfig(
        upstream_base_url=upstream_a_base_url,
        trace_dir=trace_dir,
        engine=engine,
        gpu_pool=f"local-agent-lease-{policy}",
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
    call_results: list[LeaseCallResult] = []
    try:
        gateway_url = f"http://{host}:{gateway.server_port}/v1/chat/completions"
        for label, payload in build_lease_payloads(
            model=model,
            min_prefix_tokens=min_prefix_tokens,
        ):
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
            raise RuntimeError(f"{policy} import-check failed with exit code {completed.returncode}")

    return LeasePolicyResult(
        policy=policy,
        trace_dir=trace_dir,
        report_dir=report_dir,
        call_results=call_results,
        summary=summarize_lease_trace(trace_dir),
        import_check_returncode=import_check_returncode,
    )


def post_chat_completion(
    *,
    gateway_url: str,
    payload: dict[str, Any],
    label: str,
    timeout_sec: float,
) -> LeaseCallResult:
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
            locality = payload.get("metadata", {}).get("locality", {})
            session_id = locality.get("session_id") if isinstance(locality, dict) else None
            return LeaseCallResult(
                label=label,
                session_id=session_id if isinstance(session_id, str) else "unknown-session",
                status_code=int(response.status),
                upstream_id=response.headers.get("X-Locality-Upstream", "unknown"),
                worker_id=response.headers.get("X-Locality-Worker", "unknown"),
            )
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Could not reach the gateway or upstream while running {label}. "
            f"Original error: {exc}"
        ) from exc


def summarize_lease_trace(trace_dir: Path) -> dict[str, Any]:
    rows = read_jsonl(trace_dir / "request_dump.jsonl")
    sequence_by_session: dict[str, list[str]] = {}
    lease_reasons: list[str] = []
    min_prefix_values: list[str] = []
    lease_active_count = 0
    lease_reused_count = 0
    for row in rows:
        session_id = str(row.get("session_id", "unknown-session"))
        upstream_id = str(row.get("upstream_id", "unknown-upstream"))
        sequence_by_session.setdefault(session_id, []).append(upstream_id)
        metadata = row.get("payload_metadata")
        if not isinstance(metadata, dict):
            continue
        if metadata.get("agent_locality_lease_active") is True:
            lease_active_count += 1
        if metadata.get("agent_locality_lease_reused") is True:
            lease_reused_count += 1
        reason = metadata.get("agent_locality_lease_reason")
        if isinstance(reason, str):
            lease_reasons.append(reason)
        min_prefix = metadata.get("agent_locality_min_prefix_tokens")
        if isinstance(min_prefix, int) and not isinstance(min_prefix, bool):
            min_prefix_values.append(str(min_prefix))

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
        "agent_locality_lease_active_count": lease_active_count,
        "agent_locality_lease_new_count": max(0, lease_active_count - lease_reused_count),
        "agent_locality_lease_reused_count": lease_reused_count,
        "agent_locality_no_lease_count": max(0, len(rows) - lease_active_count),
        "agent_locality_lease_reason_counts": count_values(lease_reasons),
        "agent_locality_min_prefix_token_counts": count_values(min_prefix_values),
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
            "Compare round-robin, static session affinity, and agent-locality "
            "lease routing labels through the local Locality Gateway."
        )
    )
    parser.add_argument("--upstream-a-base-url", default=DEFAULT_OLLAMA_BASE_URL)
    parser.add_argument("--upstream-b-base-url", default=DEFAULT_OLLAMA_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--engine", default="ollama")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--timeout-sec", type=float, default=120.0)
    parser.add_argument("--min-prefix-tokens", type=int, default=0)
    parser.add_argument("--run-root", type=Path, default=None)
    parser.add_argument("--report-root", type=Path, default=Path("reports"))
    parser.add_argument("--skip-import-check", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.min_prefix_tokens < 0:
        print("--min-prefix-tokens must be 0 or greater", file=sys.stderr)
        return 1
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_root = args.run_root or Path("runs") / f"agent_gateway_lease_probe_{timestamp}"
    run_root.mkdir(parents=True, exist_ok=True)
    results: list[LeasePolicyResult] = []
    try:
        for policy in LEASE_POLICIES:
            trace_dir = run_root / policy.replace("-", "_")
            report_dir = args.report_root / f"{run_root.name}_{policy.replace('-', '_')}_import"
            results.append(
                run_lease_policy(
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
                    min_prefix_tokens=args.min_prefix_tokens,
                )
            )
    except Exception as exc:
        print(f"Gateway lease probe failed: {exc}", file=sys.stderr)
        return 1

    summary = {
        "run_root": str(run_root),
        "model": args.model,
        "engine": args.engine,
        "upstream_a_base_url": args.upstream_a_base_url,
        "upstream_b_base_url": args.upstream_b_base_url,
        "agent_locality_min_prefix_tokens": args.min_prefix_tokens,
        "policies": {
            result.policy: {
                "trace_dir": str(result.trace_dir),
                "report_dir": str(result.report_dir),
                **result.summary,
            }
            for result in results
        },
    }
    summary_path = run_root / "lease_probe_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    for result in results:
        print(
            f"{result.policy}: switches={result.summary['session_worker_switch_count']} "
            f"leases={result.summary['agent_locality_lease_active_count']} "
            f"reused={result.summary['agent_locality_lease_reused_count']} "
            f"upstreams={result.summary['upstream_counts']} trace={result.trace_dir}"
        )
    print(f"Wrote lease summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
