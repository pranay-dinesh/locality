from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from run_agent_packet_probe import (
    DEFAULT_TEMPERATURE,
    DEFAULT_VLLM_BASE_URL,
    DEFAULT_VLLM_MODEL,
    DEVELOPER_CONTEXT,
    DYNAMIC_STEP_CONTEXT_TEMPLATE,
    NvidiaSmiCapture,
    ProbeHttpError,
    SYSTEM_CONTEXT,
    build_agent_trace_row,
    build_chat_payload,
    build_engine_request_row,
    build_static_context,
    build_tool_wait_row,
    prompt_token_estimate,
    run_timestamp,
    stable_hash,
    stream_chat_completion,
    utc_now_iso,
    write_engine_dump,
    write_jsonl,
)


SUPPORTED_POLICIES = ("affinity", "round-robin")


@dataclass(frozen=True)
class Endpoint:
    base_url: str
    worker_id: str


@dataclass(frozen=True)
class SessionPlan:
    session_index: int
    session_id: str
    workflow_id: str
    session_context: str
    prefix_hash: str


def parse_base_urls(raw: str) -> list[str]:
    urls = [part.strip().rstrip("/") for part in raw.split(",") if part.strip()]
    if not urls:
        raise ValueError("--base-urls must include at least one endpoint")
    return urls


def endpoint_index_for_call(
    *,
    policy: str,
    session_index: int,
    turn_index: int,
    global_call_index: int,
    endpoint_count: int,
) -> int:
    if endpoint_count <= 0:
        raise ValueError("endpoint_count must be positive")
    if policy == "affinity":
        return session_index % endpoint_count
    if policy == "round-robin":
        return (session_index + turn_index) % endpoint_count
    raise ValueError(f"policy must be one of: {', '.join(SUPPORTED_POLICIES)}")


def build_session_plans(
    *,
    run_id: str,
    session_count: int,
    workflow_family: str,
    static_context: str,
) -> list[SessionPlan]:
    if session_count <= 0:
        raise ValueError("session_count must be positive")
    plans: list[SessionPlan] = []
    for index in range(session_count):
        session_id = "sess-" + stable_hash(run_id, str(index), length=12)
        workflow_id = "wf-" + stable_hash(session_id, workflow_family, length=12)
        session_context = (
            "Repeated sanitized session identity: "
            f"session {index + 1}; stable synthetic project label "
            f"{stable_hash(session_id, length=8)}; no secrets, code, tool output, or customer data."
        )
        prefix_hash = "prefix-" + stable_hash(
            SYSTEM_CONTEXT,
            DEVELOPER_CONTEXT,
            session_context,
            static_context,
            length=12,
        )
        plans.append(
            SessionPlan(
                session_index=index,
                session_id=session_id,
                workflow_id=workflow_id,
                session_context=session_context,
                prefix_hash=prefix_hash,
            )
        )
    return plans


def build_session_messages(
    *,
    plan: SessionPlan,
    turn_index: int,
    total_turns: int,
    static_context: str,
    developer_role: str,
) -> list[dict[str, str]]:
    step_id = f"session-{plan.session_index + 1:02d}-turn-{turn_index + 1:02d}"
    return [
        {"role": "system", "content": SYSTEM_CONTEXT},
        {"role": developer_role, "content": DEVELOPER_CONTEXT},
        {"role": developer_role, "content": plan.session_context},
        {"role": developer_role, "content": static_context},
        {
            "role": developer_role,
            "content": DYNAMIC_STEP_CONTEXT_TEMPLATE.format(step_id=step_id),
        },
        {
            "role": "user",
            "content": (
                f"Session {plan.session_index + 1}, turn {turn_index + 1}/{total_turns}: "
                "return three terse labels for safe agent GPU routing evidence."
            ),
        },
    ]


def build_cache_route_event(
    *,
    timestamp: str,
    request_id: str,
    workflow_family: str,
    session_id: str,
    worker_id: str,
    gpu_pool: str,
    engine: str,
    model: str,
    prefix_hash: str,
    hit: bool,
    policy: str,
) -> dict[str, Any]:
    return {
        "timestamp": timestamp,
        "event_type": "ArtifactMatched" if hit else "CacheMiss",
        "workflow_id": workflow_family,
        "session_id": session_id,
        "request_id": request_id,
        "worker_id": worker_id,
        "gpu_pool": gpu_pool,
        "engine": engine,
        "model_id": model,
        "artifact_type": "kv_prefix_route_observation",
        "artifact_id": f"{worker_id}:{prefix_hash}",
        "prefix_hash": prefix_hash,
        "residency": "gpu",
        "hit": hit,
        "miss": not hit,
        "reason": f"{policy}_routing_observed_prefix_on_worker",
        "cache_signal_basis": "same_sanitized_prefix_sent_to_same_worker",
    }


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def summarize_policy(
    *,
    policy: str,
    endpoint_count: int,
    session_count: int,
    turns: int,
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    warm = [row for row in results if row["repeated_prefix_observed"]]
    all_ttft = [float(row["ttft_ms"]) for row in results if row.get("ttft_ms") is not None]
    warm_ttft = [float(row["ttft_ms"]) for row in warm if row.get("ttft_ms") is not None]
    all_latency = [
        float(row["latency_ms"]) for row in results if row.get("latency_ms") is not None
    ]
    warm_latency = [
        float(row["latency_ms"]) for row in warm if row.get("latency_ms") is not None
    ]
    output_tokens = sum(int(row.get("output_tokens") or 0) for row in results)
    start_times = [str(row["start_time"]) for row in results if row.get("start_time")]
    end_times = [str(row["end_time"]) for row in results if row.get("end_time")]
    duration_sec = None
    if start_times and end_times:
        from datetime import datetime

        start = datetime.fromisoformat(min(start_times).replace("Z", "+00:00"))
        end = datetime.fromisoformat(max(end_times).replace("Z", "+00:00"))
        duration_sec = max(0.0, (end - start).total_seconds())
    return {
        "policy": policy,
        "endpoint_count": endpoint_count,
        "session_count": session_count,
        "turns": turns,
        "call_count": len(results),
        "expected_worker_prefix_hit_ratio": (
            len(warm) / len(results) if results else None
        ),
        "ttft_p50_ms": percentile(all_ttft, 0.50),
        "ttft_p95_ms": percentile(all_ttft, 0.95),
        "warm_ttft_p50_ms": percentile(warm_ttft, 0.50),
        "warm_ttft_p95_ms": percentile(warm_ttft, 0.95),
        "latency_p50_ms": percentile(all_latency, 0.50),
        "latency_p95_ms": percentile(all_latency, 0.95),
        "warm_latency_p50_ms": percentile(warm_latency, 0.50),
        "warm_latency_p95_ms": percentile(warm_latency, 0.95),
        "output_tokens": output_tokens,
        "duration_sec": duration_sec,
        "useful_tokens_per_sec": (
            output_tokens / duration_sec if duration_sec and duration_sec > 0 else None
        ),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a sanitized multi-session routing probe against two or more "
            "OpenAI-compatible endpoints."
        )
    )
    parser.add_argument("--engine", default="vllm")
    parser.add_argument(
        "--base-urls",
        default=f"{DEFAULT_VLLM_BASE_URL},http://127.0.0.1:8001/v1",
        help="Comma-separated OpenAI-compatible base URLs.",
    )
    parser.add_argument("--model", default=DEFAULT_VLLM_MODEL)
    parser.add_argument("--policy", choices=SUPPORTED_POLICIES, default="affinity")
    parser.add_argument("--sessions", type=int, default=8)
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--timeout-sec", type=float, default=180.0)
    parser.add_argument("--static-context-repetitions", type=int, default=48)
    parser.add_argument("--tool-wait-sec", type=float, default=0.25)
    parser.add_argument("--gpu-pool", default="session-affinity-probe-pool")
    parser.add_argument("--worker-prefix", default="worker")
    parser.add_argument("--developer-role", choices=("system", "developer"), default="system")
    parser.add_argument("--api-key-env", default="")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--capture-nvidia-smi", action="store_true")
    return parser.parse_args(argv)


def run_probe(args: argparse.Namespace) -> Path:
    base_urls = parse_base_urls(args.base_urls)
    endpoints = [
        Endpoint(base_url=url, worker_id=f"{args.worker_prefix}-{index:02d}")
        for index, url in enumerate(base_urls)
    ]
    if args.static_context_repetitions < 0:
        raise ValueError("--static-context-repetitions must be 0 or greater")
    if args.turns <= 0:
        raise ValueError("--turns must be positive")
    if args.sessions <= 0:
        raise ValueError("--sessions must be positive")

    packet_timestamp = run_timestamp()
    out_dir = (
        args.out_dir
        or Path("runs") / f"session_affinity_probe_{args.policy}_{packet_timestamp}"
    )
    out_dir.mkdir(parents=True, exist_ok=False)

    workflow_family = f"session-affinity-{args.policy}-probe"
    run_id = "route-" + stable_hash(args.policy, packet_timestamp, length=12)
    static_context = build_static_context(args.static_context_repetitions)
    static_context_tokens_estimated = prompt_token_estimate(
        [{"role": args.developer_role, "content": static_context}]
    )
    plans = build_session_plans(
        run_id=run_id,
        session_count=args.sessions,
        workflow_family=workflow_family,
        static_context=static_context,
    )
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None

    nvidia_capture = NvidiaSmiCapture(out_dir / "nvidia_smi.csv")
    capture_started = nvidia_capture.start() if args.capture_nvidia_smi else False
    seen_worker_prefixes: set[tuple[str, str]] = set()
    agent_rows: list[dict[str, Any]] = []
    request_rows: list[dict[str, Any]] = []
    cache_rows: list[dict[str, Any]] = []
    summary_input_rows: list[dict[str, Any]] = []

    global_call_index = 0
    try:
        for turn_index in range(args.turns):
            for plan in plans:
                endpoint = endpoints[
                    endpoint_index_for_call(
                        policy=args.policy,
                        session_index=plan.session_index,
                        turn_index=turn_index,
                        global_call_index=global_call_index,
                        endpoint_count=len(endpoints),
                    )
                ]
                step_id = f"session-{plan.session_index + 1:02d}-turn-{turn_index + 1:02d}"
                request_id = f"req-{global_call_index + 1:04d}"
                messages = build_session_messages(
                    plan=plan,
                    turn_index=turn_index,
                    total_turns=args.turns,
                    static_context=static_context,
                    developer_role=args.developer_role,
                )
                prompt_estimate = prompt_token_estimate(messages)
                payload = build_chat_payload(
                    model=args.model,
                    messages=messages,
                    max_tokens=args.max_tokens,
                    include_stream_usage=True,
                )
                payload_metadata = {
                    "message_count": len(messages),
                    "message_roles": [message["role"] for message in messages],
                    "temperature": DEFAULT_TEMPERATURE,
                    "max_tokens": args.max_tokens,
                    "routing_policy": args.policy,
                    "session_index": plan.session_index,
                    "turn_index": turn_index,
                    "worker_id": endpoint.worker_id,
                    "endpoint_index": endpoints.index(endpoint),
                    "static_context_position": "stable-prefix",
                    "static_context_tokens_estimated": static_context_tokens_estimated,
                    "cacheable_prefix_tokens_estimated": prompt_token_estimate(
                        [
                            {"role": args.developer_role, "content": SYSTEM_CONTEXT},
                            {"role": args.developer_role, "content": DEVELOPER_CONTEXT},
                            {"role": args.developer_role, "content": plan.session_context},
                            {"role": args.developer_role, "content": static_context},
                        ]
                    ),
                    "stream": True,
                    "stream_usage_requested": True,
                    "stored_prompt_text": False,
                }
                worker_prefix_key = (endpoint.worker_id, plan.prefix_hash)
                repeated_on_worker = worker_prefix_key in seen_worker_prefixes
                try:
                    result = stream_chat_completion(
                        base_url=endpoint.base_url,
                        api_key=api_key,
                        payload=payload,
                        timeout_sec=args.timeout_sec,
                        request_id=request_id,
                        step_id=step_id,
                        prompt_tokens_fallback=prompt_estimate,
                        repeated_prefix_observed=repeated_on_worker,
                    )
                except ProbeHttpError as exc:
                    if exc.status_code in {400, 422} and "stream_options" in exc.body.lower():
                        payload = build_chat_payload(
                            model=args.model,
                            messages=messages,
                            max_tokens=args.max_tokens,
                            include_stream_usage=False,
                        )
                        payload_metadata["stream_usage_requested"] = False
                        result = stream_chat_completion(
                            base_url=endpoint.base_url,
                            api_key=api_key,
                            payload=payload,
                            timeout_sec=args.timeout_sec,
                            request_id=request_id,
                            step_id=step_id,
                            prompt_tokens_fallback=prompt_estimate,
                            repeated_prefix_observed=repeated_on_worker,
                        )
                    else:
                        raise
                seen_worker_prefixes.add(worker_prefix_key)

                agent_rows.append(
                    build_agent_trace_row(
                        result,
                        workflow_id=plan.workflow_id,
                        session_id=plan.session_id,
                        workflow_family=workflow_family,
                        engine=args.engine,
                        model=args.model,
                        gpu_pool=args.gpu_pool,
                        prefix_hash=plan.prefix_hash,
                        static_context_position="stable-prefix",
                        static_context_tokens_estimated=static_context_tokens_estimated,
                        cacheable_prefix_tokens_estimated=payload_metadata[
                            "cacheable_prefix_tokens_estimated"
                        ],
                    )
                )
                request_rows.append(
                    build_engine_request_row(
                        result,
                        engine=args.engine,
                        model=args.model,
                        gpu_pool=args.gpu_pool,
                        worker_id=endpoint.worker_id,
                        workflow_family=workflow_family,
                        prefix_hash=plan.prefix_hash,
                        payload_metadata=payload_metadata,
                    )
                )
                cache_rows.append(
                    build_cache_route_event(
                        timestamp=result.end_time,
                        request_id=request_id,
                        workflow_family=workflow_family,
                        session_id=plan.session_id,
                        worker_id=endpoint.worker_id,
                        gpu_pool=args.gpu_pool,
                        engine=args.engine,
                        model=args.model,
                        prefix_hash=plan.prefix_hash,
                        hit=repeated_on_worker,
                        policy=args.policy,
                    )
                )
                summary_input_rows.append(
                    {
                        "request_id": request_id,
                        "session_id": plan.session_id,
                        "worker_id": endpoint.worker_id,
                        "repeated_prefix_observed": repeated_on_worker,
                        "start_time": result.start_time,
                        "end_time": result.end_time,
                        "latency_ms": result.latency_ms,
                        "ttft_ms": result.ttft_ms,
                        "tpot_ms": result.tpot_ms,
                        "prompt_tokens": result.prompt_tokens,
                        "output_tokens": result.output_tokens,
                    }
                )
                print(
                    f"{request_id} {step_id} {endpoint.worker_id}: "
                    f"hit={int(repeated_on_worker)} latency={result.latency_ms:.1f}ms "
                    f"ttft={result.ttft_ms if result.ttft_ms is not None else 'n/a'}"
                )
                global_call_index += 1
            if turn_index + 1 < args.turns and args.tool_wait_sec > 0:
                wait_start = utc_now_iso()
                time.sleep(args.tool_wait_sec)
                wait_end = utc_now_iso()
                for plan in plans:
                    agent_rows.append(
                        build_tool_wait_row(
                            workflow_id=plan.workflow_id,
                            session_id=plan.session_id,
                            workflow_family=workflow_family,
                            step_id=f"session-{plan.session_index + 1:02d}-turn-{turn_index + 1:02d}-tool-wait",
                            tool_name="simulated-router-tool-wait",
                            start_time=wait_start,
                            end_time=wait_end,
                        )
                    )
    finally:
        if capture_started:
            nvidia_capture.stop()

    write_jsonl(out_dir / "agent_trace.jsonl", agent_rows)
    write_jsonl(out_dir / "cache_events.jsonl", cache_rows)
    engine_path = write_engine_dump(
        out_dir,
        engine=args.engine,
        request_rows=request_rows,
        metadata={
            "schema": "locality-session-affinity-probe-v1",
            "engine": args.engine,
            "model": args.model,
            "routing_policy": args.policy,
            "base_urls": base_urls,
            "worker_ids": [endpoint.worker_id for endpoint in endpoints],
            "sessions": args.sessions,
            "turns": args.turns,
            "static_context_repetitions": args.static_context_repetitions,
            "static_context_tokens_estimated": static_context_tokens_estimated,
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "cache_signal_basis": "same_sanitized_prefix_sent_to_same_worker",
        },
    )
    summary = summarize_policy(
        policy=args.policy,
        endpoint_count=len(endpoints),
        session_count=args.sessions,
        turns=args.turns,
        results=summary_input_rows,
    )
    (out_dir / "session_affinity_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    packet_name = out_dir.name
    print(f"Wrote agent trace: {out_dir / 'agent_trace.jsonl'}")
    print(f"Wrote cache route events: {out_dir / 'cache_events.jsonl'}")
    print(f"Wrote request dump: {engine_path}")
    print(f"Wrote summary: {out_dir / 'session_affinity_summary.json'}")
    print("Validate with:")
    print(
        ".venv\\Scripts\\locality.exe advisor import-check "
        f"--source {out_dir} --strict-readiness --out reports/{packet_name}_import"
    )
    return out_dir


def main(argv: list[str] | None = None) -> None:
    run_probe(parse_args(argv))


if __name__ == "__main__":
    main()
