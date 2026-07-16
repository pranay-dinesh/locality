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
    next_step_commands,
    prompt_token_estimate,
    run_timestamp,
    stable_hash,
    stream_chat_completion,
    utc_now_iso,
    write_engine_dump,
    write_jsonl,
)


SUPPORTED_POLICIES = (
    "round-robin",
    "session-affinity",
    "agent-locality-lease",
    "resume-aware-locality-lease",
)
SUPPORTED_WORKLOAD_SHAPES = ("uniform", "skewed-agent")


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
    session_kind: str
    active_turns: int


@dataclass(frozen=True)
class AgentLocalityLease:
    endpoint_index: int
    expires_at_ms: int
    score: int
    reason: str
    lease_ms: int


@dataclass
class RoutingState:
    round_robin_index: int = 0
    leases: dict[str, AgentLocalityLease] | None = None
    session_prefix_endpoint_indexes: dict[tuple[str, str], int] | None = None

    def __post_init__(self) -> None:
        if self.leases is None:
            self.leases = {}
        if self.session_prefix_endpoint_indexes is None:
            self.session_prefix_endpoint_indexes = {}


@dataclass(frozen=True)
class RoutingDecision:
    endpoint_index: int
    lease_active: bool
    lease_reused: bool
    lease_new: bool
    lease_expired: bool
    lease_ms: int | None
    lease_expires_at_ms: int | None
    lease_score: int
    lease_reason: str
    resume_aware_route: bool = False
    resume_aware_reason: str = "not_evaluated"


def parse_base_urls(raw: str) -> list[str]:
    urls = [part.strip().rstrip("/") for part in raw.split(",") if part.strip()]
    if not urls:
        raise ValueError("--base-urls must include at least one endpoint")
    return urls


def routing_time_ms_for_turn(
    *,
    turn_index: int,
    lease_ms: int,
    hot_burst_turns: int,
    in_lease_gap_ms: int,
    expiry_gap_ms: int,
) -> int:
    if turn_index < 0:
        raise ValueError("turn_index must be non-negative")
    if hot_burst_turns <= 0:
        raise ValueError("hot_burst_turns must be positive")
    if turn_index < hot_burst_turns:
        return turn_index * in_lease_gap_ms
    last_hot_time = (hot_burst_turns - 1) * in_lease_gap_ms
    post_expiry_start = last_hot_time + lease_ms + expiry_gap_ms
    return post_expiry_start + ((turn_index - hot_burst_turns) * in_lease_gap_ms)


def select_endpoint(
    *,
    policy: str,
    plan: SessionPlan,
    turn_index: int,
    endpoint_count: int,
    routing_state: RoutingState,
    routing_time_ms: int,
    lease_ms: int,
    locality_score: int,
    locality_reason: str,
) -> RoutingDecision:
    if endpoint_count <= 0:
        raise ValueError("endpoint_count must be positive")
    if policy == "session-affinity":
        return RoutingDecision(
            endpoint_index=plan.session_index % endpoint_count,
            lease_active=False,
            lease_reused=False,
            lease_new=False,
            lease_expired=False,
            lease_ms=None,
            lease_expires_at_ms=None,
            lease_score=0,
            lease_reason="not_evaluated",
        )
    if policy == "round-robin":
        return RoutingDecision(
            endpoint_index=(plan.session_index + turn_index) % endpoint_count,
            lease_active=False,
            lease_reused=False,
            lease_new=False,
            lease_expired=False,
            lease_ms=None,
            lease_expires_at_ms=None,
            lease_score=0,
            lease_reason="not_evaluated",
        )
    if policy not in {"agent-locality-lease", "resume-aware-locality-lease"}:
        raise ValueError(f"policy must be one of: {', '.join(SUPPORTED_POLICIES)}")

    assert routing_state.leases is not None
    assert routing_state.session_prefix_endpoint_indexes is not None
    existing = routing_state.leases.get(plan.session_id)
    if existing is not None and existing.expires_at_ms > routing_time_ms:
        active_lease = existing
        if locality_score > 0 and lease_ms > 0:
            active_lease = AgentLocalityLease(
                endpoint_index=existing.endpoint_index,
                expires_at_ms=routing_time_ms + lease_ms,
                score=locality_score,
                reason=locality_reason,
                lease_ms=lease_ms,
            )
            routing_state.leases[plan.session_id] = active_lease
        if locality_score > 0:
            routing_state.session_prefix_endpoint_indexes[
                (plan.session_id, plan.prefix_hash)
            ] = active_lease.endpoint_index
        return RoutingDecision(
            endpoint_index=active_lease.endpoint_index,
            lease_active=True,
            lease_reused=True,
            lease_new=False,
            lease_expired=False,
            lease_ms=active_lease.lease_ms,
            lease_expires_at_ms=active_lease.expires_at_ms,
            lease_score=active_lease.score,
            lease_reason=active_lease.reason,
        )

    lease_expired = existing is not None
    if policy == "resume-aware-locality-lease" and locality_score > 0 and lease_ms > 0:
        session_prefix = (plan.session_id, plan.prefix_hash)
        resume_endpoint_index = routing_state.session_prefix_endpoint_indexes.get(
            session_prefix
        )
        if resume_endpoint_index is not None and 0 <= resume_endpoint_index < endpoint_count:
            lease = AgentLocalityLease(
                endpoint_index=resume_endpoint_index,
                expires_at_ms=routing_time_ms + lease_ms,
                score=locality_score,
                reason=locality_reason,
                lease_ms=lease_ms,
            )
            routing_state.leases[plan.session_id] = lease
            routing_state.session_prefix_endpoint_indexes[session_prefix] = resume_endpoint_index
            return RoutingDecision(
                endpoint_index=resume_endpoint_index,
                lease_active=True,
                lease_reused=False,
                lease_new=True,
                lease_expired=lease_expired,
                lease_ms=lease.lease_ms,
                lease_expires_at_ms=lease.expires_at_ms,
                lease_score=lease.score,
                lease_reason=lease.reason,
                resume_aware_route=True,
                resume_aware_reason="session_prefix_seen_before",
            )

    endpoint_index = routing_state.round_robin_index % endpoint_count
    routing_state.round_robin_index += 1
    if locality_score > 0 and lease_ms > 0:
        lease = AgentLocalityLease(
            endpoint_index=endpoint_index,
            expires_at_ms=routing_time_ms + lease_ms,
            score=locality_score,
            reason=locality_reason,
            lease_ms=lease_ms,
        )
        routing_state.leases[plan.session_id] = lease
        routing_state.session_prefix_endpoint_indexes[
            (plan.session_id, plan.prefix_hash)
        ] = endpoint_index
        return RoutingDecision(
            endpoint_index=endpoint_index,
            lease_active=True,
            lease_reused=False,
            lease_new=True,
            lease_expired=lease_expired,
            lease_ms=lease.lease_ms,
            lease_expires_at_ms=lease.expires_at_ms,
            lease_score=lease.score,
            lease_reason=lease.reason,
        )
    routing_state.leases.pop(plan.session_id, None)
    return RoutingDecision(
        endpoint_index=endpoint_index,
        lease_active=False,
        lease_reused=False,
        lease_new=False,
        lease_expired=lease_expired,
        lease_ms=lease_ms,
        lease_expires_at_ms=None,
        lease_score=locality_score,
        lease_reason=locality_reason,
    )


def score_agent_locality(
    *,
    cacheable_prefix_tokens: int,
    tool_wait_expected_ms: int,
    min_prefix_tokens: int,
) -> tuple[int, str]:
    prefix_tokens = max(0, cacheable_prefix_tokens)
    min_prefix = max(0, min_prefix_tokens)
    if min_prefix > 0 and prefix_tokens < min_prefix:
        return 0, "below_min_prefix_tokens"

    tool_wait_score = max(0, tool_wait_expected_ms) // 100
    score = prefix_tokens + tool_wait_score
    reasons: list[str] = []
    if prefix_tokens > 0:
        reasons.append("stable_prefix")
    if tool_wait_expected_ms > 0:
        reasons.append("tool_wait_expected")
    if not reasons:
        return 0, "no_positive_locality_signal"
    if min_prefix > 0:
        reasons.append(f"min_prefix_tokens_{min_prefix}")
    return score, "+".join(reasons)


def build_session_plans(
    *,
    run_id: str,
    session_count: int,
    workflow_family: str,
    static_context: str,
    total_turns: int = 5,
    workload_shape: str = "uniform",
    hot_burst_turns: int = 3,
) -> list[SessionPlan]:
    if session_count <= 0:
        raise ValueError("session_count must be positive")
    if total_turns <= 0:
        raise ValueError("total_turns must be positive")
    if workload_shape not in SUPPORTED_WORKLOAD_SHAPES:
        raise ValueError(f"workload_shape must be one of: {', '.join(SUPPORTED_WORKLOAD_SHAPES)}")
    plans: list[SessionPlan] = []
    for index in range(session_count):
        session_id = "sess-" + stable_hash(run_id, str(index), length=12)
        workflow_id = "wf-" + stable_hash(session_id, workflow_family, length=12)
        session_kind = "normal-agent"
        active_turns = total_turns
        if workload_shape == "skewed-agent":
            if index == 0:
                session_kind = "whale-agent"
            else:
                active_turns = min(total_turns, max(1, hot_burst_turns))
        session_context = (
            "Repeated sanitized lease session identity: "
            f"session {index + 1}; kind {session_kind}; active turns {active_turns}; "
            "stable synthetic lease label "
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
                session_kind=session_kind,
                active_turns=active_turns,
            )
        )
    return plans


def active_plans_for_turn(
    plans: list[SessionPlan],
    *,
    turn_index: int,
) -> list[SessionPlan]:
    return [plan for plan in plans if turn_index < plan.active_turns]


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
                f"Session {plan.session_index + 1}, kind {plan.session_kind}, "
                f"turn {turn_index + 1}/{total_turns}: "
                "return three terse labels for safe agent locality lease evidence."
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
    lease_reused: bool,
    resume_aware_route: bool,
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
        "agent_locality_lease_reused": lease_reused,
        "agent_locality_resume_aware_route": resume_aware_route,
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
    engine: str = "unknown",
    model: str = "unknown",
    base_urls: list[str] | None = None,
    workload_shape: str,
    endpoint_count: int,
    session_count: int,
    turns: int,
    lease_ms: int,
    hot_burst_turns: int,
    results: list[dict[str, Any]],
    min_prefix_tokens: int = 0,
) -> dict[str, Any]:
    sequence_by_session: dict[str, list[str]] = {}
    workers_by_session: dict[str, set[str]] = {}
    calls_by_session: dict[str, int] = {}
    session_kind_by_session: dict[str, str] = {}
    estimated_prefill_tokens_by_worker: dict[str, int] = {}
    estimated_cold_prefix_recompute_tokens = 0
    estimated_worker_prefix_cache_value_tokens = 0
    for row in results:
        session_id = str(row["session_id"])
        worker_id = str(row["worker_id"])
        sequence_by_session.setdefault(session_id, []).append(worker_id)
        workers_by_session.setdefault(session_id, set()).add(worker_id)
        calls_by_session[session_id] = calls_by_session.get(session_id, 0) + 1
        session_kind = str(row.get("session_kind", "unknown"))
        session_kind_by_session[session_id] = session_kind
        prompt_tokens = int(row.get("prompt_tokens") or 0)
        cacheable_prefix_tokens = int(row.get("cacheable_prefix_tokens_estimated") or 0)
        estimated_prefill_tokens_by_worker[worker_id] = (
            estimated_prefill_tokens_by_worker.get(worker_id, 0) + prompt_tokens
        )
        if row["repeated_prefix_observed"]:
            estimated_worker_prefix_cache_value_tokens += cacheable_prefix_tokens
        else:
            estimated_cold_prefix_recompute_tokens += cacheable_prefix_tokens
    switches_by_session = {
        session_id: count_switches(sequence)
        for session_id, sequence in sequence_by_session.items()
    }
    warm = [row for row in results if row["repeated_prefix_observed"]]
    lease_rows = [row for row in results if row.get("agent_locality_lease_active")]
    lease_reused_rows = [row for row in results if row.get("agent_locality_lease_reused")]
    lease_new_rows = [row for row in results if row.get("agent_locality_lease_new")]
    lease_expired_rows = [row for row in results if row.get("agent_locality_lease_expired")]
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
    avg_workers = (
        sum(len(workers) for workers in workers_by_session.values()) / len(workers_by_session)
        if workers_by_session
        else None
    )
    upstream_counts = count_values(str(row["worker_id"]) for row in results)
    worker_request_imbalance = _distribution_imbalance(upstream_counts)
    estimated_prefill_token_imbalance = _distribution_imbalance(
        estimated_prefill_tokens_by_worker
    )
    max_worker_request_share = _max_share(upstream_counts)
    max_worker_prefill_token_share = _max_share(estimated_prefill_tokens_by_worker)
    return {
        "policy": policy,
        "engine": engine,
        "model": model,
        "base_urls": base_urls or [],
        "workload_shape": workload_shape,
        "endpoint_count": endpoint_count,
        "session_count": session_count,
        "turns": turns,
        "call_count": len(results),
        "lease_ms": lease_ms,
        "hot_burst_turns": hot_burst_turns,
        "agent_locality_min_prefix_tokens": min_prefix_tokens,
        "expected_worker_prefix_hit_ratio": (
            len(warm) / len(results) if results else None
        ),
        "session_upstream_sequences": sequence_by_session,
        "session_kind_by_session": session_kind_by_session,
        "calls_by_session": calls_by_session,
        "session_worker_switch_count": sum(switches_by_session.values()),
        "session_worker_switches_by_session": switches_by_session,
        "avg_workers_per_session": avg_workers,
        "upstream_counts": upstream_counts,
        "worker_request_imbalance": worker_request_imbalance,
        "max_worker_request_share": max_worker_request_share,
        "estimated_prefill_tokens_by_worker": estimated_prefill_tokens_by_worker,
        "estimated_prefill_token_imbalance": estimated_prefill_token_imbalance,
        "max_worker_prefill_token_share": max_worker_prefill_token_share,
        "estimated_cold_prefix_recompute_tokens": estimated_cold_prefix_recompute_tokens,
        "estimated_worker_prefix_cache_value_tokens": (
            estimated_worker_prefix_cache_value_tokens
        ),
        "agent_locality_lease_active_count": len(lease_rows),
        "agent_locality_lease_new_count": len(lease_new_rows),
        "agent_locality_lease_reused_count": len(lease_reused_rows),
        "agent_locality_lease_expired_count": len(lease_expired_rows),
        "agent_locality_lease_reason_counts": count_values(
            str(row.get("agent_locality_lease_reason", "not_evaluated"))
            for row in results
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


def count_switches(values: list[str]) -> int:
    return sum(1 for previous, current in zip(values, values[1:]) if previous != current)


def count_values(values: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def _distribution_imbalance(values: dict[str, int]) -> int:
    if not values:
        return 0
    return max(values.values()) - min(values.values())


def _max_share(values: dict[str, int]) -> float | None:
    total = sum(values.values())
    if total <= 0:
        return None
    return max(values.values()) / total


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a sanitized streamed vLLM routing benchmark for round-robin, "
            "static session affinity, or bounded Agent Locality Leases."
        )
    )
    parser.add_argument("--engine", default="vllm")
    parser.add_argument(
        "--base-urls",
        default=f"{DEFAULT_VLLM_BASE_URL},http://127.0.0.1:8001/v1",
        help="Comma-separated OpenAI-compatible base URLs.",
    )
    parser.add_argument("--model", default=DEFAULT_VLLM_MODEL)
    parser.add_argument("--policy", choices=SUPPORTED_POLICIES, default="agent-locality-lease")
    parser.add_argument("--sessions", type=int, default=5)
    parser.add_argument("--turns", type=int, default=5)
    parser.add_argument("--workload-shape", choices=SUPPORTED_WORKLOAD_SHAPES, default="uniform")
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--timeout-sec", type=float, default=180.0)
    parser.add_argument("--static-context-repetitions", type=int, default=48)
    parser.add_argument("--tool-wait-sec", type=float, default=0.25)
    parser.add_argument("--lease-ms", type=int, default=300)
    parser.add_argument("--lease-hot-burst-turns", type=int, default=3)
    parser.add_argument("--min-prefix-tokens", type=int, default=0)
    parser.add_argument("--lease-in-window-gap-ms", type=int, default=100)
    parser.add_argument("--lease-expiry-gap-ms", type=int, default=200)
    parser.add_argument("--tool-wait-expected-ms", type=int, default=600)
    parser.add_argument("--gpu-pool", default="agent-locality-lease-probe-pool")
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
    if args.lease_ms < 0:
        raise ValueError("--lease-ms must be 0 or greater")
    if args.min_prefix_tokens < 0:
        raise ValueError("--min-prefix-tokens must be 0 or greater")

    packet_timestamp = run_timestamp()
    out_dir = (
        args.out_dir
        or Path("runs") / f"agent_locality_lease_probe_{args.policy}_{packet_timestamp}"
    )
    out_dir.mkdir(parents=True, exist_ok=False)

    workflow_family = f"agent-locality-lease-{args.policy}-probe"
    run_id = "lease-" + stable_hash(args.policy, packet_timestamp, length=12)
    static_context = build_static_context(args.static_context_repetitions)
    static_context_tokens_estimated = prompt_token_estimate(
        [{"role": args.developer_role, "content": static_context}]
    )
    plans = build_session_plans(
        run_id=run_id,
        session_count=args.sessions,
        workflow_family=workflow_family,
        static_context=static_context,
        total_turns=args.turns,
        workload_shape=args.workload_shape,
        hot_burst_turns=args.lease_hot_burst_turns,
    )
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None

    nvidia_capture = NvidiaSmiCapture(out_dir / "nvidia_smi.csv")
    capture_started = nvidia_capture.start() if args.capture_nvidia_smi else False
    seen_worker_prefixes: set[tuple[str, str]] = set()
    agent_rows: list[dict[str, Any]] = []
    request_rows: list[dict[str, Any]] = []
    cache_rows: list[dict[str, Any]] = []
    summary_input_rows: list[dict[str, Any]] = []
    routing_state = RoutingState()

    global_call_index = 0
    try:
        for turn_index in range(args.turns):
            routing_time_ms = routing_time_ms_for_turn(
                turn_index=turn_index,
                lease_ms=args.lease_ms,
                hot_burst_turns=args.lease_hot_burst_turns,
                in_lease_gap_ms=args.lease_in_window_gap_ms,
                expiry_gap_ms=args.lease_expiry_gap_ms,
            )
            active_plans = active_plans_for_turn(plans, turn_index=turn_index)
            for plan in active_plans:
                step_id = f"session-{plan.session_index + 1:02d}-turn-{turn_index + 1:02d}"
                messages = build_session_messages(
                    plan=plan,
                    turn_index=turn_index,
                    total_turns=plan.active_turns,
                    static_context=static_context,
                    developer_role=args.developer_role,
                )
                cacheable_prefix_tokens = prompt_token_estimate(
                    [
                        {"role": args.developer_role, "content": SYSTEM_CONTEXT},
                        {"role": args.developer_role, "content": DEVELOPER_CONTEXT},
                        {"role": args.developer_role, "content": plan.session_context},
                        {"role": args.developer_role, "content": static_context},
                    ]
                )
                locality_score, locality_reason = score_agent_locality(
                    cacheable_prefix_tokens=cacheable_prefix_tokens,
                    tool_wait_expected_ms=args.tool_wait_expected_ms,
                    min_prefix_tokens=args.min_prefix_tokens,
                )
                decision = select_endpoint(
                    policy=args.policy,
                    plan=plan,
                    turn_index=turn_index,
                    endpoint_count=len(endpoints),
                    routing_state=routing_state,
                    routing_time_ms=routing_time_ms,
                    lease_ms=args.lease_ms,
                    locality_score=locality_score,
                    locality_reason=locality_reason,
                )
                endpoint = endpoints[decision.endpoint_index]
                request_id = f"req-{global_call_index + 1:04d}"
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
                    "affinity_policy": args.policy,
                    "workload_shape": args.workload_shape,
                    "session_index": plan.session_index,
                    "session_kind": plan.session_kind,
                    "session_active_turns": plan.active_turns,
                    "turn_index": turn_index,
                    "worker_id": endpoint.worker_id,
                    "endpoint_index": decision.endpoint_index,
                    "static_context_position": "stable-prefix",
                    "static_context_tokens_estimated": static_context_tokens_estimated,
                    "cacheable_prefix_tokens_estimated": cacheable_prefix_tokens,
                    "stream": True,
                    "stream_usage_requested": True,
                    "stored_prompt_text": False,
                    "agent_locality_lease_active": decision.lease_active,
                    "agent_locality_lease_reused": decision.lease_reused,
                    "agent_locality_lease_new": decision.lease_new,
                    "agent_locality_lease_expired": decision.lease_expired,
                    "agent_locality_lease_ms": decision.lease_ms,
                    "agent_locality_lease_expires_at_ms": decision.lease_expires_at_ms,
                    "agent_locality_lease_score": decision.lease_score,
                    "agent_locality_lease_reason": decision.lease_reason,
                    "agent_locality_resume_aware_route": decision.resume_aware_route,
                    "agent_locality_resume_aware_reason": decision.resume_aware_reason,
                    "agent_locality_min_prefix_tokens": args.min_prefix_tokens,
                    "agent_locality_routing_time_ms": routing_time_ms,
                    "agent_locality_tool_wait_expected_ms": args.tool_wait_expected_ms,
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

                agent_row = build_agent_trace_row(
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
                    cacheable_prefix_tokens_estimated=cacheable_prefix_tokens,
                )
                agent_row.update(
                    {
                        "upstream_id": endpoint.worker_id,
                        "observed_worker_id": endpoint.worker_id,
                        "session_affinity_key": plan.session_id,
                        "affinity_policy": args.policy,
                        "routing_policy": args.policy,
                        **{
                            key: payload_metadata[key]
                            for key in payload_metadata
                            if key.startswith("agent_locality_")
                        },
                    }
                )
                agent_rows.append(agent_row)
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
                        lease_reused=decision.lease_reused,
                        resume_aware_route=decision.resume_aware_route,
                    )
                )
                summary_input_rows.append(
                    {
                        "request_id": request_id,
                        "session_id": plan.session_id,
                        "session_kind": plan.session_kind,
                        "session_active_turns": plan.active_turns,
                        "worker_id": endpoint.worker_id,
                        "repeated_prefix_observed": repeated_on_worker,
                        "start_time": result.start_time,
                        "end_time": result.end_time,
                        "latency_ms": result.latency_ms,
                        "ttft_ms": result.ttft_ms,
                        "tpot_ms": result.tpot_ms,
                        "prompt_tokens": result.prompt_tokens,
                        "cacheable_prefix_tokens_estimated": cacheable_prefix_tokens,
                        "output_tokens": result.output_tokens,
                        **{
                            key: payload_metadata[key]
                            for key in payload_metadata
                            if key.startswith("agent_locality_")
                        },
                    }
                )
                print(
                    f"{request_id} {step_id} {endpoint.worker_id}: "
                    f"hit={int(repeated_on_worker)} "
                    f"lease_reused={int(decision.lease_reused)} "
                    f"latency={result.latency_ms:.1f}ms "
                    f"ttft={result.ttft_ms if result.ttft_ms is not None else 'n/a'}"
                )
                global_call_index += 1
            if turn_index + 1 < args.turns and args.tool_wait_sec > 0:
                wait_start = utc_now_iso()
                time.sleep(args.tool_wait_sec)
                wait_end = utc_now_iso()
                for plan in active_plans_for_turn(plans, turn_index=turn_index + 1):
                    agent_rows.append(
                        build_tool_wait_row(
                            workflow_id=plan.workflow_id,
                            session_id=plan.session_id,
                            workflow_family=workflow_family,
                            step_id=f"session-{plan.session_index + 1:02d}-turn-{turn_index + 1:02d}-tool-wait",
                            tool_name="simulated-agent-locality-tool-wait",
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
            "schema": "locality-agent-locality-lease-probe-v1",
            "engine": args.engine,
            "model": args.model,
            "routing_policy": args.policy,
            "base_urls": base_urls,
            "worker_ids": [endpoint.worker_id for endpoint in endpoints],
            "sessions": args.sessions,
            "turns": args.turns,
            "workload_shape": args.workload_shape,
            "session_active_turns": {
                plan.session_id: plan.active_turns for plan in plans
            },
            "session_kind_by_session": {
                plan.session_id: plan.session_kind for plan in plans
            },
            "lease_ms": args.lease_ms,
            "lease_hot_burst_turns": args.lease_hot_burst_turns,
            "agent_locality_min_prefix_tokens": args.min_prefix_tokens,
            "static_context_repetitions": args.static_context_repetitions,
            "static_context_tokens_estimated": static_context_tokens_estimated,
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "cache_signal_basis": "same_sanitized_prefix_sent_to_same_worker",
        },
    )
    summary = summarize_policy(
        policy=args.policy,
        engine=args.engine,
        model=args.model,
        base_urls=base_urls,
        workload_shape=args.workload_shape,
        endpoint_count=len(endpoints),
        session_count=args.sessions,
        turns=args.turns,
        lease_ms=args.lease_ms,
        hot_burst_turns=args.lease_hot_burst_turns,
        min_prefix_tokens=args.min_prefix_tokens,
        results=summary_input_rows,
    )
    (out_dir / "agent_locality_lease_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"Wrote agent trace: {out_dir / 'agent_trace.jsonl'}")
    print(f"Wrote cache route events: {out_dir / 'cache_events.jsonl'}")
    print(f"Wrote request dump: {engine_path}")
    print(f"Wrote summary: {out_dir / 'agent_locality_lease_summary.json'}")
    print("Validate and package this packet with:")
    for label, command in next_step_commands(out_dir):
        print(f"{label}:")
        print(command)
    return out_dir


def main(argv: list[str] | None = None) -> None:
    run_probe(parse_args(argv))


if __name__ == "__main__":
    main()
