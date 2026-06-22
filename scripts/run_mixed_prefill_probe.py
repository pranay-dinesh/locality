from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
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


REQUEST_CLASSES = ("long-prefill", "short-followup")
DISPATCH_POLICIES = ("long-first", "short-priority")
CACHE_EVENTS_REASON = (
    "OpenAI-compatible streaming does not expose verified server-side KV cache "
    "artifact hits, misses, residency, restores, transfers, or evictions for this "
    "probe. Repeated context is recorded as sanitized request metadata only."
)


@dataclass(frozen=True)
class MixedRequestPlan:
    request_index: int
    request_class: str
    request_id: str
    workflow_id: str
    session_id: str
    step_id: str
    session_context: str
    prefix_hash: str
    dispatch_delay_sec: float
    max_tokens: int
    static_context_repetitions: int
    tool_wait_before_request: bool


@dataclass(frozen=True)
class ScheduledCallOutcome:
    plan: MixedRequestPlan
    result: Any
    prompt_tokens_fallback: int
    payload_metadata: dict[str, Any]
    actual_dispatch_offset_ms: float


def build_request_plans(
    *,
    run_id: str,
    workflow_family: str,
    long_request_count: int,
    short_request_count: int,
    short_delay_sec: float,
    dispatch_policy: str,
    static_context: str,
    static_context_repetitions: int,
) -> list[MixedRequestPlan]:
    if long_request_count <= 0:
        raise ValueError("long_request_count must be positive")
    if short_request_count <= 0:
        raise ValueError("short_request_count must be positive")
    if short_delay_sec < 0:
        raise ValueError("short_delay_sec must be 0 or greater")
    if dispatch_policy not in DISPATCH_POLICIES:
        raise ValueError("dispatch_policy must be one of: " + ", ".join(DISPATCH_POLICIES))

    long_delay_sec = 0.0 if dispatch_policy == "long-first" else short_delay_sec
    short_dispatch_delay_sec = short_delay_sec if dispatch_policy == "long-first" else 0.0

    plans: list[MixedRequestPlan] = []
    for index in range(long_request_count):
        session_id = "sess-long-" + stable_hash(run_id, str(index), length=10)
        session_context = (
            "Repeated sanitized long-prefill session context: "
            f"analysis lane {index + 1}; no secrets, raw code, customer data, "
            "credentials, logs, or raw tool outputs."
        )
        prefix_hash = "prefix-" + stable_hash(
            SYSTEM_CONTEXT,
            DEVELOPER_CONTEXT,
            session_context,
            static_context,
            length=12,
        )
        plans.append(
            MixedRequestPlan(
                request_index=len(plans),
                request_class="long-prefill",
                request_id=f"req-long-{index + 1:04d}",
                workflow_id="wf-" + stable_hash(session_id, workflow_family, length=12),
                session_id=session_id,
                step_id=f"long-prefill-{index + 1:02d}",
                session_context=session_context,
                prefix_hash=prefix_hash,
                dispatch_delay_sec=long_delay_sec,
                max_tokens=64,
                static_context_repetitions=static_context_repetitions,
                tool_wait_before_request=False,
            )
        )

    for index in range(short_request_count):
        session_id = "sess-short-" + stable_hash(run_id, str(index), length=10)
        session_context = (
            "Repeated sanitized short-followup session context: "
            f"post-tool lane {index + 1}; no secrets, raw code, customer data, "
            "credentials, logs, or raw tool outputs."
        )
        prefix_hash = "prefix-" + stable_hash(
            SYSTEM_CONTEXT,
            DEVELOPER_CONTEXT,
            session_context,
            "short-followup",
            length=12,
        )
        plans.append(
            MixedRequestPlan(
                request_index=len(plans),
                request_class="short-followup",
                request_id=f"req-short-{index + 1:04d}",
                workflow_id="wf-" + stable_hash(session_id, workflow_family, length=12),
                session_id=session_id,
                step_id=f"short-followup-{index + 1:02d}",
                session_context=session_context,
                prefix_hash=prefix_hash,
                dispatch_delay_sec=short_dispatch_delay_sec,
                max_tokens=32,
                static_context_repetitions=0,
                tool_wait_before_request=True,
            )
        )
    return plans


def apply_plan_token_limits(
    plans: list[MixedRequestPlan],
    *,
    long_max_tokens: int,
    short_max_tokens: int,
) -> list[MixedRequestPlan]:
    if long_max_tokens <= 0:
        raise ValueError("long_max_tokens must be positive")
    if short_max_tokens <= 0:
        raise ValueError("short_max_tokens must be positive")
    updated: list[MixedRequestPlan] = []
    for plan in plans:
        max_tokens = (
            long_max_tokens if plan.request_class == "long-prefill" else short_max_tokens
        )
        updated.append(
            MixedRequestPlan(
                request_index=plan.request_index,
                request_class=plan.request_class,
                request_id=plan.request_id,
                workflow_id=plan.workflow_id,
                session_id=plan.session_id,
                step_id=plan.step_id,
                session_context=plan.session_context,
                prefix_hash=plan.prefix_hash,
                dispatch_delay_sec=plan.dispatch_delay_sec,
                max_tokens=max_tokens,
                static_context_repetitions=plan.static_context_repetitions,
                tool_wait_before_request=plan.tool_wait_before_request,
            )
        )
    return updated


def build_mixed_messages(
    *,
    plan: MixedRequestPlan,
    static_context: str,
    developer_role: str,
) -> list[dict[str, str]]:
    messages = [
        {"role": "system", "content": SYSTEM_CONTEXT},
        {"role": developer_role, "content": DEVELOPER_CONTEXT},
        {"role": developer_role, "content": plan.session_context},
    ]
    if plan.request_class == "long-prefill":
        messages.append({"role": developer_role, "content": static_context})
        messages.append(
            {
                "role": developer_role,
                "content": DYNAMIC_STEP_CONTEXT_TEMPLATE.format(step_id=plan.step_id),
            }
        )
        messages.append(
            {
                "role": "user",
                "content": (
                    "Return four terse labels for a sanitized long-context "
                    "agent analysis request."
                ),
            }
        )
        return messages
    if plan.request_class == "short-followup":
        messages.append(
            {
                "role": developer_role,
                "content": DYNAMIC_STEP_CONTEXT_TEMPLATE.format(step_id=plan.step_id),
            }
        )
        messages.append(
            {
                "role": "user",
                "content": (
                    "Return one short sanitized post-tool routing status label."
                ),
            }
        )
        return messages
    raise ValueError(f"request_class must be one of: {', '.join(REQUEST_CLASSES)}")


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


def summarize_probe(
    *,
    scheduler_variant: str,
    dispatch_policy: str,
    rows: list[dict[str, Any]],
    long_request_count: int,
    short_request_count: int,
    short_delay_sec: float,
    static_context_repetitions: int,
) -> dict[str, Any]:
    class_stats = {
        request_class: _summarize_class(
            [row for row in rows if row["request_class"] == request_class]
        )
        for request_class in REQUEST_CLASSES
    }
    start_times = [str(row["start_time"]) for row in rows if row.get("start_time")]
    end_times = [str(row["end_time"]) for row in rows if row.get("end_time")]
    duration_sec = None
    if start_times and end_times:
        start = datetime.fromisoformat(min(start_times).replace("Z", "+00:00"))
        end = datetime.fromisoformat(max(end_times).replace("Z", "+00:00"))
        duration_sec = max(0.0, (end - start).total_seconds())
    output_tokens = sum(int(row.get("output_tokens") or 0) for row in rows)
    short_stats = class_stats["short-followup"]
    return {
        "scheduler_variant": scheduler_variant,
        "dispatch_policy": dispatch_policy,
        "long_request_count": long_request_count,
        "short_request_count": short_request_count,
        "short_delay_sec": short_delay_sec,
        "static_context_repetitions": static_context_repetitions,
        "call_count": len(rows),
        "duration_sec": duration_sec,
        "output_tokens": output_tokens,
        "useful_tokens_per_sec": (
            output_tokens / duration_sec if duration_sec and duration_sec > 0 else None
        ),
        "short_ttft_p50_ms": short_stats["ttft_p50_ms"],
        "short_ttft_p95_ms": short_stats["ttft_p95_ms"],
        "short_latency_p50_ms": short_stats["latency_p50_ms"],
        "short_latency_p95_ms": short_stats["latency_p95_ms"],
        "class_stats": class_stats,
        "cache_events_written": False,
        "cache_events_reason": CACHE_EVENTS_REASON,
    }


def _summarize_class(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ttft = [float(row["ttft_ms"]) for row in rows if row.get("ttft_ms") is not None]
    latency = [
        float(row["latency_ms"]) for row in rows if row.get("latency_ms") is not None
    ]
    prompt_tokens = [
        float(row["prompt_tokens"]) for row in rows if row.get("prompt_tokens") is not None
    ]
    output_tokens = sum(int(row.get("output_tokens") or 0) for row in rows)
    return {
        "request_count": len(rows),
        "ttft_p50_ms": percentile(ttft, 0.50),
        "ttft_p95_ms": percentile(ttft, 0.95),
        "latency_p50_ms": percentile(latency, 0.50),
        "latency_p95_ms": percentile(latency, 0.95),
        "prompt_tokens_p50": percentile(prompt_tokens, 0.50),
        "prompt_tokens_p95": percentile(prompt_tokens, 0.95),
        "output_tokens": output_tokens,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a sanitized mixed-prefill scheduling probe against an "
            "OpenAI-compatible endpoint."
        )
    )
    parser.add_argument("--engine", default="vllm")
    parser.add_argument("--base-url", default=DEFAULT_VLLM_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_VLLM_MODEL)
    parser.add_argument("--scheduler-variant", default="local")
    parser.add_argument(
        "--dispatch-policy",
        choices=DISPATCH_POLICIES,
        default="long-first",
        help=(
            "Request release order for the mixed workload. long-first models "
            "short calls arriving behind long prefills; short-priority holds "
            "long prefills for --short-delay-sec so short post-tool calls get "
            "first-token priority."
        ),
    )
    parser.add_argument("--long-requests", type=int, default=4)
    parser.add_argument("--short-requests", type=int, default=8)
    parser.add_argument("--short-delay-sec", type=float, default=0.05)
    parser.add_argument("--long-max-tokens", type=int, default=64)
    parser.add_argument("--short-max-tokens", type=int, default=32)
    parser.add_argument("--warmup-calls", type=int, default=1)
    parser.add_argument("--timeout-sec", type=float, default=240.0)
    parser.add_argument("--static-context-repetitions", type=int, default=64)
    parser.add_argument("--gpu-pool", default="mixed-prefill-probe-pool")
    parser.add_argument("--worker-id", default="mixed-prefill-worker-00")
    parser.add_argument("--developer-role", choices=("system", "developer"), default="system")
    parser.add_argument("--api-key-env", default="")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--capture-nvidia-smi", action="store_true")
    return parser.parse_args(argv)


def run_probe(args: argparse.Namespace) -> Path:
    if args.long_requests <= 0:
        raise ValueError("--long-requests must be positive")
    if args.short_requests <= 0:
        raise ValueError("--short-requests must be positive")
    if args.short_delay_sec < 0:
        raise ValueError("--short-delay-sec must be 0 or greater")
    if args.static_context_repetitions < 0:
        raise ValueError("--static-context-repetitions must be 0 or greater")
    if args.warmup_calls < 0:
        raise ValueError("--warmup-calls must be 0 or greater")

    packet_timestamp = run_timestamp()
    out_dir = (
        args.out_dir
        or Path("runs")
        / (
            f"mixed_prefill_probe_{args.scheduler_variant}_"
            f"{args.dispatch_policy}_{packet_timestamp}"
        )
    )
    out_dir.mkdir(parents=True, exist_ok=False)
    workflow_family = f"mixed-prefill-{args.scheduler_variant}-probe"
    run_id = "mixed-prefill-" + stable_hash(
        args.scheduler_variant, packet_timestamp, length=12
    )
    static_context = build_static_context(args.static_context_repetitions)
    static_context_tokens_estimated = prompt_token_estimate(
        [{"role": args.developer_role, "content": static_context}]
    )
    plans = build_request_plans(
        run_id=run_id,
        workflow_family=workflow_family,
        long_request_count=args.long_requests,
        short_request_count=args.short_requests,
        short_delay_sec=args.short_delay_sec,
        dispatch_policy=args.dispatch_policy,
        static_context=static_context,
        static_context_repetitions=args.static_context_repetitions,
    )
    plans = apply_plan_token_limits(
        plans,
        long_max_tokens=args.long_max_tokens,
        short_max_tokens=args.short_max_tokens,
    )
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    nvidia_capture = NvidiaSmiCapture(out_dir / "nvidia_smi.csv")
    capture_started = nvidia_capture.start() if args.capture_nvidia_smi else False

    try:
        for index in range(args.warmup_calls):
            _run_warmup_call(
                index=index,
                base_url=args.base_url,
                api_key=api_key,
                model=args.model,
                timeout_sec=args.timeout_sec,
                developer_role=args.developer_role,
            )

        batch_start_iso = utc_now_iso()
        batch_start_perf = time.perf_counter()
        outcomes: list[ScheduledCallOutcome] = []
        max_workers = args.long_requests + args.short_requests
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(
                    _run_scheduled_call,
                    plan=plan,
                    batch_start_perf=batch_start_perf,
                    base_url=args.base_url,
                    api_key=api_key,
                    model=args.model,
                    timeout_sec=args.timeout_sec,
                    static_context=static_context,
                    developer_role=args.developer_role,
                    scheduler_variant=args.scheduler_variant,
                    dispatch_policy=args.dispatch_policy,
                    long_request_count=args.long_requests,
                    short_request_count=args.short_requests,
                )
                for plan in plans
            ]
            for future in as_completed(futures):
                outcome = future.result()
                outcomes.append(outcome)
                result = outcome.result
                print(
                    f"{result.request_id} {outcome.plan.request_class}: "
                    f"latency={result.latency_ms:.1f}ms "
                    f"ttft={result.ttft_ms if result.ttft_ms is not None else 'n/a'}"
                )
    finally:
        if capture_started:
            nvidia_capture.stop()

    outcomes.sort(key=lambda item: item.plan.request_index)
    agent_rows: list[dict[str, Any]] = []
    request_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for outcome in outcomes:
        plan = outcome.plan
        result = outcome.result
        if plan.tool_wait_before_request:
            agent_rows.append(
                build_tool_wait_row(
                    workflow_id=plan.workflow_id,
                    session_id=plan.session_id,
                    workflow_family=workflow_family,
                    step_id=f"{plan.step_id}-simulated-tool-wait",
                    tool_name="simulated-short-followup-tool-wait",
                    start_time=batch_start_iso,
                    end_time=result.start_time,
                )
            )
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
            static_context_tokens_estimated=(
                static_context_tokens_estimated
                if plan.request_class == "long-prefill"
                else 0
            ),
            cacheable_prefix_tokens_estimated=outcome.prompt_tokens_fallback,
        )
        agent_row.update(
            {
                "request_class": plan.request_class,
                "scheduler_probe": "mixed-prefill",
                "scheduler_variant": args.scheduler_variant,
                "dispatch_policy": args.dispatch_policy,
                "scheduled_delay_sec": plan.dispatch_delay_sec,
                "actual_dispatch_offset_ms": outcome.actual_dispatch_offset_ms,
                "competing_long_prefill_count": (
                    args.long_requests if plan.request_class == "short-followup" else 0
                ),
            }
        )
        agent_rows.append(agent_row)
        request_row = build_engine_request_row(
            result,
            engine=args.engine,
            model=args.model,
            gpu_pool=args.gpu_pool,
            worker_id=args.worker_id,
            workflow_family=workflow_family,
            prefix_hash=plan.prefix_hash,
            payload_metadata=outcome.payload_metadata,
        )
        request_row.update(
            {
                "request_class": plan.request_class,
                "scheduler_probe": "mixed-prefill",
                "scheduler_variant": args.scheduler_variant,
                "dispatch_policy": args.dispatch_policy,
                "scheduled_delay_sec": plan.dispatch_delay_sec,
                "actual_dispatch_offset_ms": outcome.actual_dispatch_offset_ms,
            }
        )
        request_rows.append(request_row)
        summary_rows.append(_summary_row(outcome))

    write_jsonl(out_dir / "agent_trace.jsonl", agent_rows)
    engine_path = write_engine_dump(
        out_dir,
        engine=args.engine,
        request_rows=request_rows,
        metadata={
            "schema": "locality-mixed-prefill-probe-v1",
            "engine": args.engine,
            "base_url": args.base_url,
            "model": args.model,
            "scheduler_variant": args.scheduler_variant,
            "dispatch_policy": args.dispatch_policy,
            "long_requests": args.long_requests,
            "short_requests": args.short_requests,
            "short_delay_sec": args.short_delay_sec,
            "long_max_tokens": args.long_max_tokens,
            "short_max_tokens": args.short_max_tokens,
            "warmup_calls": args.warmup_calls,
            "static_context_repetitions": args.static_context_repetitions,
            "static_context_tokens_estimated": static_context_tokens_estimated,
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "cache_events_written": False,
            "cache_events_reason": CACHE_EVENTS_REASON,
        },
    )
    summary = summarize_probe(
        scheduler_variant=args.scheduler_variant,
        dispatch_policy=args.dispatch_policy,
        rows=summary_rows,
        long_request_count=args.long_requests,
        short_request_count=args.short_requests,
        short_delay_sec=args.short_delay_sec,
        static_context_repetitions=args.static_context_repetitions,
    )
    (out_dir / "mixed_prefill_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    packet_name = out_dir.name
    print(f"Wrote agent trace: {out_dir / 'agent_trace.jsonl'}")
    print(f"Wrote request dump: {engine_path}")
    print(f"Wrote summary: {out_dir / 'mixed_prefill_summary.json'}")
    print(f"Skipped cache_events.jsonl: {CACHE_EVENTS_REASON}")
    print("Validate with:")
    print(
        ".venv\\Scripts\\locality.exe advisor import-check "
        f"--source {out_dir} --strict-readiness --out reports/{packet_name}_import"
    )
    return out_dir


def _run_scheduled_call(
    *,
    plan: MixedRequestPlan,
    batch_start_perf: float,
    base_url: str,
    api_key: str | None,
    model: str,
    timeout_sec: float,
    static_context: str,
    developer_role: str,
    scheduler_variant: str,
    dispatch_policy: str,
    long_request_count: int,
    short_request_count: int,
) -> ScheduledCallOutcome:
    messages = build_mixed_messages(
        plan=plan,
        static_context=static_context,
        developer_role=developer_role,
    )
    prompt_estimate = prompt_token_estimate(messages)
    payload = build_chat_payload(
        model=model,
        messages=messages,
        max_tokens=plan.max_tokens,
        include_stream_usage=True,
    )
    target_time = batch_start_perf + plan.dispatch_delay_sec
    sleep_sec = max(0.0, target_time - time.perf_counter())
    if sleep_sec > 0:
        time.sleep(sleep_sec)
    actual_dispatch_offset_ms = max(0.0, (time.perf_counter() - batch_start_perf) * 1000.0)
    payload_metadata = {
        "request_class": plan.request_class,
        "message_count": len(messages),
        "message_roles": [message["role"] for message in messages],
        "temperature": DEFAULT_TEMPERATURE,
        "max_tokens": plan.max_tokens,
        "scheduler_probe": "mixed-prefill",
        "scheduler_variant": scheduler_variant,
        "dispatch_policy": dispatch_policy,
        "scheduled_delay_sec": plan.dispatch_delay_sec,
        "actual_dispatch_offset_ms": round(actual_dispatch_offset_ms, 3),
        "long_request_count": long_request_count,
        "short_request_count": short_request_count,
        "static_context_repetitions": plan.static_context_repetitions,
        "prompt_tokens_fallback": prompt_estimate,
        "stored_prompt_text": False,
    }
    result = _stream_with_usage_fallback(
        base_url=base_url,
        api_key=api_key,
        payload=payload,
        payload_metadata=payload_metadata,
        timeout_sec=timeout_sec,
        request_id=plan.request_id,
        step_id=plan.step_id,
        prompt_tokens_fallback=prompt_estimate,
        repeated_prefix_observed=False,
    )
    return ScheduledCallOutcome(
        plan=plan,
        result=result,
        prompt_tokens_fallback=prompt_estimate,
        payload_metadata=payload_metadata,
        actual_dispatch_offset_ms=round(actual_dispatch_offset_ms, 3),
    )


def _run_warmup_call(
    *,
    index: int,
    base_url: str,
    api_key: str | None,
    model: str,
    timeout_sec: float,
    developer_role: str,
) -> None:
    messages = [
        {"role": "system", "content": SYSTEM_CONTEXT},
        {"role": developer_role, "content": DEVELOPER_CONTEXT},
        {"role": "user", "content": "Return OK for a sanitized warmup."},
    ]
    payload = build_chat_payload(
        model=model,
        messages=messages,
        max_tokens=4,
        include_stream_usage=True,
    )
    result = _stream_with_usage_fallback(
        base_url=base_url,
        api_key=api_key,
        payload=payload,
        payload_metadata={"request_class": "warmup", "stored_prompt_text": False},
        timeout_sec=timeout_sec,
        request_id=f"warmup-{index + 1:04d}",
        step_id=f"warmup-{index + 1:02d}",
        prompt_tokens_fallback=prompt_token_estimate(messages),
        repeated_prefix_observed=False,
    )
    print(f"{result.request_id}: warmup latency={result.latency_ms:.1f}ms")


def _stream_with_usage_fallback(
    *,
    base_url: str,
    api_key: str | None,
    payload: dict[str, Any],
    payload_metadata: dict[str, Any],
    timeout_sec: float,
    request_id: str,
    step_id: str,
    prompt_tokens_fallback: int,
    repeated_prefix_observed: bool,
) -> Any:
    try:
        return stream_chat_completion(
            base_url=base_url,
            api_key=api_key,
            payload=payload,
            timeout_sec=timeout_sec,
            request_id=request_id,
            step_id=step_id,
            prompt_tokens_fallback=prompt_tokens_fallback,
            repeated_prefix_observed=repeated_prefix_observed,
        )
    except ProbeHttpError as exc:
        unsupported_usage = any(
            token in exc.body.lower() for token in ("stream_options", "include_usage")
        )
        if exc.status_code not in {400, 422} or not unsupported_usage:
            raise
        payload = dict(payload)
        payload.pop("stream_options", None)
        payload_metadata["stream_usage_requested"] = False
        return stream_chat_completion(
            base_url=base_url,
            api_key=api_key,
            payload=payload,
            timeout_sec=timeout_sec,
            request_id=request_id,
            step_id=step_id,
            prompt_tokens_fallback=prompt_tokens_fallback,
            repeated_prefix_observed=repeated_prefix_observed,
        )


def _summary_row(outcome: ScheduledCallOutcome) -> dict[str, Any]:
    result = outcome.result
    return {
        "request_id": result.request_id,
        "step_id": result.step_id,
        "request_class": outcome.plan.request_class,
        "scheduled_delay_sec": outcome.plan.dispatch_delay_sec,
        "actual_dispatch_offset_ms": outcome.actual_dispatch_offset_ms,
        "start_time": result.start_time,
        "end_time": result.end_time,
        "latency_ms": result.latency_ms,
        "ttft_ms": result.ttft_ms,
        "tpot_ms": result.tpot_ms,
        "prompt_tokens": result.prompt_tokens,
        "output_tokens": result.output_tokens,
    }


def main(argv: list[str] | None = None) -> None:
    run_probe(parse_args(argv))


if __name__ == "__main__":
    main()
