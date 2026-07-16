from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from run_agent_packet_probe import (
    CallResult,
    DEFAULT_TEMPERATURE,
    DEFAULT_VLLM_BASE_URL,
    DEFAULT_VLLM_MODEL,
    DEVELOPER_CONTEXT,
    NvidiaSmiCapture,
    ProbeHttpError,
    SYSTEM_CONTEXT,
    build_agent_trace_row,
    build_chat_payload,
    build_engine_request_row,
    next_step_commands,
    prompt_token_estimate,
    run_timestamp,
    stable_hash,
    stream_chat_completion,
    utc_now_iso,
    write_engine_dump,
    write_jsonl,
)


RESPONSE_CACHE_WORKFLOW_FAMILY = "response-cache-agent-probe"
SUPPORTED_VARIANTS = ("baseline", "response-cache")
RESPONSE_CACHE_CONTEXT = (
    "Sanitized response-cache probe context: repeated agent subtasks may ask "
    "the same deterministic classification question more than once. No raw "
    "tool outputs, secrets, code, logs, credentials, or customer data are present."
)


@dataclass(frozen=True)
class ResponseCachePlan:
    index: int
    request_id: str
    step_id: str
    cache_group: str
    response_cache_key: str
    messages: list[dict[str, str]]
    prompt_estimate: int


def build_response_cache_plans(
    *,
    calls: int,
    unique_prompts: int,
    developer_role: str,
) -> list[ResponseCachePlan]:
    if calls <= 0:
        raise ValueError("calls must be positive")
    if unique_prompts <= 0:
        raise ValueError("unique_prompts must be positive")
    if unique_prompts > calls:
        raise ValueError("unique_prompts must be less than or equal to calls")

    plans: list[ResponseCachePlan] = []
    for index in range(calls):
        group_index = index % unique_prompts
        cache_group = f"repeat-classifier-{group_index + 1:02d}"
        messages = build_response_cache_messages(
            cache_group=cache_group,
            developer_role=developer_role,
        )
        serialized = json.dumps(messages, sort_keys=True, separators=(",", ":"))
        response_cache_key = "resp-cache-" + stable_hash(serialized, length=16)
        plans.append(
            ResponseCachePlan(
                index=index + 1,
                request_id=f"req-{index + 1:04d}",
                step_id=f"response-cache-step-{index + 1:04d}",
                cache_group=cache_group,
                response_cache_key=response_cache_key,
                messages=messages,
                prompt_estimate=prompt_token_estimate(messages),
            )
        )
    return plans


def build_response_cache_messages(
    *,
    cache_group: str,
    developer_role: str,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_CONTEXT},
        {"role": developer_role, "content": DEVELOPER_CONTEXT},
        {"role": developer_role, "content": RESPONSE_CACHE_CONTEXT},
        {
            "role": developer_role,
            "content": (
                f"Sanitized duplicate-work key: {cache_group}. Return deterministic, "
                "generic labels only."
            ),
        },
        {
            "role": "user",
            "content": (
                "Return exactly eight short labels for this repeated synthetic "
                f"agent classification task: {cache_group}."
            ),
        },
    ]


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


def summarize_response_cache_variant(
    *,
    variant: str,
    rows: list[dict[str, Any]],
    unique_prompts: int,
) -> dict[str, Any]:
    start_times = [str(row["start_time"]) for row in rows if row.get("start_time")]
    end_times = [str(row["end_time"]) for row in rows if row.get("end_time")]
    duration_sec = None
    if start_times and end_times:
        start = datetime.fromisoformat(min(start_times).replace("Z", "+00:00"))
        end = datetime.fromisoformat(max(end_times).replace("Z", "+00:00"))
        duration_sec = max(0.0, (end - start).total_seconds())

    gpu_rows = [row for row in rows if row.get("gpu_call_required") is True]
    hit_rows = [row for row in rows if row.get("response_cache_hit") is True]
    latency = [
        float(row["latency_ms"]) for row in rows if row.get("latency_ms") is not None
    ]
    gpu_latency = [
        float(row["latency_ms"])
        for row in gpu_rows
        if row.get("latency_ms") is not None
    ]
    ttft = [
        float(row["ttft_ms"])
        for row in gpu_rows
        if row.get("ttft_ms") is not None
    ]
    prompt_tokens = sum(int(row.get("prompt_tokens") or 0) for row in rows)
    output_tokens = sum(int(row.get("output_tokens") or 0) for row in rows)
    gpu_prompt_tokens = sum(int(row.get("prompt_tokens") or 0) for row in gpu_rows)
    gpu_output_tokens = sum(int(row.get("output_tokens") or 0) for row in gpu_rows)
    call_count = len(rows)
    return {
        "variant": variant,
        "call_count": call_count,
        "unique_prompt_count": unique_prompts,
        "gpu_call_count": len(gpu_rows),
        "response_cache_hit_count": len(hit_rows),
        "avoided_gpu_call_count": max(0, call_count - len(gpu_rows)),
        "response_cache_hit_ratio": len(hit_rows) / call_count if call_count else None,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "gpu_prompt_tokens": gpu_prompt_tokens,
        "gpu_output_tokens": gpu_output_tokens,
        "duration_sec": duration_sec,
        "logical_latency_p50_ms": percentile(latency, 0.50),
        "logical_latency_p95_ms": percentile(latency, 0.95),
        "gpu_latency_p50_ms": percentile(gpu_latency, 0.50),
        "gpu_latency_p95_ms": percentile(gpu_latency, 0.95),
        "gpu_ttft_p50_ms": percentile(ttft, 0.50),
        "gpu_ttft_p95_ms": percentile(ttft, 0.95),
        "output_tokens_per_wall_sec": (
            output_tokens / duration_sec if duration_sec and duration_sec > 0 else None
        ),
        "gpu_output_tokens_per_wall_sec": (
            gpu_output_tokens / duration_sec
            if duration_sec and duration_sec > 0
            else None
        ),
        "stored_prompt_text": False,
        "stored_completion_text": False,
        "cache_signal_basis": "identical_sanitized_request_payload",
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare baseline duplicate LLM calls against app-level response "
            "deduplication for deterministic agent subtasks."
        )
    )
    parser.add_argument("--engine", default="vllm")
    parser.add_argument("--base-url", default=DEFAULT_VLLM_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_VLLM_MODEL)
    parser.add_argument("--variant", choices=SUPPORTED_VARIANTS, default="baseline")
    parser.add_argument("--calls", type=int, default=8)
    parser.add_argument("--unique-prompts", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--timeout-sec", type=float, default=240.0)
    parser.add_argument("--gpu-pool", default="response-cache-probe-pool")
    parser.add_argument("--worker-id", default="response-cache-worker-00")
    parser.add_argument("--developer-role", choices=("system", "developer"), default="system")
    parser.add_argument("--api-key-env", default="")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--capture-nvidia-smi", action="store_true")
    return parser.parse_args(argv)


def run_probe(args: argparse.Namespace) -> Path:
    if args.calls <= 0:
        raise ValueError("--calls must be positive")
    if args.unique_prompts <= 0:
        raise ValueError("--unique-prompts must be positive")
    if args.unique_prompts > args.calls:
        raise ValueError("--unique-prompts must be less than or equal to --calls")
    if args.max_tokens <= 0:
        raise ValueError("--max-tokens must be positive")

    packet_timestamp = run_timestamp()
    out_dir = (
        args.out_dir
        or Path("runs") / f"response_cache_probe_{args.variant}_{packet_timestamp}"
    )
    out_dir.mkdir(parents=True, exist_ok=False)
    run_id = "response-cache-" + stable_hash(args.variant, packet_timestamp, length=12)
    workflow_id = "wf-" + stable_hash(run_id, RESPONSE_CACHE_WORKFLOW_FAMILY, length=12)
    session_id = "sess-" + stable_hash(workflow_id, length=12)
    plans = build_response_cache_plans(
        calls=args.calls,
        unique_prompts=args.unique_prompts,
        developer_role=args.developer_role,
    )
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    nvidia_capture = NvidiaSmiCapture(out_dir / "nvidia_smi.csv")
    capture_started = nvidia_capture.start() if args.capture_nvidia_smi else False

    agent_rows: list[dict[str, Any]] = []
    request_rows: list[dict[str, Any]] = []
    cache_event_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    cached_results: dict[str, CallResult] = {}
    include_stream_usage = True
    seen_keys: set[str] = set()

    try:
        for plan in plans:
            cache_hit = (
                args.variant == "response-cache"
                and plan.response_cache_key in cached_results
            )
            if cache_hit:
                cached = cached_results[plan.response_cache_key]
                result = build_cached_call_result(plan=plan, cached_result=cached)
                cache_event_rows.append(
                    build_response_cache_event(
                        timestamp=result.end_time,
                        event_type="ArtifactMatched",
                        request_id=plan.request_id,
                        response_cache_key=plan.response_cache_key,
                        worker_id=args.worker_id,
                        gpu_pool=args.gpu_pool,
                        engine=args.engine,
                        model=args.model,
                        hit=True,
                        reason="identical_sanitized_request_payload_reused",
                    )
                )
            else:
                payload = build_chat_payload(
                    model=args.model,
                    messages=plan.messages,
                    max_tokens=args.max_tokens,
                    include_stream_usage=include_stream_usage,
                )
                try:
                    result = stream_chat_completion(
                        base_url=args.base_url,
                        api_key=api_key,
                        payload=payload,
                        timeout_sec=args.timeout_sec,
                        request_id=plan.request_id,
                        step_id=plan.step_id,
                        prompt_tokens_fallback=plan.prompt_estimate,
                        repeated_prefix_observed=plan.response_cache_key in seen_keys,
                    )
                except ProbeHttpError as exc:
                    unsupported_usage = any(
                        token in exc.body.lower()
                        for token in ("stream_options", "include_usage")
                    )
                    if (
                        include_stream_usage
                        and exc.status_code in {400, 422}
                        and unsupported_usage
                    ):
                        include_stream_usage = False
                        payload = build_chat_payload(
                            model=args.model,
                            messages=plan.messages,
                            max_tokens=args.max_tokens,
                            include_stream_usage=False,
                        )
                        result = stream_chat_completion(
                            base_url=args.base_url,
                            api_key=api_key,
                            payload=payload,
                            timeout_sec=args.timeout_sec,
                            request_id=plan.request_id,
                            step_id=plan.step_id,
                            prompt_tokens_fallback=plan.prompt_estimate,
                            repeated_prefix_observed=plan.response_cache_key in seen_keys,
                        )
                    else:
                        raise
                cached_results.setdefault(plan.response_cache_key, result)
                if args.variant == "response-cache":
                    cache_event_rows.append(
                        build_response_cache_event(
                            timestamp=result.end_time,
                            event_type="ArtifactStored",
                            request_id=plan.request_id,
                            response_cache_key=plan.response_cache_key,
                            worker_id=args.worker_id,
                            gpu_pool=args.gpu_pool,
                            engine=args.engine,
                            model=args.model,
                            hit=False,
                            reason="first_identical_sanitized_request_payload",
                        )
                    )
                request_rows.append(
                    build_engine_request_row(
                        result,
                        engine=args.engine,
                        model=args.model,
                        gpu_pool=args.gpu_pool,
                        worker_id=args.worker_id,
                        workflow_family=RESPONSE_CACHE_WORKFLOW_FAMILY,
                        prefix_hash=plan.response_cache_key,
                        payload_metadata=build_payload_metadata(
                            plan=plan,
                            args=args,
                            stream_usage_requested=include_stream_usage,
                            gpu_call_required=True,
                            response_cache_hit=False,
                        ),
                    )
                )
            seen_before = plan.response_cache_key in seen_keys
            seen_keys.add(plan.response_cache_key)
            gpu_call_required = not cache_hit
            agent_row = build_agent_trace_row(
                result,
                workflow_id=workflow_id,
                session_id=session_id,
                workflow_family=RESPONSE_CACHE_WORKFLOW_FAMILY,
                engine=args.engine,
                model=args.model,
                gpu_pool=args.gpu_pool,
                prefix_hash=plan.response_cache_key,
                static_context_position="stable-prefix",
                static_context_tokens_estimated=0,
                cacheable_prefix_tokens_estimated=plan.prompt_estimate,
            )
            agent_row.update(
                {
                    "response_cache_policy": args.variant,
                    "response_cache_key": plan.response_cache_key,
                    "response_cache_hit": cache_hit,
                    "gpu_call_required": gpu_call_required,
                    "duplicate_request_observed": seen_before,
                    "cache_group": plan.cache_group,
                    "cache_signal_basis": "identical_sanitized_request_payload",
                    "prefix_cache_hits": 0 if cache_hit else agent_row["prefix_cache_hits"],
                    "prefix_cache_misses": 0 if cache_hit else agent_row["prefix_cache_misses"],
                }
            )
            agent_rows.append(agent_row)
            summary_rows.append(
                {
                    "request_id": result.request_id,
                    "step_id": result.step_id,
                    "response_cache_key": plan.response_cache_key,
                    "response_cache_hit": cache_hit,
                    "gpu_call_required": gpu_call_required,
                    "duplicate_request_observed": seen_before,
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
                f"{result.request_id} {args.variant}: "
                f"cache_hit={int(cache_hit)} gpu_call={int(gpu_call_required)} "
                f"latency={result.latency_ms:.1f}ms"
            )
    finally:
        if capture_started:
            nvidia_capture.stop()

    write_jsonl(out_dir / "agent_trace.jsonl", agent_rows)
    if cache_event_rows:
        write_jsonl(out_dir / "cache_events.jsonl", cache_event_rows)
    engine_path = write_engine_dump(
        out_dir,
        engine=args.engine,
        request_rows=request_rows,
        metadata={
            "schema": "locality-response-cache-probe-v1",
            "engine": args.engine,
            "base_url": args.base_url,
            "model": args.model,
            "variant": args.variant,
            "llm_call_count": args.calls,
            "unique_prompt_count": args.unique_prompts,
            "gpu_call_count": len(request_rows),
            "response_cache_hit_count": sum(
                1 for row in summary_rows if row["response_cache_hit"]
            ),
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "cache_signal_basis": "identical_sanitized_request_payload",
        },
    )
    summary = summarize_response_cache_variant(
        variant=args.variant,
        rows=summary_rows,
        unique_prompts=args.unique_prompts,
    )
    (out_dir / "response_cache_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"Wrote agent trace: {out_dir / 'agent_trace.jsonl'}")
    print(f"Wrote request dump: {engine_path}")
    if cache_event_rows:
        print(f"Wrote response cache events: {out_dir / 'cache_events.jsonl'}")
    print(f"Wrote summary: {out_dir / 'response_cache_summary.json'}")
    print("Validate and package this packet with:")
    for label, command in next_step_commands(out_dir):
        print(f"{label}:")
        print(command)
    return out_dir


def build_cached_call_result(
    *,
    plan: ResponseCachePlan,
    cached_result: CallResult,
) -> CallResult:
    start_time = utc_now_iso()
    start_perf = time.perf_counter()
    end_perf = time.perf_counter()
    end_time = utc_now_iso()
    latency_ms = round(max(0.0, (end_perf - start_perf) * 1000.0), 3)
    return CallResult(
        request_id=plan.request_id,
        response_id=f"cached-{plan.response_cache_key}",
        step_id=plan.step_id,
        start_time=start_time,
        end_time=end_time,
        latency_ms=latency_ms,
        ttft_ms=latency_ms,
        tpot_ms=None,
        prompt_tokens=cached_result.prompt_tokens,
        output_tokens=cached_result.output_tokens,
        prompt_tokens_estimated=bool(cached_result.prompt_tokens_estimated),
        output_tokens_estimated=bool(cached_result.output_tokens_estimated),
        output_chars=0,
        stream_chunk_count=0,
        finish_reason="response_cache_hit",
        repeated_prefix_observed=False,
    )


def build_payload_metadata(
    *,
    plan: ResponseCachePlan,
    args: argparse.Namespace,
    stream_usage_requested: bool,
    gpu_call_required: bool,
    response_cache_hit: bool,
) -> dict[str, Any]:
    return {
        "request_kind": "deterministic-agent-duplicate-subcall",
        "variant": args.variant,
        "call_index": plan.index,
        "call_count": args.calls,
        "unique_prompt_count": args.unique_prompts,
        "response_cache_key": plan.response_cache_key,
        "response_cache_hit": response_cache_hit,
        "gpu_call_required": gpu_call_required,
        "message_count": len(plan.messages),
        "message_roles": [message["role"] for message in plan.messages],
        "temperature": DEFAULT_TEMPERATURE,
        "max_tokens": args.max_tokens,
        "stream": True,
        "stream_usage_requested": stream_usage_requested,
        "stored_prompt_text": False,
    }


def build_response_cache_event(
    *,
    timestamp: str,
    event_type: str,
    request_id: str,
    response_cache_key: str,
    worker_id: str,
    gpu_pool: str,
    engine: str,
    model: str,
    hit: bool,
    reason: str,
) -> dict[str, Any]:
    return {
        "timestamp": timestamp,
        "event_type": event_type,
        "session_id": "response-cache-probe-session",
        "workflow_id": RESPONSE_CACHE_WORKFLOW_FAMILY,
        "request_id": request_id,
        "worker_id": worker_id,
        "gpu_pool": gpu_pool,
        "engine": engine,
        "model_id": model,
        "artifact_type": "agent_response_cache_entry",
        "artifact_id": f"{worker_id}:{response_cache_key}",
        "response_cache_key": response_cache_key,
        "cache_hit": hit,
        "hit": hit,
        "stored_prompt_text": False,
        "stored_completion_text": False,
        "cache_signal_basis": "identical_sanitized_request_payload",
        "reason": reason,
    }


def main(argv: list[str] | None = None) -> None:
    run_probe(parse_args(argv))


if __name__ == "__main__":
    main()
