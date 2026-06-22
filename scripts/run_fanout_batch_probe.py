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
    NvidiaSmiCapture,
    ProbeHttpError,
    build_agent_trace_row,
    build_chat_payload,
    build_engine_request_row,
    build_tool_wait_row,
    prompt_token_estimate,
    run_timestamp,
    stable_hash,
    stream_chat_completion,
    utc_now_iso,
    write_engine_dump,
    write_jsonl,
)
from run_decode_accel_probe import (
    DECODE_WORKFLOW_FAMILY,
    build_decode_messages,
    build_decode_steps,
)


SUPPORTED_VARIANTS = ("sequential", "fanout")


@dataclass(frozen=True)
class FanoutCallPlan:
    index: int
    request_id: str
    step_id: str
    messages: list[dict[str, str]]
    prompt_estimate: int
    scheduled_delay_sec: float


@dataclass(frozen=True)
class FanoutOutcome:
    plan: FanoutCallPlan
    result: Any
    dispatch_offset_ms: float


def build_fanout_plans(
    *,
    calls: int,
    developer_role: str,
    batch_window_sec: float,
) -> list[FanoutCallPlan]:
    if calls <= 0:
        raise ValueError("calls must be positive")
    if batch_window_sec < 0:
        raise ValueError("batch_window_sec must be 0 or greater")
    plans: list[FanoutCallPlan] = []
    for index, step in enumerate(build_decode_steps(calls), start=1):
        messages = build_decode_messages(step=step, developer_role=developer_role)
        plans.append(
            FanoutCallPlan(
                index=index,
                request_id=f"req-{index:04d}",
                step_id=step.step_id,
                messages=messages,
                prompt_estimate=prompt_token_estimate(messages),
                scheduled_delay_sec=(index - 1) * batch_window_sec,
            )
        )
    return plans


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


def effective_fanout_width(*, variant: str, calls: int, fanout_width: int) -> int:
    if calls <= 0:
        raise ValueError("calls must be positive")
    if fanout_width < 0:
        raise ValueError("fanout_width must be 0 or greater")
    if variant == "sequential":
        return 1
    if variant == "fanout":
        return calls if fanout_width == 0 else min(fanout_width, calls)
    raise ValueError("variant must be one of: sequential, fanout")


def summarize_fanout_variant(
    *,
    variant: str,
    rows: list[dict[str, Any]],
    batch_window_sec: float,
    fanout_width: int,
    tool_wait_count: int,
) -> dict[str, Any]:
    ttft = [float(row["ttft_ms"]) for row in rows if row.get("ttft_ms") is not None]
    tpot = [float(row["tpot_ms"]) for row in rows if row.get("tpot_ms") is not None]
    latency = [
        float(row["latency_ms"]) for row in rows if row.get("latency_ms") is not None
    ]
    output_tokens = sum(int(row.get("output_tokens") or 0) for row in rows)
    prompt_tokens = sum(int(row.get("prompt_tokens") or 0) for row in rows)
    start_times = [str(row["start_time"]) for row in rows if row.get("start_time")]
    end_times = [str(row["end_time"]) for row in rows if row.get("end_time")]
    wall_duration_sec = None
    if start_times and end_times:
        start = datetime.fromisoformat(min(start_times).replace("Z", "+00:00"))
        end = datetime.fromisoformat(max(end_times).replace("Z", "+00:00"))
        wall_duration_sec = max(0.0, (end - start).total_seconds())
    summed_latency_sec = sum(latency) / 1000.0
    return {
        "variant": variant,
        "call_count": len(rows),
        "batch_window_sec": batch_window_sec,
        "fanout_width": fanout_width,
        "tool_wait_count": tool_wait_count,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "wall_duration_sec": wall_duration_sec,
        "summed_request_latency_sec": summed_latency_sec,
        "output_tokens_per_wall_sec": (
            output_tokens / wall_duration_sec
            if wall_duration_sec and wall_duration_sec > 0
            else None
        ),
        "output_tokens_per_request_latency_sec": (
            output_tokens / summed_latency_sec if summed_latency_sec > 0 else None
        ),
        "ttft_p50_ms": percentile(ttft, 0.50),
        "ttft_p95_ms": percentile(ttft, 0.95),
        "tpot_p50_ms": percentile(tpot, 0.50),
        "tpot_p95_ms": percentile(tpot, 0.95),
        "latency_p50_ms": percentile(latency, 0.50),
        "latency_p95_ms": percentile(latency, 0.95),
        "stored_prompt_text": False,
        "stored_completion_text": False,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare serial vs fanout release of independent decode-heavy agent calls."
        )
    )
    parser.add_argument("--engine", default="vllm")
    parser.add_argument("--base-url", default=DEFAULT_VLLM_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_VLLM_MODEL)
    parser.add_argument("--variant", choices=SUPPORTED_VARIANTS, default="sequential")
    parser.add_argument("--calls", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--batch-window-sec", type=float, default=0.0)
    parser.add_argument(
        "--fanout-width",
        type=int,
        default=0,
        help="Max parallel fanout calls for --variant fanout; 0 means all calls.",
    )
    parser.add_argument("--pre-fanout-tool-wait-sec", type=float, default=0.25)
    parser.add_argument("--timeout-sec", type=float, default=240.0)
    parser.add_argument("--gpu-pool", default="fanout-batch-probe-pool")
    parser.add_argument("--worker-id", default="fanout-worker-00")
    parser.add_argument("--developer-role", choices=("system", "developer"), default="system")
    parser.add_argument("--api-key-env", default="")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--capture-nvidia-smi", action="store_true")
    return parser.parse_args(argv)


def run_probe(args: argparse.Namespace) -> Path:
    if args.calls <= 0:
        raise ValueError("--calls must be positive")
    if args.max_tokens <= 0:
        raise ValueError("--max-tokens must be positive")
    if args.batch_window_sec < 0:
        raise ValueError("--batch-window-sec must be 0 or greater")
    if args.fanout_width < 0:
        raise ValueError("--fanout-width must be 0 or greater")
    if args.pre_fanout_tool_wait_sec < 0:
        raise ValueError("--pre-fanout-tool-wait-sec must be 0 or greater")

    packet_timestamp = run_timestamp()
    out_dir = (
        args.out_dir or Path("runs") / f"fanout_batch_probe_{args.variant}_{packet_timestamp}"
    )
    out_dir.mkdir(parents=True, exist_ok=False)
    run_id = "fanout-" + stable_hash(args.variant, packet_timestamp, length=12)
    workflow_id = "wf-" + stable_hash(run_id, DECODE_WORKFLOW_FAMILY, length=12)
    session_id = "sess-" + stable_hash(workflow_id, length=12)
    prefix_hash = "prefix-" + stable_hash(workflow_id, session_id, length=12)
    plans = build_fanout_plans(
        calls=args.calls,
        developer_role=args.developer_role,
        batch_window_sec=args.batch_window_sec,
    )
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    nvidia_capture = NvidiaSmiCapture(out_dir / "nvidia_smi.csv")
    capture_started = nvidia_capture.start() if args.capture_nvidia_smi else False

    agent_rows: list[dict[str, Any]] = []
    request_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    wait_start = utc_now_iso()
    try:
        time.sleep(args.pre_fanout_tool_wait_sec)
        wait_end = utc_now_iso()
        agent_rows.append(
            build_tool_wait_row(
                workflow_id=workflow_id,
                session_id=session_id,
                workflow_family=DECODE_WORKFLOW_FAMILY,
                step_id="pre-fanout-tool-wait",
                tool_name=(
                    "simulated-parallel-tool-wait"
                    if args.variant == "fanout"
                    else "simulated-serial-tool-wait"
                ),
                start_time=wait_start,
                end_time=wait_end,
            )
        )

        effective_width = effective_fanout_width(
            variant=args.variant,
            calls=args.calls,
            fanout_width=args.fanout_width,
        )
        if args.variant == "sequential":
            outcomes = [
                _run_call(
                    plan=plan,
                    batch_start_perf=time.perf_counter(),
                    base_url=args.base_url,
                    api_key=api_key,
                    model=args.model,
                    max_tokens=args.max_tokens,
                    timeout_sec=args.timeout_sec,
                    variant=args.variant,
                    call_count=args.calls,
                )
                for plan in plans
            ]
        else:
            batch_start_perf = time.perf_counter()
            outcomes = []
            with ThreadPoolExecutor(max_workers=effective_width) as executor:
                futures = [
                    executor.submit(
                        _run_call,
                        plan=plan,
                        batch_start_perf=batch_start_perf,
                        base_url=args.base_url,
                        api_key=api_key,
                        model=args.model,
                        max_tokens=args.max_tokens,
                        timeout_sec=args.timeout_sec,
                        variant=args.variant,
                        call_count=args.calls,
                    )
                    for plan in plans
                ]
                for future in as_completed(futures):
                    outcomes.append(future.result())
        outcomes.sort(key=lambda outcome: outcome.plan.index)
    finally:
        if capture_started:
            nvidia_capture.stop()

    for outcome in outcomes:
        result = outcome.result
        agent_row = build_agent_trace_row(
            result,
            workflow_id=workflow_id,
            session_id=session_id,
            workflow_family=DECODE_WORKFLOW_FAMILY,
            engine=args.engine,
            model=args.model,
            gpu_pool=args.gpu_pool,
            prefix_hash=prefix_hash,
            static_context_position="stable-prefix",
            static_context_tokens_estimated=0,
            cacheable_prefix_tokens_estimated=outcome.plan.prompt_estimate,
        )
        agent_row.update(
            {
                "fanout_variant": args.variant,
                "batch_window_sec": args.batch_window_sec,
                "fanout_width": effective_width,
                "dispatch_offset_ms": outcome.dispatch_offset_ms,
            }
        )
        agent_rows.append(agent_row)
        payload_metadata = {
            "request_kind": "decode-heavy-agent-fanout-call",
            "variant": args.variant,
            "call_index": outcome.plan.index,
            "call_count": args.calls,
            "batch_window_sec": args.batch_window_sec,
            "fanout_width": effective_width,
            "dispatch_offset_ms": outcome.dispatch_offset_ms,
            "message_count": len(outcome.plan.messages),
            "message_roles": [message["role"] for message in outcome.plan.messages],
            "temperature": DEFAULT_TEMPERATURE,
            "max_tokens": args.max_tokens,
            "stored_prompt_text": False,
        }
        request_row = build_engine_request_row(
            result,
            engine=args.engine,
            model=args.model,
            gpu_pool=args.gpu_pool,
            worker_id=args.worker_id,
            workflow_family=DECODE_WORKFLOW_FAMILY,
            prefix_hash=prefix_hash,
            payload_metadata=payload_metadata,
        )
        request_row.update(
            {
                "fanout_variant": args.variant,
                "batch_window_sec": args.batch_window_sec,
                "dispatch_offset_ms": outcome.dispatch_offset_ms,
            }
        )
        request_rows.append(request_row)
        summary_rows.append(_summary_row(outcome))
        print(
            f"{result.request_id} {args.variant}: latency={result.latency_ms:.1f}ms "
            f"ttft={result.ttft_ms if result.ttft_ms is not None else 'n/a'} "
            f"tpot={result.tpot_ms if result.tpot_ms is not None else 'n/a'}"
        )

    write_jsonl(out_dir / "agent_trace.jsonl", agent_rows)
    engine_path = write_engine_dump(
        out_dir,
        engine=args.engine,
        request_rows=request_rows,
        metadata={
            "schema": "locality-fanout-batch-probe-v1",
            "engine": args.engine,
            "base_url": args.base_url,
            "model": args.model,
            "variant": args.variant,
            "llm_call_count": args.calls,
            "batch_window_sec": args.batch_window_sec,
            "fanout_width": effective_width,
            "pre_fanout_tool_wait_sec": args.pre_fanout_tool_wait_sec,
            "max_tokens": args.max_tokens,
            "stored_prompt_text": False,
            "stored_completion_text": False,
        },
    )
    summary = summarize_fanout_variant(
        variant=args.variant,
        rows=summary_rows,
        batch_window_sec=args.batch_window_sec,
        fanout_width=effective_width,
        tool_wait_count=1,
    )
    (out_dir / "fanout_batch_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    packet_name = out_dir.name
    print(f"Wrote agent trace: {out_dir / 'agent_trace.jsonl'}")
    print(f"Wrote request dump: {engine_path}")
    print(f"Wrote summary: {out_dir / 'fanout_batch_summary.json'}")
    print("Validate with:")
    print(
        ".venv\\Scripts\\locality.exe advisor import-check "
        f"--source {out_dir} --strict-readiness --out reports/{packet_name}_import"
    )
    return out_dir


def _run_call(
    *,
    plan: FanoutCallPlan,
    batch_start_perf: float,
    base_url: str,
    api_key: str | None,
    model: str,
    max_tokens: int,
    timeout_sec: float,
    variant: str,
    call_count: int,
) -> FanoutOutcome:
    target_time = batch_start_perf + plan.scheduled_delay_sec
    sleep_sec = max(0.0, target_time - time.perf_counter())
    if sleep_sec > 0:
        time.sleep(sleep_sec)
    dispatch_offset_ms = max(0.0, (time.perf_counter() - batch_start_perf) * 1000.0)
    payload = build_chat_payload(
        model=model,
        messages=plan.messages,
        max_tokens=max_tokens,
        include_stream_usage=True,
    )
    try:
        result = stream_chat_completion(
            base_url=base_url,
            api_key=api_key,
            payload=payload,
            timeout_sec=timeout_sec,
            request_id=plan.request_id,
            step_id=plan.step_id,
            prompt_tokens_fallback=plan.prompt_estimate,
            repeated_prefix_observed=plan.index > 1,
        )
    except ProbeHttpError as exc:
        unsupported_usage = any(
            token in exc.body.lower() for token in ("stream_options", "include_usage")
        )
        if exc.status_code not in {400, 422} or not unsupported_usage:
            raise
        payload = build_chat_payload(
            model=model,
            messages=plan.messages,
            max_tokens=max_tokens,
            include_stream_usage=False,
        )
        result = stream_chat_completion(
            base_url=base_url,
            api_key=api_key,
            payload=payload,
            timeout_sec=timeout_sec,
            request_id=plan.request_id,
            step_id=plan.step_id,
            prompt_tokens_fallback=plan.prompt_estimate,
            repeated_prefix_observed=plan.index > 1,
        )
    return FanoutOutcome(
        plan=plan,
        result=result,
        dispatch_offset_ms=round(dispatch_offset_ms, 3),
    )


def _summary_row(outcome: FanoutOutcome) -> dict[str, Any]:
    result = outcome.result
    return {
        "request_id": result.request_id,
        "step_id": result.step_id,
        "start_time": result.start_time,
        "end_time": result.end_time,
        "latency_ms": result.latency_ms,
        "ttft_ms": result.ttft_ms,
        "tpot_ms": result.tpot_ms,
        "prompt_tokens": result.prompt_tokens,
        "output_tokens": result.output_tokens,
        "dispatch_offset_ms": outcome.dispatch_offset_ms,
    }


def main(argv: list[str] | None = None) -> None:
    run_probe(parse_args(argv))


if __name__ == "__main__":
    main()
