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
    build_tool_wait_row,
    prompt_token_estimate,
    run_timestamp,
    stable_hash,
    stream_chat_completion,
    utc_now_iso,
    write_engine_dump,
    write_jsonl,
)


DECODE_WORKFLOW_FAMILY = "decode-accel-agent-probe"
DECODE_SESSION_CONTEXT = (
    "Repeated sanitized decode-acceleration session brief: synthetic agent handoff, "
    "safe checklist labels, no secrets, no raw code, no customer data, and no raw "
    "tool outputs."
)


@dataclass(frozen=True)
class DecodeStep:
    step_id: str
    user_message: str
    wait_after_label: str | None = None


DECODE_STEP_TEMPLATES = (
    DecodeStep(
        step_id="handoff-labels",
        user_message=(
            "Return exactly twelve numbered synthetic GPU-agent handoff labels. "
            "Each label must contain five to seven words."
        ),
    ),
    DecodeStep(
        step_id="risk-register",
        user_message=(
            "Return exactly ten numbered synthetic readiness risks. Each risk "
            "must be short, generic, and safe."
        ),
    ),
    DecodeStep(
        step_id="verification-plan",
        user_message=(
            "Return exactly twelve numbered generic verification checks for an "
            "agent GPU serving packet."
        ),
        wait_after_label="simulated-artifact-scan-wait",
    ),
    DecodeStep(
        step_id="operator-notes",
        user_message=(
            "Return exactly ten concise operator notes for a sanitized GPU "
            "advisor handoff."
        ),
    ),
    DecodeStep(
        step_id="routing-summary",
        user_message=(
            "Return exactly twelve numbered synthetic routing observations for "
            "agent LLM traffic."
        ),
    ),
    DecodeStep(
        step_id="cache-summary",
        user_message=(
            "Return exactly ten numbered generic cache-locality observations for "
            "agent serving."
        ),
        wait_after_label="simulated-human-review-wait",
    ),
)


def build_decode_steps(calls: int) -> list[DecodeStep]:
    if calls <= 0:
        raise ValueError("calls must be positive")
    steps: list[DecodeStep] = []
    needs_suffix = calls > len(DECODE_STEP_TEMPLATES)
    for index in range(calls):
        template = DECODE_STEP_TEMPLATES[index % len(DECODE_STEP_TEMPLATES)]
        step_id = (
            f"{template.step_id}-{index + 1:02d}" if needs_suffix else template.step_id
        )
        steps.append(
            DecodeStep(
                step_id=step_id,
                user_message=(
                    f"Call {index + 1}/{calls}. " + template.user_message
                ),
                wait_after_label=template.wait_after_label,
            )
        )
    return steps


def build_decode_messages(
    *,
    step: DecodeStep,
    developer_role: str,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_CONTEXT},
        {"role": developer_role, "content": DEVELOPER_CONTEXT},
        {"role": developer_role, "content": DECODE_SESSION_CONTEXT},
        {
            "role": developer_role,
            "content": (
                f"Sanitized decode benchmark metadata: step {step.step_id}; "
                "prefer deterministic list output; do not include raw tool output."
            ),
        },
        {"role": "user", "content": step.user_message},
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


def summarize_decode_variant(
    *,
    variant: str,
    rows: list[dict[str, Any]],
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
    duration_sec = None
    if start_times and end_times:
        start = datetime.fromisoformat(min(start_times).replace("Z", "+00:00"))
        end = datetime.fromisoformat(max(end_times).replace("Z", "+00:00"))
        duration_sec = max(0.0, (end - start).total_seconds())
    decode_ms = [
        max(0.0, float(row["latency_ms"]) - float(row["ttft_ms"]))
        for row in rows
        if row.get("latency_ms") is not None and row.get("ttft_ms") is not None
    ]
    decode_sec = sum(decode_ms) / 1000.0
    return {
        "variant": variant,
        "call_count": len(rows),
        "tool_wait_count": tool_wait_count,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "duration_sec": duration_sec,
        "output_tokens_per_wall_sec": (
            output_tokens / duration_sec if duration_sec and duration_sec > 0 else None
        ),
        "output_tokens_per_decode_sec": (
            output_tokens / decode_sec if decode_sec > 0 else None
        ),
        "ttft_p50_ms": percentile(ttft, 0.50),
        "ttft_p95_ms": percentile(ttft, 0.95),
        "tpot_p50_ms": percentile(tpot, 0.50),
        "tpot_p95_ms": percentile(tpot, 0.95),
        "latency_p50_ms": percentile(latency, 0.50),
        "latency_p95_ms": percentile(latency, 0.95),
        "cache_events_written": False,
        "cache_events_reason": (
            "Decode-acceleration probe compares generated-token timing; "
            "OpenAI-compatible streaming does not expose verified server-side "
            "KV cache event rows."
        ),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a sanitized decode-heavy agent workflow against an "
            "OpenAI-compatible endpoint."
        )
    )
    parser.add_argument("--engine", default="vllm")
    parser.add_argument("--base-url", default=DEFAULT_VLLM_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_VLLM_MODEL)
    parser.add_argument("--variant", default="baseline")
    parser.add_argument("--calls", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--timeout-sec", type=float, default=240.0)
    parser.add_argument("--tool-wait-sec", type=float, default=0.25)
    parser.add_argument("--gpu-pool", default="decode-accel-probe-pool")
    parser.add_argument("--worker-id", default="decode-worker-00")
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
    if args.tool_wait_sec < 0:
        raise ValueError("--tool-wait-sec must be 0 or greater")

    packet_timestamp = run_timestamp()
    out_dir = (
        args.out_dir or Path("runs") / f"decode_accel_probe_{args.variant}_{packet_timestamp}"
    )
    out_dir.mkdir(parents=True, exist_ok=False)
    steps = build_decode_steps(args.calls)
    run_id = "decode-accel-" + stable_hash(args.variant, packet_timestamp, length=12)
    workflow_id = "wf-" + stable_hash(run_id, DECODE_WORKFLOW_FAMILY, length=12)
    session_id = "sess-" + stable_hash(workflow_id, length=12)
    prefix_hash = "prefix-" + stable_hash(
        SYSTEM_CONTEXT,
        DEVELOPER_CONTEXT,
        DECODE_SESSION_CONTEXT,
        length=12,
    )
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    nvidia_capture = NvidiaSmiCapture(out_dir / "nvidia_smi.csv")
    capture_started = nvidia_capture.start() if args.capture_nvidia_smi else False

    agent_rows: list[dict[str, Any]] = []
    request_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    include_stream_usage = True
    try:
        for index, step in enumerate(steps, start=1):
            request_id = f"req-{index:04d}"
            messages = build_decode_messages(step=step, developer_role=args.developer_role)
            prompt_estimate = prompt_token_estimate(messages)
            payload = build_chat_payload(
                model=args.model,
                messages=messages,
                max_tokens=args.max_tokens,
                include_stream_usage=include_stream_usage,
            )
            payload_metadata = {
                "request_kind": "decode-heavy-agent-call",
                "message_count": len(messages),
                "message_roles": [message["role"] for message in messages],
                "temperature": DEFAULT_TEMPERATURE,
                "max_tokens": args.max_tokens,
                "variant": args.variant,
                "call_index": index,
                "call_count": len(steps),
                "stream": True,
                "stream_usage_requested": include_stream_usage,
                "stored_prompt_text": False,
            }
            try:
                result = stream_chat_completion(
                    base_url=args.base_url,
                    api_key=api_key,
                    payload=payload,
                    timeout_sec=args.timeout_sec,
                    request_id=request_id,
                    step_id=step.step_id,
                    prompt_tokens_fallback=prompt_estimate,
                    repeated_prefix_observed=index > 1,
                )
            except ProbeHttpError as exc:
                unsupported_usage = any(
                    token in exc.body.lower() for token in ("stream_options", "include_usage")
                )
                if include_stream_usage and exc.status_code in {400, 422} and unsupported_usage:
                    include_stream_usage = False
                    payload = build_chat_payload(
                        model=args.model,
                        messages=messages,
                        max_tokens=args.max_tokens,
                        include_stream_usage=False,
                    )
                    payload_metadata["stream_usage_requested"] = False
                    result = stream_chat_completion(
                        base_url=args.base_url,
                        api_key=api_key,
                        payload=payload,
                        timeout_sec=args.timeout_sec,
                        request_id=request_id,
                        step_id=step.step_id,
                        prompt_tokens_fallback=prompt_estimate,
                        repeated_prefix_observed=index > 1,
                    )
                else:
                    raise

            agent_rows.append(
                build_agent_trace_row(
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
                    cacheable_prefix_tokens_estimated=prompt_estimate,
                )
            )
            request_rows.append(
                build_engine_request_row(
                    result,
                    engine=args.engine,
                    model=args.model,
                    gpu_pool=args.gpu_pool,
                    worker_id=args.worker_id,
                    workflow_family=DECODE_WORKFLOW_FAMILY,
                    prefix_hash=prefix_hash,
                    payload_metadata=payload_metadata,
                )
            )
            summary_rows.append(_summary_row(result))
            print(
                f"{request_id} {step.step_id}: latency={result.latency_ms:.1f}ms "
                f"ttft={result.ttft_ms if result.ttft_ms is not None else 'n/a'} "
                f"tpot={result.tpot_ms if result.tpot_ms is not None else 'n/a'}"
            )
            if step.wait_after_label is not None:
                wait_start = utc_now_iso()
                time.sleep(max(0.0, args.tool_wait_sec))
                wait_end = utc_now_iso()
                agent_rows.append(
                    build_tool_wait_row(
                        workflow_id=workflow_id,
                        session_id=session_id,
                        workflow_family=DECODE_WORKFLOW_FAMILY,
                        step_id=f"{step.step_id}-tool-wait",
                        tool_name=step.wait_after_label,
                        start_time=wait_start,
                        end_time=wait_end,
                    )
                )
    finally:
        if capture_started:
            nvidia_capture.stop()

    write_jsonl(out_dir / "agent_trace.jsonl", agent_rows)
    engine_path = write_engine_dump(
        out_dir,
        engine=args.engine,
        request_rows=request_rows,
        metadata={
            "schema": "locality-decode-accel-probe-v1",
            "engine": args.engine,
            "base_url": args.base_url,
            "model": args.model,
            "variant": args.variant,
            "workflow_family": DECODE_WORKFLOW_FAMILY,
            "llm_call_count": len(steps),
            "simulated_tool_wait_count": sum(1 for step in steps if step.wait_after_label),
            "max_tokens": args.max_tokens,
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "cache_events_written": False,
        },
    )
    summary = summarize_decode_variant(
        variant=args.variant,
        rows=summary_rows,
        tool_wait_count=sum(1 for step in steps if step.wait_after_label),
    )
    (out_dir / "decode_accel_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    packet_name = out_dir.name
    print(f"Wrote agent trace: {out_dir / 'agent_trace.jsonl'}")
    print(f"Wrote request dump: {engine_path}")
    print(f"Wrote summary: {out_dir / 'decode_accel_summary.json'}")
    print("Validate with:")
    print(
        ".venv\\Scripts\\locality.exe advisor import-check "
        f"--source {out_dir} --strict-readiness --out reports/{packet_name}_import"
    )
    return out_dir


def _summary_row(result: Any) -> dict[str, Any]:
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
    }


def main(argv: list[str] | None = None) -> None:
    run_probe(parse_args(argv))


if __name__ == "__main__":
    main()
