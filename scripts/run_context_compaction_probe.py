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
    next_step_commands,
    run_timestamp,
    stable_hash,
    stream_chat_completion,
    utc_now_iso,
    write_engine_dump,
    write_jsonl,
)


CONTEXT_COMPACTION_WORKFLOW_FAMILY = "context-compaction-agent-probe"
SUPPORTED_VARIANTS = ("full-history", "compacted")
CONTEXT_COMPACTION_CONTEXT = (
    "Sanitized context-compaction probe context: the agent carries repeated "
    "tool/history state across turns. The packet stores only metadata and "
    "token counts, never raw tool outputs, prompts, completions, secrets, "
    "credentials, logs, code, or customer data."
)
SANITIZED_HISTORY_BLOCK = (
    "Sanitized prior-turn observation block: generic file labels, readiness "
    "checks, synthetic telemetry categories, safe issue notes, and compact "
    "status flags. No raw tool output, code, secrets, credentials, logs, or "
    "customer data are present."
)


@dataclass(frozen=True)
class ContextCompactionPlan:
    turn_index: int
    request_id: str
    step_id: str
    context_policy: str
    carried_history_blocks: int
    raw_history_tokens_estimated: int
    compacted_context_tokens_estimated: int
    actual_history_tokens_estimated: int
    context_compaction_ratio: float | None
    context_compaction_saved_tokens_estimated: int
    context_compaction_opportunity_tokens: int
    prefix_hash: str
    messages: list[dict[str, str]]
    prompt_estimate: int


def build_context_compaction_plans(
    *,
    variant: str,
    turns: int,
    history_blocks: int,
    developer_role: str,
) -> list[ContextCompactionPlan]:
    if variant not in SUPPORTED_VARIANTS:
        raise ValueError("variant must be one of: " + ", ".join(SUPPORTED_VARIANTS))
    if turns <= 0:
        raise ValueError("turns must be positive")
    if history_blocks < 0:
        raise ValueError("history_blocks must be 0 or greater")

    plans: list[ContextCompactionPlan] = []
    for turn_index in range(1, turns + 1):
        carried_blocks = history_blocks_for_turn(
            turn_index=turn_index,
            turns=turns,
            history_blocks=history_blocks,
        )
        raw_history_context = build_sanitized_history_context(carried_blocks)
        compacted_context = build_compacted_state_context(
            turn_index=turn_index,
            carried_history_blocks=carried_blocks,
        )
        raw_tokens = prompt_token_estimate(
            [{"role": developer_role, "content": raw_history_context}]
        )
        compacted_tokens = prompt_token_estimate(
            [{"role": developer_role, "content": compacted_context}]
        )
        if carried_blocks == 0:
            raw_tokens = 0
            compacted_tokens = 0
        messages = build_context_compaction_messages(
            variant=variant,
            turn_index=turn_index,
            turns=turns,
            developer_role=developer_role,
            raw_history_context=raw_history_context,
            compacted_context=compacted_context,
        )
        actual_history_tokens = raw_tokens if variant == "full-history" else compacted_tokens
        saved_tokens = max(0, raw_tokens - compacted_tokens)
        opportunity_tokens = saved_tokens if variant == "full-history" else 0
        ratio = compacted_tokens / raw_tokens if raw_tokens > 0 else None
        prefix_hash = "ctx-compact-" + stable_hash(
            variant,
            str(turn_index),
            str(carried_blocks),
            length=16,
        )
        plans.append(
            ContextCompactionPlan(
                turn_index=turn_index,
                request_id=f"req-{turn_index:04d}",
                step_id=f"context-turn-{turn_index:04d}",
                context_policy=variant,
                carried_history_blocks=carried_blocks,
                raw_history_tokens_estimated=raw_tokens,
                compacted_context_tokens_estimated=compacted_tokens,
                actual_history_tokens_estimated=actual_history_tokens,
                context_compaction_ratio=ratio,
                context_compaction_saved_tokens_estimated=saved_tokens,
                context_compaction_opportunity_tokens=opportunity_tokens,
                prefix_hash=prefix_hash,
                messages=messages,
                prompt_estimate=prompt_token_estimate(messages),
            )
        )
    return plans


def history_blocks_for_turn(*, turn_index: int, turns: int, history_blocks: int) -> int:
    if turn_index <= 0:
        raise ValueError("turn_index must be positive")
    if turns <= 0:
        raise ValueError("turns must be positive")
    if history_blocks < 0:
        raise ValueError("history_blocks must be 0 or greater")
    if history_blocks == 0:
        return 0
    return max(1, (history_blocks * turn_index + turns - 1) // turns)


def build_sanitized_history_context(block_count: int) -> str:
    if block_count < 0:
        raise ValueError("block_count must be 0 or greater")
    return "\n".join(
        f"{index:03d}. {SANITIZED_HISTORY_BLOCK}"
        for index in range(1, block_count + 1)
    )


def build_compacted_state_context(
    *,
    turn_index: int,
    carried_history_blocks: int,
) -> str:
    return (
        "Compacted agent state: prior sanitized history has been reduced to "
        f"safe counters for turn {turn_index}. "
        f"Original sanitized observation blocks represented: {carried_history_blocks}. "
        "Current goals: preserve readiness checks, cache/locality labels, and "
        "verification status. Raw tool outputs remain omitted."
    )


def build_context_compaction_messages(
    *,
    variant: str,
    turn_index: int,
    turns: int,
    developer_role: str,
    raw_history_context: str,
    compacted_context: str,
) -> list[dict[str, str]]:
    if variant not in SUPPORTED_VARIANTS:
        raise ValueError("variant must be one of: " + ", ".join(SUPPORTED_VARIANTS))
    carried_context = (
        raw_history_context if variant == "full-history" else compacted_context
    )
    return [
        {"role": "system", "content": SYSTEM_CONTEXT},
        {"role": developer_role, "content": DEVELOPER_CONTEXT},
        {"role": developer_role, "content": CONTEXT_COMPACTION_CONTEXT},
        {"role": developer_role, "content": carried_context},
        {
            "role": developer_role,
            "content": (
                f"Sanitized per-turn context: turn {turn_index}/{turns}; "
                "use only compact readiness labels."
            ),
        },
        {
            "role": "user",
            "content": (
                "Return exactly six single-word labels separated by commas. "
                f"No prose. Synthetic agent turn: {turn_index}/{turns}."
            ),
        },
    ]


def tool_wait_turns(turns: int) -> list[int]:
    if turns < 3:
        return []
    candidates = {max(1, turns // 3), max(1, (2 * turns) // 3)}
    return sorted(turn for turn in candidates if turn < turns)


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


def summarize_context_compaction_variant(
    *,
    variant: str,
    rows: list[dict[str, Any]],
    turns: int,
    history_blocks: int,
) -> dict[str, Any]:
    start_times = [str(row["start_time"]) for row in rows if row.get("start_time")]
    end_times = [str(row["end_time"]) for row in rows if row.get("end_time")]
    duration_sec = None
    if start_times and end_times:
        start = datetime.fromisoformat(min(start_times).replace("Z", "+00:00"))
        end = datetime.fromisoformat(max(end_times).replace("Z", "+00:00"))
        duration_sec = max(0.0, (end - start).total_seconds())

    warm_rows = rows[1:] if len(rows) > 1 else rows
    latency = [
        float(row["latency_ms"]) for row in rows if row.get("latency_ms") is not None
    ]
    ttft = [
        float(row["ttft_ms"]) for row in rows if row.get("ttft_ms") is not None
    ]
    tpot = [
        float(row["tpot_ms"]) for row in rows if row.get("tpot_ms") is not None
    ]
    warm_latency = [
        float(row["latency_ms"])
        for row in warm_rows
        if row.get("latency_ms") is not None
    ]
    warm_ttft = [
        float(row["ttft_ms"]) for row in warm_rows if row.get("ttft_ms") is not None
    ]
    warm_tpot = [
        float(row["tpot_ms"]) for row in warm_rows if row.get("tpot_ms") is not None
    ]
    prompt_tokens = sum(int(row.get("prompt_tokens") or 0) for row in rows)
    output_tokens = sum(int(row.get("output_tokens") or 0) for row in rows)
    raw_history_tokens = sum(
        int(row.get("raw_history_tokens_estimated") or 0) for row in rows
    )
    compacted_tokens = sum(
        int(row.get("compacted_context_tokens_estimated") or 0) for row in rows
    )
    actual_history_tokens = sum(
        int(row.get("actual_history_tokens_estimated") or 0) for row in rows
    )
    opportunity_tokens = sum(
        int(row.get("context_compaction_opportunity_tokens") or 0) for row in rows
    )
    return {
        "variant": variant,
        "turn_count": turns,
        "history_block_count": history_blocks,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "raw_history_tokens_estimated": raw_history_tokens,
        "compacted_context_tokens_estimated": compacted_tokens,
        "actual_history_tokens_estimated": actual_history_tokens,
        "context_compaction_opportunity_tokens": opportunity_tokens,
        "context_compaction_ratio": (
            actual_history_tokens / raw_history_tokens
            if raw_history_tokens > 0
            else None
        ),
        "duration_sec": duration_sec,
        "latency_p50_ms": percentile(latency, 0.50),
        "latency_p95_ms": percentile(latency, 0.95),
        "ttft_p50_ms": percentile(ttft, 0.50),
        "ttft_p95_ms": percentile(ttft, 0.95),
        "tpot_p50_ms": percentile(tpot, 0.50),
        "warm_latency_p50_ms": percentile(warm_latency, 0.50),
        "warm_latency_p95_ms": percentile(warm_latency, 0.95),
        "warm_ttft_p50_ms": percentile(warm_ttft, 0.50),
        "warm_ttft_p95_ms": percentile(warm_ttft, 0.95),
        "warm_tpot_p50_ms": percentile(warm_tpot, 0.50),
        "output_tokens_per_wall_sec": (
            output_tokens / duration_sec if duration_sec and duration_sec > 0 else None
        ),
        "stored_prompt_text": False,
        "stored_completion_text": False,
        "stored_tool_output": False,
        "cache_events_written": False,
        "cache_event_note": (
            "Skipped cache_events.jsonl because this probe observes prompt-shape "
            "metadata, not engine KV-cache events."
        ),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare carrying full sanitized agent history against compacted "
            "agent state for an OpenAI-compatible vLLM/SGLang server."
        )
    )
    parser.add_argument("--engine", default="vllm")
    parser.add_argument("--base-url", default=DEFAULT_VLLM_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_VLLM_MODEL)
    parser.add_argument("--variant", choices=SUPPORTED_VARIANTS, default="full-history")
    parser.add_argument("--turns", type=int, default=8)
    parser.add_argument("--history-blocks", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--timeout-sec", type=float, default=240.0)
    parser.add_argument("--tool-wait-sec", type=float, default=0.5)
    parser.add_argument("--gpu-pool", default="context-compaction-probe-pool")
    parser.add_argument("--worker-id", default="context-compaction-worker-00")
    parser.add_argument("--developer-role", choices=("system", "developer"), default="system")
    parser.add_argument("--api-key-env", default="")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--capture-nvidia-smi", action="store_true")
    return parser.parse_args(argv)


def run_probe(args: argparse.Namespace) -> Path:
    if args.turns <= 0:
        raise ValueError("--turns must be positive")
    if args.history_blocks < 0:
        raise ValueError("--history-blocks must be 0 or greater")
    if args.max_tokens <= 0:
        raise ValueError("--max-tokens must be positive")
    if args.tool_wait_sec < 0:
        raise ValueError("--tool-wait-sec must be 0 or greater")

    packet_timestamp = run_timestamp()
    out_dir = (
        args.out_dir
        or Path("runs") / f"context_compaction_probe_{args.variant}_{packet_timestamp}"
    )
    out_dir.mkdir(parents=True, exist_ok=False)
    run_id = "context-compaction-" + stable_hash(
        args.variant,
        packet_timestamp,
        length=12,
    )
    workflow_id = "wf-" + stable_hash(
        run_id,
        CONTEXT_COMPACTION_WORKFLOW_FAMILY,
        length=12,
    )
    session_id = "sess-" + stable_hash(workflow_id, length=12)
    plans = build_context_compaction_plans(
        variant=args.variant,
        turns=args.turns,
        history_blocks=args.history_blocks,
        developer_role=args.developer_role,
    )
    wait_turns = set(tool_wait_turns(args.turns))
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    nvidia_capture = NvidiaSmiCapture(out_dir / "nvidia_smi.csv")
    capture_started = nvidia_capture.start() if args.capture_nvidia_smi else False

    agent_rows: list[dict[str, Any]] = []
    request_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    include_stream_usage = True

    try:
        for plan in plans:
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
                    repeated_prefix_observed=plan.turn_index > 1,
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
                        repeated_prefix_observed=plan.turn_index > 1,
                    )
                else:
                    raise

            request_rows.append(
                build_engine_request_row(
                    result,
                    engine=args.engine,
                    model=args.model,
                    gpu_pool=args.gpu_pool,
                    worker_id=args.worker_id,
                    workflow_family=CONTEXT_COMPACTION_WORKFLOW_FAMILY,
                    prefix_hash=plan.prefix_hash,
                    payload_metadata=build_payload_metadata(
                        plan=plan,
                        args=args,
                        stream_usage_requested=include_stream_usage,
                    ),
                )
            )
            agent_row = build_agent_trace_row(
                result,
                workflow_id=workflow_id,
                session_id=session_id,
                workflow_family=CONTEXT_COMPACTION_WORKFLOW_FAMILY,
                engine=args.engine,
                model=args.model,
                gpu_pool=args.gpu_pool,
                prefix_hash=plan.prefix_hash,
                static_context_position="stable-prefix",
                static_context_tokens_estimated=0,
                cacheable_prefix_tokens_estimated=plan.prompt_estimate,
            )
            agent_row.update(build_context_agent_metadata(plan))
            agent_rows.append(agent_row)
            summary_rows.append(
                {
                    "request_id": result.request_id,
                    "step_id": result.step_id,
                    "turn_index": plan.turn_index,
                    "start_time": result.start_time,
                    "end_time": result.end_time,
                    "latency_ms": result.latency_ms,
                    "ttft_ms": result.ttft_ms,
                    "tpot_ms": result.tpot_ms,
                    "prompt_tokens": result.prompt_tokens,
                    "output_tokens": result.output_tokens,
                    **build_context_agent_metadata(plan),
                }
            )
            print(
                f"{result.request_id} {args.variant}: "
                f"history_blocks={plan.carried_history_blocks} "
                f"prompt_tokens={result.prompt_tokens} "
                f"ttft={_format_ms(result.ttft_ms)} latency={result.latency_ms:.1f}ms"
            )
            if plan.turn_index in wait_turns:
                wait_start = utc_now_iso()
                if args.tool_wait_sec > 0:
                    time.sleep(args.tool_wait_sec)
                wait_end = utc_now_iso()
                agent_rows.append(
                    build_tool_wait_row(
                        workflow_id=workflow_id,
                        session_id=session_id,
                        workflow_family=CONTEXT_COMPACTION_WORKFLOW_FAMILY,
                        step_id=f"simulated-tool-wait-{plan.turn_index:04d}",
                        tool_name="synthetic-context-compaction-wait",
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
            "schema": "locality-context-compaction-probe-v1",
            "engine": args.engine,
            "base_url": args.base_url,
            "model": args.model,
            "variant": args.variant,
            "turn_count": args.turns,
            "history_block_count": args.history_blocks,
            "tool_wait_turns": sorted(wait_turns),
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
            "cache_events_written": False,
        },
    )
    summary = summarize_context_compaction_variant(
        variant=args.variant,
        rows=summary_rows,
        turns=args.turns,
        history_blocks=args.history_blocks,
    )
    (out_dir / "context_compaction_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"Wrote agent trace: {out_dir / 'agent_trace.jsonl'}")
    print(f"Wrote request dump: {engine_path}")
    print(f"Wrote summary: {out_dir / 'context_compaction_summary.json'}")
    print(
        "Skipped cache_events.jsonl: this probe records observed prompt-shape "
        "metadata, not engine KV-cache events."
    )
    print("Validate and package this packet with:")
    for label, command in next_step_commands(out_dir):
        print(f"{label}:")
        print(command)
    return out_dir


def build_context_agent_metadata(plan: ContextCompactionPlan) -> dict[str, Any]:
    return {
        "context_policy": plan.context_policy,
        "raw_history_tokens_estimated": plan.raw_history_tokens_estimated,
        "compacted_context_tokens_estimated": (
            plan.compacted_context_tokens_estimated
        ),
        "actual_history_tokens_estimated": plan.actual_history_tokens_estimated,
        "context_compaction_ratio": plan.context_compaction_ratio,
        "context_compaction_saved_tokens_estimated": (
            plan.context_compaction_saved_tokens_estimated
        ),
        "context_compaction_opportunity_tokens": (
            plan.context_compaction_opportunity_tokens
        ),
        "history_block_count": plan.carried_history_blocks,
        "context_signal_basis": (
            "sanitized_history_blocks_replaced_by_compact_state"
        ),
        "stored_tool_output": False,
    }


def build_payload_metadata(
    *,
    plan: ContextCompactionPlan,
    args: argparse.Namespace,
    stream_usage_requested: bool,
) -> dict[str, Any]:
    return {
        "request_kind": "agent-context-compaction-turn",
        "variant": args.variant,
        "turn_index": plan.turn_index,
        "turn_count": args.turns,
        "history_block_count": plan.carried_history_blocks,
        "raw_history_tokens_estimated": plan.raw_history_tokens_estimated,
        "compacted_context_tokens_estimated": (
            plan.compacted_context_tokens_estimated
        ),
        "actual_history_tokens_estimated": plan.actual_history_tokens_estimated,
        "context_compaction_ratio": plan.context_compaction_ratio,
        "message_count": len(plan.messages),
        "message_roles": [message["role"] for message in plan.messages],
        "temperature": DEFAULT_TEMPERATURE,
        "max_tokens": args.max_tokens,
        "stream": True,
        "stream_usage_requested": stream_usage_requested,
        "stored_prompt_text": False,
        "stored_tool_output": False,
    }


def _format_ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}ms"


def main(argv: list[str] | None = None) -> None:
    run_probe(parse_args(argv))


if __name__ == "__main__":
    main()
