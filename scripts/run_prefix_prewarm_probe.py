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


SUPPORTED_VARIANTS = ("baseline", "prewarm")


@dataclass(frozen=True)
class PrewarmSession:
    index: int
    session_id: str
    workflow_id: str
    session_context: str
    prefix_hash: str


def build_sessions(
    *,
    run_id: str,
    session_count: int,
    workflow_family: str,
    static_context: str,
) -> list[PrewarmSession]:
    if session_count <= 0:
        raise ValueError("session_count must be positive")
    sessions: list[PrewarmSession] = []
    for index in range(session_count):
        session_id = "sess-" + stable_hash(run_id, str(index), length=12)
        workflow_id = "wf-" + stable_hash(session_id, workflow_family, length=12)
        session_context = (
            "Repeated sanitized pending-tool session context: "
            f"session {index + 1}; stable tool-result schema label "
            f"{stable_hash(session_id, length=8)}; no raw tool output, secrets, code, "
            "or customer data."
        )
        prefix_hash = "prefix-" + stable_hash(
            SYSTEM_CONTEXT,
            DEVELOPER_CONTEXT,
            session_context,
            static_context,
            length=12,
        )
        sessions.append(
            PrewarmSession(
                index=index,
                session_id=session_id,
                workflow_id=workflow_id,
                session_context=session_context,
                prefix_hash=prefix_hash,
            )
        )
    return sessions


def build_prewarm_messages(
    *,
    session: PrewarmSession,
    static_context: str,
    developer_role: str,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_CONTEXT},
        {"role": developer_role, "content": DEVELOPER_CONTEXT},
        {"role": developer_role, "content": session.session_context},
        {"role": developer_role, "content": static_context},
        {"role": "user", "content": "Return OK for a sanitized cache prewarm."},
    ]


def build_real_messages(
    *,
    session: PrewarmSession,
    static_context: str,
    developer_role: str,
) -> list[dict[str, str]]:
    step_id = f"session-{session.index + 1:02d}-post-tool"
    return [
        {"role": "system", "content": SYSTEM_CONTEXT},
        {"role": developer_role, "content": DEVELOPER_CONTEXT},
        {"role": developer_role, "content": session.session_context},
        {"role": developer_role, "content": static_context},
        {
            "role": developer_role,
            "content": DYNAMIC_STEP_CONTEXT_TEMPLATE.format(step_id=step_id),
        },
        {
            "role": "user",
            "content": (
                f"Session {session.index + 1}: after the simulated tool wait, "
                "return three terse labels for safe GPU advisor evidence."
            ),
        },
    ]


def build_cache_event(
    *,
    timestamp: str,
    event_type: str,
    request_id: str,
    workflow_family: str,
    session_id: str,
    worker_id: str,
    gpu_pool: str,
    engine: str,
    model: str,
    prefix_hash: str,
    hit: bool,
    miss: bool | None = None,
    reason: str,
) -> dict[str, Any]:
    return {
        "timestamp": timestamp,
        "event_type": event_type,
        "workflow_id": workflow_family,
        "session_id": session_id,
        "request_id": request_id,
        "worker_id": worker_id,
        "gpu_pool": gpu_pool,
        "engine": engine,
        "model_id": model,
        "artifact_type": "kv_prefix_prewarm_observation",
        "artifact_id": f"{worker_id}:{prefix_hash}",
        "prefix_hash": prefix_hash,
        "residency": "gpu",
        "hit": hit,
        "miss": not hit if miss is None else miss,
        "reason": reason,
        "cache_signal_basis": "same_sanitized_prefix_prewarmed_before_real_call",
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


def summarize_variant(
    *,
    variant: str,
    sessions: int,
    real_rows: list[dict[str, Any]],
    prewarm_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    real_ttft = [float(row["ttft_ms"]) for row in real_rows if row.get("ttft_ms") is not None]
    real_latency = [
        float(row["latency_ms"]) for row in real_rows if row.get("latency_ms") is not None
    ]
    prewarm_latency = [
        float(row["latency_ms"]) for row in prewarm_rows if row.get("latency_ms") is not None
    ]
    output_tokens = sum(int(row.get("output_tokens") or 0) for row in real_rows)
    all_rows = real_rows + prewarm_rows
    start_times = [str(row["start_time"]) for row in all_rows if row.get("start_time")]
    end_times = [str(row["end_time"]) for row in all_rows if row.get("end_time")]
    duration_sec = None
    if start_times and end_times:
        from datetime import datetime

        start = datetime.fromisoformat(min(start_times).replace("Z", "+00:00"))
        end = datetime.fromisoformat(max(end_times).replace("Z", "+00:00"))
        duration_sec = max(0.0, (end - start).total_seconds())
    return {
        "variant": variant,
        "session_count": sessions,
        "real_call_count": len(real_rows),
        "prewarm_call_count": len(prewarm_rows),
        "real_prefix_hit_ratio": (
            sum(1 for row in real_rows if row["repeated_prefix_observed"]) / len(real_rows)
            if real_rows
            else None
        ),
        "real_ttft_p50_ms": percentile(real_ttft, 0.50),
        "real_ttft_p95_ms": percentile(real_ttft, 0.95),
        "real_latency_p50_ms": percentile(real_latency, 0.50),
        "real_latency_p95_ms": percentile(real_latency, 0.95),
        "prewarm_latency_p50_ms": percentile(prewarm_latency, 0.50),
        "prewarm_latency_p95_ms": percentile(prewarm_latency, 0.95),
        "real_output_tokens": output_tokens,
        "duration_sec": duration_sec,
        "real_output_tokens_per_sec": (
            output_tokens / duration_sec if duration_sec and duration_sec > 0 else None
        ),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare cold first calls against tiny tool-wait prefix prewarms "
            "on an OpenAI-compatible endpoint."
        )
    )
    parser.add_argument("--engine", default="vllm")
    parser.add_argument("--base-url", default=DEFAULT_VLLM_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_VLLM_MODEL)
    parser.add_argument("--variant", choices=SUPPORTED_VARIANTS, default="baseline")
    parser.add_argument("--sessions", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--prewarm-max-tokens", type=int, default=4)
    parser.add_argument("--timeout-sec", type=float, default=180.0)
    parser.add_argument("--static-context-repetitions", type=int, default=48)
    parser.add_argument("--tool-wait-sec", type=float, default=0.25)
    parser.add_argument("--gpu-pool", default="prefix-prewarm-probe-pool")
    parser.add_argument("--worker-id", default="prewarm-worker-00")
    parser.add_argument("--developer-role", choices=("system", "developer"), default="system")
    parser.add_argument("--api-key-env", default="")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--capture-nvidia-smi", action="store_true")
    return parser.parse_args(argv)


def run_probe(args: argparse.Namespace) -> Path:
    if args.sessions <= 0:
        raise ValueError("--sessions must be positive")
    if args.static_context_repetitions < 0:
        raise ValueError("--static-context-repetitions must be 0 or greater")

    packet_timestamp = run_timestamp()
    out_dir = (
        args.out_dir
        or Path("runs") / f"prefix_prewarm_probe_{args.variant}_{packet_timestamp}"
    )
    out_dir.mkdir(parents=True, exist_ok=False)
    workflow_family = f"prefix-prewarm-{args.variant}-probe"
    run_id = "prewarm-" + stable_hash(args.variant, packet_timestamp, length=12)
    static_context = build_static_context(args.static_context_repetitions)
    static_context_tokens_estimated = prompt_token_estimate(
        [{"role": args.developer_role, "content": static_context}]
    )
    sessions = build_sessions(
        run_id=run_id,
        session_count=args.sessions,
        workflow_family=workflow_family,
        static_context=static_context,
    )
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    nvidia_capture = NvidiaSmiCapture(out_dir / "nvidia_smi.csv")
    capture_started = nvidia_capture.start() if args.capture_nvidia_smi else False

    agent_rows: list[dict[str, Any]] = []
    request_rows: list[dict[str, Any]] = []
    cache_rows: list[dict[str, Any]] = []
    real_summary_rows: list[dict[str, Any]] = []
    prewarm_summary_rows: list[dict[str, Any]] = []

    try:
        for index, session in enumerate(sessions, start=1):
            wait_start = utc_now_iso()
            wait_start_perf = time.perf_counter()
            prewarmed = False
            if args.variant == "prewarm":
                prewarm_request_id = f"prewarm-{index:04d}"
                messages = build_prewarm_messages(
                    session=session,
                    static_context=static_context,
                    developer_role=args.developer_role,
                )
                payload = build_chat_payload(
                    model=args.model,
                    messages=messages,
                    max_tokens=args.prewarm_max_tokens,
                    include_stream_usage=True,
                )
                prompt_estimate = prompt_token_estimate(messages)
                payload_metadata = {
                    "request_kind": "prefix-prewarm",
                    "message_count": len(messages),
                    "message_roles": [message["role"] for message in messages],
                    "temperature": DEFAULT_TEMPERATURE,
                    "max_tokens": args.prewarm_max_tokens,
                    "static_context_position": "stable-prefix",
                    "static_context_tokens_estimated": static_context_tokens_estimated,
                    "cacheable_prefix_tokens_estimated": prompt_estimate,
                    "stored_prompt_text": False,
                }
                prewarm_result = _stream_with_usage_fallback(
                    base_url=args.base_url,
                    api_key=api_key,
                    payload=payload,
                    payload_metadata=payload_metadata,
                    timeout_sec=args.timeout_sec,
                    request_id=prewarm_request_id,
                    step_id=f"session-{session.index + 1:02d}-prewarm",
                    prompt_tokens_fallback=prompt_estimate,
                    repeated_prefix_observed=False,
                )
                request_rows.append(
                    build_engine_request_row(
                        prewarm_result,
                        engine=args.engine,
                        model=args.model,
                        gpu_pool=args.gpu_pool,
                        worker_id=args.worker_id,
                        workflow_family=workflow_family,
                        prefix_hash=session.prefix_hash,
                        payload_metadata=payload_metadata,
                    )
                )
                prewarm_summary_rows.append(_summary_row(prewarm_result))
                cache_rows.append(
                    build_cache_event(
                        timestamp=prewarm_result.end_time,
                        event_type="ArtifactStored",
                        request_id=prewarm_request_id,
                        workflow_family=workflow_family,
                        session_id=session.session_id,
                        worker_id=args.worker_id,
                        gpu_pool=args.gpu_pool,
                        engine=args.engine,
                        model=args.model,
                        prefix_hash=session.prefix_hash,
                        hit=False,
                        miss=False,
                        reason="tool_wait_prefix_prewarm_stored",
                    )
                )
                prewarmed = True
            elapsed_wait_work_sec = time.perf_counter() - wait_start_perf
            time.sleep(max(0.0, args.tool_wait_sec - elapsed_wait_work_sec))
            wait_end = utc_now_iso()
            agent_rows.append(
                build_tool_wait_row(
                    workflow_id=session.workflow_id,
                    session_id=session.session_id,
                    workflow_family=workflow_family,
                    step_id=f"session-{session.index + 1:02d}-tool-wait",
                    tool_name=(
                        "simulated-tool-wait-with-prefix-prewarm"
                        if prewarmed
                        else "simulated-tool-wait"
                    ),
                    start_time=wait_start,
                    end_time=wait_end,
                )
            )

            request_id = f"req-{index:04d}"
            real_messages = build_real_messages(
                session=session,
                static_context=static_context,
                developer_role=args.developer_role,
            )
            real_prompt_estimate = prompt_token_estimate(real_messages)
            real_payload = build_chat_payload(
                model=args.model,
                messages=real_messages,
                max_tokens=args.max_tokens,
                include_stream_usage=True,
            )
            real_payload_metadata = {
                "request_kind": "post-tool-real-call",
                "message_count": len(real_messages),
                "message_roles": [message["role"] for message in real_messages],
                "temperature": DEFAULT_TEMPERATURE,
                "max_tokens": args.max_tokens,
                "variant": args.variant,
                "static_context_position": "stable-prefix",
                "static_context_tokens_estimated": static_context_tokens_estimated,
                "cacheable_prefix_tokens_estimated": real_prompt_estimate,
                "stored_prompt_text": False,
            }
            result = _stream_with_usage_fallback(
                base_url=args.base_url,
                api_key=api_key,
                payload=real_payload,
                payload_metadata=real_payload_metadata,
                timeout_sec=args.timeout_sec,
                request_id=request_id,
                step_id=f"session-{session.index + 1:02d}-post-tool",
                prompt_tokens_fallback=real_prompt_estimate,
                repeated_prefix_observed=prewarmed,
            )
            agent_rows.append(
                build_agent_trace_row(
                    result,
                    workflow_id=session.workflow_id,
                    session_id=session.session_id,
                    workflow_family=workflow_family,
                    engine=args.engine,
                    model=args.model,
                    gpu_pool=args.gpu_pool,
                    prefix_hash=session.prefix_hash,
                    static_context_position="stable-prefix",
                    static_context_tokens_estimated=static_context_tokens_estimated,
                    cacheable_prefix_tokens_estimated=real_prompt_estimate,
                )
            )
            request_rows.append(
                build_engine_request_row(
                    result,
                    engine=args.engine,
                    model=args.model,
                    gpu_pool=args.gpu_pool,
                    worker_id=args.worker_id,
                    workflow_family=workflow_family,
                    prefix_hash=session.prefix_hash,
                    payload_metadata=real_payload_metadata,
                )
            )
            cache_rows.append(
                build_cache_event(
                    timestamp=result.end_time,
                    event_type="ArtifactMatched" if prewarmed else "CacheMiss",
                    request_id=request_id,
                    workflow_family=workflow_family,
                    session_id=session.session_id,
                    worker_id=args.worker_id,
                    gpu_pool=args.gpu_pool,
                    engine=args.engine,
                    model=args.model,
                    prefix_hash=session.prefix_hash,
                    hit=prewarmed,
                    reason=(
                        "post_tool_call_reused_prewarmed_prefix"
                        if prewarmed
                        else "post_tool_call_without_prewarm"
                    ),
                )
            )
            real_summary_rows.append(_summary_row(result))
            print(
                f"{request_id} session-{session.index + 1:02d}: "
                f"prewarmed={int(prewarmed)} latency={result.latency_ms:.1f}ms "
                f"ttft={result.ttft_ms if result.ttft_ms is not None else 'n/a'}"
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
            "schema": "locality-prefix-prewarm-probe-v1",
            "variant": args.variant,
            "engine": args.engine,
            "base_url": args.base_url,
            "model": args.model,
            "sessions": args.sessions,
            "static_context_repetitions": args.static_context_repetitions,
            "static_context_tokens_estimated": static_context_tokens_estimated,
            "tool_wait_sec": args.tool_wait_sec,
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "cache_signal_basis": "same_sanitized_prefix_prewarmed_before_real_call",
        },
    )
    summary = summarize_variant(
        variant=args.variant,
        sessions=args.sessions,
        real_rows=real_summary_rows,
        prewarm_rows=prewarm_summary_rows,
    )
    (out_dir / "prefix_prewarm_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    packet_name = out_dir.name
    print(f"Wrote agent trace: {out_dir / 'agent_trace.jsonl'}")
    print(f"Wrote cache prewarm events: {out_dir / 'cache_events.jsonl'}")
    print(f"Wrote request dump: {engine_path}")
    print(f"Wrote summary: {out_dir / 'prefix_prewarm_summary.json'}")
    print("Validate with:")
    print(
        ".venv\\Scripts\\locality.exe advisor import-check "
        f"--source {out_dir} --strict-readiness --out reports/{packet_name}_import"
    )
    return out_dir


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


def _summary_row(result: Any) -> dict[str, Any]:
    return {
        "request_id": result.request_id,
        "step_id": result.step_id,
        "repeated_prefix_observed": result.repeated_prefix_observed,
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
