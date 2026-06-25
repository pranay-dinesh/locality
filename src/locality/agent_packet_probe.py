from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable


DEFAULT_VLLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_OLLAMA_MODEL = "qwen2.5-coder:1.5b"
DEFAULT_VLLM_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_SGLANG_BASE_URL = "http://127.0.0.1:30000/v1"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_TEMPERATURE = 0.0
SUPPORTED_ENGINES = ("vllm", "sglang", "ollama", "openai-compatible")
SUPPORTED_SCENARIOS = ("smoke", "coding-agent")
SUPPORTED_STATIC_CONTEXT_POSITIONS = ("stable-prefix", "dynamic-before-static")

SYSTEM_CONTEXT = (
    "You are running a local Locality packet probe. Keep answers short, generic, "
    "and free of secrets or customer data."
)
DEVELOPER_CONTEXT = (
    "Developer context: behave like a coding/research agent collecting sanitized "
    "readiness evidence. Do not include raw tool outputs."
)
REPEATED_SESSION_CONTEXT = (
    "Repeated sanitized session brief: workflow family agent packet probe; safe "
    "metadata only; no raw code, no customer data, no tool outputs."
)
LONG_STATIC_CONTEXT_BLOCK = (
    "Sanitized repeated agent workspace context block: repository map, issue notes, "
    "readiness criteria, synthetic file labels, generic latency observations, and "
    "safe prior-step summaries. This block intentionally contains no secrets, raw "
    "code, customer data, credentials, logs, or tool outputs."
)
DYNAMIC_STEP_CONTEXT_TEMPLATE = (
    "Sanitized per-step dynamic context: step {step_id}; request-specific "
    "routing labels only; no raw tool output, code, secrets, or customer data."
)


@dataclass(frozen=True)
class WorkflowStep:
    step_id: str
    user_message: str
    wait_after_label: str | None = None


@dataclass(frozen=True)
class StreamMetrics:
    latency_ms: float
    ttft_ms: float | None
    tpot_ms: float | None


@dataclass(frozen=True)
class CallResult:
    request_id: str
    response_id: str | None
    step_id: str
    start_time: str
    end_time: str
    latency_ms: float
    ttft_ms: float | None
    tpot_ms: float | None
    prompt_tokens: int | None
    output_tokens: int | None
    prompt_tokens_estimated: bool
    output_tokens_estimated: bool
    output_chars: int
    stream_chunk_count: int
    finish_reason: str | None
    repeated_prefix_observed: bool


SMOKE_WORKFLOW_STEPS = (
    WorkflowStep(
        step_id="scope",
        user_message="Return two short checks for a sanitized agent-serving packet.",
    ),
    WorkflowStep(
        step_id="redaction",
        user_message="Name three metadata fields that are safe to keep after redaction.",
        wait_after_label="simulated-code-search-wait",
    ),
    WorkflowStep(
        step_id="cache-locality",
        user_message="List two repeated-prefix locality risks as terse labels.",
    ),
    WorkflowStep(
        step_id="telemetry",
        user_message="Choose pass, warn, or missing for agent trace, serving, telemetry.",
        wait_after_label="simulated-telemetry-poll-wait",
    ),
    WorkflowStep(
        step_id="operator-question",
        user_message="Draft one neutral design-partner validation question.",
    ),
    WorkflowStep(
        step_id="readiness",
        user_message="Summarize packet readiness in one sentence.",
    ),
)

CODING_AGENT_STEP_TEMPLATES = (
    WorkflowStep(
        step_id="plan",
        user_message=(
            "Iteration {index}/{total}: return four terse bullets for a sanitized "
            "repo-analysis plan."
        ),
    ),
    WorkflowStep(
        step_id="search",
        user_message=(
            "Iteration {index}/{total}: name five generic search targets for a "
            "coding-agent validation pass."
        ),
    ),
    WorkflowStep(
        step_id="triage",
        user_message=(
            "Iteration {index}/{total}: rank three generic packet-readiness risks."
        ),
    ),
    WorkflowStep(
        step_id="tool-wait",
        user_message=(
            "Iteration {index}/{total}: summarize what to inspect after a simulated "
            "tool wait, without raw tool output."
        ),
        wait_after_label="simulated-tool-wait",
    ),
    WorkflowStep(
        step_id="edit-plan",
        user_message=(
            "Iteration {index}/{total}: draft five short labels for safe follow-up "
            "changes."
        ),
    ),
    WorkflowStep(
        step_id="verify",
        user_message=(
            "Iteration {index}/{total}: list four generic verification signals for "
            "a local-first routing lab."
        ),
    ),
    WorkflowStep(
        step_id="latency",
        user_message=(
            "Iteration {index}/{total}: explain TTFT and TPOT in two compact "
            "sentences."
        ),
    ),
    WorkflowStep(
        step_id="handoff",
        user_message=(
            "Iteration {index}/{total}: write one neutral operator handoff note."
        ),
        wait_after_label="simulated-human-review-wait",
    ),
)


class ProbeHttpError(RuntimeError):
    def __init__(self, status_code: int, body: str) -> None:
        super().__init__(f"HTTP {status_code}: {body[:500]}")
        self.status_code = status_code
        self.body = body


class NvidiaSmiCapture:
    def __init__(self, out_path: Path) -> None:
        self.out_path = out_path
        self._handle: Any | None = None
        self._process: subprocess.Popen[bytes] | None = None

    def start(self) -> bool:
        if shutil.which("nvidia-smi") is None:
            print("Warning: nvidia-smi was not found; continuing without GPU CSV capture.")
            return False
        self._handle = self.out_path.open("wb")
        try:
            self._process = subprocess.Popen(
                [
                    "nvidia-smi",
                    "--query-gpu=timestamp,uuid,name,temperature.gpu,power.draw,"
                    "utilization.gpu,memory.used,memory.total",
                    "--format=csv",
                    "-l",
                    "1",
                ],
                stdout=self._handle,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            self._handle.close()
            self._handle = None
            print(f"Warning: could not start nvidia-smi capture: {exc}")
            return False
        return True

    def stop(self) -> None:
        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        self._process = None
        if self._handle is not None:
            self._handle.close()
            self._handle = None


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def run_timestamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def stable_hash(*parts: str, length: int = 16) -> str:
    import hashlib

    joined = "\x1f".join(parts).encode("utf-8")
    return hashlib.sha256(joined).hexdigest()[:length]


def approximate_token_count(text: str) -> int:
    if not text:
        return 0
    tokens = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
    return max(1, len(tokens))


def compute_stream_metrics(
    *,
    start_perf: float,
    end_perf: float,
    first_token_perf: float | None,
    output_tokens: int | None,
) -> StreamMetrics:
    latency_ms = max(0.0, (end_perf - start_perf) * 1000.0)
    ttft_ms = None
    tpot_ms = None
    if first_token_perf is not None:
        ttft_ms = max(0.0, (first_token_perf - start_perf) * 1000.0)
        if output_tokens is not None and output_tokens > 1:
            tpot_ms = max(0.0, (end_perf - first_token_perf) * 1000.0) / float(
                output_tokens - 1
            )
    return StreamMetrics(
        latency_ms=round(latency_ms, 3),
        ttft_ms=round(ttft_ms, 3) if ttft_ms is not None else None,
        tpot_ms=round(tpot_ms, 3) if tpot_ms is not None else None,
    )


def default_call_count(scenario: str) -> int:
    return 24 if scenario == "coding-agent" else len(SMOKE_WORKFLOW_STEPS)


def default_wait_every(scenario: str) -> int:
    return 4 if scenario == "coding-agent" else 0


def build_workflow_steps(
    *,
    scenario: str,
    calls: int,
    wait_every: int,
) -> list[WorkflowStep]:
    if calls < 1:
        raise ValueError("--calls must be at least 1")
    if wait_every < 0:
        raise ValueError("--wait-every must be 0 or greater")
    templates = (
        CODING_AGENT_STEP_TEMPLATES if scenario == "coding-agent" else SMOKE_WORKFLOW_STEPS
    )
    steps: list[WorkflowStep] = []
    for index in range(1, calls + 1):
        template = templates[(index - 1) % len(templates)]
        needs_unique_suffix = calls > len(templates)
        step_id = (
            f"{template.step_id}-{index:02d}" if needs_unique_suffix else template.step_id
        )
        wait_after_label = template.wait_after_label
        if wait_every > 0 and index % wait_every == 0 and wait_after_label is None:
            wait_after_label = "simulated-tool-wait"
        steps.append(
            WorkflowStep(
                step_id=step_id,
                user_message=template.user_message.format(index=index, total=calls),
                wait_after_label=wait_after_label,
            )
        )
    return steps


def build_messages(
    step: WorkflowStep,
    *,
    developer_role: str,
    repeat_prefix_heavy: bool,
    static_context_repetitions: int = 0,
    static_context_position: str = "stable-prefix",
) -> list[dict[str, str]]:
    if static_context_position not in SUPPORTED_STATIC_CONTEXT_POSITIONS:
        raise ValueError(
            "--static-context-position must be one of: "
            + ", ".join(SUPPORTED_STATIC_CONTEXT_POSITIONS)
        )
    messages = [
        {"role": "system", "content": SYSTEM_CONTEXT},
        {"role": developer_role, "content": DEVELOPER_CONTEXT},
    ]
    if repeat_prefix_heavy:
        messages.append({"role": developer_role, "content": REPEATED_SESSION_CONTEXT})
    dynamic_context = DYNAMIC_STEP_CONTEXT_TEMPLATE.format(step_id=step.step_id)
    static_context = (
        build_static_context(static_context_repetitions)
        if static_context_repetitions > 0
        else None
    )
    if static_context_repetitions > 0:
        if static_context_position == "dynamic-before-static":
            messages.append({"role": developer_role, "content": dynamic_context})
            messages.append({"role": developer_role, "content": static_context or ""})
        else:
            messages.append({"role": developer_role, "content": static_context or ""})
            messages.append({"role": developer_role, "content": dynamic_context})
    messages.append({"role": "user", "content": step.user_message})
    return messages


def build_static_context(repetitions: int) -> str:
    if repetitions < 0:
        raise ValueError("--static-context-repetitions must be 0 or greater")
    return "\n".join(
        f"{index:03d}. {LONG_STATIC_CONTEXT_BLOCK}" for index in range(1, repetitions + 1)
    )


def prompt_token_estimate(messages: list[dict[str, str]]) -> int:
    return sum(approximate_token_count(message["content"]) for message in messages)


def build_chat_payload(
    *,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    include_stream_usage: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": DEFAULT_TEMPERATURE,
        "max_tokens": max_tokens,
        "stream": True,
    }
    if include_stream_usage:
        payload["stream_options"] = {"include_usage": True}
    return payload


def _extract_usage_tokens(usage: dict[str, Any] | None) -> tuple[int | None, int | None]:
    if not isinstance(usage, dict):
        return None, None
    prompt_tokens = _optional_int(
        usage.get("prompt_tokens")
        or usage.get("input_tokens")
        or usage.get("num_prompt_tokens")
    )
    output_tokens = _optional_int(
        usage.get("completion_tokens")
        or usage.get("output_tokens")
        or usage.get("num_generated_tokens")
    )
    return prompt_tokens, output_tokens


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(float(value))
        except ValueError:
            return None
    return None


def _extract_delta_text(choice: dict[str, Any]) -> str:
    delta = choice.get("delta")
    if isinstance(delta, dict):
        for key in ("content", "reasoning_content"):
            value = delta.get(key)
            if isinstance(value, str):
                return value
    text = choice.get("text")
    return text if isinstance(text, str) else ""


def _chat_completions_url(base_url: str) -> str:
    return f"{base_url.rstrip('/')}/chat/completions"


def stream_chat_completion(
    *,
    base_url: str,
    api_key: str | None,
    payload: dict[str, Any],
    timeout_sec: float,
    request_id: str,
    step_id: str,
    prompt_tokens_fallback: int,
    repeated_prefix_observed: bool,
) -> CallResult:
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Accept": "text/event-stream",
        "Content-Type": "application/json",
        "User-Agent": "locality-agent-packet-probe/1",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        _chat_completions_url(base_url),
        data=body,
        headers=headers,
        method="POST",
    )

    start_time = utc_now_iso()
    start_perf = time.perf_counter()
    first_token_perf: float | None = None
    response_id: str | None = None
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    output_chars = 0
    stream_chunk_count = 0
    finish_reason: str | None = None

    try:
        with urllib.request.urlopen(request, timeout=timeout_sec) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":") or not line.startswith("data:"):
                    continue
                data = line.removeprefix("data:").strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if response_id is None and isinstance(chunk.get("id"), str):
                    response_id = chunk["id"]
                usage_prompt, usage_output = _extract_usage_tokens(chunk.get("usage"))
                if usage_prompt is not None:
                    prompt_tokens = usage_prompt
                if usage_output is not None:
                    output_tokens = usage_output
                choices = chunk.get("choices")
                if not isinstance(choices, list):
                    continue
                for choice in choices:
                    if not isinstance(choice, dict):
                        continue
                    reason = choice.get("finish_reason")
                    if isinstance(reason, str):
                        finish_reason = reason
                    text_delta = _extract_delta_text(choice)
                    if not text_delta:
                        continue
                    if first_token_perf is None:
                        first_token_perf = time.perf_counter()
                    stream_chunk_count += 1
                    output_chars += len(text_delta)
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise ProbeHttpError(exc.code, error_body) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach {base_url}: {exc}") from exc

    end_perf = time.perf_counter()
    end_time = utc_now_iso()
    if output_tokens is None and output_chars > 0:
        output_tokens = max(1, round(output_chars / 4))
        output_tokens_estimated = True
    else:
        output_tokens_estimated = False
    if prompt_tokens is None:
        prompt_tokens = prompt_tokens_fallback
        prompt_tokens_estimated = True
    else:
        prompt_tokens_estimated = False
    metrics = compute_stream_metrics(
        start_perf=start_perf,
        end_perf=end_perf,
        first_token_perf=first_token_perf,
        output_tokens=output_tokens,
    )
    return CallResult(
        request_id=request_id,
        response_id=response_id,
        step_id=step_id,
        start_time=start_time,
        end_time=end_time,
        latency_ms=metrics.latency_ms,
        ttft_ms=metrics.ttft_ms,
        tpot_ms=metrics.tpot_ms,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        prompt_tokens_estimated=prompt_tokens_estimated,
        output_tokens_estimated=output_tokens_estimated,
        output_chars=output_chars,
        stream_chunk_count=stream_chunk_count,
        finish_reason=finish_reason,
        repeated_prefix_observed=repeated_prefix_observed,
    )


def build_agent_trace_row(
    result: CallResult,
    *,
    workflow_id: str,
    session_id: str,
    workflow_family: str,
    engine: str,
    model: str,
    gpu_pool: str,
    prefix_hash: str,
    static_context_position: str = "stable-prefix",
    static_context_tokens_estimated: int | None = None,
    cacheable_prefix_tokens_estimated: int | None = None,
) -> dict[str, Any]:
    cache_hits = 1 if result.repeated_prefix_observed else 0
    cache_misses = 0 if result.repeated_prefix_observed else 1
    return {
        "workflow_id": workflow_id,
        "session_id": session_id,
        "step_id": result.step_id,
        "span_kind": "llm",
        "workflow_family": workflow_family,
        "agent_name": "local-agent-packet-probe",
        "engine": engine,
        "model": model,
        "gpu_pool": gpu_pool,
        "request_id": result.request_id,
        "start_time": result.start_time,
        "end_time": result.end_time,
        "latency_ms": result.latency_ms,
        "prompt_tokens": result.prompt_tokens,
        "output_tokens": result.output_tokens,
        "prompt_tokens_estimated": result.prompt_tokens_estimated,
        "output_tokens_estimated": result.output_tokens_estimated,
        "prefix_hash": prefix_hash,
        "static_context_position": static_context_position,
        "static_context_tokens_estimated": static_context_tokens_estimated,
        "cacheable_prefix_tokens_estimated": cacheable_prefix_tokens_estimated,
        "prefix_cache_hits": cache_hits,
        "prefix_cache_misses": cache_misses,
        "prefill_ms": result.ttft_ms,
        "decode_ms": _decode_ms(result),
        "success": result.finish_reason not in {"error", "content_filter"},
        "stored_prompt_text": False,
        "stored_completion_text": False,
        "cache_signal_basis": "repeated_static_context_observed",
    }


def build_tool_wait_row(
    *,
    workflow_id: str,
    session_id: str,
    workflow_family: str,
    step_id: str,
    tool_name: str,
    start_time: str,
    end_time: str,
) -> dict[str, Any]:
    return {
        "workflow_id": workflow_id,
        "session_id": session_id,
        "step_id": step_id,
        "span_kind": "tool",
        "workflow_family": workflow_family,
        "agent_name": "local-agent-packet-probe",
        "tool_name": tool_name,
        "start_time": start_time,
        "end_time": end_time,
        "stored_tool_output": False,
    }


def build_engine_request_row(
    result: CallResult,
    *,
    engine: str,
    model: str,
    gpu_pool: str,
    worker_id: str,
    workflow_family: str,
    prefix_hash: str,
    payload_metadata: dict[str, Any],
) -> dict[str, Any]:
    base_row: dict[str, Any] = {
        "id": result.request_id,
        "request_id": result.request_id,
        "response_id": result.response_id,
        "workload_label": workflow_family,
        "gpu_pool": gpu_pool,
        "prefix_hash": prefix_hash,
        "latency_ms": result.latency_ms,
        "prompt_tokens_estimated": result.prompt_tokens_estimated,
        "output_tokens_estimated": result.output_tokens_estimated,
        "output_chars": result.output_chars,
        "stream_chunk_count": result.stream_chunk_count,
        "finish_reason": result.finish_reason,
        "repeated_prefix_observed": result.repeated_prefix_observed,
        "cache_signal_basis": "repeated_static_context_observed",
        "stored_prompt_text": False,
        "stored_completion_text": False,
        "payload_metadata": payload_metadata,
    }
    if engine == "vllm":
        base_row.update(
            {
                "backend": "vllm",
                "engine": "vllm",
                "model_name": model,
                "worker_id": worker_id,
                "arrival_time": result.start_time,
                "finished_time": result.end_time,
                "time_to_first_token_ms": result.ttft_ms,
                "inter_token_latency_ms": result.tpot_ms,
                "num_prompt_tokens": result.prompt_tokens,
                "num_generated_tokens": result.output_tokens,
                "prefix_cache_hit": result.repeated_prefix_observed,
                "prefix_cache_miss": not result.repeated_prefix_observed,
            }
        )
    elif engine == "sglang":
        base_row.update(
            {
                "server": "sglang",
                "engine": "sglang",
                "model_id": model,
                "instance_id": worker_id,
                "started_at": result.start_time,
                "completed_at": result.end_time,
                "first_token_latency_ms": result.ttft_ms,
                "time_per_output_token_ms": result.tpot_ms,
                "input_tokens": result.prompt_tokens,
                "completion_tokens": result.output_tokens,
                "cache_hit": result.repeated_prefix_observed,
                "cache_miss": not result.repeated_prefix_observed,
            }
        )
    else:
        base_row.update(
            {
                "server": engine,
                "engine": engine,
                "model_id": model,
                "instance_id": worker_id,
                "start_time": result.start_time,
                "end_time": result.end_time,
                "ttft_ms": result.ttft_ms,
                "tpot_ms": result.tpot_ms,
                "prompt_tokens": result.prompt_tokens,
                "output_tokens": result.output_tokens,
                "prefix_cache_hit": result.repeated_prefix_observed,
                "prefix_cache_miss": not result.repeated_prefix_observed,
            }
        )
    return base_row


def _decode_ms(result: CallResult) -> float | None:
    if result.ttft_ms is None:
        return None
    return round(max(0.0, result.latency_ms - result.ttft_ms), 3)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")


def write_engine_dump(
    out_dir: Path,
    *,
    engine: str,
    request_rows: list[dict[str, Any]],
    metadata: dict[str, Any],
) -> Path:
    if engine == "vllm":
        path = out_dir / "vllm_request_dump.json"
        path.write_text(
            json.dumps({"metadata": metadata, "request_logs": request_rows}, indent=2),
            encoding="utf-8",
        )
        return path
    if engine == "sglang":
        path = out_dir / "sglang_request_dump.jsonl"
    else:
        path = out_dir / "request_dump.jsonl"
    write_jsonl(path, request_rows)
    return path


def build_packet_summary(
    *,
    metadata: dict[str, Any],
    agent_rows: list[dict[str, Any]],
    request_rows: list[dict[str, Any]],
    nvidia_smi_path: Path,
) -> dict[str, Any]:
    llm_rows = [row for row in agent_rows if row.get("span_kind") == "llm"]
    worker_ids = sorted(
        {
            str(worker_id).strip()
            for row in request_rows
            if (worker_id := row.get("worker_id") or row.get("instance_id"))
        }
    )
    return {
        "schema": "locality-agent-packet-summary-v1",
        "engine": metadata.get("engine"),
        "model": metadata.get("model"),
        "scenario": metadata.get("scenario"),
        "workflow_id": metadata.get("workflow_id"),
        "workflow_family": metadata.get("workflow_family"),
        "llm_call_count": len(llm_rows),
        "tool_wait_count": sum(1 for row in agent_rows if row.get("span_kind") == "tool"),
        "worker_count": len(worker_ids),
        "worker_ids": worker_ids,
        "routing_signal": "multi-worker" if len(worker_ids) > 1 else "single-worker",
        "timing": {
            "latency_p50_ms": percentile(_numeric_values(llm_rows, "latency_ms"), 0.50),
            "latency_p95_ms": percentile(_numeric_values(llm_rows, "latency_ms"), 0.95),
            "prefill_p50_ms": percentile(_numeric_values(llm_rows, "prefill_ms"), 0.50),
            "prefill_p95_ms": percentile(_numeric_values(llm_rows, "prefill_ms"), 0.95),
            "decode_p50_ms": percentile(_numeric_values(llm_rows, "decode_ms"), 0.50),
            "decode_p95_ms": percentile(_numeric_values(llm_rows, "decode_ms"), 0.95),
        },
        "tokens": {
            "prompt_tokens": _int_total(llm_rows, "prompt_tokens"),
            "output_tokens": _int_total(llm_rows, "output_tokens"),
            "cacheable_prefix_tokens_estimated": _int_total(
                llm_rows,
                "cacheable_prefix_tokens_estimated",
            ),
        },
        "cache_signal": {
            "basis": metadata.get("cache_signal_basis"),
            "repeated_prefix_observed_count": sum(
                1 for row in llm_rows if row.get("prefix_cache_hits")
            ),
        },
        "telemetry": {
            "nvidia_smi_csv_written": nvidia_smi_path.exists(),
        },
        "privacy": {
            "stored_prompt_text": metadata.get("stored_prompt_text") is True,
            "stored_completion_text": metadata.get("stored_completion_text") is True,
            "stored_tool_outputs": metadata.get("stored_tool_outputs") is True,
        },
    }


def _numeric_values(rows: Iterable[dict[str, Any]], key: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = row.get(key)
        if isinstance(value, int | float):
            values.append(float(value))
    return values


def _int_total(rows: Iterable[dict[str, Any]], key: str) -> int:
    total = 0
    for row in rows:
        value = row.get(key)
        if isinstance(value, int):
            total += value
    return total


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * fraction, 3)


def powershell_quote(value: Path | str) -> str:
    text = str(value)
    if not text or re.search(r"\s|'", text):
        return "'" + text.replace("'", "''") + "'"
    return text


def locality_executable() -> str:
    return r".venv\Scripts\locality.exe" if os.name == "nt" else ".venv/bin/locality"


def trace_check_command(out_dir: Path) -> str:
    packet_name = out_dir.name
    report_dir = Path("reports") / f"{packet_name}_trace_check"
    return (
        f"{locality_executable()} trace-check "
        f"--trace {powershell_quote(out_dir)} "
        f"--out {powershell_quote(report_dir)}"
    )


def policy_pack_command(out_dir: Path) -> str:
    packet_name = out_dir.name
    report_dir = Path("reports") / f"{packet_name}_policy_pack"
    return (
        f"{locality_executable()} policy-pack "
        f"--trace {powershell_quote(out_dir)} "
        f"--out {powershell_quote(report_dir)}"
    )


def policy_pack_check_command(out_dir: Path) -> str:
    packet_name = out_dir.name
    pack_dir = Path("reports") / f"{packet_name}_policy_pack"
    return f"{locality_executable()} policy-pack-check --pack {powershell_quote(pack_dir)}"


def policy_pack_archive_command(out_dir: Path) -> str:
    packet_name = out_dir.name
    pack_dir = Path("reports") / f"{packet_name}_policy_pack"
    archive_path = Path("reports") / f"{packet_name}_policy_pack.zip"
    return (
        f"{locality_executable()} policy-pack-archive "
        f"--pack {powershell_quote(pack_dir)} "
        f"--out {powershell_quote(archive_path)}"
    )


def policy_pack_archive_check_command(out_dir: Path) -> str:
    packet_name = out_dir.name
    archive_path = Path("reports") / f"{packet_name}_policy_pack.zip"
    report_dir = Path("reports") / f"{packet_name}_policy_pack_zip_check"
    return (
        f"{locality_executable()} policy-pack-check "
        f"--pack {powershell_quote(archive_path)} "
        f"--out {powershell_quote(report_dir)}"
    )


def next_step_commands(out_dir: Path) -> tuple[tuple[str, str], ...]:
    return (
        ("Trace preflight", trace_check_command(out_dir)),
        ("Policy pack", policy_pack_command(out_dir)),
        ("Policy pack check", policy_pack_check_command(out_dir)),
        ("Policy pack archive", policy_pack_archive_command(out_dir)),
        ("Policy pack archive check", policy_pack_archive_check_command(out_dir)),
    )


def routing_signal_note(request_rows: Iterable[dict[str, Any]]) -> str | None:
    worker_ids = sorted(
        {
            str(worker_id).strip()
            for row in request_rows
            if (worker_id := row.get("worker_id") or row.get("instance_id"))
        }
    )
    if len(worker_ids) > 1:
        return None
    observed = worker_ids[0] if worker_ids else "none"
    return (
        "Routing note: this packet observed one logical worker "
        f"({observed}). trace-check and policy-pack may warn about routing "
        "strength and recommend no-routing-change; that still validates "
        "capture, sanitization, latency, and telemetry. Use two endpoints or "
        "the policy comparison probes for routing evidence."
    )


def default_base_url(engine: str) -> str:
    if engine == "sglang":
        return DEFAULT_SGLANG_BASE_URL
    if engine == "ollama":
        return DEFAULT_OLLAMA_BASE_URL
    return DEFAULT_VLLM_BASE_URL


def default_model(engine: str) -> str:
    return DEFAULT_OLLAMA_MODEL if engine == "ollama" else DEFAULT_VLLM_MODEL


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a small sanitized agent-style packet probe against a local "
            "OpenAI-compatible vLLM/SGLang/Ollama server."
        )
    )
    parser.add_argument("--engine", choices=SUPPORTED_ENGINES, default="vllm")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--scenario",
        choices=SUPPORTED_SCENARIOS,
        default="smoke",
        help="Probe workflow shape. Use coding-agent for a longer local pressure run.",
    )
    parser.add_argument(
        "--calls",
        type=int,
        default=None,
        help="Number of streamed LLM calls. Defaults to 6 for smoke, 24 for coding-agent.",
    )
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--timeout-sec", type=float, default=120.0)
    parser.add_argument("--tool-wait-sec", type=float, default=1.0)
    parser.add_argument(
        "--wait-every",
        type=int,
        default=None,
        help="Insert a simulated tool wait after every N calls. Use 0 to disable.",
    )
    parser.add_argument(
        "--repeat-prefix-heavy",
        action="store_true",
        help="Add an extra repeated sanitized context block to every request.",
    )
    parser.add_argument(
        "--static-context-repetitions",
        type=int,
        default=0,
        help=(
            "Append N repeated sanitized context blocks to every request. Use this "
            "to create long-prefix cache/locality pressure without storing raw prompts."
        ),
    )
    parser.add_argument(
        "--static-context-position",
        choices=SUPPORTED_STATIC_CONTEXT_POSITIONS,
        default="stable-prefix",
        help=(
            "Place long static context before per-step dynamic context "
            "(stable-prefix) or after it (dynamic-before-static)."
        ),
    )
    parser.add_argument("--gpu-pool", default="local-probe-gpu-pool")
    parser.add_argument("--worker-id", default="local-openai-compatible-server")
    parser.add_argument(
        "--developer-role",
        choices=("system", "developer"),
        default="system",
        help=(
            "Use 'system' for broad vLLM/SGLang compatibility, or 'developer' "
            "when the served chat template supports OpenAI developer messages."
        ),
    )
    parser.add_argument(
        "--api-key-env",
        default=None,
        help="Optional environment variable containing a bearer token for the endpoint.",
    )
    parser.add_argument(
        "--capture-nvidia-smi",
        action="store_true",
        help="Capture nvidia-smi CSV samples to nvidia_smi.csv while the probe runs.",
    )
    return parser.parse_args(argv)


def run_probe(args: argparse.Namespace) -> Path:
    engine = args.engine
    base_url = args.base_url or default_base_url(engine)
    model = args.model or default_model(engine)
    call_count = args.calls if args.calls is not None else default_call_count(args.scenario)
    wait_every = args.wait_every if args.wait_every is not None else default_wait_every(args.scenario)
    if args.static_context_repetitions < 0:
        raise ValueError("--static-context-repetitions must be 0 or greater")
    workflow_steps = build_workflow_steps(
        scenario=args.scenario,
        calls=call_count,
        wait_every=wait_every,
    )
    packet_timestamp = run_timestamp()
    out_dir = args.out_dir or Path("runs") / f"agent_packet_probe_{packet_timestamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    prefix_parts = [SYSTEM_CONTEXT, DEVELOPER_CONTEXT]
    if args.repeat_prefix_heavy:
        prefix_parts.append(REPEATED_SESSION_CONTEXT)
    if (
        args.static_context_repetitions > 0
        and args.static_context_position == "stable-prefix"
    ):
        prefix_parts.append(build_static_context(args.static_context_repetitions))
    static_context_tokens_estimated = (
        prompt_token_estimate(
            [
                {
                    "role": args.developer_role,
                    "content": build_static_context(args.static_context_repetitions),
                }
            ]
        )
        if args.static_context_repetitions > 0
        else 0
    )
    cacheable_prefix_tokens_estimated = prompt_token_estimate(
        [{"role": args.developer_role, "content": part} for part in prefix_parts]
    )
    prefix_hash = "prefix-" + stable_hash(*prefix_parts, length=12)
    session_id = "sess-" + stable_hash(engine, model, prefix_hash, length=12)
    workflow_id = "wf-" + stable_hash(session_id, packet_timestamp, length=12)
    workflow_family = "agent-packet-probe" if args.scenario == "smoke" else f"{args.scenario}-probe"
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None

    nvidia_capture = NvidiaSmiCapture(out_dir / "nvidia_smi.csv")
    capture_started = False
    if args.capture_nvidia_smi:
        capture_started = nvidia_capture.start()

    agent_rows: list[dict[str, Any]] = []
    request_rows: list[dict[str, Any]] = []
    include_stream_usage = True
    try:
        for index, step in enumerate(workflow_steps, start=1):
            request_id = f"req-{index:04d}"
            messages = build_messages(
                step,
                developer_role=args.developer_role,
                repeat_prefix_heavy=args.repeat_prefix_heavy,
                static_context_repetitions=args.static_context_repetitions,
                static_context_position=args.static_context_position,
            )
            prompt_estimate = prompt_token_estimate(messages)
            payload = build_chat_payload(
                model=model,
                messages=messages,
                max_tokens=args.max_tokens,
                include_stream_usage=include_stream_usage,
            )
            payload_metadata = {
                "message_count": len(messages),
                "message_roles": [message["role"] for message in messages],
                "temperature": DEFAULT_TEMPERATURE,
                "max_tokens": args.max_tokens,
                "scenario": args.scenario,
                "call_index": index,
                "call_count": len(workflow_steps),
                "repeat_prefix_heavy": args.repeat_prefix_heavy,
                "static_context_repetitions": args.static_context_repetitions,
                "static_context_position": args.static_context_position,
                "static_context_tokens_estimated": static_context_tokens_estimated,
                "cacheable_prefix_tokens_estimated": cacheable_prefix_tokens_estimated,
                "stream": True,
                "stream_usage_requested": include_stream_usage,
                "stored_prompt_text": False,
            }
            repeated_prefix_observed = index > 1
            try:
                result = stream_chat_completion(
                    base_url=base_url,
                    api_key=api_key,
                    payload=payload,
                    timeout_sec=args.timeout_sec,
                    request_id=request_id,
                    step_id=step.step_id,
                    prompt_tokens_fallback=prompt_estimate,
                    repeated_prefix_observed=repeated_prefix_observed,
                )
            except ProbeHttpError as exc:
                unsupported_usage = any(
                    token in exc.body.lower() for token in ("stream_options", "include_usage")
                )
                if include_stream_usage and exc.status_code in {400, 422} and unsupported_usage:
                    print(
                        "Warning: endpoint rejected stream_options usage capture; "
                        "retrying without response usage."
                    )
                    include_stream_usage = False
                    payload = build_chat_payload(
                        model=model,
                        messages=messages,
                        max_tokens=args.max_tokens,
                        include_stream_usage=False,
                    )
                    payload_metadata["stream_usage_requested"] = False
                    result = stream_chat_completion(
                        base_url=base_url,
                        api_key=api_key,
                        payload=payload,
                        timeout_sec=args.timeout_sec,
                        request_id=request_id,
                        step_id=step.step_id,
                        prompt_tokens_fallback=prompt_estimate,
                        repeated_prefix_observed=repeated_prefix_observed,
                    )
                else:
                    raise

            agent_rows.append(
                build_agent_trace_row(
                    result,
                    workflow_id=workflow_id,
                    session_id=session_id,
                    workflow_family=workflow_family,
                    engine=engine,
                    model=model,
                    gpu_pool=args.gpu_pool,
                    prefix_hash=prefix_hash,
                    static_context_position=args.static_context_position,
                    static_context_tokens_estimated=static_context_tokens_estimated,
                    cacheable_prefix_tokens_estimated=cacheable_prefix_tokens_estimated,
                )
            )
            request_rows.append(
                build_engine_request_row(
                    result,
                    engine=engine,
                    model=model,
                    gpu_pool=args.gpu_pool,
                    worker_id=args.worker_id,
                    workflow_family=workflow_family,
                    prefix_hash=prefix_hash,
                    payload_metadata=payload_metadata,
                )
            )
            print(
                f"{request_id} {step.step_id}: latency={result.latency_ms:.1f}ms "
                f"ttft={_display_ms(result.ttft_ms)} tpot={_display_ms(result.tpot_ms)}"
            )
            if step.wait_after_label is not None:
                wait_start = utc_now_iso()
                time.sleep(max(0.0, float(args.tool_wait_sec)))
                wait_end = utc_now_iso()
                agent_rows.append(
                    build_tool_wait_row(
                        workflow_id=workflow_id,
                        session_id=session_id,
                        workflow_family=workflow_family,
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
    metadata = {
        "schema": "locality-agent-packet-probe-v1",
        "engine": engine,
        "base_url": base_url,
        "model": model,
        "scenario": args.scenario,
        "workflow_id": workflow_id,
        "session_id": session_id,
        "workflow_family": workflow_family,
        "prefix_hash": prefix_hash,
        "llm_call_count": len(workflow_steps),
        "simulated_tool_wait_count": sum(1 for step in workflow_steps if step.wait_after_label),
        "repeat_prefix_heavy": args.repeat_prefix_heavy,
        "static_context_repetitions": args.static_context_repetitions,
        "static_context_position": args.static_context_position,
        "static_context_tokens_estimated": static_context_tokens_estimated,
        "cacheable_prefix_tokens_estimated": cacheable_prefix_tokens_estimated,
        "tool_wait_sec": args.tool_wait_sec,
        "stored_prompt_text": False,
        "stored_completion_text": False,
        "stored_tool_outputs": False,
        "cache_signal_basis": "repeated_static_context_observed",
        "cache_event_file_written": False,
        "cache_event_skip_reason": (
            "OpenAI-compatible streaming responses do not expose server-side KV "
            "artifact residency, restores, or evictions."
        ),
    }
    engine_path = write_engine_dump(
        out_dir,
        engine=engine,
        request_rows=request_rows,
        metadata=metadata,
    )
    summary = build_packet_summary(
        metadata=metadata,
        agent_rows=agent_rows,
        request_rows=request_rows,
        nvidia_smi_path=out_dir / "nvidia_smi.csv",
    )
    summary_path = out_dir / "packet_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote {out_dir / 'agent_trace.jsonl'}")
    print(f"Wrote {engine_path}")
    print(f"Wrote {summary_path}")
    if args.capture_nvidia_smi:
        if (out_dir / "nvidia_smi.csv").exists():
            print(f"Wrote {out_dir / 'nvidia_smi.csv'}")
    if note := routing_signal_note(request_rows):
        print()
        print(note)
    print()
    print("Validate and package this packet with:")
    for label, command in next_step_commands(out_dir):
        print(f"{label}:")
        print(command)
    return out_dir


def _display_ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}ms"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        run_probe(args)
    except Exception as exc:
        print(f"Probe failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
