from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType


def _load_response_cache_probe() -> ModuleType:
    repo_root = Path(__file__).resolve().parents[1]
    scripts_dir = repo_root / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    module_path = scripts_dir / "run_response_cache_probe.py"
    spec = importlib.util.spec_from_file_location("run_response_cache_probe", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


probe = _load_response_cache_probe()


def test_build_response_cache_plans_repeats_stable_payload_keys() -> None:
    plans = probe.build_response_cache_plans(
        calls=8,
        unique_prompts=2,
        developer_role="system",
    )

    assert len(plans) == 8
    assert [plan.cache_group for plan in plans[:4]] == [
        "repeat-classifier-01",
        "repeat-classifier-02",
        "repeat-classifier-01",
        "repeat-classifier-02",
    ]
    assert len({plan.response_cache_key for plan in plans}) == 2
    assert plans[0].response_cache_key == plans[2].response_cache_key
    assert plans[1].response_cache_key == plans[3].response_cache_key
    assert all(plan.prompt_estimate > 0 for plan in plans)


def test_build_response_cache_messages_are_sanitized_and_deterministic() -> None:
    messages_a = probe.build_response_cache_messages(
        cache_group="repeat-classifier-01",
        developer_role="system",
    )
    messages_b = probe.build_response_cache_messages(
        cache_group="repeat-classifier-01",
        developer_role="system",
    )

    assert messages_a == messages_b
    serialized = " ".join(message["content"].lower() for message in messages_a)
    assert "no raw tool outputs" in serialized
    assert "secrets" in serialized
    assert "repeat-classifier-01" in serialized


def test_summarize_response_cache_variant_counts_avoided_gpu_calls() -> None:
    rows = [
        {
            "request_id": "req-0001",
            "start_time": "2026-06-21T00:00:00.000Z",
            "end_time": "2026-06-21T00:00:01.000Z",
            "latency_ms": 1000.0,
            "ttft_ms": 200.0,
            "prompt_tokens": 100,
            "output_tokens": 40,
            "gpu_call_required": True,
            "response_cache_hit": False,
        },
        {
            "request_id": "req-0002",
            "start_time": "2026-06-21T00:00:01.000Z",
            "end_time": "2026-06-21T00:00:01.002Z",
            "latency_ms": 2.0,
            "ttft_ms": 2.0,
            "prompt_tokens": 100,
            "output_tokens": 40,
            "gpu_call_required": False,
            "response_cache_hit": True,
        },
    ]

    summary = probe.summarize_response_cache_variant(
        variant="response-cache",
        rows=rows,
        unique_prompts=1,
    )

    assert summary["call_count"] == 2
    assert summary["gpu_call_count"] == 1
    assert summary["response_cache_hit_count"] == 1
    assert summary["avoided_gpu_call_count"] == 1
    assert summary["response_cache_hit_ratio"] == 0.5
    assert summary["prompt_tokens"] == 200
    assert summary["gpu_prompt_tokens"] == 100
    assert summary["logical_latency_p50_ms"] == 501.0
    assert summary["gpu_latency_p50_ms"] == 1000.0
    assert summary["stored_prompt_text"] is False


def test_build_cached_call_result_uses_cached_token_counts() -> None:
    plan = probe.build_response_cache_plans(
        calls=1,
        unique_prompts=1,
        developer_role="system",
    )[0]
    cached = probe.CallResult(
        request_id="req-original",
        response_id="cmpl-original",
        step_id="original",
        start_time="2026-06-21T00:00:00.000Z",
        end_time="2026-06-21T00:00:01.000Z",
        latency_ms=1000.0,
        ttft_ms=100.0,
        tpot_ms=10.0,
        prompt_tokens=123,
        output_tokens=45,
        prompt_tokens_estimated=False,
        output_tokens_estimated=False,
        output_chars=180,
        stream_chunk_count=12,
        finish_reason="stop",
        repeated_prefix_observed=False,
    )

    result = probe.build_cached_call_result(plan=plan, cached_result=cached)

    assert result.request_id == plan.request_id
    assert result.prompt_tokens == 123
    assert result.output_tokens == 45
    assert result.finish_reason == "response_cache_hit"
    assert result.stream_chunk_count == 0
