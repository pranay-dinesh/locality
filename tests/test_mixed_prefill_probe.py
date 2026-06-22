from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType


def _load_mixed_probe() -> ModuleType:
    repo_root = Path(__file__).resolve().parents[1]
    scripts_dir = repo_root / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    module_path = scripts_dir / "run_mixed_prefill_probe.py"
    spec = importlib.util.spec_from_file_location("run_mixed_prefill_probe", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


probe = _load_mixed_probe()


def test_build_request_plans_schedules_short_calls_after_long_prefills() -> None:
    plans = probe.build_request_plans(
        run_id="unit-run",
        workflow_family="mixed-prefill-unit",
        long_request_count=2,
        short_request_count=3,
        short_delay_sec=0.125,
        dispatch_policy="long-first",
        static_context="static-safe-context",
        static_context_repetitions=4,
    )

    assert [plan.request_class for plan in plans] == [
        "long-prefill",
        "long-prefill",
        "short-followup",
        "short-followup",
        "short-followup",
    ]
    assert all(plan.dispatch_delay_sec == 0.0 for plan in plans[:2])
    assert all(plan.dispatch_delay_sec == 0.125 for plan in plans[2:])
    assert all(plan.tool_wait_before_request is False for plan in plans[:2])
    assert all(plan.tool_wait_before_request is True for plan in plans[2:])
    assert len({plan.session_id for plan in plans}) == 5
    assert len({plan.prefix_hash for plan in plans}) == 5


def test_build_request_plans_can_prioritize_short_calls() -> None:
    plans = probe.build_request_plans(
        run_id="unit-run",
        workflow_family="mixed-prefill-unit",
        long_request_count=2,
        short_request_count=3,
        short_delay_sec=0.125,
        dispatch_policy="short-priority",
        static_context="static-safe-context",
        static_context_repetitions=4,
    )

    long_plans = [plan for plan in plans if plan.request_class == "long-prefill"]
    short_plans = [plan for plan in plans if plan.request_class == "short-followup"]

    assert all(plan.dispatch_delay_sec == 0.125 for plan in long_plans)
    assert all(plan.dispatch_delay_sec == 0.0 for plan in short_plans)
    assert all(plan.tool_wait_before_request is False for plan in long_plans)
    assert all(plan.tool_wait_before_request is True for plan in short_plans)


def test_build_mixed_messages_only_long_requests_carry_static_context() -> None:
    plans = probe.build_request_plans(
        run_id="unit-run",
        workflow_family="mixed-prefill-unit",
        long_request_count=1,
        short_request_count=1,
        short_delay_sec=0.05,
        dispatch_policy="long-first",
        static_context="static-safe-context",
        static_context_repetitions=4,
    )
    long_messages = probe.build_mixed_messages(
        plan=plans[0],
        static_context="static-safe-context",
        developer_role="system",
    )
    short_messages = probe.build_mixed_messages(
        plan=plans[1],
        static_context="static-safe-context",
        developer_role="system",
    )

    assert "static-safe-context" in [message["content"] for message in long_messages]
    assert "static-safe-context" not in [message["content"] for message in short_messages]
    assert "long-context" in long_messages[-1]["content"]
    assert "post-tool" in short_messages[-1]["content"]
    assert all("raw tool outputs" in plan.session_context for plan in plans)


def test_apply_plan_token_limits_sets_class_specific_max_tokens() -> None:
    plans = probe.build_request_plans(
        run_id="unit-run",
        workflow_family="mixed-prefill-unit",
        long_request_count=1,
        short_request_count=1,
        short_delay_sec=0.05,
        dispatch_policy="long-first",
        static_context="static-safe-context",
        static_context_repetitions=4,
    )

    updated = probe.apply_plan_token_limits(
        plans,
        long_max_tokens=77,
        short_max_tokens=11,
    )

    assert updated[0].max_tokens == 77
    assert updated[1].max_tokens == 11
    assert updated[0].request_id == plans[0].request_id
    assert updated[1].request_id == plans[1].request_id


def test_summarize_probe_reports_short_tail_separately() -> None:
    rows = [
        {
            "request_id": "req-long-0001",
            "request_class": "long-prefill",
            "start_time": "2026-06-21T00:00:00.000Z",
            "end_time": "2026-06-21T00:00:01.000Z",
            "latency_ms": 1000.0,
            "ttft_ms": 500.0,
            "prompt_tokens": 3000,
            "output_tokens": 10,
        },
        {
            "request_id": "req-short-0001",
            "request_class": "short-followup",
            "start_time": "2026-06-21T00:00:00.050Z",
            "end_time": "2026-06-21T00:00:00.250Z",
            "latency_ms": 200.0,
            "ttft_ms": 120.0,
            "prompt_tokens": 80,
            "output_tokens": 4,
        },
        {
            "request_id": "req-short-0002",
            "request_class": "short-followup",
            "start_time": "2026-06-21T00:00:00.050Z",
            "end_time": "2026-06-21T00:00:00.350Z",
            "latency_ms": 300.0,
            "ttft_ms": 220.0,
            "prompt_tokens": 82,
            "output_tokens": 5,
        },
    ]

    summary = probe.summarize_probe(
        scheduler_variant="chunked-small",
        dispatch_policy="long-first",
        rows=rows,
        long_request_count=1,
        short_request_count=2,
        short_delay_sec=0.05,
        static_context_repetitions=64,
    )

    assert summary["short_ttft_p50_ms"] == 170.0
    assert summary["dispatch_policy"] == "long-first"
    assert summary["short_ttft_p95_ms"] == 215.0
    assert summary["short_latency_p95_ms"] == 295.0
    assert summary["class_stats"]["long-prefill"]["prompt_tokens_p50"] == 3000.0
    assert summary["class_stats"]["short-followup"]["output_tokens"] == 9
    assert summary["cache_events_written"] is False
