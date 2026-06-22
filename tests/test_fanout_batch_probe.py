from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType


def _load_fanout_probe() -> ModuleType:
    repo_root = Path(__file__).resolve().parents[1]
    scripts_dir = repo_root / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    module_path = scripts_dir / "run_fanout_batch_probe.py"
    spec = importlib.util.spec_from_file_location("run_fanout_batch_probe", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


probe = _load_fanout_probe()


def test_build_fanout_plans_assigns_batch_window_offsets() -> None:
    plans = probe.build_fanout_plans(
        calls=4,
        developer_role="system",
        batch_window_sec=0.025,
    )

    assert [plan.request_id for plan in plans] == [
        "req-0001",
        "req-0002",
        "req-0003",
        "req-0004",
    ]
    assert [round(plan.scheduled_delay_sec, 3) for plan in plans] == [
        0.0,
        0.025,
        0.05,
        0.075,
    ]
    assert all(plan.prompt_estimate > 0 for plan in plans)
    assert all(len(plan.messages) == 5 for plan in plans)


def test_effective_fanout_width_caps_parallelism() -> None:
    assert probe.effective_fanout_width(
        variant="sequential", calls=8, fanout_width=4
    ) == 1
    assert probe.effective_fanout_width(variant="fanout", calls=8, fanout_width=0) == 8
    assert probe.effective_fanout_width(variant="fanout", calls=8, fanout_width=4) == 4
    assert probe.effective_fanout_width(variant="fanout", calls=8, fanout_width=99) == 8


def test_summarize_fanout_variant_reports_wall_clock_throughput() -> None:
    rows = [
        {
            "request_id": "req-0001",
            "start_time": "2026-06-21T00:00:00.000Z",
            "end_time": "2026-06-21T00:00:01.000Z",
            "latency_ms": 1000.0,
            "ttft_ms": 100.0,
            "tpot_ms": 20.0,
            "prompt_tokens": 100,
            "output_tokens": 50,
        },
        {
            "request_id": "req-0002",
            "start_time": "2026-06-21T00:00:00.100Z",
            "end_time": "2026-06-21T00:00:01.100Z",
            "latency_ms": 1000.0,
            "ttft_ms": 120.0,
            "tpot_ms": 24.0,
            "prompt_tokens": 90,
            "output_tokens": 60,
        },
    ]

    summary = probe.summarize_fanout_variant(
        variant="fanout",
        rows=rows,
        batch_window_sec=0.025,
        fanout_width=2,
        tool_wait_count=1,
    )

    assert summary["variant"] == "fanout"
    assert summary["call_count"] == 2
    assert summary["fanout_width"] == 2
    assert summary["prompt_tokens"] == 190
    assert summary["output_tokens"] == 110
    assert summary["wall_duration_sec"] == 1.1
    assert summary["summed_request_latency_sec"] == 2.0
    assert round(summary["output_tokens_per_wall_sec"], 3) == 100.0
    assert summary["output_tokens_per_request_latency_sec"] == 55.0
    assert summary["ttft_p50_ms"] == 110.0
    assert summary["latency_p95_ms"] == 1000.0
    assert summary["stored_prompt_text"] is False
