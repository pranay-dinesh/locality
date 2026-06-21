from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType


def _load_decode_probe() -> ModuleType:
    repo_root = Path(__file__).resolve().parents[1]
    scripts_dir = repo_root / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    module_path = scripts_dir / "run_decode_accel_probe.py"
    spec = importlib.util.spec_from_file_location("run_decode_accel_probe", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


probe = _load_decode_probe()


def test_build_decode_steps_repeats_templates_and_preserves_waits() -> None:
    steps = probe.build_decode_steps(8)

    assert len(steps) == 8
    assert steps[0].step_id == "handoff-labels-01"
    assert steps[6].step_id == "handoff-labels-07"
    assert steps[2].wait_after_label == "simulated-artifact-scan-wait"
    assert steps[5].wait_after_label == "simulated-human-review-wait"
    assert "Call 8/8" in steps[-1].user_message


def test_build_decode_messages_are_sanitized_and_do_not_include_outputs() -> None:
    step = probe.DecodeStep(step_id="unit", user_message="Return synthetic labels.")

    messages = probe.build_decode_messages(step=step, developer_role="system")

    assert [message["role"] for message in messages] == [
        "system",
        "system",
        "system",
        "system",
        "user",
    ]
    serialized = " ".join(message["content"].lower() for message in messages)
    assert "no secrets" in serialized
    assert "no raw code" in serialized
    assert "raw tool output" in serialized
    assert "step unit" in serialized


def test_summarize_decode_variant_tracks_tpot_and_decode_throughput() -> None:
    rows = [
        {
            "request_id": "req-0001",
            "start_time": "2026-06-21T00:00:00.000Z",
            "end_time": "2026-06-21T00:00:01.000Z",
            "latency_ms": 1000.0,
            "ttft_ms": 200.0,
            "tpot_ms": 20.0,
            "prompt_tokens": 100,
            "output_tokens": 40,
        },
        {
            "request_id": "req-0002",
            "start_time": "2026-06-21T00:00:01.000Z",
            "end_time": "2026-06-21T00:00:02.500Z",
            "latency_ms": 1500.0,
            "ttft_ms": 300.0,
            "tpot_ms": 30.0,
            "prompt_tokens": 120,
            "output_tokens": 60,
        },
    ]

    summary = probe.summarize_decode_variant(
        variant="speculative",
        rows=rows,
        tool_wait_count=1,
    )

    assert summary["variant"] == "speculative"
    assert summary["call_count"] == 2
    assert summary["tool_wait_count"] == 1
    assert summary["prompt_tokens"] == 220
    assert summary["output_tokens"] == 100
    assert summary["tpot_p50_ms"] == 25.0
    assert summary["latency_p95_ms"] == 1475.0
    assert summary["output_tokens_per_wall_sec"] == 40.0
    assert round(summary["output_tokens_per_decode_sec"], 3) == 50.0
    assert summary["cache_events_written"] is False
