from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType


def _load_context_compaction_probe() -> ModuleType:
    repo_root = Path(__file__).resolve().parents[1]
    scripts_dir = repo_root / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    module_path = scripts_dir / "run_context_compaction_probe.py"
    spec = importlib.util.spec_from_file_location(
        "run_context_compaction_probe",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


probe = _load_context_compaction_probe()


def test_history_blocks_for_turn_grows_to_target() -> None:
    counts = [
        probe.history_blocks_for_turn(
            turn_index=index,
            turns=8,
            history_blocks=64,
        )
        for index in range(1, 9)
    ]

    assert counts == [8, 16, 24, 32, 40, 48, 56, 64]


def test_compacted_plan_keeps_actual_context_smaller_than_raw_history() -> None:
    full_history = probe.build_context_compaction_plans(
        variant="full-history",
        turns=4,
        history_blocks=32,
        developer_role="system",
    )
    compacted = probe.build_context_compaction_plans(
        variant="compacted",
        turns=4,
        history_blocks=32,
        developer_role="system",
    )

    assert full_history[-1].raw_history_tokens_estimated > 0
    assert compacted[-1].compacted_context_tokens_estimated > 0
    assert (
        compacted[-1].actual_history_tokens_estimated
        < full_history[-1].actual_history_tokens_estimated
    )
    assert full_history[-1].context_compaction_opportunity_tokens > 0
    assert compacted[-1].context_compaction_opportunity_tokens == 0
    assert full_history[-1].prompt_estimate > compacted[-1].prompt_estimate


def test_context_compaction_messages_are_sanitized() -> None:
    raw_history = probe.build_sanitized_history_context(2)
    compacted = probe.build_compacted_state_context(
        turn_index=1,
        carried_history_blocks=2,
    )
    messages = probe.build_context_compaction_messages(
        variant="compacted",
        turn_index=1,
        turns=4,
        developer_role="system",
        raw_history_context=raw_history,
        compacted_context=compacted,
    )

    serialized = " ".join(message["content"].lower() for message in messages)
    assert "raw tool outputs remain omitted" in serialized
    assert "secrets" in serialized
    assert "customer data" in serialized
    assert raw_history not in [message["content"] for message in messages]


def test_payload_metadata_does_not_store_prompt_text() -> None:
    plan = probe.build_context_compaction_plans(
        variant="full-history",
        turns=1,
        history_blocks=4,
        developer_role="system",
    )[0]
    args = probe.parse_args(["--variant", "full-history", "--turns", "1"])

    metadata = probe.build_payload_metadata(
        plan=plan,
        args=args,
        stream_usage_requested=True,
    )

    serialized = json.dumps(metadata).lower()
    assert "messages" not in serialized
    assert probe.SANITIZED_HISTORY_BLOCK.lower() not in serialized
    assert metadata["stored_prompt_text"] is False
    assert metadata["stored_tool_output"] is False


def test_summarize_context_compaction_variant_counts_opportunity_tokens() -> None:
    rows = [
        {
            "start_time": "2026-06-21T00:00:00.000Z",
            "end_time": "2026-06-21T00:00:01.000Z",
            "latency_ms": 1000.0,
            "ttft_ms": 250.0,
            "tpot_ms": 20.0,
            "prompt_tokens": 500,
            "output_tokens": 50,
            "raw_history_tokens_estimated": 300,
            "compacted_context_tokens_estimated": 30,
            "actual_history_tokens_estimated": 300,
            "context_compaction_opportunity_tokens": 270,
        },
        {
            "start_time": "2026-06-21T00:00:01.000Z",
            "end_time": "2026-06-21T00:00:02.000Z",
            "latency_ms": 900.0,
            "ttft_ms": 200.0,
            "tpot_ms": 18.0,
            "prompt_tokens": 700,
            "output_tokens": 60,
            "raw_history_tokens_estimated": 500,
            "compacted_context_tokens_estimated": 40,
            "actual_history_tokens_estimated": 500,
            "context_compaction_opportunity_tokens": 460,
        },
    ]

    summary = probe.summarize_context_compaction_variant(
        variant="full-history",
        rows=rows,
        turns=2,
        history_blocks=8,
    )

    assert summary["prompt_tokens"] == 1200
    assert summary["raw_history_tokens_estimated"] == 800
    assert summary["compacted_context_tokens_estimated"] == 70
    assert summary["context_compaction_opportunity_tokens"] == 730
    assert summary["context_compaction_ratio"] == 1.0
    assert summary["latency_p50_ms"] == 950.0
    assert summary["ttft_p95_ms"] == 247.5
    assert summary["cache_events_written"] is False
