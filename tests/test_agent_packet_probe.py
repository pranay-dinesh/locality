from __future__ import annotations

import json
from pathlib import Path

from locality import agent_packet_probe as probe


def test_legacy_packet_probe_script_delegates_to_package() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "run_agent_packet_probe.py"
    text = script.read_text(encoding="utf-8")

    assert "from locality.agent_packet_probe import" in text
    assert "raise SystemExit(main())" in text


def test_compute_stream_metrics_uses_ttft_and_inter_token_gap() -> None:
    metrics = probe.compute_stream_metrics(
        start_perf=10.0,
        first_token_perf=10.25,
        end_perf=11.25,
        output_tokens=6,
    )

    assert metrics.latency_ms == 1250.0
    assert metrics.ttft_ms == 250.0
    assert metrics.tpot_ms == 200.0


def test_compute_stream_metrics_leaves_ttft_absent_without_streamed_token() -> None:
    metrics = probe.compute_stream_metrics(
        start_perf=10.0,
        first_token_perf=None,
        end_perf=11.0,
        output_tokens=6,
    )

    assert metrics.latency_ms == 1000.0
    assert metrics.ttft_ms is None
    assert metrics.tpot_ms is None


def test_engine_request_rows_do_not_store_prompt_or_completion_text() -> None:
    result = probe.CallResult(
        request_id="req-0001",
        response_id="chatcmpl-unit",
        step_id="scope",
        start_time="2026-06-19T00:00:00.000Z",
        end_time="2026-06-19T00:00:01.000Z",
        latency_ms=1000.0,
        ttft_ms=100.0,
        tpot_ms=30.0,
        prompt_tokens=32,
        output_tokens=16,
        prompt_tokens_estimated=False,
        output_tokens_estimated=False,
        output_chars=64,
        stream_chunk_count=16,
        finish_reason="stop",
        repeated_prefix_observed=True,
    )

    row = probe.build_engine_request_row(
        result,
        engine="vllm",
        model="unit-model",
        gpu_pool="pool-a",
        worker_id="worker-a",
        workflow_family="agent-packet-probe",
        prefix_hash="prefix-unit",
        payload_metadata={
            "message_count": 3,
            "message_roles": ["system", "system", "user"],
            "stored_prompt_text": False,
        },
    )

    serialized = json.dumps(row).lower()
    assert "messages" not in serialized
    assert "return two short checks" not in serialized
    assert row["stored_prompt_text"] is False
    assert row["stored_completion_text"] is False
    assert row["num_prompt_tokens"] == 32
    assert row["num_generated_tokens"] == 16
    assert row["prefix_cache_hit"] is True


def test_generic_openai_compatible_row_uses_importable_aliases() -> None:
    result = probe.CallResult(
        request_id="req-0002",
        response_id="chatcmpl-unit",
        step_id="readiness",
        start_time="2026-06-19T00:00:00.000Z",
        end_time="2026-06-19T00:00:01.000Z",
        latency_ms=1000.0,
        ttft_ms=120.0,
        tpot_ms=25.0,
        prompt_tokens=40,
        output_tokens=12,
        prompt_tokens_estimated=True,
        output_tokens_estimated=True,
        output_chars=48,
        stream_chunk_count=12,
        finish_reason="stop",
        repeated_prefix_observed=False,
    )

    row = probe.build_engine_request_row(
        result,
        engine="ollama",
        model="qwen2.5-coder:1.5b",
        gpu_pool="pool-a",
        worker_id="worker-a",
        workflow_family="agent-packet-probe",
        prefix_hash="prefix-unit",
        payload_metadata={"message_count": 3, "stored_prompt_text": False},
    )

    assert row["engine"] == "ollama"
    assert row["model_id"] == "qwen2.5-coder:1.5b"
    assert row["start_time"] == result.start_time
    assert row["end_time"] == result.end_time
    assert row["ttft_ms"] == 120.0
    assert row["tpot_ms"] == 25.0
    assert row["prompt_tokens"] == 40
    assert row["output_tokens"] == 12
    assert row["prefix_cache_miss"] is True


def test_agent_trace_row_records_prompt_layout_metadata_without_text() -> None:
    result = probe.CallResult(
        request_id="req-0003",
        response_id="chatcmpl-unit",
        step_id="layout",
        start_time="2026-06-19T00:00:00.000Z",
        end_time="2026-06-19T00:00:01.000Z",
        latency_ms=1000.0,
        ttft_ms=130.0,
        tpot_ms=20.0,
        prompt_tokens=1200,
        output_tokens=24,
        prompt_tokens_estimated=True,
        output_tokens_estimated=False,
        output_chars=96,
        stream_chunk_count=24,
        finish_reason="stop",
        repeated_prefix_observed=True,
    )

    row = probe.build_agent_trace_row(
        result,
        workflow_id="wf-unit",
        session_id="sess-unit",
        workflow_family="coding-agent-probe",
        engine="vllm",
        model="unit-model",
        gpu_pool="pool-a",
        prefix_hash="prefix-short",
        static_context_position="dynamic-before-static",
        static_context_tokens_estimated=900,
        cacheable_prefix_tokens_estimated=72,
    )

    serialized = json.dumps(row).lower()
    assert "messages" not in serialized
    assert "raw prompt" not in serialized
    assert "raw tool output" not in serialized
    assert row["static_context_position"] == "dynamic-before-static"
    assert row["static_context_tokens_estimated"] == 900
    assert row["cacheable_prefix_tokens_estimated"] == 72
    assert row["stored_prompt_text"] is False
    assert row["stored_completion_text"] is False


def test_write_engine_dump_uses_generic_request_dump_for_ollama(tmp_path: Path) -> None:
    path = probe.write_engine_dump(
        tmp_path,
        engine="ollama",
        request_rows=[{"request_id": "req-0001"}],
        metadata={"engine": "ollama"},
    )

    assert path == tmp_path / "request_dump.jsonl"
    assert path.read_text(encoding="utf-8").strip() == '{"request_id":"req-0001"}'


def test_packet_summary_rolls_up_timings_workers_and_privacy(tmp_path: Path) -> None:
    result_a = probe.CallResult(
        request_id="req-0001",
        response_id="chatcmpl-a",
        step_id="scope",
        start_time="2026-06-19T00:00:00.000Z",
        end_time="2026-06-19T00:00:01.000Z",
        latency_ms=1000.0,
        ttft_ms=100.0,
        tpot_ms=20.0,
        prompt_tokens=100,
        output_tokens=10,
        prompt_tokens_estimated=False,
        output_tokens_estimated=False,
        output_chars=40,
        stream_chunk_count=10,
        finish_reason="stop",
        repeated_prefix_observed=False,
    )
    result_b = probe.CallResult(
        request_id="req-0002",
        response_id="chatcmpl-b",
        step_id="readiness",
        start_time="2026-06-19T00:00:01.000Z",
        end_time="2026-06-19T00:00:03.000Z",
        latency_ms=2000.0,
        ttft_ms=300.0,
        tpot_ms=30.0,
        prompt_tokens=120,
        output_tokens=20,
        prompt_tokens_estimated=False,
        output_tokens_estimated=False,
        output_chars=80,
        stream_chunk_count=20,
        finish_reason="stop",
        repeated_prefix_observed=True,
    )
    agent_rows = [
        probe.build_agent_trace_row(
            result_a,
            workflow_id="wf-unit",
            session_id="sess-unit",
            workflow_family="agent-packet-probe",
            engine="ollama",
            model="unit-model",
            gpu_pool="pool-a",
            prefix_hash="prefix-unit",
            cacheable_prefix_tokens_estimated=80,
        ),
        probe.build_tool_wait_row(
            workflow_id="wf-unit",
            session_id="sess-unit",
            workflow_family="agent-packet-probe",
            step_id="wait",
            tool_name="simulated-wait",
            start_time="2026-06-19T00:00:01.000Z",
            end_time="2026-06-19T00:00:02.000Z",
        ),
        probe.build_agent_trace_row(
            result_b,
            workflow_id="wf-unit",
            session_id="sess-unit",
            workflow_family="agent-packet-probe",
            engine="ollama",
            model="unit-model",
            gpu_pool="pool-a",
            prefix_hash="prefix-unit",
            cacheable_prefix_tokens_estimated=80,
        ),
    ]
    request_rows = [
        probe.build_engine_request_row(
            result_a,
            engine="ollama",
            model="unit-model",
            gpu_pool="pool-a",
            worker_id="worker-a",
            workflow_family="agent-packet-probe",
            prefix_hash="prefix-unit",
            payload_metadata={"stored_prompt_text": False},
        ),
        probe.build_engine_request_row(
            result_b,
            engine="ollama",
            model="unit-model",
            gpu_pool="pool-a",
            worker_id="worker-b",
            workflow_family="agent-packet-probe",
            prefix_hash="prefix-unit",
            payload_metadata={"stored_prompt_text": False},
        ),
    ]
    nvidia_smi_path = tmp_path / "nvidia_smi.csv"
    nvidia_smi_path.write_text("timestamp,uuid\n", encoding="utf-8")

    summary = probe.build_packet_summary(
        metadata={
            "engine": "ollama",
            "model": "unit-model",
            "scenario": "smoke",
            "workflow_id": "wf-unit",
            "workflow_family": "agent-packet-probe",
            "cache_signal_basis": "repeated_static_context_observed",
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_outputs": False,
        },
        agent_rows=agent_rows,
        request_rows=request_rows,
        nvidia_smi_path=nvidia_smi_path,
    )

    assert summary["schema"] == "locality-agent-packet-summary-v1"
    assert summary["llm_call_count"] == 2
    assert summary["tool_wait_count"] == 1
    assert summary["worker_count"] == 2
    assert summary["routing_signal"] == "multi-worker"
    assert summary["timing"]["latency_p50_ms"] == 1500.0
    assert summary["timing"]["latency_p95_ms"] == 1950.0
    assert summary["timing"]["prefill_p50_ms"] == 200.0
    assert summary["tokens"]["prompt_tokens"] == 220
    assert summary["tokens"]["cacheable_prefix_tokens_estimated"] == 160
    assert summary["cache_signal"]["repeated_prefix_observed_count"] == 1
    assert summary["telemetry"]["nvidia_smi_csv_written"] is True
    assert summary["privacy"]["stored_prompt_text"] is False


def test_ollama_defaults_match_windows_local_server() -> None:
    assert probe.default_base_url("ollama") == "http://127.0.0.1:11434/v1"
    assert probe.default_model("ollama") == "qwen2.5-coder:1.5b"


def test_build_workflow_steps_supports_long_coding_agent_runs() -> None:
    steps = probe.build_workflow_steps(
        scenario="coding-agent",
        calls=10,
        wait_every=3,
    )

    assert len(steps) == 10
    assert steps[0].step_id == "plan-01"
    assert steps[-1].step_id == "search-10"
    assert "1/10" in steps[0].user_message
    assert steps[2].wait_after_label == "simulated-tool-wait"
    assert steps[3].wait_after_label == "simulated-tool-wait"
    assert steps[7].wait_after_label == "simulated-human-review-wait"
    assert steps[8].wait_after_label == "simulated-tool-wait"


def test_build_messages_can_add_repeated_prefix_context() -> None:
    step = probe.WorkflowStep(step_id="unit", user_message="Say ok.")

    messages = probe.build_messages(
        step,
        developer_role="system",
        repeat_prefix_heavy=True,
    )

    assert [message["role"] for message in messages] == ["system", "system", "system", "user"]
    assert messages[2]["content"] == probe.REPEATED_SESSION_CONTEXT
    assert messages[-1]["content"] == "Say ok."


def test_build_messages_can_add_long_static_context_without_prompt_storage() -> None:
    step = probe.WorkflowStep(step_id="unit", user_message="Say ok.")

    messages = probe.build_messages(
        step,
        developer_role="system",
        repeat_prefix_heavy=True,
        static_context_repetitions=3,
    )

    assert [message["role"] for message in messages] == [
        "system",
        "system",
        "system",
        "system",
        "system",
        "user",
    ]
    assert messages[3]["content"].count(probe.LONG_STATIC_CONTEXT_BLOCK) == 3
    assert "001." in messages[3]["content"]
    assert "003." in messages[3]["content"]
    assert "step unit" in messages[4]["content"]
    assert messages[-1]["content"] == "Say ok."


def test_build_messages_can_make_cache_hostile_dynamic_prefix() -> None:
    step = probe.WorkflowStep(step_id="unit", user_message="Say ok.")

    stable = probe.build_messages(
        step,
        developer_role="system",
        repeat_prefix_heavy=True,
        static_context_repetitions=2,
        static_context_position="stable-prefix",
    )
    hostile = probe.build_messages(
        step,
        developer_role="system",
        repeat_prefix_heavy=True,
        static_context_repetitions=2,
        static_context_position="dynamic-before-static",
    )

    assert "step unit" in stable[4]["content"]
    assert stable[3]["content"].count(probe.LONG_STATIC_CONTEXT_BLOCK) == 2
    assert "step unit" in hostile[3]["content"]
    assert hostile[4]["content"].count(probe.LONG_STATIC_CONTEXT_BLOCK) == 2
    assert [message["content"] for message in stable[:3]] == [
        message["content"] for message in hostile[:3]
    ]
    assert stable[-1]["content"] == hostile[-1]["content"] == "Say ok."


def test_build_messages_rejects_unknown_static_context_position() -> None:
    step = probe.WorkflowStep(step_id="unit", user_message="Say ok.")

    try:
        probe.build_messages(
            step,
            developer_role="system",
            repeat_prefix_heavy=True,
            static_context_repetitions=2,
            static_context_position="sideways",
        )
    except ValueError as exc:
        assert "static-context-position" in str(exc)
    else:
        raise AssertionError("expected unknown static context position to fail")


def test_build_static_context_rejects_negative_repetitions() -> None:
    try:
        probe.build_static_context(-1)
    except ValueError as exc:
        assert "static-context-repetitions" in str(exc)
    else:
        raise AssertionError("expected negative repetitions to fail")


def test_next_step_commands_include_public_trace_policy_pack_checks() -> None:
    out_dir = Path("runs") / "agent_packet_probe_20260619T000000Z"
    commands = probe.next_step_commands(out_dir)
    labels = [label for label, _ in commands]
    command_text = "\n".join(command for _, command in commands)

    assert labels == [
        "Trace preflight",
        "Policy pack",
        "Policy pack check",
        "Policy pack archive",
        "Policy pack archive check",
    ]
    assert " trace-check " in command_text
    assert " policy-pack " in command_text
    assert " policy-pack-check " in command_text
    assert " policy-pack-archive " in command_text
    assert "agent_packet_probe_20260619T000000Z_policy_pack" in command_text
    assert "agent_packet_probe_20260619T000000Z_policy_pack.zip" in command_text
    assert "agent_packet_probe_20260619T000000Z_policy_pack_zip_check" in command_text


def test_routing_signal_note_explains_single_worker_packets() -> None:
    note = probe.routing_signal_note([{"instance_id": "local-openai-compatible-server"}])

    assert note is not None
    assert "one logical worker" in note
    assert "no-routing-change" in note
    assert "still validates capture" in note


def test_routing_signal_note_silent_for_multi_worker_packets() -> None:
    assert probe.routing_signal_note(
        [{"worker_id": "worker-a"}, {"worker_id": "worker-b"}]
    ) is None
