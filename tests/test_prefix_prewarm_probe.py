from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType


def _load_prewarm_probe() -> ModuleType:
    repo_root = Path(__file__).resolve().parents[1]
    scripts_dir = repo_root / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    module_path = scripts_dir / "run_prefix_prewarm_probe.py"
    spec = importlib.util.spec_from_file_location("run_prefix_prewarm_probe", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


probe = _load_prewarm_probe()


def test_build_sessions_create_distinct_sanitized_prefixes() -> None:
    sessions = probe.build_sessions(
        run_id="unit-run",
        session_count=3,
        workflow_family="prefix-prewarm",
        static_context="static-safe-context",
    )

    assert len(sessions) == 3
    assert len({session.session_id for session in sessions}) == 3
    assert len({session.prefix_hash for session in sessions}) == 3
    assert all("no raw tool output" in session.session_context for session in sessions)


def test_prewarm_and_real_messages_share_static_prefix_before_dynamic_text() -> None:
    session = probe.build_sessions(
        run_id="unit-run",
        session_count=1,
        workflow_family="prefix-prewarm",
        static_context="static-safe-context",
    )[0]

    prewarm = probe.build_prewarm_messages(
        session=session,
        static_context="static-safe-context",
        developer_role="system",
    )
    real = probe.build_real_messages(
        session=session,
        static_context="static-safe-context",
        developer_role="system",
    )

    assert [message["content"] for message in real[:4]] == [
        message["content"] for message in prewarm[:4]
    ]
    assert "cache prewarm" in prewarm[-1]["content"]
    assert "session-01-post-tool" in real[4]["content"]
    assert "after the simulated tool wait" in real[-1]["content"]


def test_cache_events_do_not_count_artifact_store_as_miss() -> None:
    stored = probe.build_cache_event(
        timestamp="2026-06-21T00:00:00.000Z",
        event_type="ArtifactStored",
        request_id="prewarm-0001",
        workflow_family="prefix-prewarm",
        session_id="sess-a",
        worker_id="worker-a",
        gpu_pool="pool-a",
        engine="vllm",
        model="unit-model",
        prefix_hash="prefix-a",
        hit=False,
        miss=False,
        reason="tool_wait_prefix_prewarm_stored",
    )
    matched = probe.build_cache_event(
        timestamp="2026-06-21T00:00:01.000Z",
        event_type="ArtifactMatched",
        request_id="req-0001",
        workflow_family="prefix-prewarm",
        session_id="sess-a",
        worker_id="worker-a",
        gpu_pool="pool-a",
        engine="vllm",
        model="unit-model",
        prefix_hash="prefix-a",
        hit=True,
        reason="post_tool_call_reused_prewarmed_prefix",
    )

    assert stored["event_type"] == "ArtifactStored"
    assert stored["hit"] is False
    assert stored["miss"] is False
    assert matched["event_type"] == "ArtifactMatched"
    assert matched["hit"] is True
    assert matched["miss"] is False


def test_summarize_variant_tracks_real_calls_separately_from_prewarms() -> None:
    real_rows = [
        {
            "request_id": "req-0001",
            "repeated_prefix_observed": True,
            "start_time": "2026-06-21T00:00:00.000Z",
            "end_time": "2026-06-21T00:00:01.000Z",
            "latency_ms": 100.0,
            "ttft_ms": 10.0,
            "output_tokens": 10,
        },
        {
            "request_id": "req-0002",
            "repeated_prefix_observed": True,
            "start_time": "2026-06-21T00:00:01.000Z",
            "end_time": "2026-06-21T00:00:03.000Z",
            "latency_ms": 200.0,
            "ttft_ms": 20.0,
            "output_tokens": 20,
        },
    ]
    prewarm_rows = [
        {
            "request_id": "prewarm-0001",
            "repeated_prefix_observed": False,
            "start_time": "2026-06-21T00:00:00.000Z",
            "end_time": "2026-06-21T00:00:00.500Z",
            "latency_ms": 50.0,
            "ttft_ms": 5.0,
            "output_tokens": 1,
        }
    ]

    summary = probe.summarize_variant(
        variant="prewarm",
        sessions=2,
        real_rows=real_rows,
        prewarm_rows=prewarm_rows,
    )

    assert summary["real_prefix_hit_ratio"] == 1.0
    assert summary["real_ttft_p50_ms"] == 15.0
    assert summary["real_latency_p95_ms"] == 195.0
    assert summary["prewarm_latency_p50_ms"] == 50.0
    assert summary["real_output_tokens"] == 30
