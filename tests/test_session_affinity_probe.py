from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType


def _load_affinity_probe() -> ModuleType:
    repo_root = Path(__file__).resolve().parents[1]
    scripts_dir = repo_root / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    module_path = scripts_dir / "run_session_affinity_probe.py"
    spec = importlib.util.spec_from_file_location("run_session_affinity_probe", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


probe = _load_affinity_probe()


def test_parse_base_urls_trims_and_rejects_empty() -> None:
    assert probe.parse_base_urls(" http://a/v1/ , http://b/v1 ") == [
        "http://a/v1",
        "http://b/v1",
    ]
    try:
        probe.parse_base_urls(" , ")
    except ValueError as exc:
        assert "base-urls" in str(exc)
    else:
        raise AssertionError("empty base URL list should fail")


def test_endpoint_index_for_call_models_affinity_vs_round_robin() -> None:
    affinity = [
        probe.endpoint_index_for_call(
            policy="affinity",
            session_index=0,
            turn_index=turn,
            global_call_index=turn,
            endpoint_count=2,
        )
        for turn in range(4)
    ]
    round_robin = [
        probe.endpoint_index_for_call(
            policy="round-robin",
            session_index=0,
            turn_index=turn,
            global_call_index=turn,
            endpoint_count=2,
        )
        for turn in range(4)
    ]

    assert affinity == [0, 0, 0, 0]
    assert round_robin == [0, 1, 0, 1]
    assert (
        probe.endpoint_index_for_call(
            policy="affinity",
            session_index=3,
            turn_index=12,
            global_call_index=99,
            endpoint_count=2,
        )
        == 1
    )
    assert (
        probe.endpoint_index_for_call(
            policy="round-robin",
            session_index=3,
            turn_index=2,
            global_call_index=98,
            endpoint_count=2,
        )
        == 1
    )


def test_session_plans_make_distinct_stable_prefixes() -> None:
    plans = probe.build_session_plans(
        run_id="unit-run",
        session_count=3,
        workflow_family="coding-agent",
        static_context="static-safe-context",
    )

    assert len(plans) == 3
    assert len({plan.session_id for plan in plans}) == 3
    assert len({plan.prefix_hash for plan in plans}) == 3
    assert all("no secrets" in plan.session_context for plan in plans)


def test_build_session_messages_places_dynamic_context_after_static_prefix() -> None:
    plan = probe.build_session_plans(
        run_id="unit-run",
        session_count=1,
        workflow_family="coding-agent",
        static_context="static-safe-context",
    )[0]

    messages = probe.build_session_messages(
        plan=plan,
        turn_index=0,
        total_turns=3,
        static_context="static-safe-context",
        developer_role="system",
    )

    assert [message["role"] for message in messages] == [
        "system",
        "system",
        "system",
        "system",
        "system",
        "user",
    ]
    assert messages[3]["content"] == "static-safe-context"
    assert "session-01-turn-01" in messages[4]["content"]
    assert "Session 1, turn 1/3" in messages[5]["content"]


def test_cache_route_event_uses_importable_hit_and_miss_aliases() -> None:
    hit = probe.build_cache_route_event(
        timestamp="2026-06-21T00:00:00.000Z",
        request_id="req-0001",
        workflow_family="coding-agent",
        session_id="sess-a",
        worker_id="worker-00",
        gpu_pool="pool-a",
        engine="vllm",
        model="unit-model",
        prefix_hash="prefix-a",
        hit=True,
        policy="affinity",
    )
    miss = probe.build_cache_route_event(
        timestamp="2026-06-21T00:00:01.000Z",
        request_id="req-0002",
        workflow_family="coding-agent",
        session_id="sess-a",
        worker_id="worker-01",
        gpu_pool="pool-a",
        engine="vllm",
        model="unit-model",
        prefix_hash="prefix-a",
        hit=False,
        policy="round-robin",
    )

    assert hit["event_type"] == "ArtifactMatched"
    assert hit["hit"] is True
    assert hit["miss"] is False
    assert miss["event_type"] == "CacheMiss"
    assert miss["hit"] is False
    assert miss["miss"] is True
    assert hit["artifact_id"] == "worker-00:prefix-a"
