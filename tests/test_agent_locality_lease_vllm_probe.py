from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any


def _load_lease_vllm_probe() -> ModuleType:
    repo_root = Path(__file__).resolve().parents[1]
    scripts_dir = repo_root / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    module_path = scripts_dir / "run_agent_locality_lease_vllm_probe.py"
    spec = importlib.util.spec_from_file_location(
        "run_agent_locality_lease_vllm_probe",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


probe = _load_lease_vllm_probe()


def test_routing_time_schedule_creates_hot_burst_then_expiry_gap() -> None:
    times = [
        probe.routing_time_ms_for_turn(
            turn_index=turn,
            lease_ms=300,
            hot_burst_turns=3,
            in_lease_gap_ms=100,
            expiry_gap_ms=200,
        )
        for turn in range(5)
    ]

    assert times == [0, 100, 200, 700, 800]


def test_agent_locality_lease_reuses_then_reassigns_after_expiry() -> None:
    plans = probe.build_session_plans(
        run_id="unit-run",
        session_count=5,
        workflow_family="lease-test",
        static_context="static-safe-context",
    )
    state = probe.RoutingState()
    sequence_by_session: dict[str, list[int]] = {plan.session_id: [] for plan in plans}

    for turn_index in range(5):
        routing_time_ms = probe.routing_time_ms_for_turn(
            turn_index=turn_index,
            lease_ms=300,
            hot_burst_turns=3,
            in_lease_gap_ms=100,
            expiry_gap_ms=200,
        )
        for plan in plans:
            decision = probe.select_endpoint(
                policy="agent-locality-lease",
                plan=plan,
                turn_index=turn_index,
                endpoint_count=2,
                routing_state=state,
                routing_time_ms=routing_time_ms,
                lease_ms=300,
                locality_score=100,
                locality_reason="stable_prefix",
            )
            sequence_by_session[plan.session_id].append(decision.endpoint_index)

    assert sequence_by_session[plans[0].session_id] == [0, 0, 0, 1, 1]
    assert sequence_by_session[plans[1].session_id] == [1, 1, 1, 0, 0]
    assert sequence_by_session[plans[4].session_id] == [0, 0, 0, 1, 1]


def test_resume_aware_lease_routes_post_pause_to_seen_prefix() -> None:
    plans = probe.build_session_plans(
        run_id="unit-run",
        session_count=3,
        workflow_family="resume-aware-test",
        static_context="static-safe-context",
    )
    state = probe.RoutingState()

    first = probe.select_endpoint(
        policy="resume-aware-locality-lease",
        plan=plans[0],
        turn_index=0,
        endpoint_count=2,
        routing_state=state,
        routing_time_ms=0,
        lease_ms=250,
        locality_score=100,
        locality_reason="stable_prefix",
    )
    hot_reuse = probe.select_endpoint(
        policy="resume-aware-locality-lease",
        plan=plans[0],
        turn_index=1,
        endpoint_count=2,
        routing_state=state,
        routing_time_ms=100,
        lease_ms=250,
        locality_score=100,
        locality_reason="stable_prefix",
    )
    background_one = probe.select_endpoint(
        policy="resume-aware-locality-lease",
        plan=plans[1],
        turn_index=0,
        endpoint_count=2,
        routing_state=state,
        routing_time_ms=400,
        lease_ms=250,
        locality_score=100,
        locality_reason="stable_prefix",
    )
    background_two = probe.select_endpoint(
        policy="resume-aware-locality-lease",
        plan=plans[2],
        turn_index=0,
        endpoint_count=2,
        routing_state=state,
        routing_time_ms=500,
        lease_ms=250,
        locality_score=100,
        locality_reason="stable_prefix",
    )
    resumed = probe.select_endpoint(
        policy="resume-aware-locality-lease",
        plan=plans[0],
        turn_index=2,
        endpoint_count=2,
        routing_state=state,
        routing_time_ms=600,
        lease_ms=250,
        locality_score=100,
        locality_reason="stable_prefix",
    )

    assert [
        first.endpoint_index,
        hot_reuse.endpoint_index,
        background_one.endpoint_index,
        background_two.endpoint_index,
        resumed.endpoint_index,
    ] == [0, 0, 1, 0, 0]
    assert resumed.lease_expired is True
    assert resumed.lease_new is True
    assert resumed.lease_reused is False
    assert resumed.resume_aware_route is True
    assert resumed.resume_aware_reason == "session_prefix_seen_before"


def test_skewed_agent_workload_keeps_first_session_active_longer() -> None:
    plans = probe.build_session_plans(
        run_id="unit-run",
        session_count=5,
        workflow_family="lease-test",
        static_context="static-safe-context",
        total_turns=9,
        workload_shape="skewed-agent",
        hot_burst_turns=3,
    )

    assert [plan.session_kind for plan in plans] == [
        "whale-agent",
        "normal-agent",
        "normal-agent",
        "normal-agent",
        "normal-agent",
    ]
    assert [plan.active_turns for plan in plans] == [9, 3, 3, 3, 3]
    assert [plan.session_index for plan in probe.active_plans_for_turn(plans, turn_index=2)] == [
        0,
        1,
        2,
        3,
        4,
    ]
    assert [plan.session_index for plan in probe.active_plans_for_turn(plans, turn_index=3)] == [
        0
    ]


def test_skewed_agent_lease_reduces_static_affinity_worker_imbalance() -> None:
    plans = probe.build_session_plans(
        run_id="unit-run",
        session_count=5,
        workflow_family="lease-test",
        static_context="static-safe-context",
        total_turns=9,
        workload_shape="skewed-agent",
        hot_burst_turns=3,
    )

    affinity_counts = route_counts_for_policy(
        plans=plans,
        policy="session-affinity",
        turns=9,
    )
    lease_counts = route_counts_for_policy(
        plans=plans,
        policy="agent-locality-lease",
        turns=9,
    )

    assert affinity_counts == {0: 15, 1: 6}
    assert lease_counts == {0: 9, 1: 12}
    assert max(lease_counts.values()) - min(lease_counts.values()) < (
        max(affinity_counts.values()) - min(affinity_counts.values())
    )


def test_score_agent_locality_respects_min_prefix_threshold() -> None:
    blocked_score, blocked_reason = probe.score_agent_locality(
        cacheable_prefix_tokens=256,
        tool_wait_expected_ms=600,
        min_prefix_tokens=1600,
    )
    allowed_score, allowed_reason = probe.score_agent_locality(
        cacheable_prefix_tokens=1600,
        tool_wait_expected_ms=600,
        min_prefix_tokens=1600,
    )

    assert blocked_score == 0
    assert blocked_reason == "below_min_prefix_tokens"
    assert allowed_score == 1606
    assert allowed_reason == "stable_prefix+tool_wait_expected+min_prefix_tokens_1600"


def test_round_robin_and_session_affinity_baselines_stay_distinct() -> None:
    plan = probe.build_session_plans(
        run_id="unit-run",
        session_count=1,
        workflow_family="lease-test",
        static_context="static-safe-context",
    )[0]

    round_robin = [
        probe.select_endpoint(
            policy="round-robin",
            plan=plan,
            turn_index=turn,
            endpoint_count=2,
            routing_state=probe.RoutingState(),
            routing_time_ms=turn * 100,
            lease_ms=300,
            locality_score=100,
            locality_reason="stable_prefix",
        ).endpoint_index
        for turn in range(5)
    ]
    affinity = [
        probe.select_endpoint(
            policy="session-affinity",
            plan=plan,
            turn_index=turn,
            endpoint_count=2,
            routing_state=probe.RoutingState(),
            routing_time_ms=turn * 100,
            lease_ms=300,
            locality_score=100,
            locality_reason="stable_prefix",
        ).endpoint_index
        for turn in range(5)
    ]

    assert round_robin == [0, 1, 0, 1, 0]
    assert affinity == [0, 0, 0, 0, 0]


def test_summarize_policy_counts_switches_leases_and_latency_percentiles() -> None:
    rows: list[dict[str, Any]] = [
        summary_row("sess-a", "worker-00", False, False, True, False, 100.0, 200.0),
        summary_row("sess-a", "worker-00", True, True, False, False, 20.0, 120.0),
        summary_row("sess-a", "worker-01", False, False, True, True, 90.0, 190.0),
        summary_row("sess-a", "worker-01", True, True, False, False, 25.0, 125.0),
    ]

    summary = probe.summarize_policy(
        policy="agent-locality-lease",
        workload_shape="uniform",
        endpoint_count=2,
        session_count=1,
        turns=4,
        lease_ms=300,
        hot_burst_turns=2,
        results=rows,
        min_prefix_tokens=1600,
    )

    assert summary["session_worker_switch_count"] == 1
    assert summary["agent_locality_min_prefix_tokens"] == 1600
    assert summary["avg_workers_per_session"] == 2
    assert summary["worker_request_imbalance"] == 0
    assert summary["estimated_cold_prefix_recompute_tokens"] == 100
    assert summary["expected_worker_prefix_hit_ratio"] == 0.5
    assert summary["agent_locality_lease_new_count"] == 2
    assert summary["agent_locality_lease_reused_count"] == 2
    assert summary["agent_locality_lease_expired_count"] == 1
    assert summary["ttft_p50_ms"] == 57.5
    assert summary["warm_ttft_p50_ms"] == 22.5


def route_counts_for_policy(
    *,
    plans: list[Any],
    policy: str,
    turns: int,
) -> dict[int, int]:
    state = probe.RoutingState()
    counts: dict[int, int] = {}
    for turn_index in range(turns):
        routing_time_ms = probe.routing_time_ms_for_turn(
            turn_index=turn_index,
            lease_ms=300,
            hot_burst_turns=3,
            in_lease_gap_ms=100,
            expiry_gap_ms=200,
        )
        for plan in probe.active_plans_for_turn(plans, turn_index=turn_index):
            decision = probe.select_endpoint(
                policy=policy,
                plan=plan,
                turn_index=turn_index,
                endpoint_count=2,
                routing_state=state,
                routing_time_ms=routing_time_ms,
                lease_ms=300,
                locality_score=100,
                locality_reason="stable_prefix",
            )
            counts[decision.endpoint_index] = counts.get(decision.endpoint_index, 0) + 1
    return counts


def summary_row(
    session_id: str,
    worker_id: str,
    repeated: bool,
    lease_reused: bool,
    lease_new: bool,
    lease_expired: bool,
    ttft_ms: float,
    latency_ms: float,
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "worker_id": worker_id,
        "repeated_prefix_observed": repeated,
        "agent_locality_lease_active": True,
        "agent_locality_lease_reused": lease_reused,
        "agent_locality_lease_new": lease_new,
        "agent_locality_lease_expired": lease_expired,
        "agent_locality_lease_reason": "stable_prefix",
        "start_time": "2026-06-22T00:00:00.000Z",
        "end_time": "2026-06-22T00:00:01.000Z",
        "ttft_ms": ttft_ms,
        "latency_ms": latency_ms,
        "prompt_tokens": 100,
        "cacheable_prefix_tokens_estimated": 50,
        "output_tokens": 10,
    }
