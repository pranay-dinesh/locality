from __future__ import annotations

import json
import time

import pytest
import yaml

from locality.control.policy_base import JobDescriptor, SystemState
from locality.control.thermal_credit_policy import ThermalCreditPolicy
from locality.control.thermal_headroom_mpc_policy import ThermalHeadroomMpcPolicy
from locality.experiments.replay import build_policy, replay_control, state_at_event
from locality.telemetry.schema import GpuSample, WorkloadEvent
from locality.telemetry.storage import (
    connect,
    create_run,
    fetch_controller_decisions,
    initialize_schema,
    insert_gpu_samples,
    insert_workload_event,
)


def _sample(ts_ns: int, temp_c: float) -> GpuSample:
    return GpuSample(
        ts_ns=ts_ns,
        hostname="test",
        provider="mock",
        gpu_index=0,
        gpu_uuid="GPU-1",
        gpu_name="Mock",
        temperature_gpu_c=temp_c,
        temperature_memory_c=None,
        temperature_hotspot_c=None,
        power_draw_w=100.0,
        power_limit_w=200.0,
        energy_j=None,
        utilization_gpu_pct=50.0,
        utilization_memory_pct=None,
        memory_used_mb=None,
        memory_total_mb=None,
        graphics_clock_mhz=None,
        sm_clock_mhz=None,
        memory_clock_mhz=None,
        video_clock_mhz=None,
        pstate=None,
        throttle_active=False,
        throttle_reason_gpu_idle=False,
        throttle_reason_app_clocks=False,
        throttle_reason_sw_power_cap=False,
        throttle_reason_hw_slowdown=False,
        throttle_reason_hw_thermal=False,
        throttle_reason_sw_thermal=False,
        throttle_reason_sync_boost=False,
        throttle_reason_hw_power_brake=False,
        raw={},
    )


def test_replay_writes_controller_decisions(tmp_path) -> None:
    db_path = tmp_path / "replay.sqlite"
    out_dir = tmp_path / "replay"
    base = time.time_ns()

    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="replay")
        insert_gpu_samples(
            conn,
            run_id,
            [
                _sample(base, 80.0),
                _sample(base + 1_000_000_000, 81.0),
                _sample(base + 2_000_000_000, 82.0),
            ],
        )
        insert_workload_event(
            conn,
            run_id,
            WorkloadEvent(
                ts_ns=base + 2_000_000_000,
                event_type="job_start",
                job_id="job-1",
                workload_name="unit",
                workload_class="matmul",
            ),
        )
        conn.commit()

    result = replay_control(
        db_path=db_path,
        run_id="latest",
        policy_name="reactive-threshold",
        config_path=None,
        out_dir=out_dir,
    )

    with connect(db_path) as conn:
        decisions = fetch_controller_decisions(conn, result.run_id)

    assert result.decision_count == 1
    assert result.delayed_count == 1
    assert decisions[0]["decision"] == "delay"
    metadata = json.loads(decisions[0]["metadata_json"])
    assert metadata["recent_temperature_change_c"] == 2.0
    assert metadata["recent_temperature_slope_c_per_sec"] == 0.5
    assert metadata["current_temp_headroom_c"] is None
    assert metadata["current_temp_c"] == 82.0
    assert (out_dir / "replay_summary.json").exists()
    replay_decisions = json.loads(
        (out_dir / "replay_decisions.json").read_text(encoding="utf-8")
    )
    assert replay_decisions["decisions"][0]["job_id"] == "job-1"
    assert replay_decisions["decisions"][0]["current_temp_c"] == 82.0
    assert "## Decisions" in (out_dir / "replay_summary.md").read_text(
        encoding="utf-8"
    )


def test_replay_temperature_offset_changes_mpc_decision(tmp_path) -> None:
    db_path = tmp_path / "replay_offset.sqlite"
    out_dir = tmp_path / "replay_offset"
    config_path = tmp_path / "mpc.yaml"
    base = time.time_ns()
    config_path.write_text(
        yaml.safe_dump(
            {
                "thermal_headroom_mpc": {
                    "safe_temp_limit_c": 56,
                    "default_action_temp_rise_c": 2.0,
                    "action_temp_rise_by_class_c": {"prefill": 2.0},
                    "job_costs": {"prefill": 0.4},
                    "decode_value_c": 0.2,
                    "unlock_prefill_value_c": 0.0,
                    "nonfinal_prefill_value_c": 0.0,
                    "debt_penalty_coeff": 0.0,
                    "min_delay_ms": 50,
                    "max_delay_ms": 200,
                    "horizon_sec": 1,
                    "history_sec": 4,
                    "min_history_samples": 1,
                    "min_history_sec": 0,
                    "uncertainty_margin_c": 0.0,
                }
            }
        ),
        encoding="utf-8",
    )

    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="replay-offset")
        insert_gpu_samples(conn, run_id, [_sample(base, 53.0)])
        insert_workload_event(
            conn,
            run_id,
            WorkloadEvent(
                ts_ns=base,
                event_type="job_start",
                job_id="req0-prefill-0",
                workload_name="unit",
                workload_class="prefill",
            ),
        )
        conn.commit()

    result = replay_control(
        db_path=db_path,
        run_id="latest",
        policy_name="thermal-headroom-mpc",
        config_path=config_path,
        out_dir=out_dir,
        temperature_offset_c=2.0,
    )

    assert result.policy_name == "thermal-headroom-mpc-temp-offset-p2c"
    assert result.delayed_count == 1
    summary = json.loads((out_dir / "replay_summary.json").read_text(encoding="utf-8"))
    decisions = json.loads((out_dir / "replay_decisions.json").read_text(encoding="utf-8"))
    assert summary["temperature_offset_c"] == 2.0
    assert decisions["decisions"][0]["current_temp_c"] == 55.0
    assert decisions["decisions"][0]["phase_predicted_temp_c"] == 57.0
    assert decisions["decisions"][0]["decision"] == "delay"


def test_build_policy_loads_thermal_headroom_mpc_config() -> None:
    policy = build_policy(
        "thermal-headroom-mpc",
        {
            "thermal_headroom_mpc": {
                "safe_temp_limit_c": 56,
                "default_action_temp_rise_c": 0.5,
                "action_temp_rise_by_class_c": {"prefill": 1.0, "decode": 0.7},
                "job_costs": {"prefill": 0.4, "decode": 0.1},
                "debt_penalty_coeff": 0.01,
                "min_delay_ms": 50,
                "max_delay_ms": 200,
                "decode_value_c": 0.2,
                "unlock_prefill_value_c": 1.0,
                "unlock_prefill_classes": ["prefill"],
            }
        },
    )
    assert isinstance(policy, ThermalHeadroomMpcPolicy)
    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=54.5,
        predicted_temp_c=59.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=0.0,
    )

    prefill_decision = policy.decide(
        state,
        JobDescriptor(
            job_id="req0-prefill-0",
            workload_class="prefill",
            metadata={"phase_key": "req0-prefill"},
        ),
    )
    hot_decode_decision = policy.decide(
        SystemState(
            ts_ns=2,
            gpu_uuid="GPU-1",
            current_temp_c=55.5,
            predicted_temp_c=56.0,
            uncertainty_c=0.0,
            throttle_active=False,
            thermal_debt_c_s=0.0,
        ),
        JobDescriptor(
            job_id="req0-decode-0",
            workload_class="decode",
            metadata={"phase_key": "req0-decode"},
        ),
    )

    assert prefill_decision.decision == "admit"
    assert prefill_decision.metadata["phase_predicted_temp_c"] == 55.5
    assert prefill_decision.metadata["horizon_predicted_temp_c"] == 59.0
    assert hot_decode_decision.decision == "delay"
    assert hot_decode_decision.reason == "mpc action exceeds thermal envelope"


def test_headroom_mpc_slo_urgency_credit_admits_old_decode() -> None:
    policy = build_policy(
        "thermal-headroom-mpc",
        {
            "thermal_headroom_mpc": {
                "safe_temp_limit_c": 60.0,
                "default_action_temp_rise_c": 1.0,
                "default_job_cost_c": 0.6,
                "job_costs": {"decode": 0.6},
                "debt_penalty_coeff": 0.0,
                "decode_value_c": 0.05,
                "nonfinal_prefill_value_c": 0.0,
                "slo_urgency_value_c": 0.3,
                "slo_urgency_wait_ms": 500,
                "slo_urgency_classes": ["decode"],
                "min_delay_ms": 50,
                "max_delay_ms": 200,
            }
        },
    )
    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=58.5,
        predicted_temp_c=58.5,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=0.0,
    )

    young_decode = policy.decide(
        state,
        JobDescriptor(
            job_id="req0-decode-0",
            workload_class="decode",
            metadata={
                "phase_key": "req0-decode",
                "request_id": "req0",
                "request_wait_ms": 100.0,
            },
        ),
    )
    old_decode = policy.decide(
        state,
        JobDescriptor(
            job_id="req0-decode-1",
            workload_class="decode",
            metadata={
                "phase_key": "req0-decode",
                "request_id": "req0",
                "request_wait_ms": 750.0,
            },
        ),
    )

    assert young_decode.decision == "delay"
    assert young_decode.reason == "mpc low action credit"
    assert young_decode.metadata["slo_urgency_credit_c"] == 0.0
    assert old_decode.decision == "admit"
    assert old_decode.metadata["slo_urgency_credit_c"] == 0.3
    assert old_decode.metadata["value_credit_c"] == 0.35


def test_headroom_mpc_slo_urgency_credit_respects_thermal_budget() -> None:
    policy = build_policy(
        "thermal-headroom-mpc",
        {
            "thermal_headroom_mpc": {
                "safe_temp_limit_c": 60.0,
                "default_action_temp_rise_c": 1.0,
                "default_job_cost_c": 0.2,
                "job_costs": {"decode": 0.2},
                "debt_penalty_coeff": 0.0,
                "decode_value_c": 0.05,
                "slo_urgency_value_c": 0.3,
                "slo_urgency_wait_ms": 500,
                "slo_urgency_classes": ["decode"],
                "slo_urgency_max_recent_debt_c_s": 1.0,
                "slo_urgency_max_total_debt_c_s": 3.0,
                "slo_urgency_min_predicted_headroom_c": 0.5,
            }
        },
    )
    old_decode = JobDescriptor(
        job_id="req0-decode-1",
        workload_class="decode",
        metadata={
            "phase_key": "req0-decode",
            "request_id": "req0",
            "request_wait_ms": 750.0,
        },
    )
    low_debt_state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=58.5,
        predicted_temp_c=58.5,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=0.5,
        metadata={"recent_thermal_debt_c_s": 0.5},
    )
    high_recent_debt_state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=59.0,
        predicted_temp_c=59.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=0.5,
        metadata={"recent_thermal_debt_c_s": 2.0},
    )
    low_headroom_state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=59.6,
        predicted_temp_c=59.6,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=0.5,
        metadata={"recent_thermal_debt_c_s": 0.5},
    )

    low_debt_decision = policy.decide(low_debt_state, old_decode)
    high_debt_decision = policy.decide(high_recent_debt_state, old_decode)
    low_headroom_decision = policy.decide(low_headroom_state, old_decode)

    assert low_debt_decision.decision == "admit"
    assert low_debt_decision.metadata["slo_urgency_credit_c"] == 0.3
    assert high_debt_decision.decision == "delay"
    assert high_debt_decision.metadata["slo_urgency_credit_c"] == 0.0
    assert high_debt_decision.metadata["slo_urgency_max_recent_debt_c_s"] == 1.0
    assert low_headroom_decision.decision == "delay"
    assert low_headroom_decision.metadata["slo_urgency_credit_c"] == 0.0
    assert low_headroom_decision.metadata["slo_urgency_min_predicted_headroom_c"] == 0.5


def test_headroom_mpc_slo_urgency_credit_tapers_near_debt_budget() -> None:
    policy = build_policy(
        "thermal-headroom-mpc",
        {
            "thermal_headroom_mpc": {
                "safe_temp_limit_c": 60.0,
                "default_action_temp_rise_c": 1.0,
                "default_job_cost_c": 0.2,
                "job_costs": {"decode": 0.2},
                "debt_penalty_coeff": 0.0,
                "decode_value_c": 0.05,
                "slo_urgency_value_c": 0.3,
                "slo_urgency_wait_ms": 500,
                "slo_urgency_classes": ["decode"],
                "slo_urgency_max_recent_debt_c_s": 3.0,
                "slo_urgency_recent_debt_taper_c_s": 2.0,
            }
        },
    )
    old_decode = JobDescriptor(
        job_id="req0-decode-1",
        workload_class="decode",
        metadata={
            "phase_key": "req0-decode",
            "request_id": "req0",
            "request_wait_ms": 750.0,
        },
    )
    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=58.8,
        predicted_temp_c=58.8,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=0.0,
        metadata={"recent_thermal_debt_c_s": 2.0},
    )

    decision = policy.decide(state, old_decode)

    assert decision.metadata["slo_urgency_credit_c"] == pytest.approx(0.15)
    assert decision.metadata["slo_urgency_scale"] == 0.5
    assert decision.metadata["value_credit_c"] == pytest.approx(0.2)
    assert decision.metadata["slo_urgency_recent_debt_taper_c_s"] == 2.0


def test_headroom_mpc_soft_debt_guard_can_use_recent_debt() -> None:
    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=42.0,
        predicted_temp_c=42.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=5.0,
        metadata={"recent_thermal_debt_c_s": 0.1},
    )
    job = JobDescriptor(
        job_id="req1-prefill-mlp-chunk2",
        workload_class="prefill",
        metadata={"phase_key": "req1-prefill-mlp-chunk2"},
    )

    total_guard_policy = build_policy(
        "thermal-headroom-mpc",
        {
            "thermal_headroom_mpc": {
                "safe_temp_limit_c": 60.0,
                "default_action_temp_rise_c": 1.0,
                "debt_soft_cap_c_s": 3.0,
                "soft_debt_guard_classes": ["prefill"],
                "debt_penalty_coeff": 0.0,
            }
        },
    )
    recent_guard_policy = build_policy(
        "thermal-headroom-mpc",
        {
            "thermal_headroom_mpc": {
                "safe_temp_limit_c": 60.0,
                "default_action_temp_rise_c": 1.0,
                "debt_soft_cap_c_s": 3.0,
                "soft_debt_guard_classes": ["prefill"],
                "soft_debt_guard_debt_source": "recent",
                "debt_penalty_coeff": 0.0,
            }
        },
    )

    total_decision = total_guard_policy.decide(state, job)
    recent_decision = recent_guard_policy.decide(state, job)

    assert total_decision.decision == "delay"
    assert total_decision.reason == "mpc soft debt guard"
    assert total_decision.metadata["soft_debt_guard_debt_source"] == "total"
    assert total_decision.metadata["soft_debt_guard_debt_c_s"] == 5.0
    assert recent_decision.decision == "admit"
    assert recent_decision.metadata["soft_debt_guard_debt_source"] == "recent"
    assert recent_decision.metadata["soft_debt_guard_debt_c_s"] == 0.1


def test_state_at_event_uses_headroom_mpc_predictor_section() -> None:
    base = time.time_ns()
    samples = [
        {
            "ts_ns": base,
            "temperature_gpu_c": 54.0,
            "gpu_uuid": "GPU-1",
            "throttle_active": 0,
        },
        {
            "ts_ns": base + 1_000_000_000,
            "temperature_gpu_c": 55.0,
            "gpu_uuid": "GPU-1",
            "throttle_active": 0,
        },
    ]

    state = state_at_event(
        samples,
        base + 1_000_000_000,
        {
            "thermal_headroom_mpc": {
                "horizon_sec": 2,
                "history_sec": 4,
                "min_history_samples": 2,
                "min_history_sec": 1,
                "max_warming_slope_c_per_sec": 0.25,
                "uncertainty_margin_c": 0.3,
                "debt_threshold_c": 54,
            }
        },
    )

    assert state.predicted_temp_c == 55.5
    assert state.uncertainty_c == 0.3
    assert state.metadata["temperature_slope_c_per_sec"] == 0.25
    assert state.thermal_debt_c_s > 0


def test_build_policy_loads_phase_guard_config() -> None:
    policy = build_policy(
        "thermal-credit",
        {
            "thermal_credit": {
                "safe_temp_limit_c": 60,
                "default_job_cost_c": 0,
                "current_temp_limit_c": 60,
                "phase_guard_delay_ms": 180,
                "phase_guard_classes": ["matmul"],
                "phase_guard_after_classes": ["matmul"],
                "phase_guard_min_current_temp_c": 54,
                "phase_guard_min_recent_debt_c_s": 3.5,
                "phase_guard_min_temp_change_c": 8,
            }
        },
    )
    assert isinstance(policy, ThermalCreditPolicy)

    decision = policy.decide(
        SystemState(
            ts_ns=1,
            gpu_uuid="GPU-1",
            current_temp_c=54.0,
            predicted_temp_c=55.0,
            uncertainty_c=0.0,
            throttle_active=False,
            thermal_debt_c_s=12.0,
            metadata={
                "current_temp_headroom_c": 6.0,
                "recent_thermal_debt_c_s": 4.0,
                "recent_temperature_change_c": 9.0,
            },
        ),
        JobDescriptor(
            job_id="matmul-long-0",
            workload_class="matmul",
            metadata={"previous_phase_class": "matmul"},
        ),
    )

    assert decision.reason == "phase transition guard"
    assert decision.delay_ms == 180


def test_build_policy_loads_phase_guard_list_config() -> None:
    policy = build_policy(
        "thermal-credit",
        {
            "thermal_credit": {
                "safe_temp_limit_c": 60,
                "default_job_cost_c": 0,
                "current_temp_limit_c": 60,
                "phase_guards": [
                    {
                        "delay_ms": 210,
                        "classes": ["matmul"],
                        "phase_keys": ["matmul-base"],
                        "after_phase_keys": ["memory-mid"],
                        "min_current_temp_c": 49,
                        "min_recent_debt_c_s": 1.5,
                    }
                ],
            }
        },
    )
    assert isinstance(policy, ThermalCreditPolicy)

    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=50.0,
        predicted_temp_c=55.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=12.0,
        metadata={"recent_thermal_debt_c_s": 2.0},
    )
    matching_decision = policy.decide(
        state,
        JobDescriptor(
            job_id="matmul-base-0",
            workload_class="matmul",
            metadata={
                "phase_key": "matmul-base",
                "previous_phase_key": "memory-mid",
            },
        ),
    )
    wrong_previous_decision = policy.decide(
        state,
        JobDescriptor(
            job_id="matmul-base-0",
            workload_class="matmul",
            metadata={
                "phase_key": "matmul-base",
                "previous_phase_key": "memory-tail",
            },
        ),
    )

    assert matching_decision.reason == "phase transition guard"
    assert matching_decision.delay_ms == 210
    assert matching_decision.metadata["phase_key"] == "matmul-base"
    assert matching_decision.metadata["previous_phase_key"] == "memory-mid"
    assert wrong_previous_decision.decision == "admit"


def test_build_policy_loads_phase_guard_total_debt_config() -> None:
    policy = build_policy(
        "thermal-credit",
        {
            "thermal_credit": {
                "safe_temp_limit_c": 60,
                "default_job_cost_c": 0,
                "current_temp_limit_c": 60,
                "phase_guards": [
                    {
                        "delay_ms": 150,
                        "classes": ["matmul"],
                        "phase_keys": ["mlp-block"],
                        "after_phase_keys": ["attention-long"],
                        "min_current_temp_c": 55,
                        "min_total_debt_c_s": 4,
                        "min_temp_change_c": 10,
                    }
                ],
            }
        },
    )
    assert isinstance(policy, ThermalCreditPolicy)

    decision = policy.decide(
        SystemState(
            ts_ns=1,
            gpu_uuid="GPU-1",
            current_temp_c=56.0,
            predicted_temp_c=55.0,
            uncertainty_c=0.0,
            throttle_active=False,
            thermal_debt_c_s=4.0,
            metadata={
                "recent_thermal_debt_c_s": 0.0,
                "recent_temperature_change_c": 11.0,
            },
        ),
        JobDescriptor(
            job_id="mlp-block-0",
            workload_class="matmul",
            metadata={
                "phase_key": "mlp-block",
                "previous_phase_key": "attention-long",
            },
        ),
    )

    assert decision.reason == "phase transition guard"
    assert decision.delay_ms == 150
    assert decision.metadata["phase_guard_min_total_debt_c_s"] == 4.0


def test_build_policy_loads_response_guard_class_delay_overrides() -> None:
    policy = build_policy(
        "thermal-credit",
        {
            "thermal_credit": {
                "safe_temp_limit_c": 60,
                "default_job_cost_c": 0,
                "current_temp_limit_c": 60,
                "response_guard_delay_ms": 150,
                "response_guard_delay_by_class_ms": {"memory": 100},
                "response_guard_classes": ["matmul", "memory"],
                "response_guard_min_headroom_c": 1.0,
                "response_guard_min_temp_change_c": 0.5,
            }
        },
    )
    assert isinstance(policy, ThermalCreditPolicy)

    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=59.5,
        predicted_temp_c=55.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=0.0,
        metadata={
            "current_temp_headroom_c": 0.5,
            "recent_temperature_change_c": 0.6,
        },
    )

    memory_decision = policy.decide(
        state,
        JobDescriptor(job_id="memory-0", workload_class="memory"),
    )
    matmul_decision = policy.decide(
        state,
        JobDescriptor(job_id="matmul-0", workload_class="matmul"),
    )

    assert memory_decision.delay_ms == 100
    assert matmul_decision.delay_ms == 150


def test_build_policy_loads_response_guard_phase_key_delay_overrides() -> None:
    policy = build_policy(
        "thermal-credit",
        {
            "thermal_credit": {
                "safe_temp_limit_c": 60,
                "default_job_cost_c": 0,
                "current_temp_limit_c": 60,
                "response_guard_delay_ms": 150,
                "response_guard_delay_by_phase_key_ms": {"memory-mid": 125},
                "response_guard_classes": ["memory"],
                "response_guard_min_headroom_c": 1.0,
                "response_guard_min_temp_change_c": 0.5,
            }
        },
    )
    assert isinstance(policy, ThermalCreditPolicy)

    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=59.5,
        predicted_temp_c=55.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=0.0,
        metadata={
            "current_temp_headroom_c": 0.5,
            "recent_temperature_change_c": 0.6,
        },
    )

    memory_mid_decision = policy.decide(
        state,
        JobDescriptor(
            job_id="memory-mid-0",
            workload_class="memory",
            metadata={"phase_key": "memory-mid"},
        ),
    )
    memory_tail_decision = policy.decide(
        state,
        JobDescriptor(
            job_id="memory-tail-0",
            workload_class="memory",
            metadata={"phase_key": "memory-tail"},
        ),
    )

    assert memory_mid_decision.delay_ms == 125
    assert memory_tail_decision.delay_ms == 150
