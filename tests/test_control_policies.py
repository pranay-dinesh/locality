from __future__ import annotations

from locality.control.policy_base import JobDescriptor, SystemState
from locality.control.reactive_threshold_policy import ReactiveThresholdConfig, ReactiveThresholdPolicy
from locality.control.thermal_credit_policy import (
    ThermalCreditConfig,
    ThermalCreditPhaseGuardConfig,
    ThermalCreditPolicy,
)


def test_reactive_threshold_policy_delays_above_threshold() -> None:
    policy = ReactiveThresholdPolicy(ReactiveThresholdConfig(temp_limit_c=80.0, delay_ms=1234))
    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=81.0,
        predicted_temp_c=None,
        uncertainty_c=None,
        throttle_active=False,
        thermal_debt_c_s=0.0,
    )

    decision = policy.decide(state, None)

    assert decision.decision == "delay"
    assert decision.delay_ms == 1234


def test_thermal_credit_policy_delays_when_credit_is_negative() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            safe_temp_limit_c=82.0,
            default_job_cost_c=2.0,
            debt_penalty_coeff=0.0,
            min_delay_ms=250,
            max_delay_ms=3000,
        )
    )
    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=79.0,
        predicted_temp_c=83.0,
        uncertainty_c=1.0,
        throttle_active=False,
        thermal_debt_c_s=0.0,
    )

    decision = policy.decide(state, JobDescriptor(job_id="job-1"))

    assert decision.decision == "delay"
    assert decision.delay_ms == 3000
    assert decision.metadata["credit_c"] < 0


def test_thermal_credit_policy_current_temperature_guard() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            safe_temp_limit_c=82.0,
            current_temp_limit_c=60.0,
            current_temp_delay_ms=125,
        )
    )
    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=61.0,
        predicted_temp_c=55.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=0.0,
    )

    decision = policy.decide(state, JobDescriptor(job_id="job-1"))

    assert decision.decision == "delay"
    assert decision.delay_ms == 125
    assert decision.reason == "current temperature guard"


def test_thermal_credit_policy_uses_workload_class_job_cost() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            safe_temp_limit_c=60.0,
            default_job_cost_c=0.0,
            job_costs={"memory": 5.0},
        )
    )
    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=55.0,
        predicted_temp_c=56.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=0.0,
    )

    decision = policy.decide(state, JobDescriptor(job_id="job-1", workload_class="memory"))

    assert decision.decision == "delay"
    assert decision.metadata["job_cost_c"] == 5.0


def test_thermal_credit_current_temperature_guard_can_be_class_scoped() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            safe_temp_limit_c=60.0,
            default_job_cost_c=0.0,
            current_temp_limit_c=60.0,
            current_temp_delay_ms=125,
            current_temp_guard_classes={"matmul"},
        )
    )
    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=61.0,
        predicted_temp_c=55.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=0.0,
    )

    memory_decision = policy.decide(state, JobDescriptor(job_id="job-1", workload_class="memory"))
    matmul_decision = policy.decide(state, JobDescriptor(job_id="job-2", workload_class="matmul"))

    assert memory_decision.decision == "admit"
    assert matmul_decision.decision == "delay"


def test_thermal_credit_current_temperature_guard_can_escalate_on_debt() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            safe_temp_limit_c=60.0,
            default_job_cost_c=0.0,
            current_temp_limit_c=60.0,
            current_temp_delay_ms=100,
            current_temp_guard_classes={"matmul"},
            debt_guard_threshold_c_s=5.0,
            debt_guard_delay_ms=250,
            debt_guard_classes={"matmul"},
        )
    )
    low_debt_state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=61.0,
        predicted_temp_c=55.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=4.0,
    )
    high_debt_state = SystemState(
        ts_ns=2,
        gpu_uuid="GPU-1",
        current_temp_c=61.0,
        predicted_temp_c=55.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=5.0,
    )
    high_debt_cool_state = SystemState(
        ts_ns=3,
        gpu_uuid="GPU-1",
        current_temp_c=59.0,
        predicted_temp_c=55.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=5.0,
    )

    low_debt_decision = policy.decide(
        low_debt_state,
        JobDescriptor(job_id="job-1", workload_class="matmul"),
    )
    high_debt_decision = policy.decide(
        high_debt_state,
        JobDescriptor(job_id="job-2", workload_class="matmul"),
    )
    memory_decision = policy.decide(
        high_debt_state,
        JobDescriptor(job_id="job-3", workload_class="memory"),
    )
    cool_matmul_decision = policy.decide(
        high_debt_cool_state,
        JobDescriptor(job_id="job-4", workload_class="matmul"),
    )

    assert low_debt_decision.delay_ms == 100
    assert low_debt_decision.reason == "current temperature guard"
    assert high_debt_decision.delay_ms == 250
    assert high_debt_decision.reason == "current temperature debt guard"
    assert high_debt_decision.metadata["debt_guard_active"] is True
    assert memory_decision.decision == "admit"
    assert cool_matmul_decision.delay_ms == 250
    assert cool_matmul_decision.reason == "thermal debt guard"


def test_thermal_credit_debt_guard_can_use_recent_window_value() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            safe_temp_limit_c=60.0,
            default_job_cost_c=0.0,
            debt_guard_threshold_c_s=5.0,
            debt_guard_delay_ms=250,
            debt_guard_classes={"matmul"},
            debt_guard_window_sec=8.0,
        )
    )
    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=59.0,
        predicted_temp_c=55.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=50.0,
        metadata={"recent_thermal_debt_c_s": 4.0},
    )
    hot_recent_state = SystemState(
        ts_ns=2,
        gpu_uuid="GPU-1",
        current_temp_c=59.0,
        predicted_temp_c=55.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=50.0,
        metadata={"recent_thermal_debt_c_s": 5.0},
    )

    cool_recent_decision = policy.decide(
        state,
        JobDescriptor(job_id="job-1", workload_class="matmul"),
    )
    hot_recent_decision = policy.decide(
        hot_recent_state,
        JobDescriptor(job_id="job-2", workload_class="matmul"),
    )

    assert cool_recent_decision.decision == "admit"
    assert hot_recent_decision.decision == "delay"
    assert hot_recent_decision.reason == "thermal debt guard"
    assert hot_recent_decision.metadata["debt_guard_value_c_s"] == 5.0
    assert hot_recent_decision.metadata["debt_guard_window_sec"] == 8.0


def test_thermal_credit_response_guard_delays_when_headroom_is_low_and_warming() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            safe_temp_limit_c=60.0,
            default_job_cost_c=0.0,
            current_temp_limit_c=60.0,
            response_guard_delay_ms=250,
            response_guard_classes={"matmul"},
            response_guard_min_headroom_c=1.0,
            response_guard_min_temp_change_c=0.5,
            response_guard_window_sec=3.0,
        )
    )
    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=59.2,
        predicted_temp_c=55.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=0.0,
        metadata={
            "current_temp_headroom_c": 0.8,
            "recent_temperature_change_c": 0.6,
            "recent_temperature_slope_c_per_sec": 0.2,
        },
    )

    decision = policy.decide(state, JobDescriptor(job_id="job-1", workload_class="matmul"))

    assert decision.decision == "delay"
    assert decision.delay_ms == 250
    assert decision.reason == "thermal response guard"
    assert decision.metadata["current_temp_headroom_c"] == 0.8
    assert decision.metadata["recent_temperature_change_c"] == 0.6


def test_thermal_credit_response_guard_can_use_class_delay_override() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            safe_temp_limit_c=60.0,
            default_job_cost_c=0.0,
            current_temp_limit_c=60.0,
            response_guard_delay_ms=250,
            response_guard_delay_by_class_ms={"memory": 100},
            response_guard_classes={"matmul", "memory"},
            response_guard_min_headroom_c=1.0,
            response_guard_min_temp_change_c=0.5,
        )
    )
    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=59.2,
        predicted_temp_c=55.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=0.0,
        metadata={
            "current_temp_headroom_c": 0.8,
            "recent_temperature_change_c": 0.6,
        },
    )

    memory_decision = policy.decide(
        state,
        JobDescriptor(job_id="job-1", workload_class="memory"),
    )
    matmul_decision = policy.decide(
        state,
        JobDescriptor(job_id="job-2", workload_class="matmul"),
    )

    assert memory_decision.decision == "delay"
    assert memory_decision.delay_ms == 100
    assert memory_decision.metadata["response_guard_delay_ms"] == 100
    assert matmul_decision.decision == "delay"
    assert matmul_decision.delay_ms == 250
    assert matmul_decision.metadata["response_guard_delay_ms"] == 250


def test_thermal_credit_response_guard_prefers_phase_key_delay_override() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            safe_temp_limit_c=60.0,
            default_job_cost_c=0.0,
            current_temp_limit_c=60.0,
            response_guard_delay_ms=250,
            response_guard_delay_by_phase_key_ms={"memory-mid": 125},
            response_guard_delay_by_class_ms={"memory": 100},
            response_guard_classes={"memory"},
            response_guard_min_headroom_c=1.0,
            response_guard_min_temp_change_c=0.5,
        )
    )
    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=59.2,
        predicted_temp_c=55.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=0.0,
        metadata={
            "current_temp_headroom_c": 0.8,
            "recent_temperature_change_c": 0.6,
        },
    )

    phase_decision = policy.decide(
        state,
        JobDescriptor(
            job_id="job-1",
            workload_class="memory",
            metadata={"phase_key": "memory-mid"},
        ),
    )
    class_decision = policy.decide(
        state,
        JobDescriptor(
            job_id="job-2",
            workload_class="memory",
            metadata={"phase_key": "memory-tail"},
        ),
    )

    assert phase_decision.delay_ms == 125
    assert phase_decision.metadata["response_guard_delay_ms"] == 125
    assert class_decision.delay_ms == 100
    assert class_decision.metadata["response_guard_delay_ms"] == 100


def test_thermal_credit_response_guard_does_not_delay_recovering_headroom() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            safe_temp_limit_c=60.0,
            default_job_cost_c=0.0,
            current_temp_limit_c=60.0,
            response_guard_delay_ms=250,
            response_guard_classes={"matmul"},
            response_guard_min_headroom_c=1.0,
            response_guard_min_temp_change_c=0.5,
        )
    )
    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=59.2,
        predicted_temp_c=55.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=0.0,
        metadata={
            "current_temp_headroom_c": 0.8,
            "recent_temperature_change_c": -0.2,
        },
    )

    decision = policy.decide(state, JobDescriptor(job_id="job-1", workload_class="matmul"))

    assert decision.decision == "admit"
    assert decision.reason == "sufficient thermal credit"


def test_thermal_credit_response_guard_can_use_measured_slope() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            safe_temp_limit_c=60.0,
            default_job_cost_c=0.0,
            current_temp_limit_c=60.0,
            response_guard_delay_ms=250,
            response_guard_classes={"matmul"},
            response_guard_min_headroom_c=1.0,
            response_guard_min_slope_c_per_sec=0.2,
        )
    )
    warming_state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=59.2,
        predicted_temp_c=55.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=0.0,
        metadata={
            "current_temp_headroom_c": 0.8,
            "recent_temperature_slope_c_per_sec": 0.2,
        },
    )
    flat_state = SystemState(
        ts_ns=2,
        gpu_uuid="GPU-1",
        current_temp_c=59.2,
        predicted_temp_c=55.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=0.0,
        metadata={
            "current_temp_headroom_c": 0.8,
            "recent_temperature_slope_c_per_sec": 0.1,
        },
    )

    warming_decision = policy.decide(
        warming_state,
        JobDescriptor(job_id="job-1", workload_class="matmul"),
    )
    flat_decision = policy.decide(
        flat_state,
        JobDescriptor(job_id="job-2", workload_class="matmul"),
    )

    assert warming_decision.reason == "thermal response guard"
    assert flat_decision.decision == "admit"


def test_thermal_credit_phase_guard_delays_successive_hot_phase_with_recent_heat() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            safe_temp_limit_c=60.0,
            default_job_cost_c=0.0,
            current_temp_limit_c=60.0,
            phase_guard_delay_ms=180,
            phase_guard_classes={"matmul"},
            phase_guard_after_classes={"matmul"},
            phase_guard_min_current_temp_c=54.0,
            phase_guard_min_recent_debt_c_s=3.5,
            phase_guard_min_temp_change_c=8.0,
        )
    )
    state = SystemState(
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
    )

    decision = policy.decide(
        state,
        JobDescriptor(
            job_id="matmul-long-0",
            workload_class="matmul",
            metadata={"previous_phase_class": "matmul"},
        ),
    )

    assert decision.decision == "delay"
    assert decision.delay_ms == 180
    assert decision.reason == "phase transition guard"
    assert decision.metadata["previous_phase_class"] == "matmul"
    assert decision.metadata["recent_thermal_debt_c_s"] == 4.0
    assert decision.metadata["phase_guard_min_recent_debt_c_s"] == 3.5


def test_thermal_credit_phase_guard_requires_previous_class_and_heat_signal() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            safe_temp_limit_c=60.0,
            default_job_cost_c=0.0,
            current_temp_limit_c=60.0,
            phase_guard_delay_ms=180,
            phase_guard_classes={"matmul"},
            phase_guard_after_classes={"matmul"},
            phase_guard_min_current_temp_c=54.0,
            phase_guard_min_recent_debt_c_s=3.5,
            phase_guard_min_temp_change_c=8.0,
        )
    )
    low_heat_state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=54.0,
        predicted_temp_c=55.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=12.0,
        metadata={
            "current_temp_headroom_c": 6.0,
            "recent_thermal_debt_c_s": 3.0,
            "recent_temperature_change_c": 9.0,
        },
    )
    high_heat_state = SystemState(
        ts_ns=2,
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
    )

    low_heat_decision = policy.decide(
        low_heat_state,
        JobDescriptor(
            job_id="matmul-long-0",
            workload_class="matmul",
            metadata={"previous_phase_class": "matmul"},
        ),
    )
    wrong_phase_decision = policy.decide(
        high_heat_state,
        JobDescriptor(
            job_id="matmul-base-0",
            workload_class="matmul",
            metadata={"previous_phase_class": "memory"},
        ),
    )

    assert low_heat_decision.decision == "admit"
    assert wrong_phase_decision.decision == "admit"


def test_thermal_credit_phase_guard_can_match_phase_keys() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            safe_temp_limit_c=60.0,
            default_job_cost_c=0.0,
            current_temp_limit_c=60.0,
            phase_guards=[
                ThermalCreditPhaseGuardConfig(
                    delay_ms=210,
                    classes={"matmul"},
                    phase_keys={"matmul-base"},
                    after_phase_keys={"memory-mid"},
                    min_current_temp_c=49.0,
                    min_recent_debt_c_s=1.5,
                )
            ],
        )
    )
    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=50.0,
        predicted_temp_c=55.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=5.0,
        metadata={"recent_thermal_debt_c_s": 2.0},
    )

    matched_decision = policy.decide(
        state,
        JobDescriptor(
            job_id="matmul-base-0",
            workload_class="matmul",
            metadata={
                "phase_key": "matmul-base",
                "previous_phase_class": "memory",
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
                "previous_phase_class": "memory",
                "previous_phase_key": "memory-prime",
            },
        ),
    )

    assert matched_decision.decision == "delay"
    assert matched_decision.delay_ms == 210
    assert matched_decision.reason == "phase transition guard"
    assert matched_decision.metadata["phase_key"] == "matmul-base"
    assert matched_decision.metadata["previous_phase_key"] == "memory-mid"
    assert matched_decision.metadata["phase_guard_after_phase_keys"] == ["memory-mid"]
    assert wrong_previous_decision.decision == "admit"


def test_thermal_credit_phase_guard_can_require_total_debt() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            safe_temp_limit_c=60.0,
            default_job_cost_c=0.0,
            current_temp_limit_c=60.0,
            phase_guards=[
                ThermalCreditPhaseGuardConfig(
                    delay_ms=150,
                    classes={"matmul"},
                    phase_keys={"mlp-block"},
                    after_phase_keys={"attention-long"},
                    min_current_temp_c=55.0,
                    min_total_debt_c_s=4.0,
                    min_temp_change_c=10.0,
                )
            ],
        )
    )
    low_total_debt_state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=56.0,
        predicted_temp_c=55.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=3.0,
        metadata={
            "recent_thermal_debt_c_s": 0.0,
            "recent_temperature_change_c": 11.0,
        },
    )
    high_total_debt_state = SystemState(
        ts_ns=2,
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
    )
    job = JobDescriptor(
        job_id="mlp-block-0",
        workload_class="matmul",
        metadata={
            "phase_key": "mlp-block",
            "previous_phase_key": "attention-long",
        },
    )

    low_total_debt_decision = policy.decide(low_total_debt_state, job)
    high_total_debt_decision = policy.decide(high_total_debt_state, job)

    assert low_total_debt_decision.decision == "admit"
    assert high_total_debt_decision.decision == "delay"
    assert high_total_debt_decision.delay_ms == 150
    assert high_total_debt_decision.reason == "phase transition guard"
    assert high_total_debt_decision.metadata["thermal_debt_c_s"] == 4.0
    assert high_total_debt_decision.metadata["recent_thermal_debt_c_s"] == 0.0
    assert high_total_debt_decision.metadata["phase_guard_min_total_debt_c_s"] == 4.0


def test_thermal_credit_response_guard_can_escalate_on_debt() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            safe_temp_limit_c=60.0,
            default_job_cost_c=0.0,
            current_temp_limit_c=60.0,
            response_guard_delay_ms=150,
            response_guard_classes={"matmul"},
            response_guard_min_headroom_c=-2.0,
            response_guard_min_temp_change_c=0.5,
            debt_guard_threshold_c_s=5.0,
            debt_guard_delay_ms=250,
            debt_guard_classes={"matmul"},
            debt_guard_window_sec=4.0,
        )
    )
    low_debt_state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=63.0,
        predicted_temp_c=55.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=10.0,
        metadata={
            "current_temp_headroom_c": -3.0,
            "recent_temperature_change_c": 1.0,
            "recent_thermal_debt_c_s": 4.0,
        },
    )
    high_debt_state = SystemState(
        ts_ns=2,
        gpu_uuid="GPU-1",
        current_temp_c=63.0,
        predicted_temp_c=55.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=10.0,
        metadata={
            "current_temp_headroom_c": -3.0,
            "recent_temperature_change_c": 1.0,
            "recent_thermal_debt_c_s": 5.0,
        },
    )

    low_debt_decision = policy.decide(
        low_debt_state,
        JobDescriptor(job_id="job-1", workload_class="matmul"),
    )
    high_debt_decision = policy.decide(
        high_debt_state,
        JobDescriptor(job_id="job-2", workload_class="matmul"),
    )

    assert low_debt_decision.reason == "thermal response guard"
    assert low_debt_decision.delay_ms == 150
    assert high_debt_decision.reason == "thermal response debt guard"
    assert high_debt_decision.delay_ms == 250
    assert high_debt_decision.metadata["debt_guard_active"] is True
    assert high_debt_decision.metadata["debt_guard_value_c_s"] == 5.0


def test_thermal_credit_debt_guard_can_use_progressive_delay() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            safe_temp_limit_c=60.0,
            default_job_cost_c=0.0,
            debt_guard_threshold_c_s=5.0,
            debt_guard_delay_ms=150,
            debt_guard_delay_per_c_s_ms=30.0,
            debt_guard_max_delay_ms=220,
            debt_guard_classes={"matmul"},
            debt_guard_window_sec=4.0,
        )
    )
    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=52.0,
        predicted_temp_c=55.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=20.0,
        metadata={"recent_thermal_debt_c_s": 7.0},
    )
    capped_state = SystemState(
        ts_ns=2,
        gpu_uuid="GPU-1",
        current_temp_c=52.0,
        predicted_temp_c=55.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=20.0,
        metadata={"recent_thermal_debt_c_s": 10.0},
    )

    decision = policy.decide(state, JobDescriptor(job_id="job-1", workload_class="matmul"))
    capped_decision = policy.decide(
        capped_state,
        JobDescriptor(job_id="job-2", workload_class="matmul"),
    )

    assert decision.reason == "thermal debt guard"
    assert decision.delay_ms == 210
    assert decision.metadata["debt_guard_delay_ms"] == 210
    assert capped_decision.delay_ms == 220
    assert capped_decision.metadata["debt_guard_delay_ms"] == 220


def test_thermal_credit_debt_guard_can_require_current_temp_floor() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            safe_temp_limit_c=60.0,
            default_job_cost_c=0.0,
            debt_guard_threshold_c_s=5.0,
            debt_guard_delay_ms=150,
            debt_guard_classes={"matmul"},
            debt_guard_window_sec=4.0,
            debt_guard_min_current_temp_c=60.0,
        )
    )
    recovered_state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=55.0,
        predicted_temp_c=55.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=20.0,
        metadata={"recent_thermal_debt_c_s": 8.0},
    )
    hot_state = SystemState(
        ts_ns=2,
        gpu_uuid="GPU-1",
        current_temp_c=60.0,
        predicted_temp_c=55.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=20.0,
        metadata={"recent_thermal_debt_c_s": 8.0},
    )

    recovered_decision = policy.decide(
        recovered_state,
        JobDescriptor(job_id="job-1", workload_class="matmul"),
    )
    hot_decision = policy.decide(hot_state, JobDescriptor(job_id="job-2", workload_class="matmul"))

    assert recovered_decision.decision == "admit"
    assert hot_decision.reason == "thermal debt guard"
    assert hot_decision.delay_ms == 150
    assert hot_decision.metadata["debt_guard_min_current_temp_c"] == 60.0


def test_thermal_credit_hysteresis_holds_until_recent_debt_release() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            safe_temp_limit_c=60.0,
            default_job_cost_c=0.0,
            current_temp_limit_c=60.0,
            current_temp_delay_ms=100,
            current_temp_guard_classes={"matmul"},
            hysteresis_classes={"matmul"},
            hysteresis_release_debt_c_s=2.0,
            hysteresis_delay_ms=125,
        )
    )

    first_decision = policy.decide(
        SystemState(
            ts_ns=1,
            gpu_uuid="GPU-1",
            current_temp_c=61.0,
            predicted_temp_c=55.0,
            uncertainty_c=0.0,
            throttle_active=False,
            thermal_debt_c_s=1.0,
            metadata={"recent_thermal_debt_c_s": 1.0},
        ),
        JobDescriptor(job_id="job-1", workload_class="matmul"),
    )
    held_decision = policy.decide(
        SystemState(
            ts_ns=2,
            gpu_uuid="GPU-1",
            current_temp_c=58.0,
            predicted_temp_c=55.0,
            uncertainty_c=0.0,
            throttle_active=False,
            thermal_debt_c_s=3.0,
            metadata={"recent_thermal_debt_c_s": 3.0},
        ),
        JobDescriptor(job_id="job-2", workload_class="matmul"),
    )
    released_decision = policy.decide(
        SystemState(
            ts_ns=3,
            gpu_uuid="GPU-1",
            current_temp_c=58.0,
            predicted_temp_c=55.0,
            uncertainty_c=0.0,
            throttle_active=False,
            thermal_debt_c_s=1.5,
            metadata={"recent_thermal_debt_c_s": 1.5},
        ),
        JobDescriptor(job_id="job-3", workload_class="matmul"),
    )

    assert first_decision.reason == "current temperature guard"
    assert held_decision.decision == "delay"
    assert held_decision.delay_ms == 125
    assert held_decision.reason == "hysteresis guard"
    assert released_decision.decision == "admit"


def test_thermal_credit_hysteresis_can_release_by_temperature() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            safe_temp_limit_c=60.0,
            default_job_cost_c=0.0,
            current_temp_limit_c=60.0,
            current_temp_delay_ms=100,
            current_temp_guard_classes={"matmul"},
            hysteresis_classes={"matmul"},
            hysteresis_release_temp_c=55.0,
            hysteresis_delay_ms=125,
        )
    )

    policy.decide(
        SystemState(
            ts_ns=1,
            gpu_uuid="GPU-1",
            current_temp_c=61.0,
            predicted_temp_c=55.0,
            uncertainty_c=0.0,
            throttle_active=False,
            thermal_debt_c_s=1.0,
        ),
        JobDescriptor(job_id="job-1", workload_class="matmul"),
    )
    held_decision = policy.decide(
        SystemState(
            ts_ns=2,
            gpu_uuid="GPU-1",
            current_temp_c=56.0,
            predicted_temp_c=55.0,
            uncertainty_c=0.0,
            throttle_active=False,
            thermal_debt_c_s=0.0,
        ),
        JobDescriptor(job_id="job-2", workload_class="matmul"),
    )
    released_decision = policy.decide(
        SystemState(
            ts_ns=3,
            gpu_uuid="GPU-1",
            current_temp_c=55.0,
            predicted_temp_c=55.0,
            uncertainty_c=0.0,
            throttle_active=False,
            thermal_debt_c_s=0.0,
        ),
        JobDescriptor(job_id="job-3", workload_class="matmul"),
    )

    assert held_decision.reason == "hysteresis guard"
    assert released_decision.decision == "admit"


def test_thermal_credit_can_always_admit_cooling_class() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            safe_temp_limit_c=60.0,
            default_job_cost_c=0.0,
            max_delay_ms=3000,
            always_admit_classes={"memory"},
        )
    )
    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=58.0,
        predicted_temp_c=61.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=0.0,
    )

    decision = policy.decide(state, JobDescriptor(job_id="job-1", workload_class="memory"))

    assert decision.decision == "admit"
    assert decision.reason == "always-admit workload class"


def test_thermal_credit_always_admit_does_not_override_throttle() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            max_delay_ms=3000,
            always_admit_classes={"memory"},
        )
    )
    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=58.0,
        predicted_temp_c=55.0,
        uncertainty_c=0.0,
        throttle_active=True,
        thermal_debt_c_s=0.0,
    )

    decision = policy.decide(state, JobDescriptor(job_id="job-1", workload_class="memory"))

    assert decision.decision == "delay"
    assert decision.reason == "already throttling"


def test_thermal_credit_can_conditionally_admit_cooling_class_below_temp_limit() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            safe_temp_limit_c=60.0,
            default_job_cost_c=0.0,
            cooling_admit_classes={"memory"},
            cooling_admit_temp_limit_c=60.0,
        )
    )
    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=59.0,
        predicted_temp_c=65.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=0.0,
    )

    decision = policy.decide(state, JobDescriptor(job_id="job-1", workload_class="memory"))

    assert decision.decision == "admit"
    assert decision.reason == "conditional cooling-class admit"


def test_thermal_credit_conditional_cooling_admit_does_not_apply_above_temp_limit() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            safe_temp_limit_c=60.0,
            default_job_cost_c=0.0,
            cooling_admit_classes={"memory"},
            cooling_admit_temp_limit_c=60.0,
            max_delay_ms=3000,
        )
    )
    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=61.0,
        predicted_temp_c=65.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=0.0,
    )

    decision = policy.decide(state, JobDescriptor(job_id="job-1", workload_class="memory"))

    assert decision.decision == "delay"
    assert decision.reason == "thermal credit negative"


def test_thermal_credit_can_conditionally_admit_cooling_class_by_slope() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            safe_temp_limit_c=60.0,
            default_job_cost_c=0.0,
            cooling_admit_classes={"memory"},
            cooling_admit_max_slope_c_per_sec=0.0,
        )
    )
    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=61.0,
        predicted_temp_c=65.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=0.0,
        metadata={"temperature_slope_c_per_sec": -0.1},
    )

    decision = policy.decide(state, JobDescriptor(job_id="job-1", workload_class="memory"))

    assert decision.decision == "admit"
    assert decision.reason == "conditional cooling-class admit"
    assert decision.metadata["temperature_slope_c_per_sec"] == -0.1


def test_thermal_credit_conditional_cooling_admit_blocks_warming_slope() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            safe_temp_limit_c=60.0,
            default_job_cost_c=0.0,
            cooling_admit_classes={"memory"},
            cooling_admit_max_slope_c_per_sec=0.0,
            max_delay_ms=3000,
        )
    )
    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=59.0,
        predicted_temp_c=65.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=0.0,
        metadata={"temperature_slope_c_per_sec": 0.1},
    )

    decision = policy.decide(state, JobDescriptor(job_id="job-1", workload_class="memory"))

    assert decision.decision == "delay"
    assert decision.reason == "thermal credit negative"


def test_thermal_credit_can_conditionally_admit_cooling_class_after_hot_class() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            safe_temp_limit_c=60.0,
            default_job_cost_c=0.0,
            cooling_admit_classes={"memory"},
            cooling_admit_after_classes={"matmul"},
        )
    )
    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=61.0,
        predicted_temp_c=65.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=0.0,
    )

    decision = policy.decide(
        state,
        JobDescriptor(
            job_id="job-1",
            workload_class="memory",
            metadata={"previous_phase_class": "matmul"},
        ),
    )

    assert decision.decision == "admit"
    assert decision.reason == "conditional cooling-class admit"
    assert decision.metadata["previous_phase_class"] == "matmul"


def test_thermal_credit_phase_cooling_admit_blocks_wrong_previous_class() -> None:
    policy = ThermalCreditPolicy(
        ThermalCreditConfig(
            safe_temp_limit_c=60.0,
            default_job_cost_c=0.0,
            cooling_admit_classes={"memory"},
            cooling_admit_after_classes={"matmul"},
            max_delay_ms=3000,
        )
    )
    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-1",
        current_temp_c=61.0,
        predicted_temp_c=65.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=0.0,
    )

    decision = policy.decide(
        state,
        JobDescriptor(
            job_id="job-1",
            workload_class="memory",
            metadata={"previous_phase_class": "memory"},
        ),
    )

    assert decision.decision == "delay"
    assert decision.reason == "thermal credit negative"
