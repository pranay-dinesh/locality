from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

from locality.config import (
    LlmServingExperimentConfig,
    LlmServingRequestConfig,
    LlmServingSchedulerConfig,
    LlmServingThermalConfig,
)
from locality.control.policy_base import ControlDecision, SystemState
from locality.experiments.llm_serving_sim import (
    PhaseWorkItem,
    RequestSpec,
    ScheduledPhase,
    _LlmServingSimulator,
    generate_request_trace,
    run_llm_serving_experiment,
)
from locality.telemetry.storage import (
    connect,
    fetch_controller_decisions,
    fetch_gpu_samples,
    fetch_workload_events,
)


def _small_config(tmp_path: Path) -> LlmServingExperimentConfig:
    return LlmServingExperimentConfig(
        experiment_name="llm-serving-test",
        output_db=tmp_path / "llm_serving.sqlite",
        out_dir=tmp_path / "llm_serving_report",
        random_seed=11,
        policies=["fifo", "reactive-threshold", "thermal-credit"],
        request=LlmServingRequestConfig(
            arrival_rate_rps=2.0,
            duration_sec=5.0,
            max_requests=6,
            prompt_tokens_min=64,
            prompt_tokens_max=96,
            output_tokens_min=16,
            output_tokens_max=24,
            slo_ms=5000.0,
            drain_timeout_sec=10.0,
        ),
        thermal=LlmServingThermalConfig(
            initial_temp_c=55.0,
            safe_temp_limit_c=65.0,
            debt_threshold_c=62.0,
            throttle_temp_c=75.0,
            prefill_tokens_per_sec=500.0,
            decode_tokens_per_sec=120.0,
            decode_chunk_tokens=8,
            sample_interval_sec=0.25,
        ),
        scheduler=LlmServingSchedulerConfig(
            reactive_delay_ms=100,
            thermal_credit_min_delay_ms=50,
            thermal_credit_max_delay_ms=200,
            thermal_credit_prefill_cost_c=1.0,
            thermal_credit_decode_cost_c=0.1,
            prediction_horizon_sec=3.0,
            uncertainty_margin_c=0.0,
        ),
    )


def test_generate_request_trace_is_deterministic(tmp_path: Path) -> None:
    config = _small_config(tmp_path)

    first = generate_request_trace(config)
    second = generate_request_trace(config)

    assert first == second
    assert config.request.max_requests is not None
    assert len(first) <= config.request.max_requests
    assert all(request.arrival_sec < config.request.duration_sec for request in first)


def test_llm_serving_prediction_uses_rc_exponential_cooling(tmp_path: Path) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "thermal": LlmServingThermalConfig(
                ambient_temp_c=40.0,
                initial_temp_c=60.0,
                idle_power_w=40.0,
                heat_gain_c_per_s_at_100w=1.0,
                cooling_coeff_per_sec=0.1,
            ),
            "scheduler": LlmServingSchedulerConfig(
                prediction_horizon_sec=10.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="temp-aware",
        request_trace=[],
        base_ns=1_700_000_000_000_000_000,
    )

    predicted_temp_c = simulator._predicted_temp_after(
        duration_sec=10.0,
        power_w=config.thermal.idle_power_w,
    )
    state = simulator._system_state()

    assert math.isclose(
        predicted_temp_c,
        40.0 + (20.0 * math.exp(-1.0)),
        rel_tol=1e-6,
    )
    assert state.metadata["prediction_model"] == "rc_exponential"
    assert math.isclose(
        state.predicted_temp_c or 0.0,
        predicted_temp_c,
        rel_tol=1e-6,
    )


def test_llm_serving_throttle_hysteresis_releases_below_band(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "thermal": LlmServingThermalConfig(
                ambient_temp_c=60.0,
                initial_temp_c=66.0,
                throttle_temp_c=65.0,
                throttle_hysteresis_c=3.0,
                idle_power_w=0.0,
                decode_tokens_per_sec=120.0,
                decode_chunk_tokens=8,
                cooling_coeff_per_sec=0.5,
                heat_gain_c_per_s_at_100w=0.0,
                sample_interval_sec=0.5,
                throttle_slowdown_factor=1.5,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="fifo",
        request_trace=[],
        base_ns=1_700_000_000_000_000_000,
    )
    item = PhaseWorkItem(
        request_id="req-hysteresis",
        phase_type="decode",
        ready_sec=0.0,
        sequence=1,
        output_tokens=8,
    )
    base_duration_sec = (
        config.thermal.decode_base_ms / 1000.0
    ) + (item.output_tokens / config.thermal.decode_tokens_per_sec)

    assert simulator.thermal_model.throttle_active

    simulator.thermal_model.advance(duration_sec=1.0, power_w=0.0, utilization_pct=0.0)

    assert 62.0 < simulator.thermal_model.temp_c < 65.0
    assert simulator.thermal_model.throttle_active
    assert math.isclose(
        simulator._phase_duration_sec(item),
        base_duration_sec * config.thermal.throttle_slowdown_factor,
    )

    simulator.thermal_model.advance(duration_sec=2.0, power_w=0.0, utilization_pct=0.0)

    assert simulator.thermal_model.temp_c < 62.0
    assert not simulator.thermal_model.throttle_active
    assert math.isclose(simulator._phase_duration_sec(item), base_duration_sec)

    summary = simulator._summary()

    assert summary["thermal"]["throttle_hysteresis_c"] == 3.0
    assert summary["thermal"]["throttle_release_temp_c"] == 62.0
    assert summary["thermal"]["throttle_residency_sec"] > 0.0


def test_llm_serving_experiment_writes_reports_and_telemetry(tmp_path: Path) -> None:
    config = _small_config(tmp_path)

    result = run_llm_serving_experiment(config)

    assert len(result.policy_results) == 3
    assert result.comparison["reference_policy"] == "reactive-threshold"
    assert (config.out_dir / "serving_comparison.json").exists()
    assert (config.out_dir / "serving_comparison.md").exists()
    assert (config.out_dir / "serving_goodput.png").exists()

    thermal_credit = next(
        policy_result
        for policy_result in result.policy_results
        if policy_result.policy_name == "thermal-credit"
    )
    assert thermal_credit.summary["completed_request_count"] > 0
    assert thermal_credit.summary["latency_ms"]["p95"] is not None
    assert thermal_credit.summary["energy"]["joules_per_output_token"] is not None
    assert (
        thermal_credit.summary["facility"]["facility_joules_per_output_token"]
        is not None
    )
    assert thermal_credit.summary["facility"]["water_ml_per_output_token"] is not None
    assert (
        thermal_credit.summary["facility"]["good_output_tokens_per_facility_kwh"]
        is not None
    )
    assert thermal_credit.summary["facility"]["good_output_tokens_per_liter"] is not None
    assert (thermal_credit.report_dir / "summary.json").exists()
    assert (thermal_credit.report_dir / "serving_summary.json").exists()

    with connect(config.output_db) as conn:
        samples = fetch_gpu_samples(conn, thermal_credit.run_id)
        events = fetch_workload_events(conn, thermal_credit.run_id)
        decisions = fetch_controller_decisions(conn, thermal_credit.run_id)

    assert samples
    assert any(event["event_type"] == "request_arrival" for event in events)
    assert any(event["event_type"] == "request_end" for event in events)
    assert decisions

    comparison = json.loads(
        (config.out_dir / "serving_comparison.json").read_text(encoding="utf-8")
    )
    assert comparison["hypothesis_result"]["verdict"] in {
        "supports",
        "not-supported",
        "inconclusive",
    }


def test_llm_serving_facility_model_uses_ambient_and_hotspot_excess(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["fifo"],
            "thermal": LlmServingThermalConfig(
                ambient_temp_c=45.0,
                initial_temp_c=63.0,
                safe_temp_limit_c=70.0,
                debt_threshold_c=55.0,
                throttle_temp_c=90.0,
                prefill_tokens_per_sec=500.0,
                decode_tokens_per_sec=120.0,
                decode_chunk_tokens=8,
                facility_pue=1.20,
                facility_wue_l_per_kwh=1.0,
                facility_ambient_ref_c=20.0,
                facility_pue_per_c_above_ref=0.003,
                facility_pue_per_hotspot_c=0.010,
                facility_wue_per_c_above_ref_l_per_kwh=0.015,
                facility_wue_per_hotspot_c_l_per_kwh=0.030,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="fifo",
        request_trace=[RequestSpec("req-hot", 0.0, 96, 16)],
        base_ns=1_700_000_000_000_000_000,
    )

    summary = simulator.run()

    assert summary["facility"]["ambient_excess_c"] == 25.0
    assert summary["thermal"]["avg_hotspot_excess_c"] > 0.0
    assert summary["facility"]["effective_pue"] > summary["facility"]["base_pue"]
    assert (
        summary["facility"]["effective_wue_l_per_kwh"]
        > summary["facility"]["base_wue_l_per_kwh"]
    )
    assert summary["facility"]["water_ml_per_output_token"] is not None
    assert summary["facility"]["good_output_tokens_per_facility_kwh"] is not None
    assert summary["facility"]["good_output_tokens_per_liter"] is not None


def test_thermal_credit_scheduler_uses_decode_when_prefill_lacks_credit(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-credit"],
            "thermal": LlmServingThermalConfig(
                initial_temp_c=75.0,
                safe_temp_limit_c=76.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_min_delay_ms=50,
                thermal_credit_max_delay_ms=200,
                thermal_credit_prefill_cost_c=1.25,
                thermal_credit_decode_cost_c=0.20,
                thermal_credit_debt_penalty_coeff=0.0,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-credit",
        request_trace=[],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-prefill",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=512,
        ),
        PhaseWorkItem(
            request_id="req-decode",
            phase_type="decode",
            ready_sec=0.0,
            sequence=2,
            output_tokens=8,
            previous_phase_type="prefill",
        ),
    ]

    scheduled = simulator._schedule_next_phase()

    assert scheduled.item.phase_type == "decode"
    assert simulator.decisions[0].job_id == "req-prefill-prefill-0"
    assert simulator.decisions[0].decision == "delay"
    assert simulator.decisions[1].job_id == "req-decode-decode-0"
    assert simulator.decisions[1].decision == "admit"


def test_thermal_headroom_mpc_uses_action_temperature_before_horizon(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                ambient_temp_c=45.0,
                initial_temp_c=59.0,
                safe_temp_limit_c=60.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_power_w=245.0,
                prefill_tokens_per_sec=5000.0,
                prefill_base_ms=0.0,
                heat_gain_c_per_s_at_100w=1.0,
                cooling_coeff_per_sec=0.0,
                sample_interval_sec=0.25,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_min_delay_ms=50,
                thermal_credit_max_delay_ms=200,
                thermal_credit_prefill_cost_c=1.0,
                thermal_credit_decode_cost_c=0.1,
                thermal_credit_debt_penalty_coeff=0.0,
                thermal_headroom_mpc_unlock_prefill_value_c=0.0,
                prediction_horizon_sec=4.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[RequestSpec("req-short", 0.0, 512, 8)],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator.thermal_model.advance(
        duration_sec=0.1,
        power_w=config.thermal.prefill_power_w,
        utilization_pct=92.0,
    )
    item = PhaseWorkItem(
        request_id="req-short",
        phase_type="prefill",
        ready_sec=0.0,
        sequence=1,
        prompt_tokens=32,
    )

    decision = simulator._decide(item)

    assert decision.decision == "admit"
    assert decision.metadata["phase_predicted_temp_c"] <= config.thermal.safe_temp_limit_c
    assert decision.metadata["horizon_predicted_temp_c"] > config.thermal.safe_temp_limit_c


def test_thermal_headroom_mpc_prefers_prefill_that_unlocks_decode(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.0,
                safe_temp_limit_c=70.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                max_decode_batch_size=2,
                prefill_tokens_per_sec=500.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_min_delay_ms=50,
                thermal_credit_max_delay_ms=200,
                thermal_credit_prefill_cost_c=1.0,
                thermal_credit_decode_cost_c=0.1,
                thermal_credit_debt_penalty_coeff=0.0,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[
            RequestSpec("req-final", 0.0, 128, 8),
            RequestSpec("req-long", 0.0, 4096, 8),
        ],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator._arrival_cursor = 2
    simulator.requests["req-final"].prefill_tokens_completed = 64
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-long",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=64,
        ),
        PhaseWorkItem(
            request_id="req-final",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=2,
            prompt_tokens=64,
            chunk_index=1,
            previous_phase_type="prefill",
        ),
    ]

    scheduled = simulator._schedule_next_phase()

    assert scheduled.item.job_id == "req-final-prefill-1"
    assert scheduled.decision is not None
    assert scheduled.decision.metadata["unlocks_decode"] is True


def test_thermal_headroom_mpc_prefill_utility_prefers_more_future_decode(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                initial_temp_c=50.0,
                safe_temp_limit_c=70.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                max_decode_batch_size=2,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_prefill_cost_c=0.1,
                thermal_credit_debt_penalty_coeff=0.0,
                thermal_headroom_mpc_prefill_utility_score_weight=5.0,
                thermal_headroom_mpc_prefill_utility_debt_epsilon_c_s=8.0,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[
            RequestSpec("req-short-output", 0.0, 64, 8),
            RequestSpec("req-long-output", 0.0, 64, 128),
        ],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator._arrival_cursor = 2
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-short-output",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=64,
        ),
        PhaseWorkItem(
            request_id="req-long-output",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=2,
            prompt_tokens=64,
        ),
    ]

    scheduled = simulator._schedule_next_phase()

    assert scheduled.item.request_id == "req-long-output"
    assert scheduled.decision is not None
    assert scheduled.decision.metadata["prefill_future_decode_units"] == 16.0
    assert scheduled.decision.metadata["prefill_imminent_decode_units"] == 2.0
    assert scheduled.decision.metadata["prefill_utility_per_debt"] > 0.0


def test_thermal_headroom_mpc_prefill_utility_prefers_urgent_decode_unlock(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                initial_temp_c=50.0,
                safe_temp_limit_c=70.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                max_decode_batch_size=4,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_prefill_cost_c=0.1,
                thermal_credit_debt_penalty_coeff=0.0,
                thermal_headroom_mpc_prefill_utility_score_weight=5.0,
                thermal_headroom_mpc_prefill_utility_deadline_weight=5.0,
                thermal_headroom_mpc_prefill_utility_debt_epsilon_c_s=8.0,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[
            RequestSpec("req-loose", 0.0, 64, 32),
            RequestSpec("req-urgent", -9.0, 64, 32),
        ],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator._arrival_cursor = 2
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-loose",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=64,
        ),
        PhaseWorkItem(
            request_id="req-urgent",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=2,
            prompt_tokens=64,
        ),
    ]

    scheduled = simulator._schedule_next_phase()

    assert scheduled.item.request_id == "req-urgent"
    assert scheduled.decision is not None
    assert scheduled.decision.metadata["prefill_imminent_decode_units"] == 4.0
    assert scheduled.decision.metadata["prefill_deadline_urgency"] > 0.25
    assert (
        scheduled.decision.metadata["prefill_deadline_utility_units"]
        > scheduled.decision.metadata["prefill_imminent_decode_units"]
    )


def test_thermal_headroom_mpc_max_weight_prefers_deadline_pressure(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                initial_temp_c=50.0,
                safe_temp_limit_c=70.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_prefill_cost_c=0.1,
                thermal_credit_debt_penalty_coeff=0.0,
                thermal_headroom_mpc_score_mode="max_weight",
                thermal_headroom_mpc_max_weight_phase_value=0.0,
                thermal_headroom_mpc_max_weight_queue=0.0,
                thermal_headroom_mpc_max_weight_deadline=10.0,
                thermal_headroom_mpc_max_weight_headroom=0.0,
                thermal_headroom_mpc_max_weight_debt=0.0,
                thermal_headroom_mpc_max_weight_energy=0.0,
                thermal_headroom_mpc_prefill_utility_score_weight=0.0,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[
            RequestSpec("req-loose", 0.0, 64, 32),
            RequestSpec("req-urgent", -9.0, 64, 32),
        ],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator._arrival_cursor = 2
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-loose",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=64,
        ),
        PhaseWorkItem(
            request_id="req-urgent",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=2,
            prompt_tokens=64,
        ),
    ]

    scheduled = simulator._schedule_next_phase()

    assert scheduled.item.request_id == "req-urgent"
    assert scheduled.decision is not None
    assert scheduled.decision.metadata["max_weight_deadline_pressure"] > 0.8
    assert "max_weight_score" in scheduled.decision.metadata


def test_thermal_headroom_mpc_virtual_queue_updates_from_deadline_pressure(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                initial_temp_c=50.0,
                safe_temp_limit_c=70.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_prefill_cost_c=0.1,
                thermal_credit_debt_penalty_coeff=0.0,
                thermal_headroom_mpc_score_mode="virtual_queue",
                thermal_headroom_mpc_vq_decay=0.5,
                thermal_headroom_mpc_vq_slo_target=0.0,
                thermal_headroom_mpc_vq_debt_target_c_s=999.0,
                thermal_headroom_mpc_vq_energy_target_w=999.0,
                thermal_headroom_mpc_max_weight_phase_value=0.0,
                thermal_headroom_mpc_max_weight_queue=0.0,
                thermal_headroom_mpc_max_weight_deadline=0.0,
                thermal_headroom_mpc_vq_slo_weight=10.0,
                thermal_headroom_mpc_max_weight_headroom=0.0,
                thermal_headroom_mpc_max_weight_debt=0.0,
                thermal_headroom_mpc_max_weight_energy=0.0,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[
            RequestSpec("req-loose", 0.0, 64, 32),
            RequestSpec("req-urgent", -9.0, 64, 32),
        ],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator._arrival_cursor = 2
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-loose",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=64,
        ),
        PhaseWorkItem(
            request_id="req-urgent",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=2,
            prompt_tokens=64,
        ),
    ]

    scheduled = simulator._schedule_next_phase()

    assert scheduled.item.request_id == "req-urgent"
    assert scheduled.decision is not None
    assert simulator._mpc_virtual_queue_update_count == 1
    assert simulator._mpc_vq_slo > 0.8
    assert scheduled.decision.metadata["virtual_queue_slo"] == simulator._mpc_vq_slo
    assert "virtual_queue_score" in scheduled.decision.metadata


def test_thermal_headroom_mpc_power_cap_executes_instead_of_delay(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "thermal": LlmServingThermalConfig(
                ambient_temp_c=60.0,
                initial_temp_c=61.0,
                safe_temp_limit_c=61.08,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_power_w=245.0,
                prefill_tokens_per_sec=500.0,
                prefill_chunk_tokens=64,
                heat_gain_c_per_s_at_100w=0.50,
                cooling_coeff_per_sec=0.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_prefill_cost_c=0.1,
                thermal_credit_debt_penalty_coeff=0.0,
                thermal_headroom_mpc_nonfinal_prefill_value_c=1.0,
                thermal_headroom_mpc_power_capping=True,
                thermal_headroom_mpc_power_cap_min_fraction=0.1,
                thermal_headroom_mpc_power_cap_speed_exponent=0.3,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[RequestSpec("req-capped", 0.0, 128, 8)],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator._arrival_cursor = 1
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-capped",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=64,
        ),
    ]

    scheduled = simulator._schedule_next_phase()
    simulator._run_scheduled_phase(scheduled)
    summary = simulator._summary()
    prefill_start_event = next(
        event
        for event in simulator.events
        if event.event_type == "job_start" and event.workload_class == "prefill"
    )

    assert scheduled.decision is not None
    assert scheduled.decision.decision == "admit"
    assert scheduled.decision.reason == "mpc power-capped action fits thermal envelope"
    assert scheduled.decision.metadata["phase_predicted_temp_c"] > 61.08
    assert scheduled.decision.metadata["power_capped_predicted_temp_c"] <= 61.08
    assert scheduled.decision.metadata["power_capped_power_w"] < 245.0
    assert prefill_start_event.metadata["power_capped_execution"] is True
    assert summary["controller"]["mpc_power_capped_phase_count"] == 1


def test_power_cap_only_executes_capped_fifo_action(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["power-cap-only"],
            "thermal": LlmServingThermalConfig(
                ambient_temp_c=60.0,
                initial_temp_c=61.0,
                safe_temp_limit_c=61.08,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_power_w=245.0,
                prefill_tokens_per_sec=500.0,
                prefill_chunk_tokens=64,
                heat_gain_c_per_s_at_100w=0.50,
                cooling_coeff_per_sec=0.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_headroom_mpc_power_capping=True,
                thermal_headroom_mpc_power_cap_min_fraction=0.1,
                thermal_headroom_mpc_power_cap_speed_exponent=0.3,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="power-cap-only",
        request_trace=[RequestSpec("req-power-cap-only", 0.0, 128, 8)],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator._arrival_cursor = 1
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-power-cap-only",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=64,
        ),
    ]

    scheduled = simulator._schedule_next_phase()
    simulator._run_scheduled_phase(scheduled)
    summary = simulator._summary()
    prefill_start_event = next(
        event
        for event in simulator.events
        if event.event_type == "job_start" and event.workload_class == "prefill"
    )

    assert scheduled.decision is not None
    assert scheduled.decision.decision == "admit"
    assert scheduled.decision.reason == (
        "power-cap-only capped action fits thermal envelope"
    )
    assert scheduled.decision.metadata["decision_model"] == "power_cap_only"
    assert scheduled.decision.metadata["phase_predicted_temp_c"] > 61.08
    assert scheduled.decision.metadata["power_capped_predicted_temp_c"] <= 61.08
    assert prefill_start_event.metadata["power_capped_execution"] is True
    assert summary["controller"]["power_capped_phase_count"] == 1
    assert summary["controller"]["mpc_power_capped_phase_count"] == 0


def test_thermal_headroom_mpc_fifo_power_cap_bypass_can_preempt_decode(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                ambient_temp_c=60.0,
                initial_temp_c=61.0,
                safe_temp_limit_c=61.08,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                idle_power_w=45.0,
                prefill_power_w=245.0,
                decode_power_w=55.0,
                prefill_tokens_per_sec=500.0,
                decode_tokens_per_sec=120.0,
                prefill_chunk_tokens=64,
                max_decode_batch_size=2,
                heat_gain_c_per_s_at_100w=0.50,
                cooling_coeff_per_sec=0.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_prefill_cost_c=0.1,
                thermal_credit_decode_cost_c=0.1,
                thermal_credit_debt_penalty_coeff=0.0,
                thermal_headroom_mpc_power_capping=True,
                thermal_headroom_mpc_power_cap_min_fraction=0.1,
                thermal_headroom_mpc_power_cap_speed_exponent=0.3,
                thermal_headroom_mpc_fifo_power_cap_bypass=True,
                thermal_headroom_mpc_fifo_power_cap_min_deadline_pressure=0.5,
                thermal_headroom_mpc_fifo_power_cap_max_bypasses=1,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[
            RequestSpec("req-urgent-prefill", 0.0, 64, 8),
            RequestSpec("req-fresh-decode", 7.5, 128, 8),
        ],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator.thermal_model.advance(
        duration_sec=8.0,
        power_w=config.thermal.idle_power_w,
        utilization_pct=0.0,
    )
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-urgent-prefill",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=64,
        ),
        PhaseWorkItem(
            request_id="req-fresh-decode",
            phase_type="decode",
            ready_sec=8.0,
            sequence=2,
            output_tokens=8,
            previous_phase_type="prefill",
        ),
    ]

    scheduled = simulator._schedule_next_phase()

    assert scheduled.item.request_id == "req-urgent-prefill"
    assert scheduled.decision is not None
    assert scheduled.decision.metadata["mpc_fifo_power_cap_bypass"] is True
    assert scheduled.decision.metadata["power_capped_execution"] is True
    assert scheduled.decision.metadata["decision_model"] == "power_cap_only"
    assert simulator._mpc_fifo_power_cap_bypass_count == 1
    simulator._run_phase(scheduled.item, scheduled.decision)
    start_event = next(
        event
        for event in simulator.events
        if event.event_type == "job_start" and event.job_id == scheduled.item.job_id
    )
    assert start_event.metadata["mpc_fifo_power_cap_bypass"] is True
    assert "mpc_fifo_power_cap_utility_per_debt" in start_event.metadata

    capped_out_schedule = simulator._schedule_next_phase()

    assert capped_out_schedule.item.phase_type == "decode"
    assert simulator._mpc_fifo_power_cap_bypass_count == 1


def test_thermal_headroom_mpc_fifo_power_cap_bypass_requires_utility_density(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                ambient_temp_c=60.0,
                initial_temp_c=61.0,
                safe_temp_limit_c=61.08,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                idle_power_w=45.0,
                prefill_power_w=245.0,
                decode_power_w=55.0,
                prefill_tokens_per_sec=500.0,
                decode_tokens_per_sec=120.0,
                prefill_chunk_tokens=64,
                max_decode_batch_size=2,
                heat_gain_c_per_s_at_100w=0.50,
                cooling_coeff_per_sec=0.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_prefill_cost_c=0.1,
                thermal_credit_decode_cost_c=0.1,
                thermal_credit_debt_penalty_coeff=0.0,
                thermal_headroom_mpc_power_capping=True,
                thermal_headroom_mpc_power_cap_min_fraction=0.1,
                thermal_headroom_mpc_power_cap_speed_exponent=0.3,
                thermal_headroom_mpc_fifo_power_cap_bypass=True,
                thermal_headroom_mpc_fifo_power_cap_min_deadline_pressure=0.5,
                thermal_headroom_mpc_fifo_power_cap_min_utility_ratio=999.0,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[
            RequestSpec("req-urgent-prefill", 0.0, 64, 8),
            RequestSpec("req-fresh-decode", 7.5, 128, 8),
        ],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator.thermal_model.advance(
        duration_sec=8.0,
        power_w=config.thermal.idle_power_w,
        utilization_pct=0.0,
    )
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-urgent-prefill",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=64,
        ),
        PhaseWorkItem(
            request_id="req-fresh-decode",
            phase_type="decode",
            ready_sec=8.0,
            sequence=2,
            output_tokens=8,
            previous_phase_type="prefill",
        ),
    ]

    scheduled = simulator._schedule_next_phase()

    assert scheduled.item.phase_type == "decode"
    assert simulator._mpc_fifo_power_cap_bypass_count == 0


def test_thermal_headroom_mpc_blocked_decode_power_cap_bypass_preempts_prefill(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.0,
                safe_temp_limit_c=80.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                prefill_tokens_per_sec=500.0,
                decode_tokens_per_sec=120.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_headroom_mpc_blocked_decode_power_cap_bypass=True,
                thermal_headroom_mpc_blocked_decode_power_cap_min_utility_ratio=0.0,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[
            RequestSpec("req-prefill", 0.0, 192, 8),
            RequestSpec("req-decode", 0.0, 64, 64),
        ],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator._arrival_cursor = 2
    simulator.requests["req-decode"].prefill_tokens_completed = 64
    prefill_item = PhaseWorkItem(
        request_id="req-prefill",
        phase_type="prefill",
        ready_sec=0.0,
        sequence=1,
        prompt_tokens=64,
    )
    decode_item = PhaseWorkItem(
        request_id="req-decode",
        phase_type="decode",
        ready_sec=0.0,
        sequence=2,
        output_tokens=8,
        previous_phase_type="prefill",
    )
    prefill_decision = simulator._decide(prefill_item, record=False)
    delayed_decode_decision = ControlDecision(
        decision="delay",
        delay_ms=500,
        reason="synthetic blocked decode",
        metadata={
            "phase_key": "decode",
            "workload_class": "decode",
            "predicted_debt_growth_c_s": 10.0,
            "phase_energy_j": 100.0,
        },
    )
    capped_decode_decision = ControlDecision(
        decision="admit",
        reason="synthetic capped decode",
        metadata={
            "phase_key": "decode",
            "workload_class": "decode",
            "power_capped_execution": True,
            "power_capped_predicted_debt_growth_c_s": 0.1,
            "predicted_debt_growth_c_s": 10.0,
            "phase_energy_j": 10.0,
        },
    )

    def capped_decode(
        item: PhaseWorkItem,
        *,
        record: bool = True,
    ) -> ControlDecision:
        assert item == decode_item
        assert record is False
        return capped_decode_decision

    simulator._decide_power_cap_only = capped_decode  # type: ignore[method-assign]
    bypass = simulator._thermal_headroom_mpc_blocked_decode_power_cap_bypass(
        selected_prefill=(prefill_item, prefill_decision, 1.0),
        delayed=[(decode_item, delayed_decode_decision, -1.0)],
    )

    assert bypass is not None
    assert bypass.item == decode_item
    assert bypass.decision is not None
    assert bypass.decision.metadata["mpc_blocked_decode_power_cap_bypass"] is True
    assert bypass.decision.metadata["mpc_blocked_decode_original_delay_reason"] == (
        "synthetic blocked decode"
    )
    assert bypass.decision.metadata["mpc_blocked_decode_selected_prefill_job_id"] == (
        prefill_item.job_id
    )
    assert (
        bypass.decision.metadata["mpc_blocked_decode_utility_per_debt"]
        >= bypass.decision.metadata["mpc_blocked_decode_prefill_utility_per_debt"]
        * config.scheduler.thermal_headroom_mpc_blocked_decode_power_cap_min_utility_ratio
    )


def test_thermal_headroom_mpc_decode_cooling_recovery_delays_for_decode(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.0,
                safe_temp_limit_c=80.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                prefill_tokens_per_sec=500.0,
                decode_tokens_per_sec=120.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_headroom_mpc_decode_cooling_recovery=True,
                thermal_headroom_mpc_decode_cooling_recovery_max_delay_ms=500,
                thermal_headroom_mpc_decode_cooling_recovery_min_utility_ratio=0.0,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[
            RequestSpec("req-prefill", 0.0, 192, 8),
            RequestSpec("req-decode", 0.0, 64, 64),
        ],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator._arrival_cursor = 2
    simulator.requests["req-decode"].prefill_tokens_completed = 64
    prefill_item = PhaseWorkItem(
        request_id="req-prefill",
        phase_type="prefill",
        ready_sec=0.0,
        sequence=1,
        prompt_tokens=64,
    )
    decode_item = PhaseWorkItem(
        request_id="req-decode",
        phase_type="decode",
        ready_sec=0.0,
        sequence=2,
        output_tokens=8,
        previous_phase_type="prefill",
    )
    prefill_decision = simulator._decide(prefill_item, record=False)
    delayed_decode_decision = ControlDecision(
        decision="delay",
        delay_ms=500,
        reason="synthetic blocked decode",
        metadata={"phase_key": "decode", "workload_class": "decode"},
    )

    def recovery_plan(
        item: PhaseWorkItem,
        *,
        delayed_decodes: list[tuple[PhaseWorkItem, ControlDecision, float]],
    ) -> dict[str, float] | None:
        assert item == decode_item
        assert len(delayed_decodes) == 1
        return {
            "delay_sec": 0.2,
            "power_w": 80.0,
            "duration_sec": 0.1,
            "speed_scale": 0.5,
            "batch_planning": 0.0,
            "batch_size": 1.0,
            "batch_tokens": 8.0,
            "start_temp_c": 60.0,
            "predicted_temp_c": 61.0,
            "effective_predicted_temp_c": 61.0,
            "safe_limit_c": 80.0,
            "predicted_debt_growth_c_s": 0.0,
            "power_capped_execution": 1.0,
            "delay_cost_c_s": 0.2,
            "debt_cost_c_s": 0.25,
            "cost_c_s": 0.45,
            "utility": 10.0,
            "utility_per_cost": 22.0,
        }

    simulator._thermal_headroom_mpc_decode_cooling_recovery_plan = recovery_plan  # type: ignore[method-assign]
    schedule = simulator._thermal_headroom_mpc_decode_cooling_recovery_schedule(
        selected_prefill=(prefill_item, prefill_decision, 1.0),
        delayed=[(decode_item, delayed_decode_decision, -1.0)],
    )

    assert schedule is not None
    assert schedule.item == decode_item
    assert schedule.delay_sec == 0.2
    assert schedule.decision is not None
    assert schedule.decision.decision == "delay"
    assert schedule.decision.metadata["mpc_decode_cooling_recovery_selected"] is True
    assert schedule.decision.metadata["mpc_decode_cooling_recovery_delay_sec"] == 0.2
    assert schedule.decision.metadata["mpc_decode_cooling_recovery_batch_size"] == 1.0
    assert simulator._mpc_decode_cooling_recovery_candidate_count == 1
    assert simulator._mpc_decode_cooling_recovery_feasible_count == 1


def test_thermal_headroom_mpc_decode_cooling_recovery_batch_plan(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                ambient_temp_c=40.0,
                initial_temp_c=55.0,
                safe_temp_limit_c=90.0,
                debt_threshold_c=90.0,
                throttle_temp_c=95.0,
                prefill_chunk_tokens=64,
                decode_tokens_per_sec=120.0,
                decode_chunk_tokens=8,
                max_decode_batch_size=4,
                decode_batch_efficiency=0.75,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_headroom_mpc_power_capping=True,
                thermal_headroom_mpc_decode_cooling_recovery=True,
                thermal_headroom_mpc_decode_cooling_recovery_batch_planning=True,
                thermal_headroom_mpc_decode_cooling_recovery_max_delay_ms=500,
                thermal_headroom_mpc_decode_cooling_recovery_step_ms=100,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    requests = [
        RequestSpec("req-decode-a", 0.0, 64, 64),
        RequestSpec("req-decode-b", 0.0, 64, 64),
        RequestSpec("req-decode-c", 0.0, 64, 64),
    ]
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=requests,
        base_ns=1_700_000_000_000_000_000,
    )
    simulator._arrival_cursor = len(requests)
    for request in requests:
        simulator.requests[request.request_id].prefill_tokens_completed = 64
    decode_items = [
        PhaseWorkItem(
            request_id=request.request_id,
            phase_type="decode",
            ready_sec=0.0,
            sequence=index,
            output_tokens=8,
            previous_phase_type="prefill",
        )
        for index, request in enumerate(requests, start=1)
    ]
    delayed_decodes = [
        (
            item,
            ControlDecision(
                decision="delay",
                delay_ms=500,
                reason="synthetic blocked decode",
                metadata={},
            ),
            -1.0,
        )
        for item in decode_items
    ]

    plan = simulator._thermal_headroom_mpc_decode_cooling_recovery_plan(
        decode_items[0],
        delayed_decodes=delayed_decodes,
    )

    assert plan is not None
    assert plan["batch_planning"] == 1.0
    assert plan["batch_size"] == 3.0
    assert plan["batch_tokens"] == 24.0
    assert plan["utility"] > 1.0


def test_thermal_headroom_mpc_fifo_power_cap_bypass_preserves_decode_backlog(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                ambient_temp_c=60.0,
                initial_temp_c=61.0,
                safe_temp_limit_c=61.08,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                idle_power_w=45.0,
                prefill_power_w=245.0,
                decode_power_w=55.0,
                prefill_tokens_per_sec=500.0,
                decode_tokens_per_sec=120.0,
                prefill_chunk_tokens=64,
                max_decode_batch_size=4,
                heat_gain_c_per_s_at_100w=0.50,
                cooling_coeff_per_sec=0.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_prefill_cost_c=0.1,
                thermal_credit_decode_cost_c=0.1,
                thermal_credit_debt_penalty_coeff=0.0,
                thermal_headroom_mpc_power_capping=True,
                thermal_headroom_mpc_power_cap_min_fraction=0.1,
                thermal_headroom_mpc_power_cap_speed_exponent=0.3,
                thermal_headroom_mpc_fifo_power_cap_bypass=True,
                thermal_headroom_mpc_fifo_power_cap_min_deadline_pressure=0.5,
                thermal_headroom_mpc_fifo_power_cap_min_utility_ratio=0.0,
                thermal_headroom_mpc_fifo_power_cap_max_ready_decodes=1,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[
            RequestSpec("req-urgent-prefill", 0.0, 64, 8),
            RequestSpec("req-decode-a", 7.5, 128, 8),
            RequestSpec("req-decode-b", 7.5, 128, 8),
        ],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator.thermal_model.advance(
        duration_sec=8.0,
        power_w=config.thermal.idle_power_w,
        utilization_pct=0.0,
    )
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-urgent-prefill",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=64,
        ),
        PhaseWorkItem(
            request_id="req-decode-a",
            phase_type="decode",
            ready_sec=8.0,
            sequence=2,
            output_tokens=8,
            previous_phase_type="prefill",
        ),
        PhaseWorkItem(
            request_id="req-decode-b",
            phase_type="decode",
            ready_sec=8.0,
            sequence=3,
            output_tokens=8,
            previous_phase_type="prefill",
        ),
    ]

    scheduled = simulator._schedule_next_phase()

    assert scheduled.item.phase_type == "decode"
    assert simulator._mpc_fifo_power_cap_bypass_count == 0


def test_thermal_headroom_mpc_fifo_power_cap_bypass_respects_decode_pressure(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                ambient_temp_c=60.0,
                initial_temp_c=61.0,
                safe_temp_limit_c=61.08,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                idle_power_w=45.0,
                prefill_power_w=245.0,
                decode_power_w=55.0,
                prefill_tokens_per_sec=500.0,
                decode_tokens_per_sec=120.0,
                prefill_chunk_tokens=64,
                max_decode_batch_size=2,
                heat_gain_c_per_s_at_100w=0.50,
                cooling_coeff_per_sec=0.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_prefill_cost_c=0.1,
                thermal_credit_decode_cost_c=0.1,
                thermal_credit_debt_penalty_coeff=0.0,
                thermal_headroom_mpc_power_capping=True,
                thermal_headroom_mpc_power_cap_min_fraction=0.1,
                thermal_headroom_mpc_power_cap_speed_exponent=0.3,
                thermal_headroom_mpc_fifo_power_cap_bypass=True,
                thermal_headroom_mpc_fifo_power_cap_min_deadline_pressure=0.5,
                thermal_headroom_mpc_fifo_power_cap_min_utility_ratio=0.0,
                thermal_headroom_mpc_fifo_power_cap_max_decode_deadline_pressure=0.5,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[
            RequestSpec("req-urgent-prefill", 0.0, 64, 8),
            RequestSpec("req-urgent-decode", 0.0, 128, 8),
        ],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator.thermal_model.advance(
        duration_sec=8.0,
        power_w=config.thermal.idle_power_w,
        utilization_pct=0.0,
    )
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-urgent-prefill",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=64,
        ),
        PhaseWorkItem(
            request_id="req-urgent-decode",
            phase_type="decode",
            ready_sec=8.0,
            sequence=2,
            output_tokens=8,
            previous_phase_type="prefill",
        ),
    ]

    scheduled = simulator._schedule_next_phase()

    assert scheduled.item.phase_type == "decode"
    assert simulator._mpc_fifo_power_cap_bypass_count == 0


def test_thermal_headroom_mpc_sparse_fifo_power_cap_mode_delegates_fifo(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.0,
                safe_temp_limit_c=65.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_power_w=80.0,
                decode_power_w=80.0,
                prefill_tokens_per_sec=500.0,
                decode_tokens_per_sec=120.0,
                prefill_chunk_tokens=64,
                max_decode_batch_size=2,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_headroom_mpc_sparse_fifo_power_cap_mode=True,
                thermal_headroom_mpc_sparse_fifo_observation_sec=5.0,
                thermal_headroom_mpc_sparse_fifo_max_arrival_rate_rps=0.5,
                thermal_headroom_mpc_sparse_fifo_max_ready_items=3,
                thermal_headroom_mpc_sparse_fifo_full_speed_when_safe=True,
                thermal_headroom_mpc_sparse_fifo_full_speed_margin_c=1.0,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[
            RequestSpec("req-prefill", 0.0, 64, 8),
            RequestSpec("req-decode", 1.0, 64, 8),
        ],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator.thermal_model.advance(
        duration_sec=8.0,
        power_w=config.thermal.idle_power_w,
        utilization_pct=0.0,
    )
    simulator._arrival_cursor = 2
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-prefill",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=64,
        ),
        PhaseWorkItem(
            request_id="req-decode",
            phase_type="decode",
            ready_sec=8.0,
            sequence=2,
            output_tokens=8,
            previous_phase_type="prefill",
        ),
    ]

    scheduled = simulator._schedule_next_phase()

    assert scheduled.item.request_id == "req-prefill"
    assert scheduled.decision is not None
    assert scheduled.decision.metadata["mpc_sparse_fifo_power_cap_mode"] is True
    assert scheduled.decision.metadata["mpc_sparse_fifo_full_speed"] is True
    assert scheduled.decision.metadata["power_capped_execution"] is False
    assert scheduled.decision.metadata["full_speed_temp_source"] == "effective"
    assert scheduled.decision.metadata["full_speed_comparison_temp_c"] == (
        scheduled.decision.metadata["effective_phase_predicted_temp_c"]
    )
    assert scheduled.decision.metadata["mpc_sparse_fifo_observed_arrival_rate_rps"] == (
        0.4
    )
    assert simulator._mpc_sparse_fifo_power_cap_schedule_count == 1
    assert simulator._mpc_sparse_fifo_full_speed_schedule_count == 1


def test_thermal_headroom_mpc_sparse_fifo_full_speed_can_use_raw_prediction(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.0,
                safe_temp_limit_c=65.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_power_w=80.0,
                prefill_tokens_per_sec=500.0,
                prefill_chunk_tokens=64,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_headroom_mpc_sparse_fifo_power_cap_mode=True,
                thermal_headroom_mpc_sparse_fifo_observation_sec=5.0,
                thermal_headroom_mpc_sparse_fifo_max_arrival_rate_rps=0.5,
                thermal_headroom_mpc_sparse_fifo_max_ready_items=3,
                thermal_headroom_mpc_sparse_fifo_full_speed_when_safe=True,
                thermal_headroom_mpc_sparse_fifo_full_speed_temp_source="raw",
                thermal_headroom_mpc_model_margin_c=20.0,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[RequestSpec("req-prefill", 0.0, 64, 8)],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator.thermal_model.advance(
        duration_sec=8.0,
        power_w=config.thermal.idle_power_w,
        utilization_pct=0.0,
    )
    simulator._arrival_cursor = 1
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-prefill",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=64,
        ),
    ]

    scheduled = simulator._schedule_next_phase()

    assert scheduled.item.request_id == "req-prefill"
    assert scheduled.decision is not None
    assert scheduled.decision.decision == "admit"
    assert scheduled.decision.metadata["mpc_sparse_fifo_full_speed"] is True
    assert scheduled.decision.metadata["full_speed_temp_source"] == "raw"
    assert scheduled.decision.metadata["full_speed_comparison_temp_c"] == (
        scheduled.decision.metadata["phase_predicted_temp_c"]
    )
    assert (
        scheduled.decision.metadata["effective_phase_predicted_temp_c"]
        > config.thermal.safe_temp_limit_c
    )


def test_thermal_headroom_mpc_preserves_feasible_decode_over_unlocking_prefill(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.0,
                safe_temp_limit_c=57.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_power_w=80.0,
                decode_power_w=170.0,
                prefill_tokens_per_sec=5000.0,
                decode_tokens_per_sec=80.0,
                prefill_chunk_tokens=64,
                max_decode_batch_size=2,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_prefill_cost_c=0.05,
                thermal_credit_decode_cost_c=0.05,
                thermal_credit_debt_penalty_coeff=0.0,
                thermal_headroom_mpc_unlock_prefill_value_c=4.0,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[
            RequestSpec("req-prefill", 0.0, 64, 8),
            RequestSpec("req-decode", 0.0, 128, 64),
        ],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator._arrival_cursor = 2
    simulator.requests["req-decode"].prefill_tokens_completed = 128
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-prefill",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=64,
        ),
        PhaseWorkItem(
            request_id="req-decode",
            phase_type="decode",
            ready_sec=0.0,
            sequence=2,
            output_tokens=64,
            previous_phase_type="prefill",
        ),
    ]

    scheduled = simulator._schedule_next_phase()
    summary = simulator._summary()

    assert scheduled.item.job_id == "req-decode-decode-0"
    assert scheduled.delay_sec == 0.0
    assert scheduled.decision is not None
    assert scheduled.decision.decision == "admit"
    assert summary["controller"]["mpc_feasible_decode_slot_count"] == 1
    assert summary["controller"]["mpc_decode_preserving_bypass_count"] == 1


def test_thermal_headroom_mpc_grows_thermally_feasible_decode_batch(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                initial_temp_c=50.0,
                safe_temp_limit_c=70.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                decode_power_w=100.0,
                decode_batch_extra_power_w=10.0,
                decode_tokens_per_sec=500.0,
                decode_base_ms=5.0,
                max_decode_batch_size=3,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_decode_cost_c=0.05,
                thermal_credit_debt_penalty_coeff=0.0,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[
            RequestSpec("req-a", 0.0, 64, 8),
            RequestSpec("req-b", 0.0, 64, 8),
            RequestSpec("req-c", 0.0, 64, 8),
        ],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator._arrival_cursor = 3
    for request_id in simulator.requests:
        simulator.requests[request_id].prefill_tokens_completed = 64
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-a",
            phase_type="decode",
            ready_sec=0.0,
            sequence=1,
            output_tokens=8,
            previous_phase_type="prefill",
        ),
        PhaseWorkItem(
            request_id="req-b",
            phase_type="decode",
            ready_sec=0.0,
            sequence=2,
            output_tokens=8,
            previous_phase_type="prefill",
        ),
        PhaseWorkItem(
            request_id="req-c",
            phase_type="decode",
            ready_sec=0.0,
            sequence=3,
            output_tokens=8,
            previous_phase_type="prefill",
        ),
    ]

    scheduled = simulator._schedule_next_phase()
    simulator._run_scheduled_phase(scheduled)
    summary = simulator._summary()

    assert scheduled.item.phase_type == "decode"
    assert scheduled.decision is not None
    assert scheduled.decision.metadata["thermal_feasible_decode_batch_size"] == 3
    assert summary["serving"]["max_observed_decode_batch_size"] == 3
    assert summary["controller"]["mpc_decode_batch_growth_count"] == 2
    assert summary["controller"]["mpc_decode_batch_thermal_reject_count"] == 0


def test_thermal_headroom_mpc_rejects_decode_batch_growth_when_combined_hot(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                ambient_temp_c=44.0,
                initial_temp_c=55.0,
                safe_temp_limit_c=56.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                idle_power_w=45.0,
                decode_power_w=95.0,
                decode_batch_extra_power_w=200.0,
                decode_tokens_per_sec=5000.0,
                decode_base_ms=100.0,
                heat_gain_c_per_s_at_100w=10.0,
                cooling_coeff_per_sec=0.0,
                max_decode_batch_size=2,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_decode_cost_c=0.05,
                thermal_credit_debt_penalty_coeff=0.0,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[
            RequestSpec("req-a", 0.0, 64, 1),
            RequestSpec("req-b", 0.0, 64, 1),
        ],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator._arrival_cursor = 2
    for request_id in simulator.requests:
        simulator.requests[request_id].prefill_tokens_completed = 64
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-a",
            phase_type="decode",
            ready_sec=0.0,
            sequence=1,
            output_tokens=1,
            previous_phase_type="prefill",
        ),
        PhaseWorkItem(
            request_id="req-b",
            phase_type="decode",
            ready_sec=0.0,
            sequence=2,
            output_tokens=1,
            previous_phase_type="prefill",
        ),
    ]

    scheduled = simulator._schedule_next_phase()
    simulator._run_scheduled_phase(scheduled)
    summary = simulator._summary()

    assert scheduled.item.phase_type == "decode"
    assert scheduled.decision is not None
    assert scheduled.decision.metadata["thermal_feasible_decode_batch_size"] == 1
    assert summary["serving"]["max_observed_decode_batch_size"] == 1
    assert summary["controller"]["mpc_decode_batch_growth_count"] == 0
    assert summary["controller"]["mpc_decode_batch_thermal_reject_count"] == 1
    assert len(simulator.ready) == 1


def test_thermal_headroom_mpc_debt_recovery_rejects_extra_decode_batch_growth(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                ambient_temp_c=44.0,
                initial_temp_c=59.0,
                safe_temp_limit_c=60.0,
                debt_threshold_c=58.0,
                throttle_temp_c=90.0,
                idle_power_w=45.0,
                decode_power_w=95.0,
                decode_batch_extra_power_w=400.0,
                decode_tokens_per_sec=5000.0,
                decode_base_ms=100.0,
                heat_gain_c_per_s_at_100w=1.0,
                cooling_coeff_per_sec=0.0,
                sample_interval_sec=0.1,
                max_decode_batch_size=2,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_decode_cost_c=0.05,
                thermal_credit_debt_penalty_coeff=0.0,
                thermal_headroom_mpc_debt_recovery_threshold_c_s=0.01,
                thermal_headroom_mpc_debt_recovery_max_pressure_c_s=0.1,
                thermal_headroom_mpc_debt_recovery_headroom_c=0.8,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[
            RequestSpec("req-a", 0.0, 64, 1),
            RequestSpec("req-b", 0.0, 64, 1),
        ],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator.thermal_model.advance(
        duration_sec=0.2,
        power_w=config.thermal.idle_power_w,
        utilization_pct=0.0,
    )
    simulator._arrival_cursor = 2
    for request_id in simulator.requests:
        simulator.requests[request_id].prefill_tokens_completed = 64
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-a",
            phase_type="decode",
            ready_sec=0.0,
            sequence=1,
            output_tokens=1,
            previous_phase_type="prefill",
        ),
        PhaseWorkItem(
            request_id="req-b",
            phase_type="decode",
            ready_sec=0.0,
            sequence=2,
            output_tokens=1,
            previous_phase_type="prefill",
        ),
    ]

    scheduled = simulator._schedule_next_phase()
    simulator._run_scheduled_phase(scheduled)
    summary = simulator._summary()

    assert scheduled.item.phase_type == "decode"
    assert scheduled.decision is not None
    assert scheduled.decision.metadata["thermal_feasible_decode_batch_size"] == 1
    assert scheduled.decision.metadata["debt_recovery_pressure"] == 1.0
    assert summary["serving"]["max_observed_decode_batch_size"] == 1
    assert summary["controller"]["mpc_decode_batch_growth_count"] == 0
    assert summary["controller"]["mpc_decode_batch_thermal_reject_count"] == 0
    assert summary["controller"]["mpc_decode_batch_debt_recovery_reject_count"] == 1


def test_thermal_headroom_mpc_queue_pressure_can_rescue_low_credit_prefill(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.4,
                safe_temp_limit_c=56.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                idle_power_w=45.0,
                prefill_power_w=45.0,
                prefill_tokens_per_sec=5000.0,
                prefill_chunk_tokens=64,
                max_decode_batch_size=2,
                cooling_coeff_per_sec=0.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_prefill_cost_c=1.0,
                thermal_credit_debt_penalty_coeff=0.0,
                thermal_headroom_mpc_nonfinal_prefill_value_c=0.0,
                thermal_headroom_mpc_queue_pressure_value_c=0.5,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[
            RequestSpec("req-a", 0.0, 128, 8),
            RequestSpec("req-b", 0.0, 128, 8),
        ],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator._arrival_cursor = 2
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-a",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=64,
        ),
        PhaseWorkItem(
            request_id="req-b",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=2,
            prompt_tokens=64,
        ),
    ]

    decision = simulator._decide(simulator.ready[0])

    assert decision.decision == "admit"
    assert decision.metadata["queue_pressure"] == 1.0
    assert decision.metadata["queue_pressure_credit_c"] == 0.5
    assert decision.metadata["action_credit_c"] >= decision.metadata["job_cost_c"]


def test_thermal_headroom_mpc_prefill_utility_credit_can_rescue_prefill(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.4,
                safe_temp_limit_c=56.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                idle_power_w=45.0,
                prefill_power_w=45.0,
                prefill_tokens_per_sec=5000.0,
                prefill_chunk_tokens=64,
                cooling_coeff_per_sec=0.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_prefill_cost_c=1.0,
                thermal_credit_debt_penalty_coeff=0.0,
                thermal_headroom_mpc_unlock_prefill_value_c=0.0,
                thermal_headroom_mpc_prefill_utility_credit_c=0.5,
                thermal_headroom_mpc_prefill_utility_debt_epsilon_c_s=0.1,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[RequestSpec("req-valuable", 0.0, 64, 64)],
        base_ns=1_700_000_000_000_000_000,
    )
    item = PhaseWorkItem(
        request_id="req-valuable",
        phase_type="prefill",
        ready_sec=0.0,
        sequence=1,
        prompt_tokens=64,
    )

    decision = simulator._decide(item)

    assert decision.decision == "admit"
    assert decision.metadata["prefill_future_decode_units"] == 8.0
    assert decision.metadata["prefill_utility_credit_c"] == 0.5
    assert decision.metadata["action_credit_c"] >= decision.metadata["job_cost_c"]


def test_thermal_headroom_mpc_effective_headroom_uses_lag_and_margin(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.0,
                safe_temp_limit_c=56.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_power_w=50.0,
                prefill_tokens_per_sec=5000.0,
                sample_interval_sec=0.05,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_prefill_cost_c=0.05,
                thermal_credit_debt_penalty_coeff=0.0,
                thermal_headroom_mpc_sensor_lag_sec=1.0,
                thermal_headroom_mpc_model_margin_c=0.5,
                prediction_horizon_sec=0.0,
                recent_window_sec=0.1,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[RequestSpec("req-hot", 0.0, 64, 8)],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator.thermal_model.advance(
        duration_sec=0.1,
        power_w=250.0,
        utilization_pct=92.0,
    )
    item = PhaseWorkItem(
        request_id="req-hot",
        phase_type="prefill",
        ready_sec=0.0,
        sequence=1,
        prompt_tokens=1,
    )

    decision = simulator._decide(item)

    assert decision.decision == "delay"
    assert decision.reason == "mpc action exceeds thermal envelope"
    assert (
        decision.metadata["effective_phase_predicted_temp_c"]
        > decision.metadata["phase_predicted_temp_c"]
    )
    assert decision.metadata["sensor_lag_adjustment_c"] > 0.5
    assert decision.metadata["model_margin_c"] == 0.5
    assert decision.metadata["thermal_headroom_power_allow_w"] >= 0.0


def test_thermal_headroom_mpc_sim_soft_debt_guard_can_use_recent_debt(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "thermal": LlmServingThermalConfig(
                initial_temp_c=42.0,
                safe_temp_limit_c=60.0,
                debt_threshold_c=54.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                prefill_tokens_per_sec=500.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_prefill_cost_c=1.0,
                thermal_credit_decode_cost_c=0.1,
                thermal_credit_debt_penalty_coeff=0.0,
                thermal_headroom_mpc_debt_soft_cap_c_s=3.0,
                thermal_headroom_mpc_soft_debt_guard_debt_source="recent",
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[RequestSpec("req-long", 0.0, 1024, 8)],
        base_ns=1_700_000_000_000_000_000,
    )
    state = SystemState(
        ts_ns=1,
        gpu_uuid="GPU-llm-serving-sim",
        current_temp_c=42.0,
        predicted_temp_c=42.0,
        uncertainty_c=0.0,
        throttle_active=False,
        thermal_debt_c_s=5.0,
        metadata={"recent_thermal_debt_c_s": 0.1},
    )
    item = PhaseWorkItem(
        request_id="req-long",
        phase_type="prefill",
        ready_sec=0.0,
        sequence=1,
        prompt_tokens=64,
    )

    guard_debt_c_s = simulator._thermal_headroom_mpc_soft_debt_guard_debt_c_s(state)
    guarded = simulator._thermal_headroom_mpc_soft_debt_guard(item, guard_debt_c_s)

    assert guard_debt_c_s == 0.1
    assert guarded is False


def test_sarathi_like_policy_chunks_prefill_before_decode(tmp_path: Path) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["sarathi-like"],
            "thermal": LlmServingThermalConfig(
                prefill_chunk_tokens=64,
                decode_chunk_tokens=8,
                prefill_tokens_per_sec=500.0,
                decode_tokens_per_sec=120.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="sarathi-like",
        request_trace=[RequestSpec("req-chunked", 0.0, 150, 8)],
        base_ns=1_700_000_000_000_000_000,
    )

    summary = simulator.run()

    prefill_start_events = [
        event
        for event in simulator.events
        if event.event_type == "job_start" and event.workload_class == "prefill"
    ]
    assert [event.prompt_tokens for event in prefill_start_events] == [64, 64, 22]
    assert summary["completed_request_count"] == 1
    assert summary["serving"]["prefill_chunk_count"] == 3
    assert summary["serving"]["prefill_chunk_tokens"] == 64


def test_sarathi_power_cap_prefers_decode_with_power_cap_guard(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["sarathi-power-cap"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                ambient_temp_c=45.0,
                initial_temp_c=61.9,
                safe_temp_limit_c=62.0,
                debt_threshold_c=60.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                prefill_power_w=245.0,
                decode_power_w=135.0,
                decode_chunk_tokens=8,
                prefill_tokens_per_sec=500.0,
                decode_tokens_per_sec=120.0,
                heat_gain_c_per_s_at_100w=0.5,
                cooling_coeff_per_sec=0.014,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_headroom_mpc_power_capping=True,
                thermal_headroom_mpc_power_cap_min_fraction=0.20,
                thermal_headroom_mpc_power_cap_speed_exponent=0.25,
                prediction_horizon_sec=4.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="sarathi-power-cap",
        request_trace=[
            RequestSpec("req-prefill", 0.0, 128, 8),
            RequestSpec("req-decode", 0.0, 128, 16),
        ],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator._arrival_cursor = 2
    simulator.ready = [
        PhaseWorkItem(
            "req-prefill",
            "prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=64,
        ),
        PhaseWorkItem(
            "req-decode",
            "decode",
            ready_sec=0.0,
            sequence=2,
            output_tokens=8,
            previous_phase_type="prefill",
        ),
    ]

    scheduled = simulator._schedule_next_phase()

    assert scheduled.item.phase_type == "decode"
    assert scheduled.decision is not None
    assert scheduled.decision.metadata["decision_model"] == "power_cap_only"
    assert simulator.policy.name == "sarathi-power-cap"


def test_thermal_headroom_mpc_serving_power_cap_candidate_beats_sparse_fifo(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                ambient_temp_c=45.0,
                initial_temp_c=61.4,
                safe_temp_limit_c=62.0,
                debt_threshold_c=60.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                prefill_power_w=245.0,
                decode_power_w=135.0,
                decode_chunk_tokens=8,
                prefill_tokens_per_sec=500.0,
                decode_tokens_per_sec=120.0,
                heat_gain_c_per_s_at_100w=0.5,
                cooling_coeff_per_sec=0.014,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_headroom_mpc_power_capping=True,
                thermal_headroom_mpc_power_cap_min_fraction=0.20,
                thermal_headroom_mpc_power_cap_speed_exponent=0.25,
                thermal_headroom_mpc_sparse_fifo_power_cap_mode=True,
                thermal_headroom_mpc_sparse_fifo_observation_sec=5.0,
                thermal_headroom_mpc_sparse_fifo_max_arrival_rate_rps=10.0,
                thermal_headroom_mpc_serving_power_cap_candidate=True,
                thermal_headroom_mpc_serving_power_cap_min_utility_ratio=0.0,
                thermal_headroom_mpc_serving_power_cap_max_extra_debt_c_s=10.0,
                thermal_headroom_mpc_serving_power_cap_stall_gate=True,
                prediction_horizon_sec=4.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[
            RequestSpec("req-prefill", 0.0, 128, 8),
            RequestSpec("req-decode", 0.0, 128, 16),
        ],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator.thermal_model.time_sec = 5.0
    simulator._arrival_cursor = 2
    simulator.ready = [
        PhaseWorkItem(
            "req-prefill",
            "prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=64,
        ),
        PhaseWorkItem(
            "req-decode",
            "decode",
            ready_sec=0.0,
            sequence=2,
            output_tokens=8,
            previous_phase_type="prefill",
        ),
    ]

    scheduled = simulator._schedule_next_phase()

    assert scheduled.item.phase_type == "decode"
    assert scheduled.decision is not None
    assert scheduled.decision.metadata["mpc_serving_power_cap_selected"] is True
    assert scheduled.decision.metadata["mpc_serving_power_cap_stall_passes"] is True
    assert (
        scheduled.decision.metadata["mpc_serving_power_cap_prevents_decode_stall"]
        is True
    )
    assert math.isclose(
        scheduled.decision.metadata["mpc_serving_power_cap_avoided_decode_tokens"],
        8.0,
    )
    assert (
        scheduled.decision.metadata[
            "mpc_serving_power_cap_selected_slack_consumed_sec"
        ]
        > 0.0
    )
    assert scheduled.decision.metadata["mpc_serving_power_cap_context"] == "sparse_fifo"
    assert simulator._mpc_serving_power_cap_schedule_count == 1


def test_thermal_headroom_mpc_serving_power_cap_stall_gate_rejects_low_urgency(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                ambient_temp_c=45.0,
                initial_temp_c=61.4,
                safe_temp_limit_c=62.0,
                debt_threshold_c=60.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                prefill_power_w=245.0,
                decode_power_w=135.0,
                decode_chunk_tokens=8,
                prefill_tokens_per_sec=500.0,
                decode_tokens_per_sec=120.0,
                heat_gain_c_per_s_at_100w=0.5,
                cooling_coeff_per_sec=0.014,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_headroom_mpc_power_capping=True,
                thermal_headroom_mpc_power_cap_min_fraction=0.20,
                thermal_headroom_mpc_power_cap_speed_exponent=0.25,
                thermal_headroom_mpc_serving_power_cap_candidate=True,
                thermal_headroom_mpc_serving_power_cap_min_utility_ratio=0.0,
                thermal_headroom_mpc_serving_power_cap_max_extra_debt_c_s=10.0,
                thermal_headroom_mpc_serving_power_cap_stall_gate=True,
                thermal_headroom_mpc_serving_power_cap_min_decode_deadline_pressure=1.5,
                prediction_horizon_sec=4.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[
            RequestSpec("req-prefill", 0.0, 128, 8),
            RequestSpec("req-decode", 0.0, 128, 16),
        ],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator.thermal_model.time_sec = 5.0
    simulator._arrival_cursor = 2
    simulator.ready = [
        PhaseWorkItem(
            "req-prefill",
            "prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=64,
        ),
        PhaseWorkItem(
            "req-decode",
            "decode",
            ready_sec=0.0,
            sequence=2,
            output_tokens=8,
            previous_phase_type="prefill",
        ),
    ]
    selected = ScheduledPhase(
        item=simulator.ready[0],
        decision=ControlDecision(
            decision="admit",
            reason="test selected prefill",
            metadata={
                "predicted_debt_growth_c_s": 0.0,
                "queue_pressure": 0.0,
            },
        ),
    )

    scheduled = simulator._thermal_headroom_mpc_serving_power_cap_candidate(
        selected=selected,
        context="test",
    )

    assert scheduled is None
    assert simulator._mpc_serving_power_cap_stall_reject_count == 1
    assert simulator._mpc_serving_power_cap_magnitude_reject_count == 0


def test_thermal_headroom_mpc_serving_power_cap_stall_gate_rejects_tiny_savings(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                ambient_temp_c=45.0,
                initial_temp_c=61.4,
                safe_temp_limit_c=62.0,
                debt_threshold_c=60.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                prefill_power_w=245.0,
                decode_power_w=135.0,
                decode_chunk_tokens=8,
                prefill_tokens_per_sec=500.0,
                decode_tokens_per_sec=120.0,
                heat_gain_c_per_s_at_100w=0.5,
                cooling_coeff_per_sec=0.014,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_headroom_mpc_power_capping=True,
                thermal_headroom_mpc_power_cap_min_fraction=0.20,
                thermal_headroom_mpc_power_cap_speed_exponent=0.25,
                thermal_headroom_mpc_serving_power_cap_candidate=True,
                thermal_headroom_mpc_serving_power_cap_min_utility_ratio=0.0,
                thermal_headroom_mpc_serving_power_cap_max_extra_debt_c_s=10.0,
                thermal_headroom_mpc_serving_power_cap_stall_gate=True,
                thermal_headroom_mpc_serving_power_cap_min_avoided_decode_tokens=9.0,
                prediction_horizon_sec=4.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[
            RequestSpec("req-prefill", 0.0, 128, 8),
            RequestSpec("req-decode", 0.0, 128, 16),
        ],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator.thermal_model.time_sec = 5.0
    simulator._arrival_cursor = 2
    simulator.ready = [
        PhaseWorkItem(
            "req-prefill",
            "prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=64,
        ),
        PhaseWorkItem(
            "req-decode",
            "decode",
            ready_sec=0.0,
            sequence=2,
            output_tokens=8,
            previous_phase_type="prefill",
        ),
    ]
    selected = ScheduledPhase(
        item=simulator.ready[0],
        decision=ControlDecision(
            decision="admit",
            reason="test selected prefill",
            metadata={
                "predicted_debt_growth_c_s": 0.0,
                "queue_pressure": 0.0,
            },
        ),
    )

    scheduled = simulator._thermal_headroom_mpc_serving_power_cap_candidate(
        selected=selected,
        context="test",
    )

    assert scheduled is None
    assert simulator._mpc_serving_power_cap_stall_reject_count == 1
    assert simulator._mpc_serving_power_cap_magnitude_reject_count == 1


def test_thermal_headroom_mpc_serving_power_cap_candidate_respects_debt_cap(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                ambient_temp_c=45.0,
                initial_temp_c=61.8,
                safe_temp_limit_c=62.0,
                debt_threshold_c=60.0,
                throttle_temp_c=90.0,
                prefill_power_w=245.0,
                decode_power_w=135.0,
                decode_chunk_tokens=8,
                prefill_tokens_per_sec=500.0,
                decode_tokens_per_sec=120.0,
                heat_gain_c_per_s_at_100w=0.5,
                cooling_coeff_per_sec=0.014,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_headroom_mpc_power_capping=True,
                thermal_headroom_mpc_power_cap_min_fraction=0.20,
                thermal_headroom_mpc_power_cap_speed_exponent=0.25,
                thermal_headroom_mpc_serving_power_cap_candidate=True,
                thermal_headroom_mpc_serving_power_cap_min_utility_ratio=0.0,
                thermal_headroom_mpc_serving_power_cap_max_extra_debt_c_s=0.0,
                prediction_horizon_sec=4.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[
            RequestSpec("req-prefill", 0.0, 128, 8),
            RequestSpec("req-decode", 0.0, 128, 64),
        ],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator._arrival_cursor = 2
    simulator.ready = [
        PhaseWorkItem(
            "req-prefill",
            "prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=16,
        ),
        PhaseWorkItem(
            "req-decode",
            "decode",
            ready_sec=0.0,
            sequence=2,
            output_tokens=64,
            previous_phase_type="prefill",
        ),
    ]
    selected = ScheduledPhase(
        item=simulator.ready[0],
        decision=ControlDecision(
            decision="admit",
            reason="test selected low-debt prefill",
            metadata={
                "predicted_debt_growth_c_s": 0.0,
                "queue_pressure": 0.0,
            },
        ),
    )

    scheduled = simulator._thermal_headroom_mpc_serving_power_cap_candidate(
        selected=selected,
        context="test",
    )

    assert scheduled is None
    assert simulator._mpc_serving_power_cap_debt_reject_count == 1


def test_thermal_credit_window_prefill_unlocks_fuller_decode_batch(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-credit-window"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.0,
                safe_temp_limit_c=55.7,
                debt_threshold_c=55.5,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                max_decode_batch_size=2,
                prefill_tokens_per_sec=500.0,
                decode_tokens_per_sec=120.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_min_delay_ms=50,
                thermal_credit_max_delay_ms=200,
                thermal_credit_prefill_cost_c=1.0,
                thermal_credit_decode_cost_c=0.1,
                thermal_credit_debt_penalty_coeff=0.0,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-credit-window",
        request_trace=[
            RequestSpec("req-decode", 0.0, 128, 72),
            RequestSpec("req-prefill", 0.0, 128, 8),
        ],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator._arrival_cursor = 2
    simulator.requests["req-decode"].prefill_tokens_completed = 128
    simulator.requests["req-prefill"].prefill_tokens_completed = 64
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-decode",
            phase_type="decode",
            ready_sec=0.0,
            sequence=1,
            output_tokens=64,
            previous_phase_type="prefill",
        ),
        PhaseWorkItem(
            request_id="req-prefill",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=2,
            prompt_tokens=64,
            chunk_index=1,
            previous_phase_type="prefill",
        ),
    ]

    scheduled = simulator._schedule_next_phase()
    simulator._run_scheduled_phase(scheduled)
    decode_scheduled = simulator._schedule_next_phase()
    simulator._run_scheduled_phase(decode_scheduled)
    summary = simulator._summary()

    assert scheduled.item.job_id == "req-decode-decode-0"
    assert summary["serving"]["max_observed_decode_batch_size"] == 2
    assert summary["serving"]["mixed_batch_count"] == 1
    assert summary["serving"]["mixed_prefill_chunk_count"] == 1
    assert summary["completed_request_count"] == 2


def test_thermal_headroom_mpc_mixed_prefill_uses_deadline_utility(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                initial_temp_c=50.0,
                safe_temp_limit_c=70.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                max_decode_batch_size=2,
                prefill_tokens_per_sec=500.0,
                decode_tokens_per_sec=120.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_min_delay_ms=50,
                thermal_credit_max_delay_ms=200,
                thermal_credit_prefill_cost_c=0.1,
                thermal_credit_decode_cost_c=0.1,
                thermal_credit_debt_penalty_coeff=0.0,
                thermal_headroom_mpc_prefill_utility_score_weight=5.0,
                thermal_headroom_mpc_prefill_utility_deadline_weight=5.0,
                thermal_headroom_mpc_prefill_utility_debt_epsilon_c_s=8.0,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[
            RequestSpec("req-decode", 0.0, 128, 8),
            RequestSpec("req-loose", 0.0, 64, 16),
            RequestSpec("req-urgent", -9.0, 64, 16),
        ],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator._arrival_cursor = 3
    simulator.requests["req-decode"].prefill_tokens_completed = 128
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-decode",
            phase_type="decode",
            ready_sec=0.0,
            sequence=1,
            output_tokens=8,
            previous_phase_type="prefill",
        ),
        PhaseWorkItem(
            request_id="req-loose",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=2,
            prompt_tokens=64,
        ),
        PhaseWorkItem(
            request_id="req-urgent",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=3,
            prompt_tokens=64,
        ),
    ]

    scheduled = simulator._schedule_next_phase()
    simulator._run_scheduled_phase(scheduled)
    summary = simulator._summary()
    prefill_start_events = [
        event
        for event in simulator.events
        if event.event_type == "job_start" and event.workload_class == "prefill"
    ]

    assert scheduled.item.job_id == "req-decode-decode-0"
    assert [event.job_id for event in prefill_start_events] == [
        "req-urgent-prefill-0"
    ]
    assert prefill_start_events[0].metadata["mixed_prefill_count"] == 1
    assert summary["serving"]["mixed_batch_count"] == 1
    assert summary["serving"]["mixed_prefill_chunk_count"] == 1


def test_thermal_credit_window_mixes_nonfinal_prefill_chunk(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-credit-window"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.0,
                safe_temp_limit_c=58.0,
                debt_threshold_c=57.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                max_decode_batch_size=2,
                prefill_tokens_per_sec=500.0,
                decode_tokens_per_sec=120.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_min_delay_ms=50,
                thermal_credit_max_delay_ms=200,
                thermal_credit_prefill_cost_c=1.0,
                thermal_credit_decode_cost_c=0.1,
                thermal_credit_debt_penalty_coeff=0.0,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-credit-window",
        request_trace=[
            RequestSpec("req-decode", 0.0, 128, 8),
            RequestSpec("req-prefill", 0.0, 192, 8),
        ],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator._arrival_cursor = 2
    simulator.requests["req-decode"].prefill_tokens_completed = 128
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-decode",
            phase_type="decode",
            ready_sec=0.0,
            sequence=1,
            output_tokens=8,
            previous_phase_type="prefill",
        ),
        PhaseWorkItem(
            request_id="req-prefill",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=2,
            prompt_tokens=64,
            chunk_index=0,
        ),
    ]

    scheduled = simulator._schedule_next_phase()
    simulator._run_scheduled_phase(scheduled)
    summary = simulator._summary()
    prefill_start_events = [
        event
        for event in simulator.events
        if event.event_type == "job_start" and event.workload_class == "prefill"
    ]

    assert scheduled.item.job_id == "req-decode-decode-0"
    assert [event.job_id for event in prefill_start_events] == ["req-prefill-prefill-0"]
    assert prefill_start_events[0].metadata["mixed_prefill_count"] == 1
    assert summary["serving"]["mixed_batch_count"] == 1
    assert summary["serving"]["mixed_prefill_chunk_count"] == 1


def test_thermal_credit_window_skips_nonfinal_prefill_when_decode_window_is_short(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-credit-window"],
            "request": LlmServingRequestConfig(slo_ms=10_000.0),
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.0,
                safe_temp_limit_c=58.0,
                debt_threshold_c=57.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                max_decode_batch_size=2,
                prefill_tokens_per_sec=500.0,
                decode_tokens_per_sec=120.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_min_delay_ms=50,
                thermal_credit_max_delay_ms=200,
                thermal_credit_prefill_cost_c=1.0,
                thermal_credit_decode_cost_c=0.1,
                thermal_credit_debt_penalty_coeff=0.0,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-credit-window",
        request_trace=[
            RequestSpec("req-decode", 0.0, 128, 8),
            RequestSpec("req-prefill", 0.0, 4096, 8),
        ],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator._arrival_cursor = 2
    simulator.requests["req-decode"].prefill_tokens_completed = 128
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-decode",
            phase_type="decode",
            ready_sec=0.0,
            sequence=1,
            output_tokens=8,
            previous_phase_type="prefill",
        ),
        PhaseWorkItem(
            request_id="req-prefill",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=2,
            prompt_tokens=64,
            chunk_index=0,
        ),
    ]

    scheduled = simulator._schedule_next_phase()
    simulator._run_scheduled_phase(scheduled)
    summary = simulator._summary()

    assert scheduled.item.job_id == "req-decode-decode-0"
    assert summary["serving"]["mixed_batch_count"] == 0
    assert simulator.ready[0].phase_type == "prefill"


def test_thermal_credit_window_uses_full_prefill_when_headroom_allows(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-credit-window"],
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.0,
                safe_temp_limit_c=80.0,
                prefill_chunk_tokens=64,
                prefill_tokens_per_sec=500.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_prefill_cost_c=1.0,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-credit-window",
        request_trace=[RequestSpec("req-full", 0.0, 150, 8)],
        base_ns=1_700_000_000_000_000_000,
    )

    summary = simulator.run()
    prefill_start_events = [
        event
        for event in simulator.events
        if event.event_type == "job_start" and event.workload_class == "prefill"
    ]

    assert [event.prompt_tokens for event in prefill_start_events] == [150]
    assert summary["serving"]["prefill_chunk_count"] == 1


def test_thermal_credit_window_adapts_prefill_chunk_when_credit_is_tight(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-credit-window"],
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.0,
                safe_temp_limit_c=55.7,
                prefill_chunk_tokens=64,
                prefill_tokens_per_sec=500.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_prefill_cost_c=1.0,
                thermal_credit_debt_penalty_coeff=0.0,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-credit-window",
        request_trace=[],
        base_ns=1_700_000_000_000_000_000,
    )
    spec = RequestSpec("req-tight", 0.0, 150, 8)

    chunk_tokens = simulator._next_prefill_chunk_tokens(
        spec=spec,
        completed_tokens=0,
    )

    assert 0 < chunk_tokens < spec.prompt_tokens
    assert chunk_tokens >= 64


def test_thermal_headroom_mpc_shrinks_ready_prefill_chunk_when_hot(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "thermal": LlmServingThermalConfig(
                initial_temp_c=61.0,
                safe_temp_limit_c=61.09,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_power_w=245.0,
                prefill_tokens_per_sec=500.0,
                prefill_chunk_tokens=64,
                heat_gain_c_per_s_at_100w=0.50,
                cooling_coeff_per_sec=0.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_prefill_cost_c=1.0,
                thermal_credit_debt_penalty_coeff=0.0,
                thermal_headroom_mpc_nonfinal_prefill_value_c=0.25,
                thermal_headroom_mpc_adaptive_prefill_chunking=True,
                thermal_headroom_mpc_min_prefill_chunk_tokens=8,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[RequestSpec("req-hot-prefill", 0.0, 150, 8)],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator._arrival_cursor = 1
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-hot-prefill",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=64,
        ),
    ]

    scheduled = simulator._schedule_next_phase()

    assert 8 <= scheduled.item.prompt_tokens < 64
    assert scheduled.decision is not None
    assert scheduled.decision.decision == "admit"
    assert simulator._mpc_ready_prefill_chunk_shrink_count == 1


def test_thermal_headroom_mpc_creates_full_prefill_chunk_when_cool(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.0,
                safe_temp_limit_c=80.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                prefill_tokens_per_sec=500.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_credit_prefill_cost_c=1.0,
                thermal_headroom_mpc_adaptive_prefill_chunking=True,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[],
        base_ns=1_700_000_000_000_000_000,
    )
    spec = RequestSpec("req-cool-prefill", 0.0, 150, 8)

    chunk_tokens = simulator._next_prefill_chunk_tokens(
        spec=spec,
        completed_tokens=0,
    )

    assert chunk_tokens == 150
    assert simulator._mpc_ready_prefill_chunk_growth_count == 0


def test_thermal_headroom_mpc_target_prefill_chunk_grows_when_cool(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.0,
                safe_temp_limit_c=80.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                prefill_tokens_per_sec=500.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_headroom_mpc_prefill_target_chunk_tokens=192,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[],
        base_ns=1_700_000_000_000_000_000,
    )
    spec = RequestSpec("req-target", 0.0, 300, 8)

    chunk_tokens = simulator._next_prefill_chunk_tokens(
        spec=spec,
        completed_tokens=0,
    )

    assert chunk_tokens == 192


def test_thermal_headroom_mpc_target_prefill_chunk_respects_decode_pressure(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.0,
                safe_temp_limit_c=80.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                prefill_tokens_per_sec=500.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_headroom_mpc_prefill_target_chunk_tokens=192,
                thermal_headroom_mpc_prefill_target_max_ready_decodes=0,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-decode",
            phase_type="decode",
            ready_sec=0.0,
            sequence=1,
            output_tokens=8,
            previous_phase_type="prefill",
        ),
    ]
    spec = RequestSpec("req-target", 0.0, 300, 8)

    chunk_tokens = simulator._thermal_headroom_mpc_target_prefill_chunk_tokens(
        spec=spec,
        completed_tokens=0,
        fallback_chunk_tokens=64,
    )

    assert chunk_tokens is None


def test_thermal_headroom_mpc_target_prefill_chunk_respects_arrival_gate(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.0,
                safe_temp_limit_c=80.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                prefill_tokens_per_sec=500.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_headroom_mpc_prefill_target_chunk_tokens=192,
                thermal_headroom_mpc_prefill_target_max_arrival_rate_rps=0.5,
                thermal_headroom_mpc_sparse_fifo_observation_sec=5.0,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    request_trace = [
        RequestSpec(f"req-{index}", float(index), 300, 8)
        for index in range(4)
    ]
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=request_trace,
        base_ns=1_700_000_000_000_000_000,
    )
    simulator.thermal_model.advance(
        duration_sec=5.0,
        power_w=config.thermal.idle_power_w,
        utilization_pct=0.0,
    )
    simulator._arrival_cursor = len(request_trace)
    spec = RequestSpec("req-target", 0.0, 300, 8)

    chunk_tokens = simulator._thermal_headroom_mpc_target_prefill_chunk_tokens(
        spec=spec,
        completed_tokens=0,
        fallback_chunk_tokens=64,
    )

    assert chunk_tokens is None


def test_thermal_headroom_mpc_target_prefill_chunk_grows_ready_chunk(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.0,
                safe_temp_limit_c=80.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                prefill_tokens_per_sec=500.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_headroom_mpc_prefill_target_chunk_tokens=192,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    request = RequestSpec("req-ready", 0.0, 300, 8)
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[request],
        base_ns=1_700_000_000_000_000_000,
    )

    simulator._arrival_cursor = 1
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-ready",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=64,
        ),
    ]

    simulator._refresh_ready_prefill_chunks()

    assert simulator.ready[0].prompt_tokens == 192
    assert simulator._mpc_ready_prefill_chunk_growth_count == 1


def test_thermal_headroom_mpc_target_prefill_candidate_competes(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.0,
                safe_temp_limit_c=80.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                prefill_tokens_per_sec=500.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_headroom_mpc_prefill_target_chunk_tokens=192,
                thermal_headroom_mpc_prefill_target_mode="candidate",
                thermal_headroom_mpc_prefill_target_max_debt_recovery_pressure=1.0,
                thermal_headroom_mpc_adaptive_prefill_chunking=True,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    request = RequestSpec("req-candidate", 0.0, 192, 8)
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[request],
        base_ns=1_700_000_000_000_000_000,
    )

    def pressured_state(_state: SystemState) -> tuple[float, float]:
        return 5.0, 0.5

    simulator._thermal_headroom_mpc_debt_recovery_pressure = pressured_state  # type: ignore[method-assign]
    simulator._arrival_cursor = 1
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-candidate",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=64,
        ),
    ]

    scheduled = simulator._schedule_next_phase()

    assert scheduled.item.prompt_tokens == 192
    assert scheduled.decision is not None
    assert scheduled.decision.metadata["mpc_prefill_target_candidate"] is True
    assert scheduled.decision.metadata["mpc_prefill_target_original_tokens"] == 64
    assert scheduled.decision.metadata["mpc_prefill_target_tokens"] == 192
    assert simulator._mpc_prefill_target_candidate_count == 1
    assert simulator._mpc_prefill_target_candidate_win_count == 1
    assert simulator._mpc_ready_prefill_chunk_growth_count == 1


def test_thermal_headroom_mpc_target_prefill_candidate_can_shrink(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.0,
                safe_temp_limit_c=80.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                prefill_tokens_per_sec=500.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_headroom_mpc_prefill_target_chunk_tokens=192,
                thermal_headroom_mpc_prefill_target_mode="candidate",
                thermal_headroom_mpc_prefill_target_max_debt_recovery_pressure=1.0,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    request = RequestSpec("req-candidate-shrink", 0.0, 300, 8)
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[request],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator._arrival_cursor = 1
    item = PhaseWorkItem(
        request_id="req-candidate-shrink",
        phase_type="prefill",
        ready_sec=0.0,
        sequence=1,
        prompt_tokens=300,
    )
    decision = simulator._decide(item, record=False)
    score = simulator._thermal_headroom_mpc_score(item, decision)

    candidate = simulator._thermal_headroom_mpc_prefill_target_candidate(
        item=item,
        decision=decision,
        score=score,
    )

    assert candidate is not None
    target_item, target_decision, _target_score = candidate
    assert target_item.prompt_tokens == 192
    assert target_decision.metadata["mpc_prefill_target_original_tokens"] == 300
    assert target_decision.metadata["mpc_prefill_target_tokens"] == 192
    assert simulator._mpc_prefill_target_candidate_count == 1


def test_thermal_headroom_mpc_prefill_marginal_candidate_competes(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.0,
                safe_temp_limit_c=80.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                prefill_tokens_per_sec=500.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_headroom_mpc_prefill_target_mode="marginal",
                thermal_headroom_mpc_prefill_target_max_debt_recovery_pressure=1.0,
                thermal_headroom_mpc_adaptive_prefill_chunking=True,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    request = RequestSpec("req-marginal", 0.0, 192, 8)
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[request],
        base_ns=1_700_000_000_000_000_000,
    )

    def pressured_state(_state: SystemState) -> tuple[float, float]:
        return 5.0, 0.5

    simulator._thermal_headroom_mpc_debt_recovery_pressure = pressured_state  # type: ignore[method-assign]
    simulator._arrival_cursor = 1
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-marginal",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=64,
        ),
    ]

    scheduled = simulator._schedule_next_phase()

    assert scheduled.item.prompt_tokens == 192
    assert scheduled.decision is not None
    assert scheduled.decision.metadata["mpc_prefill_marginal_candidate"] is True
    assert scheduled.decision.metadata["mpc_prefill_marginal_original_tokens"] == 64
    assert scheduled.decision.metadata["mpc_prefill_marginal_tokens"] == 192
    assert simulator._mpc_prefill_marginal_candidate_count > 0
    assert simulator._mpc_prefill_marginal_candidate_win_count == 1
    assert simulator._mpc_ready_prefill_chunk_growth_count == 1


def test_thermal_headroom_mpc_prefill_marginal_opportunity_cost_discourages_growth(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.0,
                safe_temp_limit_c=80.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                prefill_tokens_per_sec=500.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_headroom_mpc_prefill_target_mode="marginal",
                thermal_headroom_mpc_prefill_target_max_debt_recovery_pressure=1.0,
                thermal_headroom_mpc_prefill_marginal_decode_opportunity_cost_c_s_per_slot=100.0,
                thermal_headroom_mpc_adaptive_prefill_chunking=True,
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    request = RequestSpec("req-marginal-cost", 0.0, 192, 8)
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[request],
        base_ns=1_700_000_000_000_000_000,
    )

    def pressured_state(_state: SystemState) -> tuple[float, float]:
        return 5.0, 0.5

    simulator._thermal_headroom_mpc_debt_recovery_pressure = pressured_state  # type: ignore[method-assign]
    simulator._arrival_cursor = 1
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-marginal-cost",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=64,
        ),
    ]

    scheduled = simulator._schedule_next_phase()

    assert scheduled.item.prompt_tokens < 64
    assert scheduled.decision is not None
    assert scheduled.decision.metadata["mpc_prefill_marginal_candidate"] is True
    assert (
        scheduled.decision.metadata["mpc_prefill_marginal_decode_opportunity_cost"]
        > 0.0
    )
    assert simulator._mpc_prefill_marginal_candidate_count > 0
    assert simulator._mpc_prefill_marginal_candidate_win_count == 1
    assert simulator._mpc_ready_prefill_chunk_growth_count == 0
    assert simulator._mpc_ready_prefill_chunk_shrink_count == 1


def test_thermal_headroom_mpc_prefill_marginal_extra_duration_cost(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.0,
                safe_temp_limit_c=80.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                prefill_tokens_per_sec=500.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_headroom_mpc_prefill_target_mode="marginal",
                thermal_headroom_mpc_prefill_marginal_decode_opportunity_cost_c_s_per_slot=10.0,
                thermal_headroom_mpc_prefill_marginal_opportunity_cost_mode=(
                    "extra_duration"
                ),
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    request = RequestSpec("req-extra-duration", 0.0, 192, 8)
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[request],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator._arrival_cursor = 1
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-extra-duration",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=64,
        ),
    ]
    base_item = simulator.ready[0]
    longer_item = replace(base_item, prompt_tokens=192)
    shorter_item = replace(base_item, prompt_tokens=16)
    base_decision = simulator._decide(base_item, record=False)
    longer_decision = simulator._decide(longer_item, record=False)
    shorter_decision = simulator._decide(shorter_item, record=False)
    base_terms = simulator._thermal_headroom_mpc_prefill_marginal_terms(
        item=base_item,
        decision=base_decision,
    )
    longer_terms = simulator._thermal_headroom_mpc_prefill_marginal_terms(
        item=longer_item,
        decision=longer_decision,
        baseline_duration_sec=base_terms["duration_sec"],
    )
    shorter_terms = simulator._thermal_headroom_mpc_prefill_marginal_terms(
        item=shorter_item,
        decision=shorter_decision,
        baseline_duration_sec=base_terms["duration_sec"],
    )

    assert base_terms["opportunity_duration_sec"] == 0.0
    assert base_terms["decode_opportunity_cost"] == 0.0
    assert longer_terms["opportunity_duration_sec"] > 0.0
    assert longer_terms["decode_opportunity_cost"] > 0.0
    assert shorter_terms["opportunity_duration_sec"] == 0.0
    assert shorter_terms["decode_opportunity_cost"] == 0.0


def test_thermal_headroom_mpc_prefill_marginal_decode_unlock_delta_cost(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.0,
                safe_temp_limit_c=80.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                prefill_tokens_per_sec=500.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_headroom_mpc_prefill_target_mode="marginal",
                thermal_headroom_mpc_prefill_marginal_decode_opportunity_cost_c_s_per_slot=10.0,
                thermal_headroom_mpc_prefill_marginal_opportunity_cost_mode=(
                    "decode_unlock_delta"
                ),
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    request = RequestSpec("req-unlock-delta", 0.0, 192, 8)
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[request],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator._arrival_cursor = 1
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-unlock-delta",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=64,
        ),
    ]
    base_item = simulator.ready[0]
    full_item = replace(base_item, prompt_tokens=192)
    shorter_item = replace(base_item, prompt_tokens=16)
    base_decision = simulator._decide(base_item, record=False)
    full_decision = simulator._decide(full_item, record=False)
    shorter_decision = simulator._decide(shorter_item, record=False)
    base_terms = simulator._thermal_headroom_mpc_prefill_marginal_terms(
        item=base_item,
        decision=base_decision,
    )
    full_terms = simulator._thermal_headroom_mpc_prefill_marginal_terms(
        item=full_item,
        decision=full_decision,
        baseline_decode_unlock_eta_sec=base_terms["decode_unlock_eta_sec"],
        baseline_chunk_tokens=base_item.prompt_tokens,
    )
    shorter_terms = simulator._thermal_headroom_mpc_prefill_marginal_terms(
        item=shorter_item,
        decision=shorter_decision,
        baseline_decode_unlock_eta_sec=base_terms["decode_unlock_eta_sec"],
        baseline_chunk_tokens=base_item.prompt_tokens,
    )

    assert full_terms["decode_unlock_eta_sec"] < base_terms["decode_unlock_eta_sec"]
    assert full_terms["decode_unlock_delay_sec"] == 0.0
    assert full_terms["decode_opportunity_cost"] == 0.0
    assert shorter_terms["decode_unlock_eta_sec"] > base_terms["decode_unlock_eta_sec"]
    assert shorter_terms["decode_unlock_delay_sec"] > 0.0
    assert shorter_terms["decode_opportunity_cost"] > 0.0


def test_thermal_headroom_mpc_prefill_marginal_decode_batch_value_self_delay(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.0,
                safe_temp_limit_c=80.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                prefill_tokens_per_sec=500.0,
                decode_tokens_per_sec=120.0,
                decode_chunk_tokens=8,
                max_decode_batch_size=4,
                decode_batch_efficiency=0.65,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_headroom_mpc_prefill_target_mode="marginal",
                thermal_headroom_mpc_prefill_marginal_decode_opportunity_cost_c_s_per_slot=10.0,
                thermal_headroom_mpc_prefill_marginal_opportunity_cost_mode=(
                    "decode_batch_value"
                ),
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    request = RequestSpec("req-batch-value", 0.0, 192, 64)
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[request],
        base_ns=1_700_000_000_000_000_000,
    )
    simulator._arrival_cursor = 1
    simulator.ready = [
        PhaseWorkItem(
            request_id="req-batch-value",
            phase_type="prefill",
            ready_sec=0.0,
            sequence=1,
            prompt_tokens=64,
        ),
    ]
    base_item = simulator.ready[0]
    full_item = replace(base_item, prompt_tokens=192)
    shorter_item = replace(base_item, prompt_tokens=16)
    base_decision = simulator._decide(base_item, record=False)
    full_decision = simulator._decide(full_item, record=False)
    shorter_decision = simulator._decide(shorter_item, record=False)
    base_terms = simulator._thermal_headroom_mpc_prefill_marginal_terms(
        item=base_item,
        decision=base_decision,
    )
    full_terms = simulator._thermal_headroom_mpc_prefill_marginal_terms(
        item=full_item,
        decision=full_decision,
        baseline_decode_unlock_eta_sec=base_terms["decode_unlock_eta_sec"],
        baseline_chunk_tokens=base_item.prompt_tokens,
    )
    shorter_terms = simulator._thermal_headroom_mpc_prefill_marginal_terms(
        item=shorter_item,
        decision=shorter_decision,
        baseline_decode_unlock_eta_sec=base_terms["decode_unlock_eta_sec"],
        baseline_chunk_tokens=base_item.prompt_tokens,
    )

    assert full_terms["decode_unlock_eta_sec"] < base_terms["decode_unlock_eta_sec"]
    assert full_terms["decode_opportunity_cost"] == 0.0
    assert full_terms["decode_batch_self_delayed_tokens"] == 0.0
    assert shorter_terms["decode_unlock_eta_sec"] > base_terms["decode_unlock_eta_sec"]
    assert shorter_terms["decode_batch_self_delayed_tokens"] > 0.0
    assert shorter_terms["decode_batch_ready_tokens"] == 0.0
    assert shorter_terms["decode_opportunity_cost"] > 0.0


def test_thermal_headroom_mpc_prefill_marginal_decode_batch_value_ready_batch(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "request": LlmServingRequestConfig(
                arrival_rate_rps=2.0,
                duration_sec=5.0,
                max_requests=3,
                prompt_tokens_min=64,
                prompt_tokens_max=96,
                output_tokens_min=32,
                output_tokens_max=64,
                slo_ms=1000.0,
                drain_timeout_sec=10.0,
            ),
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.0,
                safe_temp_limit_c=80.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                prefill_tokens_per_sec=500.0,
                decode_tokens_per_sec=120.0,
                decode_chunk_tokens=8,
                max_decode_batch_size=4,
                decode_batch_efficiency=0.65,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_headroom_mpc_prefill_target_mode="marginal",
                thermal_headroom_mpc_prefill_marginal_decode_opportunity_cost_c_s_per_slot=10.0,
                thermal_headroom_mpc_prefill_marginal_opportunity_cost_mode=(
                    "decode_batch_value"
                ),
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    requests = [
        RequestSpec("req-prefill", 0.0, 192, 64),
        RequestSpec("req-decode-a", 0.0, 64, 64),
        RequestSpec("req-decode-b", 0.0, 64, 64),
    ]
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=requests,
        base_ns=1_700_000_000_000_000_000,
    )
    simulator._arrival_cursor = len(requests)
    for request in requests[1:]:
        simulator.requests[request.request_id].prefill_tokens_completed = (
            request.prompt_tokens
        )
    prefill_item = PhaseWorkItem(
        request_id="req-prefill",
        phase_type="prefill",
        ready_sec=0.0,
        sequence=1,
        prompt_tokens=64,
    )
    simulator.ready = [prefill_item]
    decision = simulator._decide(prefill_item, record=False)
    no_ready_terms = simulator._thermal_headroom_mpc_prefill_marginal_terms(
        item=prefill_item,
        decision=decision,
    )
    simulator.ready = [
        prefill_item,
        PhaseWorkItem(
            request_id="req-decode-a",
            phase_type="decode",
            ready_sec=0.0,
            sequence=2,
            output_tokens=8,
        ),
        PhaseWorkItem(
            request_id="req-decode-b",
            phase_type="decode",
            ready_sec=0.0,
            sequence=3,
            output_tokens=8,
        ),
    ]
    ready_terms = simulator._thermal_headroom_mpc_prefill_marginal_terms(
        item=prefill_item,
        decision=decision,
    )

    assert no_ready_terms["decode_opportunity_cost"] == 0.0
    assert ready_terms["decode_batch_ready_tokens"] > 0.0
    assert ready_terms["decode_batch_size"] == 2.0
    assert ready_terms["decode_batch_efficiency_loss"] > 1.0
    assert ready_terms["decode_opportunity_cost"] > no_ready_terms[
        "decode_opportunity_cost"
    ]


def test_thermal_headroom_mpc_prefill_marginal_decode_batch_value_gate_exposure(
    tmp_path: Path,
) -> None:
    def build_simulator(max_ready_decodes: int) -> _LlmServingSimulator:
        config = _small_config(tmp_path).model_copy(
            update={
                "policies": ["thermal-headroom-mpc"],
                "request": LlmServingRequestConfig(
                    arrival_rate_rps=2.0,
                    duration_sec=5.0,
                    max_requests=3,
                    prompt_tokens_min=64,
                    prompt_tokens_max=96,
                    output_tokens_min=64,
                    output_tokens_max=64,
                    slo_ms=1000.0,
                    drain_timeout_sec=10.0,
                ),
                "thermal": LlmServingThermalConfig(
                    initial_temp_c=55.0,
                    safe_temp_limit_c=80.0,
                    debt_threshold_c=90.0,
                    throttle_temp_c=90.0,
                    prefill_chunk_tokens=64,
                    prefill_tokens_per_sec=500.0,
                    decode_tokens_per_sec=120.0,
                    decode_chunk_tokens=8,
                    max_decode_batch_size=4,
                    decode_batch_efficiency=0.65,
                ),
                "scheduler": LlmServingSchedulerConfig(
                    thermal_headroom_mpc_prefill_target_mode="marginal",
                    thermal_headroom_mpc_prefill_target_max_ready_decodes=(
                        max_ready_decodes
                    ),
                    thermal_headroom_mpc_prefill_target_max_debt_recovery_pressure=1.0,
                    thermal_headroom_mpc_prefill_marginal_decode_opportunity_cost_c_s_per_slot=100.0,
                    thermal_headroom_mpc_prefill_marginal_opportunity_cost_mode=(
                        "decode_batch_value"
                    ),
                    thermal_headroom_mpc_adaptive_prefill_chunking=True,
                    prediction_horizon_sec=0.0,
                    uncertainty_margin_c=0.0,
                ),
            }
        )
        requests = [
            RequestSpec("req-prefill", 0.0, 192, 64),
            RequestSpec("req-decode", 0.0, 64, 64),
        ]
        simulator = _LlmServingSimulator(
            config=config,
            policy_name="thermal-headroom-mpc",
            request_trace=requests,
            base_ns=1_700_000_000_000_000_000,
        )
        simulator._arrival_cursor = len(requests)
        simulator.requests["req-decode"].prefill_tokens_completed = 64
        simulator.ready = [
            PhaseWorkItem(
                request_id="req-prefill",
                phase_type="prefill",
                ready_sec=0.0,
                sequence=1,
                prompt_tokens=64,
            ),
            PhaseWorkItem(
                request_id="req-decode",
                phase_type="decode",
                ready_sec=0.0,
                sequence=2,
                output_tokens=8,
            ),
        ]
        return simulator

    gated_simulator = build_simulator(max_ready_decodes=0)
    gated_item = gated_simulator.ready[0]
    gated_decision = gated_simulator._decide(gated_item, record=False)
    gated_score = gated_simulator._thermal_headroom_mpc_score(
        gated_item,
        gated_decision,
    )

    exposed_simulator = build_simulator(max_ready_decodes=1)
    exposed_item = exposed_simulator.ready[0]
    exposed_decision = exposed_simulator._decide(exposed_item, record=False)
    exposed_score = exposed_simulator._thermal_headroom_mpc_score(
        exposed_item,
        exposed_decision,
    )

    gated_candidate = gated_simulator._thermal_headroom_mpc_prefill_target_candidate(
        item=gated_item,
        decision=gated_decision,
        score=gated_score,
    )
    exposed_candidate = exposed_simulator._thermal_headroom_mpc_prefill_target_candidate(
        item=exposed_item,
        decision=exposed_decision,
        score=exposed_score,
    )

    assert gated_candidate is None
    assert exposed_candidate is not None
    _target_item, target_decision, _target_score = exposed_candidate
    assert target_decision.metadata["mpc_prefill_marginal_decode_batch_ready_tokens"] > 0
    assert target_decision.metadata["mpc_prefill_marginal_decode_opportunity_cost"] > 0
    assert target_decision.metadata["mpc_prefill_marginal_decode_batch_size"] == 1.0


def test_thermal_headroom_mpc_target_candidate_mode_preserves_adaptive_baseline(
    tmp_path: Path,
) -> None:
    config = _small_config(tmp_path).model_copy(
        update={
            "policies": ["thermal-headroom-mpc"],
            "thermal": LlmServingThermalConfig(
                initial_temp_c=55.0,
                safe_temp_limit_c=80.0,
                debt_threshold_c=90.0,
                throttle_temp_c=90.0,
                prefill_chunk_tokens=64,
                prefill_tokens_per_sec=500.0,
            ),
            "scheduler": LlmServingSchedulerConfig(
                thermal_headroom_mpc_prefill_target_chunk_tokens=192,
                thermal_headroom_mpc_prefill_target_mode="candidate",
                prediction_horizon_sec=0.0,
                uncertainty_margin_c=0.0,
            ),
        }
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="thermal-headroom-mpc",
        request_trace=[],
        base_ns=1_700_000_000_000_000_000,
    )
    spec = RequestSpec("req-candidate", 0.0, 192, 8)

    chunk_tokens = simulator._next_prefill_chunk_tokens(
        spec=spec,
        completed_tokens=0,
    )

    assert chunk_tokens == 192
