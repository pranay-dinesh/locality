from __future__ import annotations

import json
from pathlib import Path

from locality.config import (
    LlmServingExperimentConfig,
    LlmServingMatrixConfig,
    LlmServingRequestConfig,
    LlmServingSchedulerConfig,
    LlmServingThermalConfig,
    LlmServingTokenMixConfig,
)
from locality.experiments.llm_serving_matrix import (
    _phase_aware_window_wins,
    _predictive_headroom_wins,
    _scenario_configs,
    _scenario_verdicts,
    _thermal_credit_hard_baseline_wins,
    _wilson_interval,
    run_llm_serving_matrix,
)
from locality.experiments.llm_serving_sim import (
    PhaseWorkItem,
    RequestSpec,
    _LlmServingSimulator,
)


def _matrix_base_config(tmp_path: Path) -> LlmServingExperimentConfig:
    return LlmServingExperimentConfig(
        experiment_name="matrix-test-base",
        output_db=tmp_path / "unused.sqlite",
        out_dir=tmp_path / "unused-report",
        policies=["fifo", "temp-aware", "reactive-threshold", "thermal-credit"],
        request=LlmServingRequestConfig(
            arrival_rate_rps=1.4,
            duration_sec=5.0,
            max_requests=6,
            prompt_tokens_min=64,
            prompt_tokens_max=96,
            output_tokens_min=16,
            output_tokens_max=24,
            slo_ms=5000.0,
            drain_timeout_sec=8.0,
        ),
        thermal=LlmServingThermalConfig(
            initial_temp_c=55.0,
            safe_temp_limit_c=65.0,
            debt_threshold_c=63.0,
            throttle_temp_c=75.0,
            prefill_tokens_per_sec=500.0,
            decode_tokens_per_sec=120.0,
            decode_chunk_tokens=8,
            sample_interval_sec=0.25,
        ),
        scheduler=LlmServingSchedulerConfig(
            reactive_delay_ms=100,
            temp_aware_delay_ms=100,
            thermal_credit_min_delay_ms=50,
            thermal_credit_max_delay_ms=200,
            thermal_credit_prefill_cost_c=1.0,
            thermal_credit_decode_cost_c=0.1,
            prediction_horizon_sec=3.0,
            uncertainty_margin_c=0.0,
        ),
    )


def test_llm_serving_matrix_writes_summary_reports(tmp_path: Path) -> None:
    config = LlmServingMatrixConfig(
        out_dir=tmp_path / "matrix-report",
        base=_matrix_base_config(tmp_path),
        policies=["fifo", "temp-aware", "reactive-threshold", "thermal-credit"],
        seeds=[3, 5],
        arrival_rates_rps=[1.0],
        slo_ms_values=[5000.0],
        safe_temp_limits_c=[65.0],
        decode_chunk_tokens_values=[8],
        max_decode_batch_size_values=[1],
        thermal_credit_max_delay_ms_values=[200],
        token_mixes=[
            LlmServingTokenMixConfig(
                name="tiny",
                prompt_tokens_min=64,
                prompt_tokens_max=96,
                output_tokens_min=16,
                output_tokens_max=24,
            )
        ],
    )

    result = run_llm_serving_matrix(config)

    assert result.scenario_count == 2
    assert result.run_count == 8
    assert result.verdict in {"supports", "conditional", "not-supported", "inconclusive"}
    assert (config.out_dir / "matrix_summary.json").exists()
    assert (config.out_dir / "matrix_summary.md").exists()
    assert (config.out_dir / "matrix_goodput.png").exists()
    assert (config.out_dir / "calibration.md").exists()

    summary = json.loads((config.out_dir / "matrix_summary.json").read_text(encoding="utf-8"))
    assert len(summary["rows"]) == 8
    assert len(summary["scenario_verdicts"]) == 2
    assert {row["policy_name"] for row in summary["aggregate"]} == {
        "fifo",
        "temp-aware",
        "reactive-threshold",
        "thermal-credit",
    }
    thermal_rows = [
        row for row in summary["rows"] if row["policy_name"] == "thermal-credit"
    ]
    assert all("goodput_delta_vs_reactive_pct" in row for row in thermal_rows)
    assert all("throttle_residency_sec" in row for row in thermal_rows)
    assert all("throttle_risk_residency_sec" in row for row in thermal_rows)
    assert all("power_capped_phase_count" in row for row in thermal_rows)
    assert all("mpc_fifo_power_cap_bypass_count" in row for row in thermal_rows)
    assert all("mpc_serving_power_cap_candidate_count" in row for row in thermal_rows)
    assert all("mpc_serving_power_cap_admissible_count" in row for row in thermal_rows)
    assert all("mpc_serving_power_cap_schedule_count" in row for row in thermal_rows)
    assert all(
        "mpc_serving_power_cap_utility_reject_count" in row
        for row in thermal_rows
    )
    assert all(
        "mpc_serving_power_cap_debt_reject_count" in row for row in thermal_rows
    )
    assert all(
        "mpc_serving_power_cap_stall_reject_count" in row for row in thermal_rows
    )
    assert all(
        "mpc_serving_power_cap_magnitude_reject_count" in row
        for row in thermal_rows
    )
    assert all(
        "mpc_blocked_decode_power_cap_bypass_count" in row
        for row in thermal_rows
    )
    assert all(
        "mpc_blocked_decode_power_cap_candidate_count" in row
        for row in thermal_rows
    )
    assert all(
        "mpc_blocked_decode_power_cap_admissible_count" in row
        for row in thermal_rows
    )
    assert all(
        "mpc_blocked_decode_power_cap_utility_reject_count" in row
        for row in thermal_rows
    )
    assert all(
        "mpc_decode_cooling_recovery_candidate_count" in row
        for row in thermal_rows
    )
    assert all(
        "mpc_decode_cooling_recovery_feasible_count" in row
        for row in thermal_rows
    )
    assert all(
        "mpc_decode_cooling_recovery_schedule_count" in row
        for row in thermal_rows
    )
    assert all(
        "mpc_decode_cooling_recovery_avg_batch_size" in row
        for row in thermal_rows
    )
    assert all(
        "mpc_decode_cooling_recovery_max_batch_size" in row
        for row in thermal_rows
    )
    assert all(
        "mpc_decode_cooling_recovery_utility_reject_count" in row
        for row in thermal_rows
    )
    assert all("mpc_ready_prefill_chunk_shrink_count" in row for row in thermal_rows)
    assert all("mpc_ready_prefill_chunk_growth_count" in row for row in thermal_rows)
    assert all("mpc_prefill_target_candidate_count" in row for row in thermal_rows)
    assert all("mpc_prefill_target_candidate_win_count" in row for row in thermal_rows)
    assert all("mpc_prefill_marginal_candidate_count" in row for row in thermal_rows)
    assert all("mpc_prefill_marginal_candidate_win_count" in row for row in thermal_rows)
    assert all("mpc_sparse_fifo_power_cap_schedule_count" in row for row in thermal_rows)
    assert all("mpc_sparse_fifo_full_speed_schedule_count" in row for row in thermal_rows)
    assert all("facility_joules_per_output_token" in row for row in thermal_rows)
    assert all("water_ml_per_output_token" in row for row in thermal_rows)
    assert "support_rate_ci95_low" in summary["overall"]
    assert "support_rate_ci95_high" in summary["overall"]
    assert summary["overall"]["evidence_strength"] in {
        "strong",
        "moderate",
        "exploratory",
        "negative",
        "inconclusive",
    }
    assert all("support_rate_ci95_low" in row for row in summary["regime_summary"])
    assert all("support_rate_ci95_high" in row for row in summary["regime_summary"])
    assert any(row["field"] == "slo_ms" for row in summary["regime_summary"])


def test_scenario_verdicts_keep_descriptors_for_single_policy_diagnostic() -> None:
    verdicts = _scenario_verdicts(
        [
            {
                "scenario_id": "scn-0000",
                "policy_name": "thermal-headroom-mpc",
                "seed": 13,
                "arrival_rate_rps": 1.6,
                "slo_ms": 20_000.0,
                "safe_temp_limit_c": 62.5,
                "ambient_temp_c": 45.0,
                "scenario_prefill_chunk_tokens": 96,
                "decode_chunk_tokens": 8,
                "max_decode_batch_size": 4,
                "thermal_credit_max_delay_ms": 500,
                "token_mix": "decode_heavy",
            }
        ]
    )

    assert verdicts == [
        {
            "scenario_id": "scn-0000",
            "verdict": "inconclusive",
            "reason": "thermal-headroom policy or reactive-threshold was not run",
            "seed": 13,
            "arrival_rate_rps": 1.6,
            "slo_ms": 20_000.0,
            "safe_temp_limit_c": 62.5,
            "ambient_temp_c": 45.0,
            "scenario_prefill_chunk_tokens": 96,
            "decode_chunk_tokens": 8,
            "max_decode_batch_size": 4,
            "thermal_credit_max_delay_ms": 500,
            "token_mix": "decode_heavy",
        }
    ]


def test_wilson_interval_bounds_observed_rate() -> None:
    low, high = _wilson_interval(27, 30)

    assert low is not None
    assert high is not None
    assert 0.70 < low < 0.90
    assert 0.90 < high < 1.0
    assert _wilson_interval(0, 0) == (None, None)


def test_baseline_plus_sensitivities_covers_each_sweep_axis(tmp_path: Path) -> None:
    config = LlmServingMatrixConfig(
        scenario_mode="baseline_plus_sensitivities",
        out_dir=tmp_path / "matrix-report",
        base=_matrix_base_config(tmp_path),
        seeds=[3, 5],
        arrival_rates_rps=[1.0, 1.2],
        slo_ms_values=[5000.0, 3000.0],
        safe_temp_limits_c=[65.0, 63.0],
        ambient_temp_values_c=[55.0, 50.0],
        decode_chunk_tokens_values=[8, 4],
        max_decode_batch_size_values=[1, 2],
        thermal_credit_max_delay_ms_values=[200, 400],
        token_mixes=[
            LlmServingTokenMixConfig(
                name="tiny",
                prompt_tokens_min=64,
                prompt_tokens_max=96,
                output_tokens_min=16,
                output_tokens_max=24,
            )
        ],
    )

    scenarios = _scenario_configs(config)

    assert len(scenarios) == 28
    assert {scenario.seed for scenario in scenarios} == {3, 5}
    assert {scenario.arrival_rate_rps for scenario in scenarios} == {1.0, 1.2}
    assert {scenario.slo_ms for scenario in scenarios} == {3000.0, 5000.0}
    assert {scenario.safe_temp_limit_c for scenario in scenarios} == {63.0, 65.0}
    assert {scenario.ambient_temp_c for scenario in scenarios} == {50.0, 55.0}
    assert {scenario.decode_chunk_tokens for scenario in scenarios} == {4, 8}
    assert {scenario.max_decode_batch_size for scenario in scenarios} == {1, 2}
    assert {scenario.thermal_credit_max_delay_ms for scenario in scenarios} == {200, 400}


def test_matrix_verdict_uses_best_thermal_headroom_candidate() -> None:
    base_row = {
        "arrival_rate_rps": 1.0,
        "decode_chunk_tokens": 8,
        "max_decode_batch_size": 4,
        "safe_temp_limit_c": 64.0,
        "ambient_temp_c": 45.0,
        "scenario_id": "scn-thermal",
        "scenario_prefill_chunk_tokens": 128,
        "seed": 7,
        "slo_ms": 10_000.0,
        "thermal_credit_max_delay_ms": 500,
        "throttle_risk_sample_count": 0,
        "token_mix": "tiny",
    }
    rows = [
        {
            **base_row,
            "policy_name": "reactive-threshold",
            "goodput_requests_per_sec": 1.0,
            "thermal_debt_c_s": 20.0,
        },
        {
            **base_row,
            "policy_name": "thermal-credit",
            "goodput_requests_per_sec": 0.9,
            "thermal_debt_c_s": 4.0,
        },
        {
            **base_row,
            "policy_name": "thermal-credit-window",
            "goodput_requests_per_sec": 1.1,
            "thermal_debt_c_s": 5.0,
        },
        {
            **base_row,
            "policy_name": "sarathi-like",
            "goodput_requests_per_sec": 1.05,
            "thermal_debt_c_s": 10.0,
        },
    ]

    verdict = _scenario_verdicts(rows)[0]
    hard_wins = _thermal_credit_hard_baseline_wins(rows)

    assert verdict["verdict"] == "supports"
    assert verdict["thermal_policy_name"] == "thermal-credit-window"
    assert hard_wins == {"win_count": 1, "n": 1}


def test_matrix_predictive_headroom_wins_compare_against_window() -> None:
    base_row = {
        "arrival_rate_rps": 1.0,
        "decode_chunk_tokens": 8,
        "max_decode_batch_size": 4,
        "safe_temp_limit_c": 64.0,
        "ambient_temp_c": 45.0,
        "scenario_id": "scn-predictive",
        "scenario_prefill_chunk_tokens": 128,
        "seed": 7,
        "slo_ms": 10_000.0,
        "thermal_credit_max_delay_ms": 500,
        "throttle_risk_sample_count": 0,
        "token_mix": "tiny",
    }
    rows = [
        {
            **base_row,
            "policy_name": "reactive-threshold",
            "goodput_requests_per_sec": 1.0,
            "thermal_debt_c_s": 20.0,
        },
        {
            **base_row,
            "policy_name": "thermal-credit-window",
            "goodput_requests_per_sec": 1.1,
            "thermal_debt_c_s": 5.0,
        },
        {
            **base_row,
            "policy_name": "thermal-headroom-mpc",
            "goodput_requests_per_sec": 1.2,
            "thermal_debt_c_s": 5.5,
        },
    ]

    assert _predictive_headroom_wins(rows) == {"win_count": 1, "n": 1}


def test_matrix_verdict_tie_breaks_thermal_candidate_by_lower_debt() -> None:
    base_row = {
        "arrival_rate_rps": 1.0,
        "decode_chunk_tokens": 8,
        "max_decode_batch_size": 4,
        "safe_temp_limit_c": 64.0,
        "ambient_temp_c": 45.0,
        "scenario_id": "scn-thermal-tie",
        "scenario_prefill_chunk_tokens": 128,
        "seed": 7,
        "slo_ms": 10_000.0,
        "thermal_credit_max_delay_ms": 500,
        "throttle_risk_sample_count": 0,
        "token_mix": "tiny",
    }
    rows = [
        {
            **base_row,
            "policy_name": "reactive-threshold",
            "goodput_requests_per_sec": 1.0,
            "thermal_debt_c_s": 20.0,
            "p95_latency_ms": 2000.0,
        },
        {
            **base_row,
            "policy_name": "thermal-credit",
            "goodput_requests_per_sec": 1.1,
            "thermal_debt_c_s": 4.0,
            "p95_latency_ms": 2200.0,
        },
        {
            **base_row,
            "policy_name": "thermal-credit-window",
            "goodput_requests_per_sec": 1.1,
            "thermal_debt_c_s": 5.0,
            "p95_latency_ms": 2100.0,
        },
    ]

    verdict = _scenario_verdicts(rows)[0]

    assert verdict["verdict"] == "supports"
    assert verdict["thermal_policy_name"] == "thermal-credit"


def test_matrix_verdict_counts_win_when_reactive_goodput_is_zero() -> None:
    base_row = {
        "arrival_rate_rps": 1.4,
        "decode_chunk_tokens": 8,
        "max_decode_batch_size": 2,
        "safe_temp_limit_c": 60.0,
        "ambient_temp_c": 45.0,
        "scenario_id": "scn-zero-reactive",
        "scenario_prefill_chunk_tokens": 96,
        "seed": 7,
        "slo_ms": 10_000.0,
        "thermal_credit_max_delay_ms": 500,
        "throttle_risk_sample_count": 0,
        "token_mix": "decode_pressure",
    }
    rows = [
        {
            **base_row,
            "policy_name": "reactive-threshold",
            "goodput_requests_per_sec": 0.0,
            "thermal_debt_c_s": 40.0,
            "p95_latency_ms": None,
        },
        {
            **base_row,
            "policy_name": "thermal-credit",
            "goodput_requests_per_sec": 0.1,
            "thermal_debt_c_s": 10.0,
            "p95_latency_ms": 20_000.0,
        },
    ]

    verdict = _scenario_verdicts(rows)[0]

    assert verdict["verdict"] == "supports"
    assert verdict["goodput_gain_vs_reactive_pct"] == float("inf")


def test_hard_baseline_win_prefers_thermally_feasible_reference() -> None:
    base_row = {
        "arrival_rate_rps": 1.0,
        "decode_chunk_tokens": 8,
        "max_decode_batch_size": 4,
        "safe_temp_limit_c": 62.0,
        "ambient_temp_c": 45.0,
        "scenario_id": "scn-feasible-hard",
        "scenario_prefill_chunk_tokens": 128,
        "seed": 7,
        "slo_ms": 10_000.0,
        "thermal_credit_max_delay_ms": 500,
        "throttle_risk_sample_count": 0,
        "token_mix": "tiny",
    }
    rows = [
        {
            **base_row,
            "policy_name": "reactive-threshold",
            "goodput_requests_per_sec": 1.0,
            "thermal_debt_c_s": 12.0,
            "max_temp_c": 62.4,
        },
        {
            **base_row,
            "policy_name": "sarathi-like",
            "goodput_requests_per_sec": 2.0,
            "thermal_debt_c_s": 30.0,
            "max_temp_c": 66.0,
        },
        {
            **base_row,
            "policy_name": "thermal-credit-window",
            "goodput_requests_per_sec": 1.1,
            "thermal_debt_c_s": 11.0,
            "max_temp_c": 62.0,
        },
    ]

    hard_wins = _thermal_credit_hard_baseline_wins(rows)

    assert hard_wins == {"win_count": 1, "n": 1}


def test_hard_baseline_can_use_power_cap_only_reference() -> None:
    base_row = {
        "arrival_rate_rps": 1.0,
        "decode_chunk_tokens": 8,
        "max_decode_batch_size": 4,
        "safe_temp_limit_c": 62.0,
        "ambient_temp_c": 45.0,
        "scenario_id": "scn-power-cap-ref",
        "scenario_prefill_chunk_tokens": 128,
        "seed": 7,
        "slo_ms": 10_000.0,
        "thermal_credit_max_delay_ms": 500,
        "throttle_risk_sample_count": 0,
        "token_mix": "tiny",
    }
    rows = [
        {
            **base_row,
            "policy_name": "reactive-threshold",
            "goodput_requests_per_sec": 0.10,
            "thermal_debt_c_s": 20.0,
            "max_temp_c": 62.1,
        },
        {
            **base_row,
            "policy_name": "power-cap-only",
            "goodput_requests_per_sec": 0.20,
            "thermal_debt_c_s": 18.0,
            "max_temp_c": 62.0,
        },
        {
            **base_row,
            "policy_name": "thermal-headroom-mpc",
            "goodput_requests_per_sec": 0.25,
            "thermal_debt_c_s": 18.5,
            "max_temp_c": 62.0,
        },
    ]

    hard_wins = _thermal_credit_hard_baseline_wins(rows)

    assert hard_wins == {"win_count": 1, "n": 1}


def test_hard_baseline_can_use_sarathi_power_cap_reference() -> None:
    base_row = {
        "arrival_rate_rps": 1.0,
        "decode_chunk_tokens": 8,
        "max_decode_batch_size": 4,
        "safe_temp_limit_c": 62.0,
        "ambient_temp_c": 45.0,
        "scenario_id": "scn-sarathi-power-cap-ref",
        "scenario_prefill_chunk_tokens": 128,
        "seed": 7,
        "slo_ms": 10_000.0,
        "thermal_credit_max_delay_ms": 500,
        "throttle_risk_sample_count": 0,
        "token_mix": "tiny",
    }
    rows = [
        {
            **base_row,
            "policy_name": "reactive-threshold",
            "goodput_requests_per_sec": 0.10,
            "thermal_debt_c_s": 20.0,
            "max_temp_c": 62.1,
        },
        {
            **base_row,
            "policy_name": "sarathi-power-cap",
            "goodput_requests_per_sec": 0.22,
            "thermal_debt_c_s": 18.0,
            "max_temp_c": 62.0,
        },
        {
            **base_row,
            "policy_name": "power-cap-only",
            "goodput_requests_per_sec": 0.20,
            "thermal_debt_c_s": 18.0,
            "max_temp_c": 62.0,
        },
        {
            **base_row,
            "policy_name": "thermal-headroom-mpc",
            "goodput_requests_per_sec": 0.25,
            "thermal_debt_c_s": 18.5,
            "max_temp_c": 62.0,
        },
    ]

    hard_wins = _thermal_credit_hard_baseline_wins(rows)

    assert hard_wins == {"win_count": 1, "n": 1}


def test_phase_aware_window_win_allows_debt_below_reactive_envelope() -> None:
    base_row = {
        "arrival_rate_rps": 1.4,
        "decode_chunk_tokens": 8,
        "max_decode_batch_size": 2,
        "max_temp_c": 61.5,
        "safe_temp_limit_c": 62.0,
        "ambient_temp_c": 45.0,
        "scenario_id": "scn-window-win",
        "scenario_prefill_chunk_tokens": 96,
        "seed": 3,
        "slo_ms": 10_000.0,
        "thermal_credit_max_delay_ms": 500,
        "throttle_risk_sample_count": 0,
        "token_mix": "decode_pressure",
    }
    rows = [
        {
            **base_row,
            "policy_name": "reactive-threshold",
            "goodput_requests_per_sec": 0.14,
            "thermal_debt_c_s": 43.0,
        },
        {
            **base_row,
            "policy_name": "thermal-credit",
            "goodput_requests_per_sec": 0.21,
            "thermal_debt_c_s": 21.0,
        },
        {
            **base_row,
            "policy_name": "thermal-credit-window",
            "goodput_requests_per_sec": 0.25,
            "thermal_debt_c_s": 29.0,
        },
    ]

    assert _phase_aware_window_wins(rows) == {"win_count": 1, "n": 1}


def test_cheapest_phase_first_prefers_ready_decode() -> None:
    config = LlmServingExperimentConfig(
        policies=["cheapest-phase-first"],
        request=LlmServingRequestConfig(slo_ms=10000.0),
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="cheapest-phase-first",
        request_trace=[
            RequestSpec("req-prefill", 0.0, 512, 32),
            RequestSpec("req-decode", 0.0, 512, 32),
        ],
        base_ns=1_710_000_000_000_000_000,
    )
    simulator.ready = [
        PhaseWorkItem("req-prefill", "prefill", ready_sec=0.0, sequence=1, prompt_tokens=512),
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
    assert scheduled.decision.reason == "fifo no-control baseline"


def test_slo_fifo_orders_by_request_deadline_before_sequence() -> None:
    config = LlmServingExperimentConfig(
        policies=["slo-fifo"],
        request=LlmServingRequestConfig(slo_ms=10000.0),
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="slo-fifo",
        request_trace=[
            RequestSpec("req-old", 0.0, 512, 32),
            RequestSpec("req-new", 5.0, 512, 32),
        ],
        base_ns=1_710_000_000_000_000_000,
    )
    simulator.ready = [
        PhaseWorkItem("req-new", "prefill", ready_sec=0.0, sequence=1, prompt_tokens=512),
        PhaseWorkItem("req-old", "prefill", ready_sec=0.0, sequence=2, prompt_tokens=512),
    ]

    scheduled = simulator._schedule_next_phase()

    assert scheduled.item.request_id == "req-old"


def test_temp_aware_baseline_delays_when_predicted_hot() -> None:
    config = LlmServingExperimentConfig(
        policies=["temp-aware"],
        thermal=LlmServingThermalConfig(
            initial_temp_c=65.0,
            safe_temp_limit_c=64.0,
            throttle_temp_c=90.0,
        ),
        scheduler=LlmServingSchedulerConfig(
            temp_aware_delay_ms=123,
            prediction_horizon_sec=0.0,
        ),
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="temp-aware",
        request_trace=[RequestSpec("req-hot", 0.0, 512, 32)],
        base_ns=1_710_000_000_000_000_000,
    )
    simulator.ready = [
        PhaseWorkItem("req-hot", "prefill", ready_sec=0.0, sequence=1, prompt_tokens=512)
    ]

    scheduled = simulator._schedule_next_phase()

    assert scheduled.delay_sec == 0.123
    assert scheduled.decision is not None
    assert scheduled.decision.reason == "current temperature above safe limit"


def test_decode_batching_runs_multiple_ready_decode_chunks_together() -> None:
    config = LlmServingExperimentConfig(
        policies=["cheapest-phase-first"],
        request=LlmServingRequestConfig(slo_ms=10000.0),
        thermal=LlmServingThermalConfig(max_decode_batch_size=2),
    )
    simulator = _LlmServingSimulator(
        config=config,
        policy_name="cheapest-phase-first",
        request_trace=[
            RequestSpec("req-a", 0.0, 128, 8),
            RequestSpec("req-b", 0.0, 128, 8),
        ],
        base_ns=1_710_000_000_000_000_000,
    )
    simulator._arrival_cursor = 2
    simulator.ready = [
        PhaseWorkItem(
            "req-a",
            "decode",
            ready_sec=0.0,
            sequence=1,
            output_tokens=8,
            previous_phase_type="prefill",
        ),
        PhaseWorkItem(
            "req-b",
            "decode",
            ready_sec=0.0,
            sequence=2,
            output_tokens=8,
            previous_phase_type="prefill",
        ),
    ]

    scheduled = simulator._schedule_next_phase()
    simulator._run_scheduled_phase(scheduled)
    summary = simulator._summary()

    assert simulator.ready == []
    assert summary["completed_request_count"] == 2
    assert summary["serving"]["max_observed_decode_batch_size"] == 2
    batch_start_events = [
        event
        for event in simulator.events
        if event.event_type == "job_start" and event.workload_class == "decode"
    ]
    assert len(batch_start_events) == 2
    assert all(event.batch_size == 2 for event in batch_start_events)
    assert all(event.metadata["decode_batch_size"] == 2 for event in batch_start_events)


def test_matrix_calibration_report_summarizes_configured_telemetry(
    tmp_path: Path,
) -> None:
    calibration_path = tmp_path / "external" / "summary.json"
    calibration_path.parent.mkdir(parents=True)
    calibration_path.write_text(
        json.dumps(
            {
                "run_name": "external-calibration",
                "metrics": {
                    "temperature_gpu_c": {"max": 71.5},
                    "power_draw_w": {"avg": 155.0},
                    "thermal_debt_c_s": 42.0,
                },
                "phase_fingerprints": [{"phase_key": "decode"}],
            }
        ),
        encoding="utf-8",
    )
    config = LlmServingMatrixConfig(
        out_dir=tmp_path / "matrix-report",
        base=_matrix_base_config(tmp_path),
        policies=["fifo", "reactive-threshold", "thermal-credit"],
        seeds=[3],
        arrival_rates_rps=[1.0],
        slo_ms_values=[5000.0],
        safe_temp_limits_c=[65.0],
        decode_chunk_tokens_values=[8],
        max_decode_batch_size_values=[1],
        thermal_credit_max_delay_ms_values=[200],
        token_mixes=[
            LlmServingTokenMixConfig(
                name="tiny",
                prompt_tokens_min=64,
                prompt_tokens_max=96,
                output_tokens_min=16,
                output_tokens_max=24,
            )
        ],
        calibration_summary_paths=[calibration_path],
    )

    run_llm_serving_matrix(config)

    calibration = json.loads((config.out_dir / "calibration.json").read_text(encoding="utf-8"))
    calibration_md = (config.out_dir / "calibration.md").read_text(encoding="utf-8")
    assert calibration["aggregate"]["observation_count"] == 1
    assert calibration["aggregate"]["max_temp_c_max"] == 71.5
    assert calibration["observations"][0]["phase_fingerprint_count"] == 1
    assert "Simulator Assumptions" in calibration_md
