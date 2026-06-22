from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from locality.config import (
    LlmServingExperimentConfig,
    LlmServingMatrixConfig,
    LlmServingTokenMixConfig,
)
from locality.experiments.llm_serving_sim import (
    _LlmServingSimulator,
    _normalize_policy_name,
    _pct_delta,
    generate_request_trace,
)


@dataclass(frozen=True, slots=True)
class LlmServingMatrixResult:
    out_dir: Path
    scenario_count: int
    run_count: int
    verdict: str
    summary: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _Scenario:
    scenario_id: str
    seed: int
    arrival_rate_rps: float
    slo_ms: float
    safe_temp_limit_c: float
    ambient_temp_c: float
    prefill_chunk_tokens: int | None
    decode_chunk_tokens: int
    max_decode_batch_size: int
    thermal_credit_max_delay_ms: int
    token_mix_name: str
    config: LlmServingExperimentConfig


_ScenarioTuple = tuple[
    int,
    float,
    float,
    float,
    float,
    int | None,
    int,
    int,
    int,
    LlmServingTokenMixConfig,
]

_THERMAL_POLICY_NAMES = (
    "thermal-headroom-mpc",
    "thermal-credit-window",
    "thermal-credit",
)
_HARDER_REFERENCE_POLICY_NAMES = (
    "slo-fifo",
    "cheapest-phase-first",
    "sarathi-like",
    "sarathi-power-cap",
    "power-cap-only",
    "temp-aware",
    "reactive-threshold",
)
_THERMAL_FEASIBLE_TEMP_MARGIN_C = 1.0
_THERMAL_CANDIDATE_GOODPUT_TIE_PCT = 0.5


def _scenario_configs(config: LlmServingMatrixConfig) -> list[_Scenario]:
    scenarios: list[_Scenario] = []
    for index, (
        seed,
        arrival_rate,
        slo_ms,
        safe_temp_limit_c,
        ambient_temp_c,
        prefill_chunk_tokens,
        decode_chunk_tokens,
        max_decode_batch_size,
        thermal_credit_max_delay_ms,
        token_mix,
    ) in enumerate(_scenario_parameter_tuples(config)):
        scenario_id = f"scn-{index:04d}"
        request = config.base.request.model_copy(
            update={
                "arrival_rate_rps": arrival_rate,
                "slo_ms": slo_ms,
                "prompt_tokens_min": token_mix.prompt_tokens_min,
                "prompt_tokens_max": token_mix.prompt_tokens_max,
                "output_tokens_min": token_mix.output_tokens_min,
                "output_tokens_max": token_mix.output_tokens_max,
            }
        )
        thermal = config.base.thermal.model_copy(
            update={
                "safe_temp_limit_c": safe_temp_limit_c,
                "ambient_temp_c": ambient_temp_c,
                "debt_threshold_c": safe_temp_limit_c - 2.0,
                "prefill_chunk_tokens": prefill_chunk_tokens,
                "decode_chunk_tokens": decode_chunk_tokens,
                "max_decode_batch_size": max_decode_batch_size,
            }
        )
        scheduler = config.base.scheduler.model_copy(
            update={
                "thermal_credit_max_delay_ms": thermal_credit_max_delay_ms,
            }
        )
        scenario_config = config.base.model_copy(
            update={
                "experiment_name": f"{config.experiment_name}_{scenario_id}",
                "random_seed": seed,
                "policies": config.policies,
                "request": request,
                "thermal": thermal,
                "scheduler": scheduler,
            },
            deep=True,
        )
        scenarios.append(
            _Scenario(
                scenario_id=scenario_id,
                seed=seed,
                arrival_rate_rps=arrival_rate,
                slo_ms=slo_ms,
                safe_temp_limit_c=safe_temp_limit_c,
                ambient_temp_c=ambient_temp_c,
                prefill_chunk_tokens=prefill_chunk_tokens,
                decode_chunk_tokens=decode_chunk_tokens,
                max_decode_batch_size=max_decode_batch_size,
                thermal_credit_max_delay_ms=thermal_credit_max_delay_ms,
                token_mix_name=token_mix.name,
                config=scenario_config,
            )
        )
    return scenarios


def _scenario_parameter_tuples(config: LlmServingMatrixConfig) -> list[_ScenarioTuple]:
    if config.scenario_mode == "full_product":
        return [
            (
                seed,
                arrival_rate,
                slo_ms,
                safe_temp_limit_c,
                ambient_temp_c,
                prefill_chunk_tokens,
                decode_chunk_tokens,
                max_decode_batch_size,
                thermal_credit_max_delay_ms,
                token_mix,
            )
            for (
                seed,
                arrival_rate,
                slo_ms,
                safe_temp_limit_c,
                ambient_temp_c,
                prefill_chunk_tokens,
                decode_chunk_tokens,
                max_decode_batch_size,
                thermal_credit_max_delay_ms,
                token_mix,
            ) in product(
                config.seeds,
                config.arrival_rates_rps,
                config.slo_ms_values,
                config.safe_temp_limits_c,
                _ambient_temp_values_c(config),
                _prefill_chunk_tokens_values(config),
                config.decode_chunk_tokens_values,
                config.max_decode_batch_size_values,
                config.thermal_credit_max_delay_ms_values,
                config.token_mixes,
            )
        ]
    if config.scenario_mode == "baseline_plus_sensitivities":
        return _baseline_plus_sensitivity_tuples(config)
    raise ValueError(f"unknown LLM-serving scenario mode: {config.scenario_mode}")


def _baseline_plus_sensitivity_tuples(
    config: LlmServingMatrixConfig,
) -> list[_ScenarioTuple]:
    base_slo_ms = _first_float(config.slo_ms_values, "slo_ms_values")
    base_safe_temp_c = _first_float(config.safe_temp_limits_c, "safe_temp_limits_c")
    base_ambient_temp_c = _first_float(
        _ambient_temp_values_c(config),
        "ambient_temp_values_c",
    )
    base_prefill_chunk_tokens = _first_prefill_chunk_tokens(config)
    base_decode_chunk_tokens = _first_int(
        config.decode_chunk_tokens_values,
        "decode_chunk_tokens_values",
    )
    base_delay_ms = _first_int(
        config.thermal_credit_max_delay_ms_values,
        "thermal_credit_max_delay_ms_values",
    )
    sensitivity_arrival_rate = _representative_arrival_rate(config)

    rows: list[_ScenarioTuple] = []
    seen: set[tuple[Any, ...]] = set()

    def append_unique(row: _ScenarioTuple) -> None:
        key = (
            *row[:9],
            row[9].name,
            row[9].prompt_tokens_min,
            row[9].prompt_tokens_max,
            row[9].output_tokens_min,
            row[9].output_tokens_max,
        )
        if key in seen:
            return
        seen.add(key)
        rows.append(row)

    for seed, arrival_rate, max_decode_batch_size, token_mix in product(
        config.seeds,
        config.arrival_rates_rps,
        config.max_decode_batch_size_values,
        config.token_mixes,
    ):
        append_unique(
            (
                seed,
                arrival_rate,
                base_slo_ms,
                base_safe_temp_c,
                base_ambient_temp_c,
                base_prefill_chunk_tokens,
                base_decode_chunk_tokens,
                max_decode_batch_size,
                base_delay_ms,
                token_mix,
            )
        )

    for seed, max_decode_batch_size, token_mix in product(
        config.seeds,
        config.max_decode_batch_size_values,
        config.token_mixes,
    ):
        for slo_ms in config.slo_ms_values:
            if slo_ms != base_slo_ms:
                append_unique(
                    (
                        seed,
                        sensitivity_arrival_rate,
                        slo_ms,
                        base_safe_temp_c,
                        base_ambient_temp_c,
                        base_prefill_chunk_tokens,
                        base_decode_chunk_tokens,
                        max_decode_batch_size,
                        base_delay_ms,
                        token_mix,
                    )
                )
        for safe_temp_limit_c in config.safe_temp_limits_c:
            if safe_temp_limit_c != base_safe_temp_c:
                append_unique(
                    (
                        seed,
                        sensitivity_arrival_rate,
                        base_slo_ms,
                        safe_temp_limit_c,
                        base_ambient_temp_c,
                        base_prefill_chunk_tokens,
                        base_decode_chunk_tokens,
                        max_decode_batch_size,
                        base_delay_ms,
                        token_mix,
                    )
                )
        for ambient_temp_c in _ambient_temp_values_c(config):
            if ambient_temp_c != base_ambient_temp_c:
                append_unique(
                    (
                        seed,
                        sensitivity_arrival_rate,
                        base_slo_ms,
                        base_safe_temp_c,
                        ambient_temp_c,
                        base_prefill_chunk_tokens,
                        base_decode_chunk_tokens,
                        max_decode_batch_size,
                        base_delay_ms,
                        token_mix,
                    )
                )
        for prefill_chunk_tokens in _prefill_chunk_tokens_values(config):
            if prefill_chunk_tokens != base_prefill_chunk_tokens:
                append_unique(
                    (
                        seed,
                        sensitivity_arrival_rate,
                        base_slo_ms,
                        base_safe_temp_c,
                        base_ambient_temp_c,
                        prefill_chunk_tokens,
                        base_decode_chunk_tokens,
                        max_decode_batch_size,
                        base_delay_ms,
                        token_mix,
                    )
                )
        for decode_chunk_tokens in config.decode_chunk_tokens_values:
            if decode_chunk_tokens != base_decode_chunk_tokens:
                append_unique(
                    (
                        seed,
                        sensitivity_arrival_rate,
                        base_slo_ms,
                        base_safe_temp_c,
                        base_ambient_temp_c,
                        base_prefill_chunk_tokens,
                        decode_chunk_tokens,
                        max_decode_batch_size,
                        base_delay_ms,
                        token_mix,
                    )
                )
        for thermal_credit_max_delay_ms in config.thermal_credit_max_delay_ms_values:
            if thermal_credit_max_delay_ms != base_delay_ms:
                append_unique(
                    (
                        seed,
                        sensitivity_arrival_rate,
                        base_slo_ms,
                        base_safe_temp_c,
                        base_ambient_temp_c,
                        base_prefill_chunk_tokens,
                        base_decode_chunk_tokens,
                        max_decode_batch_size,
                        thermal_credit_max_delay_ms,
                        token_mix,
                    )
                )
    return rows


def _first_float(values: list[float], field_name: str) -> float:
    if not values:
        raise ValueError(f"{field_name} must contain at least one value")
    return values[0]


def _first_int(values: list[int], field_name: str) -> int:
    if not values:
        raise ValueError(f"{field_name} must contain at least one value")
    return values[0]


def _prefill_chunk_tokens_values(config: LlmServingMatrixConfig) -> list[int | None]:
    if config.prefill_chunk_tokens_values:
        return config.prefill_chunk_tokens_values
    return [config.base.thermal.prefill_chunk_tokens]


def _first_prefill_chunk_tokens(config: LlmServingMatrixConfig) -> int | None:
    return _prefill_chunk_tokens_values(config)[0]


def _ambient_temp_values_c(config: LlmServingMatrixConfig) -> list[float]:
    if config.ambient_temp_values_c:
        return config.ambient_temp_values_c
    return [config.base.thermal.ambient_temp_c]


def _representative_arrival_rate(config: LlmServingMatrixConfig) -> float:
    if config.base.request.arrival_rate_rps in config.arrival_rates_rps:
        return config.base.request.arrival_rate_rps
    return _first_float(config.arrival_rates_rps, "arrival_rates_rps")


def _run_scenario(
    scenario: _Scenario,
    policies: list[str],
    scenario_index: int,
) -> list[dict[str, Any]]:
    request_trace = generate_request_trace(scenario.config)
    if not request_trace:
        raise ValueError(f"scenario {scenario.scenario_id} generated no requests")

    rows: list[dict[str, Any]] = []
    for policy_index, raw_policy_name in enumerate(policies):
        policy_name = _normalize_policy_name(raw_policy_name)
        simulator = _LlmServingSimulator(
            config=scenario.config,
            policy_name=policy_name,
            request_trace=request_trace,
            base_ns=1_710_000_000_000_000_000
            + scenario_index * 1_000_000_000_000
            + policy_index * 10_000_000_000,
        )
        summary = simulator.run()
        rows.append(_flatten_summary(scenario, policy_name, summary))
    return rows


def _flatten_summary(
    scenario: _Scenario,
    policy_name: str,
    summary: dict[str, Any],
) -> dict[str, Any]:
    return {
        "scenario_id": scenario.scenario_id,
        "seed": scenario.seed,
        "arrival_rate_rps": scenario.arrival_rate_rps,
        "slo_ms": scenario.slo_ms,
        "safe_temp_limit_c": scenario.safe_temp_limit_c,
        "ambient_temp_c": scenario.ambient_temp_c,
        "scenario_prefill_chunk_tokens": scenario.prefill_chunk_tokens,
        "decode_chunk_tokens": scenario.decode_chunk_tokens,
        "max_decode_batch_size": scenario.max_decode_batch_size,
        "thermal_credit_max_delay_ms": scenario.thermal_credit_max_delay_ms,
        "token_mix": scenario.token_mix_name,
        "policy_name": policy_name,
        "request_count": summary["request_count"],
        "completed_request_count": summary["completed_request_count"],
        "good_request_count": summary["good_request_count"],
        "goodput_requests_per_sec": summary["goodput_requests_per_sec"],
        "completed_requests_per_sec": summary["completed_requests_per_sec"],
        "goodput_output_tokens_per_sec": summary["goodput_output_tokens_per_sec"],
        "completed_output_tokens_per_sec": summary["completed_output_tokens_per_sec"],
        "prefill_chunk_tokens": summary["serving"]["prefill_chunk_tokens"],
        "avg_prefill_chunk_tokens": summary["serving"]["avg_prefill_chunk_tokens"],
        "avg_decode_batch_size": summary["serving"]["avg_decode_batch_size"],
        "max_observed_decode_batch_size": summary["serving"][
            "max_observed_decode_batch_size"
        ],
        "mixed_batch_count": summary["serving"]["mixed_batch_count"],
        "avg_mixed_batch_size": summary["serving"]["avg_mixed_batch_size"],
        "mixed_prefill_chunk_count": summary["serving"]["mixed_prefill_chunk_count"],
        "avg_mixed_prefill_count": summary["serving"]["avg_mixed_prefill_count"],
        "p95_latency_ms": summary["latency_ms"]["p95"],
        "p99_latency_ms": summary["latency_ms"]["p99"],
        "ttft_p95_ms": summary["ttft_ms"]["p95"],
        "max_temp_c": summary["thermal"]["max_temp_c"],
        "thermal_debt_c_s": summary["thermal"]["thermal_debt_c_s"],
        "avg_hotspot_excess_c": summary["thermal"]["avg_hotspot_excess_c"],
        "max_hotspot_excess_c": summary["thermal"]["max_hotspot_excess_c"],
        "throttle_sample_count": summary["thermal"]["throttle_sample_count"],
        "throttle_residency_sec": summary["thermal"]["throttle_residency_sec"],
        "throttle_risk_sample_count": summary["thermal"]["throttle_risk_sample_count"],
        "throttle_risk_residency_sec": summary["thermal"][
            "throttle_risk_residency_sec"
        ],
        "energy_j": summary["energy"]["energy_j"],
        "joules_per_completed_request": summary["energy"][
            "joules_per_completed_request"
        ],
        "joules_per_good_request": summary["energy"]["joules_per_good_request"],
        "joules_per_output_token": summary["energy"]["joules_per_output_token"],
        "facility_effective_pue": summary["facility"]["effective_pue"],
        "facility_effective_wue_l_per_kwh": summary["facility"][
            "effective_wue_l_per_kwh"
        ],
        "facility_joules_per_output_token": summary["facility"][
            "facility_joules_per_output_token"
        ],
        "water_ml_per_output_token": summary["facility"]["water_ml_per_output_token"],
        "good_output_tokens_per_facility_kwh": summary["facility"][
            "good_output_tokens_per_facility_kwh"
        ],
        "good_output_tokens_per_liter": summary["facility"][
            "good_output_tokens_per_liter"
        ],
        "decision_count": summary["controller"]["decision_count"],
        "delayed_decision_count": summary["controller"]["delayed_decision_count"],
        "controller_delay_ms": summary["controller"]["controller_delay_ms"],
        "power_capped_phase_count": summary["controller"][
            "power_capped_phase_count"
        ],
        "mpc_power_capped_phase_count": summary["controller"][
            "mpc_power_capped_phase_count"
        ],
        "mpc_fifo_power_cap_bypass_count": summary["controller"][
            "mpc_fifo_power_cap_bypass_count"
        ],
        "mpc_serving_power_cap_candidate_count": summary["controller"][
            "mpc_serving_power_cap_candidate_count"
        ],
        "mpc_serving_power_cap_admissible_count": summary["controller"][
            "mpc_serving_power_cap_admissible_count"
        ],
        "mpc_serving_power_cap_utility_reject_count": summary["controller"][
            "mpc_serving_power_cap_utility_reject_count"
        ],
        "mpc_serving_power_cap_debt_reject_count": summary["controller"][
            "mpc_serving_power_cap_debt_reject_count"
        ],
        "mpc_serving_power_cap_stall_reject_count": summary["controller"][
            "mpc_serving_power_cap_stall_reject_count"
        ],
        "mpc_serving_power_cap_magnitude_reject_count": summary["controller"][
            "mpc_serving_power_cap_magnitude_reject_count"
        ],
        "mpc_serving_power_cap_schedule_count": summary["controller"][
            "mpc_serving_power_cap_schedule_count"
        ],
        "mpc_blocked_decode_power_cap_bypass_count": summary["controller"][
            "mpc_blocked_decode_power_cap_bypass_count"
        ],
        "mpc_blocked_decode_power_cap_candidate_count": summary["controller"][
            "mpc_blocked_decode_power_cap_candidate_count"
        ],
        "mpc_blocked_decode_power_cap_admissible_count": summary["controller"][
            "mpc_blocked_decode_power_cap_admissible_count"
        ],
        "mpc_blocked_decode_power_cap_utility_reject_count": summary["controller"][
            "mpc_blocked_decode_power_cap_utility_reject_count"
        ],
        "mpc_decode_cooling_recovery_candidate_count": summary["controller"][
            "mpc_decode_cooling_recovery_candidate_count"
        ],
        "mpc_decode_cooling_recovery_feasible_count": summary["controller"][
            "mpc_decode_cooling_recovery_feasible_count"
        ],
        "mpc_decode_cooling_recovery_utility_reject_count": summary["controller"][
            "mpc_decode_cooling_recovery_utility_reject_count"
        ],
        "mpc_decode_cooling_recovery_schedule_count": summary["controller"][
            "mpc_decode_cooling_recovery_schedule_count"
        ],
        "mpc_decode_cooling_recovery_avg_batch_size": summary["controller"][
            "mpc_decode_cooling_recovery_avg_batch_size"
        ],
        "mpc_decode_cooling_recovery_max_batch_size": summary["controller"][
            "mpc_decode_cooling_recovery_max_batch_size"
        ],
        "mpc_ready_prefill_chunk_shrink_count": summary["controller"][
            "mpc_ready_prefill_chunk_shrink_count"
        ],
        "mpc_ready_prefill_chunk_growth_count": summary["controller"][
            "mpc_ready_prefill_chunk_growth_count"
        ],
        "mpc_prefill_target_candidate_count": summary["controller"][
            "mpc_prefill_target_candidate_count"
        ],
        "mpc_prefill_target_candidate_win_count": summary["controller"][
            "mpc_prefill_target_candidate_win_count"
        ],
        "mpc_prefill_marginal_candidate_count": summary["controller"][
            "mpc_prefill_marginal_candidate_count"
        ],
        "mpc_prefill_marginal_candidate_win_count": summary["controller"][
            "mpc_prefill_marginal_candidate_win_count"
        ],
        "mpc_sparse_fifo_power_cap_schedule_count": summary["controller"][
            "mpc_sparse_fifo_power_cap_schedule_count"
        ],
        "mpc_sparse_fifo_full_speed_schedule_count": summary["controller"][
            "mpc_sparse_fifo_full_speed_schedule_count"
        ],
    }


def _annotate_pairwise(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_scenario: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        by_scenario[str(row["scenario_id"])][str(row["policy_name"])] = row

    annotated: list[dict[str, Any]] = []
    for row in rows:
        scenario_rows = by_scenario[str(row["scenario_id"])]
        reactive = scenario_rows.get("reactive-threshold")
        best_harder = _best_harder_reference(scenario_rows)
        annotated_row = dict(row)
        if reactive is not None:
            annotated_row.update(_delta_fields(row, reactive, "reactive"))
        if best_harder is not None:
            annotated_row["best_harder_reference_policy"] = best_harder["policy_name"]
            annotated_row.update(_delta_fields(row, best_harder, "best_harder"))
        annotated.append(annotated_row)
    return annotated


def _best_harder_reference(
    scenario_rows: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    candidates = [
        scenario_rows[policy_name]
        for policy_name in _HARDER_REFERENCE_POLICY_NAMES
        if policy_name in scenario_rows
    ]
    if not candidates:
        return None
    feasible_candidates = [
        row for row in candidates if _is_thermally_feasible_reference(row)
    ]
    if feasible_candidates:
        candidates = feasible_candidates
    return max(candidates, key=lambda row: float(row["goodput_requests_per_sec"]))


def _is_thermally_feasible_reference(row: dict[str, Any]) -> bool:
    max_temp_c = row.get("max_temp_c")
    safe_temp_limit_c = row.get("safe_temp_limit_c")
    if max_temp_c is not None and safe_temp_limit_c is not None:
        if float(max_temp_c) > (
            float(safe_temp_limit_c) + _THERMAL_FEASIBLE_TEMP_MARGIN_C
        ):
            return False
    return int(row.get("throttle_risk_sample_count") or 0) <= 2


def _delta_fields(
    row: dict[str, Any],
    reference: dict[str, Any],
    suffix: str,
) -> dict[str, Any]:
    return {
        f"goodput_delta_vs_{suffix}_pct": _pct_delta(
            row["goodput_requests_per_sec"],
            reference["goodput_requests_per_sec"],
        ),
        f"thermal_debt_delta_vs_{suffix}_c_s": (
            row["thermal_debt_c_s"] - reference["thermal_debt_c_s"]
        ),
        f"p95_latency_delta_vs_{suffix}_pct": _pct_delta(
            row["p95_latency_ms"],
            reference["p95_latency_ms"],
        ),
        f"joules_per_output_token_delta_vs_{suffix}_pct": _pct_delta(
            row["joules_per_output_token"],
            reference["joules_per_output_token"],
        ),
    }


def _scenario_verdicts(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_scenario: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        by_scenario[str(row["scenario_id"])][str(row["policy_name"])] = row

    verdicts: list[dict[str, Any]] = []
    for scenario_id, scenario_rows in sorted(by_scenario.items()):
        thermal_candidates = _thermal_policy_candidates(scenario_rows)
        reactive = scenario_rows.get("reactive-threshold")
        if not thermal_candidates or reactive is None:
            scenario_sample = next(iter(scenario_rows.values()))
            verdicts.append(
                {
                    "scenario_id": scenario_id,
                    "verdict": "inconclusive",
                    "reason": "thermal-headroom policy or reactive-threshold was not run",
                    **_scenario_descriptor_fields(scenario_sample),
                }
            )
            continue
        thermal_candidate, comparison = _best_thermal_candidate_vs_reference(
            thermal_candidates,
            reactive,
        )
        verdicts.append(
            {
                "scenario_id": scenario_id,
                "verdict": (
                    "supports" if comparison["supports"] else "not-supported"
                ),
                "thermal_policy_name": thermal_candidate["policy_name"],
                "goodput_gain_vs_reactive_pct": comparison["goodput_gain_pct"],
                "thermal_debt_delta_vs_reactive_c_s": comparison["debt_delta_c_s"],
                "throttle_risk_sample_delta_vs_reactive": comparison["risk_delta"],
                "debt_guard_c_s": comparison["debt_guard_c_s"],
                **_scenario_descriptor_fields(thermal_candidate),
            }
        )
    return verdicts


def _scenario_descriptor_fields(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "seed": row["seed"],
        "arrival_rate_rps": row["arrival_rate_rps"],
        "slo_ms": row["slo_ms"],
        "safe_temp_limit_c": row["safe_temp_limit_c"],
        "ambient_temp_c": row["ambient_temp_c"],
        "scenario_prefill_chunk_tokens": row["scenario_prefill_chunk_tokens"],
        "decode_chunk_tokens": row["decode_chunk_tokens"],
        "max_decode_batch_size": row["max_decode_batch_size"],
        "thermal_credit_max_delay_ms": row["thermal_credit_max_delay_ms"],
        "token_mix": row["token_mix"],
    }


def _thermal_policy_candidates(
    scenario_rows: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        scenario_rows[policy_name]
        for policy_name in _THERMAL_POLICY_NAMES
        if policy_name in scenario_rows
    ]


def _best_thermal_candidate_vs_reference(
    candidates: list[dict[str, Any]],
    reference: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    comparisons = [
        (candidate, _thermal_candidate_comparison(candidate, reference))
        for candidate in candidates
    ]
    supported = [
        (candidate, comparison)
        for candidate, comparison in comparisons
        if comparison["supports"]
    ]
    if supported:
        return _choose_best_thermal_candidate(supported)
    return _choose_best_thermal_candidate(comparisons)


def _choose_best_thermal_candidate(
    candidates: list[tuple[dict[str, Any], dict[str, Any]]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    best_goodput = max(
        float(candidate["goodput_requests_per_sec"])
        for candidate, _comparison in candidates
    )
    near_best = [
        (candidate, comparison)
        for candidate, comparison in candidates
        if (_pct_delta(candidate["goodput_requests_per_sec"], best_goodput) or 0.0)
        >= -_THERMAL_CANDIDATE_GOODPUT_TIE_PCT
    ]
    return max(near_best, key=lambda item: _thermal_candidate_rank_key(item[0]))


def _thermal_candidate_rank_key(row: dict[str, Any]) -> tuple[float, float, float]:
    p95_latency_ms = row.get("p95_latency_ms")
    return (
        -float(row["thermal_debt_c_s"]),
        -float(p95_latency_ms) if p95_latency_ms is not None else float("-inf"),
        float(row["goodput_requests_per_sec"]),
    )


def _thermal_candidate_comparison(
    candidate: dict[str, Any],
    reference: dict[str, Any],
) -> dict[str, Any]:
    goodput_gain_pct = _pct_delta(
        candidate["goodput_requests_per_sec"],
        reference["goodput_requests_per_sec"],
    )
    debt_delta_c_s = candidate["thermal_debt_c_s"] - reference["thermal_debt_c_s"]
    debt_guard_c_s = max(1.0, reference["thermal_debt_c_s"] * 0.05)
    risk_delta = (
        candidate["throttle_risk_sample_count"]
        - reference["throttle_risk_sample_count"]
    )
    supports = (
        goodput_gain_pct is not None
        and goodput_gain_pct > 2.0
        and debt_delta_c_s <= debt_guard_c_s
        and risk_delta <= 2
    )
    return {
        "supports": supports,
        "goodput_gain_pct": goodput_gain_pct,
        "debt_delta_c_s": debt_delta_c_s,
        "risk_delta": risk_delta,
        "debt_guard_c_s": debt_guard_c_s,
    }


def _aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["policy_name"])].append(row)

    aggregate: list[dict[str, Any]] = []
    for policy_name, group in sorted(grouped.items()):
        aggregate.append(
            {
                "policy_name": policy_name,
                "n": len(group),
                **_metric_stats(group, "goodput_requests_per_sec"),
                **_metric_stats(group, "goodput_output_tokens_per_sec"),
                **_metric_stats(group, "p95_latency_ms"),
                **_metric_stats(group, "p99_latency_ms"),
                **_metric_stats(group, "thermal_debt_c_s"),
                **_metric_stats(group, "avg_hotspot_excess_c"),
                **_metric_stats(group, "max_hotspot_excess_c"),
                **_metric_stats(group, "max_temp_c"),
                **_metric_stats(group, "throttle_residency_sec"),
                **_metric_stats(group, "throttle_risk_sample_count"),
                **_metric_stats(group, "throttle_risk_residency_sec"),
                **_metric_stats(group, "avg_prefill_chunk_tokens"),
                **_metric_stats(group, "avg_decode_batch_size"),
                **_metric_stats(group, "mixed_batch_count"),
                **_metric_stats(group, "avg_mixed_prefill_count"),
                **_metric_stats(group, "joules_per_completed_request"),
                **_metric_stats(group, "joules_per_output_token"),
                **_metric_stats(group, "facility_effective_pue"),
                **_metric_stats(group, "facility_effective_wue_l_per_kwh"),
                **_metric_stats(group, "facility_joules_per_output_token"),
                **_metric_stats(group, "water_ml_per_output_token"),
                **_metric_stats(group, "good_output_tokens_per_facility_kwh"),
                **_metric_stats(group, "good_output_tokens_per_liter"),
                **_metric_stats(group, "power_capped_phase_count"),
                **_metric_stats(group, "mpc_power_capped_phase_count"),
                **_metric_stats(group, "mpc_fifo_power_cap_bypass_count"),
                **_metric_stats(group, "mpc_serving_power_cap_candidate_count"),
                **_metric_stats(group, "mpc_serving_power_cap_admissible_count"),
                **_metric_stats(group, "mpc_serving_power_cap_schedule_count"),
                **_metric_stats(group, "mpc_serving_power_cap_utility_reject_count"),
                **_metric_stats(group, "mpc_serving_power_cap_debt_reject_count"),
                **_metric_stats(group, "mpc_serving_power_cap_stall_reject_count"),
                **_metric_stats(
                    group,
                    "mpc_serving_power_cap_magnitude_reject_count",
                ),
                **_metric_stats(group, "mpc_blocked_decode_power_cap_bypass_count"),
                **_metric_stats(group, "mpc_blocked_decode_power_cap_candidate_count"),
                **_metric_stats(group, "mpc_blocked_decode_power_cap_admissible_count"),
                **_metric_stats(
                    group,
                    "mpc_blocked_decode_power_cap_utility_reject_count",
                ),
                **_metric_stats(group, "mpc_decode_cooling_recovery_candidate_count"),
                **_metric_stats(group, "mpc_decode_cooling_recovery_feasible_count"),
                **_metric_stats(group, "mpc_decode_cooling_recovery_schedule_count"),
                **_metric_stats(group, "mpc_decode_cooling_recovery_avg_batch_size"),
                **_metric_stats(group, "mpc_decode_cooling_recovery_max_batch_size"),
                **_metric_stats(
                    group,
                    "mpc_decode_cooling_recovery_utility_reject_count",
                ),
                **_metric_stats(group, "mpc_ready_prefill_chunk_shrink_count"),
                **_metric_stats(group, "mpc_ready_prefill_chunk_growth_count"),
                **_metric_stats(group, "mpc_prefill_target_candidate_count"),
                **_metric_stats(group, "mpc_prefill_target_candidate_win_count"),
                **_metric_stats(group, "mpc_prefill_marginal_candidate_count"),
                **_metric_stats(group, "mpc_prefill_marginal_candidate_win_count"),
                **_metric_stats(group, "mpc_sparse_fifo_power_cap_schedule_count"),
                **_metric_stats(group, "mpc_sparse_fifo_full_speed_schedule_count"),
                "mean_good_requests": mean(
                    float(row["good_request_count"]) for row in group
                ),
            }
        )
    return aggregate


def _metric_stats(group: list[dict[str, Any]], field: str) -> dict[str, float | None]:
    values = [float(row[field]) for row in group if row.get(field) is not None]
    if not values:
        return {f"{field}_mean": None, f"{field}_stdev": None}
    if len(values) == 1:
        return {f"{field}_mean": values[0], f"{field}_stdev": 0.0}
    return {f"{field}_mean": mean(values), f"{field}_stdev": stdev(values)}


def _overall_result(
    *,
    scenario_verdicts: list[dict[str, Any]],
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    supported = [row for row in scenario_verdicts if row["verdict"] == "supports"]
    not_supported = [
        row for row in scenario_verdicts if row["verdict"] == "not-supported"
    ]
    valid_n = len(supported) + len(not_supported)
    support_rate = len(supported) / valid_n if valid_n else 0.0
    hard_wins = _thermal_credit_hard_baseline_wins(rows)
    hard_win_rate = hard_wins["win_count"] / hard_wins["n"] if hard_wins["n"] else 0.0
    phase_wins = _phase_aware_window_wins(rows)
    phase_win_rate = (
        phase_wins["win_count"] / phase_wins["n"] if phase_wins["n"] else 0.0
    )
    predictive_wins = _predictive_headroom_wins(rows)
    predictive_win_rate = (
        predictive_wins["win_count"] / predictive_wins["n"]
        if predictive_wins["n"]
        else 0.0
    )
    if valid_n == 0:
        verdict = "inconclusive"
        reason = "no scenarios had both thermal-credit and reactive-threshold results"
    elif support_rate >= 0.67 and hard_win_rate >= 0.5:
        verdict = "supports"
        reason = (
            "a thermal-headroom policy wins most thermal-safe comparisons against reactive "
            "and at least half of comparisons against harder baselines"
        )
    elif len(supported) > 0:
        verdict = "conditional"
        reason = (
            "thermal-headroom scheduling helps in some regimes but does not dominate across "
            "the full swept matrix"
        )
    else:
        verdict = "not-supported"
        reason = (
            "thermal-headroom scheduling did not produce thermal-safe goodput wins "
            "in the swept matrix"
        )
    result = {
        "verdict": verdict,
        "reason": reason,
        "scenario_count": valid_n,
        "support_count": len(supported),
        "not_supported_count": len(not_supported),
        "support_rate": support_rate,
        **_rate_interval_fields(
            "support_rate",
            success_count=len(supported),
            sample_count=valid_n,
        ),
        "hard_baseline_win_count": hard_wins["win_count"],
        "hard_baseline_comparison_count": hard_wins["n"],
        "hard_baseline_win_rate": hard_win_rate,
        **_rate_interval_fields(
            "hard_baseline_win_rate",
            success_count=hard_wins["win_count"],
            sample_count=hard_wins["n"],
        ),
        "phase_aware_window_win_count": phase_wins["win_count"],
        "phase_aware_window_comparison_count": phase_wins["n"],
        "phase_aware_window_win_rate": phase_win_rate,
        **_rate_interval_fields(
            "phase_aware_window_win_rate",
            success_count=phase_wins["win_count"],
            sample_count=phase_wins["n"],
        ),
        "predictive_headroom_win_count": predictive_wins["win_count"],
        "predictive_headroom_comparison_count": predictive_wins["n"],
        "predictive_headroom_win_rate": predictive_win_rate,
        **_rate_interval_fields(
            "predictive_headroom_win_rate",
            success_count=predictive_wins["win_count"],
            sample_count=predictive_wins["n"],
        ),
    }
    evidence_strength, evidence_strength_reason = _evidence_strength(result)
    result["evidence_strength"] = evidence_strength
    result["evidence_strength_reason"] = evidence_strength_reason
    return result


def _evidence_strength(overall: dict[str, Any]) -> tuple[str, str]:
    verdict = str(overall.get("verdict"))
    if verdict == "supports":
        support_low = overall.get("support_rate_ci95_low")
        hard_low = overall.get("hard_baseline_win_rate_ci95_low")
        if (
            support_low is not None
            and hard_low is not None
            and float(support_low) >= 0.67
            and float(hard_low) >= 0.50
        ):
            return (
                "strong",
                "point estimate and Wilson lower bounds clear the support thresholds",
            )
        return (
            "moderate",
            "point estimate clears support thresholds, but at least one Wilson lower bound does not",
        )
    if verdict == "conditional":
        return (
            "exploratory",
            "some regimes support the claim, but the swept matrix does not dominate",
        )
    if verdict == "not-supported":
        return (
            "negative",
            "the swept matrix did not find thermal-safe useful-goodput wins",
        )
    return "inconclusive", "not enough paired comparisons were available"


def _rate_interval_fields(
    prefix: str,
    *,
    success_count: int,
    sample_count: int,
) -> dict[str, float | None]:
    low, high = _wilson_interval(success_count, sample_count)
    return {
        f"{prefix}_ci95_low": low,
        f"{prefix}_ci95_high": high,
    }


def _wilson_interval(
    success_count: int,
    sample_count: int,
    *,
    z_score: float = 1.96,
) -> tuple[float | None, float | None]:
    if sample_count <= 0:
        return None, None
    successes = max(0, min(success_count, sample_count))
    n = float(sample_count)
    p_hat = successes / n
    z2 = z_score * z_score
    denominator = 1.0 + (z2 / n)
    center = (p_hat + (z2 / (2.0 * n))) / denominator
    margin = (
        z_score
        * math.sqrt(((p_hat * (1.0 - p_hat)) + (z2 / (4.0 * n))) / n)
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def _thermal_credit_hard_baseline_wins(rows: list[dict[str, Any]]) -> dict[str, int]:
    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        grouped[str(row["scenario_id"])][str(row["policy_name"])] = row
    win_count = 0
    comparison_count = 0
    for scenario_rows in grouped.values():
        thermal_candidates = _thermal_policy_candidates(scenario_rows)
        best_harder = _best_harder_reference(scenario_rows)
        if not thermal_candidates or best_harder is None:
            continue
        comparison_count += 1
        _candidate, comparison = _best_thermal_candidate_vs_reference(
            thermal_candidates,
            best_harder,
        )
        if comparison["supports"]:
            win_count += 1
    return {"win_count": win_count, "n": comparison_count}


def _phase_aware_window_wins(rows: list[dict[str, Any]]) -> dict[str, int]:
    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        grouped[str(row["scenario_id"])][str(row["policy_name"])] = row
    win_count = 0
    comparison_count = 0
    for scenario_rows in grouped.values():
        thermal_credit = scenario_rows.get("thermal-credit")
        window = scenario_rows.get("thermal-credit-window")
        if thermal_credit is None or window is None:
            continue
        comparison_count += 1
        if _phase_aware_window_comparison(window, thermal_credit, scenario_rows):
            win_count += 1
    return {"win_count": win_count, "n": comparison_count}


def _predictive_headroom_wins(rows: list[dict[str, Any]]) -> dict[str, int]:
    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        grouped[str(row["scenario_id"])][str(row["policy_name"])] = row
    win_count = 0
    comparison_count = 0
    for scenario_rows in grouped.values():
        predictive = scenario_rows.get("thermal-headroom-mpc")
        window = scenario_rows.get("thermal-credit-window")
        if predictive is None or window is None:
            continue
        comparison_count += 1
        if _phase_aware_window_comparison(predictive, window, scenario_rows):
            win_count += 1
    return {"win_count": win_count, "n": comparison_count}


def _phase_aware_window_comparison(
    window: dict[str, Any],
    thermal_credit: dict[str, Any],
    scenario_rows: dict[str, dict[str, Any]],
) -> bool:
    goodput_gain_pct = _pct_delta(
        window["goodput_requests_per_sec"],
        thermal_credit["goodput_requests_per_sec"],
    )
    if goodput_gain_pct is None or goodput_gain_pct <= 2.0:
        return False
    if not _is_thermally_feasible_reference(window):
        return False
    if (
        int(window.get("throttle_risk_sample_count") or 0)
        - int(thermal_credit.get("throttle_risk_sample_count") or 0)
        > 2
    ):
        return False

    reactive = scenario_rows.get("reactive-threshold")
    if reactive is not None:
        reactive_debt_guard_c_s = max(1.0, float(reactive["thermal_debt_c_s"]) * 0.05)
        return float(window["thermal_debt_c_s"]) <= (
            float(reactive["thermal_debt_c_s"]) + reactive_debt_guard_c_s
        )

    thermal_debt_guard_c_s = max(
        1.0,
        float(thermal_credit["thermal_debt_c_s"]) * 0.25,
    )
    return float(window["thermal_debt_c_s"]) <= (
        float(thermal_credit["thermal_debt_c_s"]) + thermal_debt_guard_c_s
    )


def _regime_summary(
    scenario_verdicts: list[dict[str, Any]],
    field: str,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for verdict in scenario_verdicts:
        grouped[str(verdict[field])].append(verdict)
    rows: list[dict[str, Any]] = []
    for value, group in sorted(grouped.items(), key=lambda item: item[0]):
        supported = sum(1 for row in group if row["verdict"] == "supports")
        valid = sum(1 for row in group if row["verdict"] in {"supports", "not-supported"})
        rows.append(
            {
                "field": field,
                "value": value,
                "scenario_count": valid,
                "support_count": supported,
                "support_rate": supported / valid if valid else 0.0,
                **_rate_interval_fields(
                    "support_rate",
                    success_count=supported,
                    sample_count=valid,
                ),
            }
        )
    return rows


def _write_json(
    *,
    out_dir: Path,
    rows: list[dict[str, Any]],
    aggregate_rows: list[dict[str, Any]],
    scenario_verdicts: list[dict[str, Any]],
    overall: dict[str, Any],
    config: LlmServingMatrixConfig,
) -> dict[str, Any]:
    regime_summary = [
        *(_regime_summary(scenario_verdicts, "arrival_rate_rps")),
        *(_regime_summary(scenario_verdicts, "slo_ms")),
        *(_regime_summary(scenario_verdicts, "safe_temp_limit_c")),
        *(_regime_summary(scenario_verdicts, "ambient_temp_c")),
        *(_regime_summary(scenario_verdicts, "token_mix")),
        *(_regime_summary(scenario_verdicts, "scenario_prefill_chunk_tokens")),
        *(_regime_summary(scenario_verdicts, "decode_chunk_tokens")),
        *(_regime_summary(scenario_verdicts, "max_decode_batch_size")),
        *(_regime_summary(scenario_verdicts, "thermal_credit_max_delay_ms")),
    ]
    summary = {
        "overall": overall,
        "rows": rows,
        "aggregate": aggregate_rows,
        "scenario_verdicts": scenario_verdicts,
        "regime_summary": regime_summary,
        "config": config.model_dump(mode="json"),
    }
    (out_dir / "matrix_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return summary


def _write_markdown(out_dir: Path, summary: dict[str, Any]) -> None:
    overall = summary["overall"]
    lines = [
        "# LLM Serving Matrix Summary",
        "",
        f"Verdict: `{overall['verdict']}`",
        "",
        overall["reason"],
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Scenarios | {overall['scenario_count']} |",
        f"| Scenario mode | {summary['config']['scenario_mode']} |",
        f"| Supports | {overall['support_count']} |",
        f"| Not supported | {overall['not_supported_count']} |",
        f"| Evidence strength | {overall['evidence_strength']} |",
        "| Support rate | "
        f"{_format_rate_with_ci(overall, 'support_rate')} |",
        "| Hard-baseline win rate | "
        f"{_format_rate_with_ci(overall, 'hard_baseline_win_rate')} |",
        "| Phase-aware window win rate | "
        f"{_format_rate_with_ci(overall, 'phase_aware_window_win_rate')} |",
        "| Predictive headroom win rate | "
        f"{_format_rate_with_ci(overall, 'predictive_headroom_win_rate')} |",
        "",
        "## Policy Averages",
        "",
        "| Policy | N | Goodput req/s | Useful tok/s | p95 ms | Debt C*s | Hotspot excess C | Max C | Throttle s | Risk s | Avg prefill chunk | Avg decode batch | Mixed batches | Power-capped phases | FIFO cap bypasses | Serving cap candidates | Serving cap admissible | Serving cap schedules | Serving cap utility rejects | Serving cap debt rejects | Serving cap stall rejects | Serving cap magnitude rejects | Blocked decode candidates | Blocked decode admissible | Blocked decode bypasses | Blocked decode utility rejects | Cooling candidates | Cooling feasible | Cooling schedules | Cooling avg batch | Cooling max batch | Cooling utility rejects | Chunk shrinks | Chunk growths | Target candidates | Target wins | Marginal candidates | Marginal wins | Sparse FIFO schedules | Sparse full-speed schedules | J/output token | Eff PUE | Eff WUE L/kWh | Facility J/output token | Water mL/output token | Useful tok/facility kWh | Useful tok/L |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["aggregate"]:
        lines.append(
            "| {policy_name} | {n} | {goodput_requests_per_sec_mean:.3f} | "
            "{goodput_output_tokens_per_sec_mean:.3f} | {p95_latency_ms_mean:.3f} | "
            "{thermal_debt_c_s_mean:.3f} | {avg_hotspot_excess_c_mean:.3f} | "
            "{max_temp_c_mean:.3f} | "
            "{throttle_residency_sec_mean:.3f} | "
            "{throttle_risk_residency_sec_mean:.3f} | "
            "{avg_prefill_chunk_tokens_mean:.3f} | {avg_decode_batch_size_mean:.3f} | "
            "{mixed_batch_count_mean:.3f} | "
            "{power_capped_phase_count_mean:.3f} | "
            "{mpc_fifo_power_cap_bypass_count_mean:.3f} | "
            "{mpc_serving_power_cap_candidate_count_mean:.3f} | "
            "{mpc_serving_power_cap_admissible_count_mean:.3f} | "
            "{mpc_serving_power_cap_schedule_count_mean:.3f} | "
            "{mpc_serving_power_cap_utility_reject_count_mean:.3f} | "
            "{mpc_serving_power_cap_debt_reject_count_mean:.3f} | "
            "{mpc_serving_power_cap_stall_reject_count_mean:.3f} | "
            "{mpc_serving_power_cap_magnitude_reject_count_mean:.3f} | "
            "{mpc_blocked_decode_power_cap_candidate_count_mean:.3f} | "
            "{mpc_blocked_decode_power_cap_admissible_count_mean:.3f} | "
            "{mpc_blocked_decode_power_cap_bypass_count_mean:.3f} | "
            "{mpc_blocked_decode_power_cap_utility_reject_count_mean:.3f} | "
            "{mpc_decode_cooling_recovery_candidate_count_mean:.3f} | "
            "{mpc_decode_cooling_recovery_feasible_count_mean:.3f} | "
            "{mpc_decode_cooling_recovery_schedule_count_mean:.3f} | "
            "{mpc_decode_cooling_recovery_avg_batch_size_mean:.3f} | "
            "{mpc_decode_cooling_recovery_max_batch_size_mean:.3f} | "
            "{mpc_decode_cooling_recovery_utility_reject_count_mean:.3f} | "
            "{mpc_ready_prefill_chunk_shrink_count_mean:.3f} | "
            "{mpc_ready_prefill_chunk_growth_count_mean:.3f} | "
            "{mpc_prefill_target_candidate_count_mean:.3f} | "
            "{mpc_prefill_target_candidate_win_count_mean:.3f} | "
            "{mpc_prefill_marginal_candidate_count_mean:.3f} | "
            "{mpc_prefill_marginal_candidate_win_count_mean:.3f} | "
            "{mpc_sparse_fifo_power_cap_schedule_count_mean:.3f} | "
            "{mpc_sparse_fifo_full_speed_schedule_count_mean:.3f} | "
            "{joules_per_output_token_mean:.3f} | "
            "{facility_effective_pue_mean:.3f} | "
            "{facility_effective_wue_l_per_kwh_mean:.3f} | "
            "{facility_joules_per_output_token_mean:.3f} | "
            "{water_ml_per_output_token_mean:.6f} | "
            "{good_output_tokens_per_facility_kwh_mean:.3f} | "
            "{good_output_tokens_per_liter_mean:.3f} |".format(
                **_format_aggregate_row(row)
            )
        )
    lines.extend(
        [
            "",
            "## Regime Support Rates",
            "",
            "| Field | Value | Scenarios | Supports | Support rate |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in summary["regime_summary"]:
        lines.append(
            "| {field} | {value} | {scenario_count} | {support_count} | "
            "{support_rate} |".format(
                **{
                    **row,
                    "support_rate": _format_rate_with_ci(row, "support_rate"),
                }
            )
        )

    failure_rows = [
        row
        for row in summary["scenario_verdicts"]
        if row["verdict"] == "not-supported"
    ][:12]
    if failure_rows:
        lines.extend(
            [
                "",
                "## First Not-Supported Regimes",
                "",
                "| Scenario | Thermal policy | Seed | Arrival | SLO ms | Safe C | Ambient C | PChunk | DChunk | Batch | Delay ms | Mix | Goodput vs reactive % | Debt vs reactive C*s |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
            ]
        )
        for row in failure_rows:
            goodput_gain = _format_optional(row["goodput_gain_vs_reactive_pct"])
            lines.append(
                "| {scenario_id} | {thermal_policy_name} | {seed} | {arrival_rate_rps:.3f} | "
                "{slo_ms:.0f} | {safe_temp_limit_c:.1f} | {ambient_temp_c:.1f} | "
                "{scenario_prefill_chunk_tokens} | {decode_chunk_tokens} | "
                "{max_decode_batch_size} | {thermal_credit_max_delay_ms} | {token_mix} | "
                "{goodput_gain_vs_reactive_pct} | "
                "{thermal_debt_delta_vs_reactive_c_s:.3f} |".format(
                    **{
                        **row,
                        "goodput_gain_vs_reactive_pct": goodput_gain,
                    }
                )
            )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"Evidence strength is `{overall['evidence_strength']}`: "
            f"{overall['evidence_strength_reason']}.",
            "",
            "Raw FIFO throughput is reported separately from useful SLO-goodput. "
            "A thermal-headroom win requires more useful goodput than reactive while "
            "staying within the thermal-debt and throttle-risk guardrails. When multiple "
            "thermal-headroom policies are present, the verdict uses the strongest "
            "supporting candidate for each scenario.",
            "",
            f"Hard-baseline win rate is {overall['hard_baseline_win_rate']:.3f}. "
            "Hard-baseline comparisons prefer thermally feasible baselines first; "
            "when this is low, the result should be read as a thermal-safety tradeoff "
            "against reactive control, not as proof that thermal-credit dominates "
            "stronger thermal-safe scheduling baselines.",
            "",
            "Phase-aware window wins compare thermal-credit-window directly against "
            "plain thermal-credit, requiring useful-goodput lift while staying "
            "thermally feasible and inside the reactive thermal-debt envelope.",
            "",
            "Predictive headroom wins compare thermal-headroom-mpc directly against "
            "thermal-credit-window under the same thermal feasibility and reactive-debt "
            "guardrails.",
        ]
    )
    (out_dir / "matrix_summary.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def _format_aggregate_row(row: dict[str, Any]) -> dict[str, Any]:
    formatted = dict(row)
    for key, value in list(formatted.items()):
        if value is None:
            formatted[key] = 0.0
    return formatted


def _format_optional(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.3f}"


def _format_rate_with_ci(row: dict[str, Any], key: str) -> str:
    low = row.get(f"{key}_ci95_low")
    high = row.get(f"{key}_ci95_high")
    if low is None or high is None:
        return f"{float(row.get(key) or 0.0):.3f}"
    return f"{float(row[key]):.3f} [{float(low):.3f}, {float(high):.3f}]"


def _plot_metric(
    *,
    out_dir: Path,
    aggregate_rows: list[dict[str, Any]],
    field: str,
    title: str,
    y_label: str,
    filename: str,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=120)
    labels = [row["policy_name"] for row in aggregate_rows]
    means = [row[f"{field}_mean"] or 0.0 for row in aggregate_rows]
    stdevs = [row[f"{field}_stdev"] or 0.0 for row in aggregate_rows]
    ax.bar(labels, means, yerr=stdevs, capsize=3)
    ax.set_title(title)
    ax.set_ylabel(y_label)
    ax.tick_params(axis="x", rotation=22)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / filename)
    plt.close(fig)


def _plot_support_rates(out_dir: Path, regime_rows: list[dict[str, Any]]) -> None:
    selected = [row for row in regime_rows if row["field"] == "arrival_rate_rps"]
    if not selected:
        return
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=120)
    labels = [row["value"] for row in selected]
    ax.bar(labels, [row["support_rate"] for row in selected])
    ax.set_title("Thermal-credit support rate by arrival rate")
    ax.set_ylabel("Support rate")
    ax.set_ylim(0, 1.0)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "support_rate_by_arrival.png")
    plt.close(fig)


def _write_plots(out_dir: Path, summary: dict[str, Any]) -> None:
    aggregate_rows = summary["aggregate"]
    _plot_metric(
        out_dir=out_dir,
        aggregate_rows=aggregate_rows,
        field="goodput_requests_per_sec",
        title="Mean useful request goodput",
        y_label="req/s",
        filename="matrix_goodput.png",
    )
    _plot_metric(
        out_dir=out_dir,
        aggregate_rows=aggregate_rows,
        field="thermal_debt_c_s",
        title="Mean thermal debt",
        y_label="C*s",
        filename="matrix_thermal_debt.png",
    )
    _plot_metric(
        out_dir=out_dir,
        aggregate_rows=aggregate_rows,
        field="p95_latency_ms",
        title="Mean p95 latency proxy",
        y_label="ms",
        filename="matrix_p95_latency.png",
    )
    _plot_metric(
        out_dir=out_dir,
        aggregate_rows=aggregate_rows,
        field="joules_per_output_token",
        title="Mean joules per output token",
        y_label="J/token",
        filename="matrix_joules_per_token.png",
    )
    _plot_metric(
        out_dir=out_dir,
        aggregate_rows=aggregate_rows,
        field="good_output_tokens_per_liter",
        title="Mean useful output tokens per liter",
        y_label="tokens/L",
        filename="matrix_tokens_per_liter.png",
    )
    _plot_support_rates(out_dir, summary["regime_summary"])


def _write_calibration_report(config: LlmServingMatrixConfig, out_dir: Path) -> None:
    lines = [
        "# LLM Serving Simulator Calibration Notes",
        "",
    ]
    calibration_paths = _resolved_calibration_paths(config)
    payload: dict[str, Any] = {
        "calibration_summary_paths": [str(path) for path in calibration_paths],
        "simulator_assumptions": {
            "initial_temp_c": config.base.thermal.initial_temp_c,
            "safe_temp_limit_c": config.base.thermal.safe_temp_limit_c,
            "debt_threshold_c": config.base.thermal.debt_threshold_c,
            "prefill_power_w": config.base.thermal.prefill_power_w,
            "decode_power_w": config.base.thermal.decode_power_w,
            "heat_gain_c_per_s_at_100w": config.base.thermal.heat_gain_c_per_s_at_100w,
            "cooling_coeff_per_sec": config.base.thermal.cooling_coeff_per_sec,
            "facility_pue": config.base.thermal.facility_pue,
            "facility_wue_l_per_kwh": config.base.thermal.facility_wue_l_per_kwh,
            "facility_ambient_ref_c": config.base.thermal.facility_ambient_ref_c,
            "facility_pue_per_c_above_ref": (
                config.base.thermal.facility_pue_per_c_above_ref
            ),
            "facility_pue_per_hotspot_c": (
                config.base.thermal.facility_pue_per_hotspot_c
            ),
            "facility_wue_per_c_above_ref_l_per_kwh": (
                config.base.thermal.facility_wue_per_c_above_ref_l_per_kwh
            ),
            "facility_wue_per_hotspot_c_l_per_kwh": (
                config.base.thermal.facility_wue_per_hotspot_c_l_per_kwh
            ),
        },
        "observations": [],
    }
    if not calibration_paths:
        lines.extend(
            [
                "No external telemetry summaries were configured or discovered for calibration.",
                "",
                "Current matrix results should be read as simulator evidence, not as "
                "hardware-calibrated proof. Add analysis `summary.json` paths under "
                "`calibration_summary_paths` to compare simulator assumptions against "
                "observed temperature rise, power, and phase fingerprints.",
            ]
        )
    else:
        lines.extend(
            [
                "This is a sanity check, not a fitted calibration. It compares the simulator "
                "assumptions used by the matrix against existing external telemetry summaries.",
                "",
                "## Simulator Assumptions",
                "",
                "| Parameter | Value |",
                "|---|---:|",
                f"| Initial temp C | {config.base.thermal.initial_temp_c:.3f} |",
                f"| Safe temp limit C | {config.base.thermal.safe_temp_limit_c:.3f} |",
                f"| Debt threshold C | {config.base.thermal.debt_threshold_c:.3f} |",
                f"| Prefill power W | {config.base.thermal.prefill_power_w:.3f} |",
                f"| Decode power W | {config.base.thermal.decode_power_w:.3f} |",
                f"| Heat gain C/s at 100 W | {config.base.thermal.heat_gain_c_per_s_at_100w:.3f} |",
                f"| Cooling coeff /s | {config.base.thermal.cooling_coeff_per_sec:.3f} |",
                f"| Base facility PUE | {config.base.thermal.facility_pue:.3f} |",
                f"| Base facility WUE L/kWh | {config.base.thermal.facility_wue_l_per_kwh:.3f} |",
                f"| Facility ambient reference C | {config.base.thermal.facility_ambient_ref_c:.3f} |",
                f"| PUE per C above ambient reference | {config.base.thermal.facility_pue_per_c_above_ref:.6f} |",
                f"| PUE per hotspot C | {config.base.thermal.facility_pue_per_hotspot_c:.6f} |",
                f"| WUE per C above ambient reference L/kWh | {config.base.thermal.facility_wue_per_c_above_ref_l_per_kwh:.6f} |",
                f"| WUE per hotspot C L/kWh | {config.base.thermal.facility_wue_per_hotspot_c_l_per_kwh:.6f} |",
                "",
                "## Existing Telemetry Observations",
                "",
            ]
        )
        lines.append("| Summary | Run | Max C | Avg W | Debt C*s | Phase fingerprints |")
        lines.append("|---|---|---:|---:|---:|---:|")
        observations = []
        for path in calibration_paths:
            observation = _load_calibration_observation(path)
            observations.append(observation)
            payload["observations"].append(observation)
            lines.append(
                "| {path} | {run_name} | {max_temp_c:.3f} | {avg_power_w:.3f} | "
                "{thermal_debt_c_s:.3f} | {phase_fingerprint_count} |".format(
                    **{
                        **observation,
                        "max_temp_c": observation["max_temp_c"] or 0.0,
                        "avg_power_w": observation["avg_power_w"] or 0.0,
                        "thermal_debt_c_s": observation["thermal_debt_c_s"] or 0.0,
                    }
                )
            )
        aggregate = _calibration_aggregate(observations)
        payload["aggregate"] = aggregate
        lines.extend(
            [
                "",
                "## Aggregate Observation Range",
                "",
                "| Metric | Value |",
                "|---|---:|",
                f"| Observation count | {aggregate['observation_count']} |",
                f"| Max temp min C | {_format_optional(aggregate['max_temp_c_min'])} |",
                f"| Max temp max C | {_format_optional(aggregate['max_temp_c_max'])} |",
                f"| Avg power mean W | {_format_optional(aggregate['avg_power_w_mean'])} |",
                f"| Thermal debt mean C*s | {_format_optional(aggregate['thermal_debt_c_s_mean'])} |",
                "",
                "If the simulator matrix is used for stronger claims, fit these constants "
                "against matched prefill/decode-like telemetry rather than treating "
                "the defaults as hardware truth.",
            ]
        )
    (out_dir / "calibration.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    (out_dir / "calibration.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _resolved_calibration_paths(config: LlmServingMatrixConfig) -> list[Path]:
    if config.calibration_summary_paths:
        return config.calibration_summary_paths
    reports_dir = Path("reports")
    if not reports_dir.exists():
        return []
    candidates = [
        path
        for path in reports_dir.rglob("summary.json")
        if "external" in str(path).lower() and "llm_serving" not in str(path).lower()
    ]
    return sorted(candidates)[:12]


def _load_calibration_observation(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "path": str(path),
            "run_name": "missing",
            "max_temp_c": None,
            "avg_power_w": None,
            "thermal_debt_c_s": None,
            "phase_fingerprint_count": 0,
            "error": "file does not exist",
        }
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {
            "path": str(path),
            "run_name": "invalid-json",
            "max_temp_c": None,
            "avg_power_w": None,
            "thermal_debt_c_s": None,
            "phase_fingerprint_count": 0,
            "error": str(exc),
        }
    metrics = data.get("metrics", {})
    return {
        "path": str(path),
        "run_name": data.get("run_name", ""),
        "max_temp_c": metrics.get("temperature_gpu_c", {}).get("max"),
        "avg_power_w": metrics.get("power_draw_w", {}).get("avg"),
        "thermal_debt_c_s": metrics.get("thermal_debt_c_s"),
        "phase_fingerprint_count": len(data.get("phase_fingerprints", [])),
    }


def _calibration_aggregate(observations: list[dict[str, Any]]) -> dict[str, Any]:
    max_temps = [
        float(observation["max_temp_c"])
        for observation in observations
        if observation.get("max_temp_c") is not None
    ]
    avg_powers = [
        float(observation["avg_power_w"])
        for observation in observations
        if observation.get("avg_power_w") is not None
    ]
    debts = [
        float(observation["thermal_debt_c_s"])
        for observation in observations
        if observation.get("thermal_debt_c_s") is not None
    ]
    return {
        "observation_count": len(observations),
        "max_temp_c_min": min(max_temps) if max_temps else None,
        "max_temp_c_max": max(max_temps) if max_temps else None,
        "max_temp_c_mean": mean(max_temps) if max_temps else None,
        "avg_power_w_mean": mean(avg_powers) if avg_powers else None,
        "thermal_debt_c_s_mean": mean(debts) if debts else None,
    }


def run_llm_serving_matrix(config: LlmServingMatrixConfig) -> LlmServingMatrixResult:
    config.out_dir.mkdir(parents=True, exist_ok=True)
    normalized_policies = [_normalize_policy_name(policy) for policy in config.policies]
    scenarios = _scenario_configs(config)

    rows: list[dict[str, Any]] = []
    for scenario_index, scenario in enumerate(scenarios):
        rows.extend(_run_scenario(scenario, normalized_policies, scenario_index))

    rows = _annotate_pairwise(rows)
    aggregate_rows = _aggregate_rows(rows)
    scenario_verdicts = _scenario_verdicts(rows)
    overall = _overall_result(scenario_verdicts=scenario_verdicts, rows=rows)
    summary = _write_json(
        out_dir=config.out_dir,
        rows=rows,
        aggregate_rows=aggregate_rows,
        scenario_verdicts=scenario_verdicts,
        overall=overall,
        config=config,
    )
    _write_markdown(config.out_dir, summary)
    _write_plots(config.out_dir, summary)
    _write_calibration_report(config, config.out_dir)
    return LlmServingMatrixResult(
        out_dir=config.out_dir,
        scenario_count=len(scenarios),
        run_count=len(rows),
        verdict=str(overall["verdict"]),
        summary=summary,
    )


__all__ = [
    "LlmServingMatrixResult",
    "run_llm_serving_matrix",
]
