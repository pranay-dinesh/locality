from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from typer.testing import CliRunner

from locality.advisor import (
    _sample_in_window,
    _select_available_serving_robustness,
    _select_supported_serving_robustness,
    _telemetry_timestamp_alternate_ns,
    run_advisor_claim_report,
    run_advisor_dossier,
    run_advisor_dossier_verification,
    run_advisor_evidence_bundle,
    run_advisor_evidence_suite,
    run_advisor_local_bundle,
    run_advisor_matrix_bundle,
    run_advisor_report,
    run_advisor_serving_study,
    run_advisor_study_brief,
)
from locality.cli import app
from locality.config import (
    AdvisorClaimReportConfig,
    AdvisorConfig,
    AdvisorDossierConfig,
    AdvisorDossierVerificationConfig,
    AdvisorEvidenceBundleConfig,
    AdvisorEvidenceSuiteConfig,
    AdvisorLocalBundleConfig,
    AdvisorMatrixBundleConfig,
    AdvisorServingStudyConfig,
    AdvisorStudyBriefConfig,
    LlmServingExperimentConfig,
    LlmServingMatrixConfig,
    LlmServingRequestConfig,
    LlmServingSchedulerConfig,
    LlmServingThermalConfig,
    LlmServingTokenMixConfig,
)
from locality.telemetry.schema import GpuSample
from locality.telemetry.storage import (
    connect,
    create_run,
    initialize_schema,
    insert_gpu_samples,
)


def _write_json(path: Path, payload: dict[str, object]) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _matrix_payload(rows: list[dict[str, object]]) -> dict[str, object]:
    return {
        "rows": rows,
        "aggregate": [],
        "overall": {},
        "config": {"scenario_mode": "unit"},
    }


def _matrix_row(
    *,
    scenario_id: str = "scn-0001",
    policy_name: str,
    goodput: float,
    p95_ms: float,
    debt: float,
    joules: float,
    water_tokens_per_liter: float = 1_000_000.0,
) -> dict[str, object]:
    return {
        "scenario_id": scenario_id,
        "token_mix": "chat",
        "policy_name": policy_name,
        "goodput_requests_per_sec": goodput,
        "goodput_output_tokens_per_sec": goodput * 100.0,
        "p95_latency_ms": p95_ms,
        "p99_latency_ms": p95_ms * 1.2,
        "thermal_debt_c_s": debt,
        "max_temp_c": 62.0,
        "throttle_risk_residency_sec": 0.0,
        "joules_per_output_token": joules,
        "facility_joules_per_output_token": joules * 1.2,
        "good_output_tokens_per_liter": water_tokens_per_liter,
        "request_count": 10,
        "good_request_count": 10,
    }


def _bundle_payload(
    *,
    title: str = "unit-bundle",
    score_delta: float = 12.0,
    confidence: float = 0.9,
    telemetry: bool = True,
    matrix_verdict: str | None = None,
) -> dict[str, object]:
    advisor: dict[str, object] = {
        "candidate_count": 2,
        "eligible_count": 1,
        "risk_mode": "production-safe",
        "current_policy": "fifo",
        "current_policy_source": "config",
        "telemetry_context": (
            {"gpu_names": ["Unit GPU"], "sample_count": 2} if telemetry else None
        ),
        "top_candidates": [],
        "warnings": [],
        "recommendations": [
            {
                "recommendation_type": "best_overall",
                "target": "candidate-b",
                "suggested_action": "Prefer candidate-b",
                "expected_delta": "+12.0 advisor-score points vs median",
                "confidence": confidence,
                "rationale": "Best weighted score.",
            },
            {
                "recommendation_type": "best_energy_per_token",
                "target": "candidate-b",
                "suggested_action": "Use candidate-b for energy-sensitive serving",
                "expected_delta": "-0.1000 energy units/token vs median",
                "confidence": confidence,
                "rationale": "Lowest observed joules/token.",
            },
            {
                "recommendation_type": "avoid_config",
                "target": "candidate-a",
                "suggested_action": "Avoid candidate-a",
                "expected_delta": "score 10.0",
                "confidence": confidence,
                "rationale": "p99 latency exceeds SLO",
            },
        ],
        "current_vs_recommended": [
            {
                "workload_label": "unit-workload",
                "current_candidate": "candidate-a",
                "recommended_candidate": "candidate-b",
                "current_policy": "fifo",
                "recommended_policy": "thermal-credit",
                "score_delta": score_delta,
                "recommended_eligible": True,
                "confidence": confidence,
                "rationale": "Best ranked eligible candidate.",
            }
        ],
    }
    payload: dict[str, object] = {
        "title": title,
        "generated_at_utc": "2026-06-16T00:00:00+00:00",
        "advisor": advisor,
        "artifact_paths": {},
        "source_inventory": [{"path": "unit", "exists": True}],
        "validation_checks": [
            {"name": "candidate_configurations_parsed", "status": "pass", "value": 2},
            {"name": "recommendations_generated", "status": "pass", "value": 3},
            {"name": "source_inventory_present", "status": "pass", "value": 1},
            {"name": "advisor_artifacts_written", "status": "pass", "value": 5},
            {
                "name": "telemetry_context_attached",
                "status": "pass" if telemetry else "warn",
                "value": telemetry,
            },
            {"name": "candidate_metric_confidence", "status": "pass", "value": 0},
            {"name": "risk_mode_has_eligible_candidates", "status": "pass", "value": 1},
        ],
        "limitations": [],
    }
    if matrix_verdict is not None:
        payload["matrix_context"] = {
            "scenario_count": 1,
            "run_count": 2,
            "verdict": matrix_verdict,
            "scenario_mode": "full_product",
            "policies": ["fifo", "thermal-credit"],
        }
    if telemetry:
        payload["local_context"] = {"provider_used": "mock"}
    return payload


def _external_serving_bundle_payload() -> dict[str, object]:
    payload = _bundle_payload(title="external-serving", telemetry=False)
    advisor = payload["advisor"]
    assert isinstance(advisor, dict)
    advisor["source_type_counts"] = {"external_serving_comparison": 2}
    advisor["top_candidates"] = [
        {
            "candidate_id": "comparison:external-serving:0000:fifo",
            "source_type": "external_serving_comparison",
            "engine_label": "fifo",
            "metrics": {
                "goodput_requests_per_sec": 0.1,
                "p95_latency_ms": 20000.0,
                "joules_per_request": 300.0,
                "thermal_debt_c_s": 20.0,
            },
        },
        {
            "candidate_id": "comparison:external-serving:0001:decode-window",
            "source_type": "external_serving_comparison",
            "engine_label": "decode-window",
            "metrics": {
                "goodput_requests_per_sec": 0.11,
                "p95_latency_ms": 18000.0,
                "joules_per_request": 310.0,
                "thermal_debt_c_s": 5.0,
            },
        },
    ]
    payload["source_inventory"] = [
        {
            "path": "comparison",
            "exists": True,
            "kind": "directory",
            "discovered_supported_files": ["comparison.json"],
        }
    ]
    return payload


def _serving_comparison_payload(
    *,
    reference_label: str = "fifo",
    candidate_label: str = "decodewindow_mpc_recent",
    request_delta_pct: float = 10.0,
    p95_latency_delta_pct: float = -10.0,
    debt_delta_c_s: float = -30.0,
    max_temp_delta_c: float = -5.0,
    joules_request_delta_pct: float = -8.0,
) -> dict[str, object]:
    reference_rps = 10.0
    reference_p95 = 1000.0
    reference_p99 = 1200.0
    reference_joules = 50.0
    reference_debt = 40.0
    reference_temp = 70.0
    candidate_rps = reference_rps * (1.0 + request_delta_pct / 100.0)
    candidate_p95 = reference_p95 * (1.0 + p95_latency_delta_pct / 100.0)
    candidate_p99 = reference_p99 * (1.0 + p95_latency_delta_pct / 100.0)
    candidate_joules = reference_joules * (1.0 + joules_request_delta_pct / 100.0)
    candidate_debt = reference_debt + debt_delta_c_s
    candidate_temp = reference_temp + max_temp_delta_c
    return {
        "reference_label": reference_label,
        "runs": [
            {
                "label": reference_label,
                "run_id": f"{reference_label}-run",
                "jobs_per_sec": reference_rps,
                "llm_requests_per_sec": reference_rps,
                "llm_request_p95_latency_ms": reference_p95,
                "llm_request_p99_latency_ms": reference_p99,
                "joules_per_job_estimate": reference_joules,
                "joules_per_llm_request_estimate": reference_joules,
                "thermal_debt_c_s": reference_debt,
                "max_temp_c": reference_temp,
                "completed_jobs": 10,
                "llm_completed_request_count": 10,
                "duration_sec": 1.0,
            },
            {
                "label": candidate_label,
                "run_id": f"{candidate_label}-run",
                "jobs_per_sec": candidate_rps,
                "llm_requests_per_sec": candidate_rps,
                "llm_request_p95_latency_ms": candidate_p95,
                "llm_request_p99_latency_ms": candidate_p99,
                "joules_per_job_estimate": candidate_joules,
                "joules_per_llm_request_estimate": candidate_joules,
                "thermal_debt_c_s": candidate_debt,
                "max_temp_c": candidate_temp,
                "completed_jobs": 10,
                "llm_completed_request_count": 10,
                "duration_sec": 1.0,
            },
        ],
        "aggregate": [
            {
                "label": reference_label,
                "n": 1,
                "jobs_per_sec_mean": reference_rps,
                "llm_requests_per_sec_mean": reference_rps,
                "llm_request_p95_latency_ms_mean": reference_p95,
                "llm_request_p99_latency_ms_mean": reference_p99,
                "joules_per_job_estimate_mean": reference_joules,
                "joules_per_llm_request_estimate_mean": reference_joules,
                "thermal_debt_c_s_mean": reference_debt,
                "max_temp_c_mean": reference_temp,
            },
            {
                "label": candidate_label,
                "n": 1,
                "jobs_per_sec_mean": candidate_rps,
                "jobs_per_sec_delta_vs_reference_pct": request_delta_pct,
                "llm_requests_per_sec_mean": candidate_rps,
                "llm_requests_per_sec_delta_vs_reference_pct": request_delta_pct,
                "llm_request_p95_latency_ms_mean": candidate_p95,
                "llm_request_p99_latency_ms_mean": candidate_p99,
                "joules_per_job_estimate_mean": candidate_joules,
                "joules_per_job_delta_vs_reference_pct": joules_request_delta_pct,
                "joules_per_llm_request_estimate_mean": candidate_joules,
                "joules_per_llm_request_delta_vs_reference_pct": (joules_request_delta_pct),
                "thermal_debt_c_s_mean": candidate_debt,
                "thermal_debt_delta_vs_reference_c_s": debt_delta_c_s,
                "max_temp_c_mean": candidate_temp,
            },
        ],
        "paired_summary": [
            {
                "label": candidate_label,
                "n": 1,
                "jobs_per_sec_delta_pct_mean": request_delta_pct,
                "jobs_per_sec_delta_pct_stdev": 0.0,
                "win_count": 1 if request_delta_pct > 0 else 0,
                "win_rate": 1.0 if request_delta_pct > 0 else 0.0,
                "one_sided_sign_p": 0.5,
            }
        ],
    }


def _matrix_overall_payload(
    *,
    verdict: str,
    scenario_count: int,
    support_count: int,
    support_rate: float,
    support_rate_ci95_low: float,
) -> dict[str, object]:
    return {
        "rows": [],
        "aggregate": [],
        "scenario_verdicts": [],
        "regime_summary": [],
        "config": {"scenario_mode": "unit"},
        "overall": {
            "verdict": verdict,
            "scenario_count": scenario_count,
            "support_count": support_count,
            "support_rate": support_rate,
            "support_rate_ci95_low": support_rate_ci95_low,
            "support_rate_ci95_high": min(1.0, support_rate + 0.1),
            "hard_baseline_comparison_count": scenario_count,
            "hard_baseline_win_count": support_count,
            "hard_baseline_win_rate": support_rate,
            "hard_baseline_win_rate_ci95_low": support_rate_ci95_low,
            "predictive_headroom_comparison_count": scenario_count,
            "predictive_headroom_win_count": support_count,
            "predictive_headroom_win_rate": support_rate,
            "predictive_headroom_win_rate_ci95_low": support_rate_ci95_low,
            "reason": "unit matrix reason",
            "evidence_strength_reason": "unit confidence reason",
        },
    }


def _tiny_llm_matrix_config(tmp_path: Path) -> LlmServingMatrixConfig:
    base = LlmServingExperimentConfig(
        experiment_name="advisor-matrix-base",
        output_db=tmp_path / "unused.sqlite",
        out_dir=tmp_path / "unused-report",
        policies=["fifo", "thermal-credit"],
        request=LlmServingRequestConfig(
            arrival_rate_rps=1.0,
            duration_sec=2.0,
            max_requests=3,
            prompt_tokens_min=32,
            prompt_tokens_max=48,
            output_tokens_min=8,
            output_tokens_max=12,
            slo_ms=4000.0,
            drain_timeout_sec=4.0,
        ),
        thermal=LlmServingThermalConfig(
            initial_temp_c=50.0,
            safe_temp_limit_c=64.0,
            debt_threshold_c=62.0,
            throttle_temp_c=76.0,
            prefill_tokens_per_sec=500.0,
            decode_tokens_per_sec=120.0,
            decode_chunk_tokens=4,
            sample_interval_sec=0.5,
        ),
        scheduler=LlmServingSchedulerConfig(
            reactive_delay_ms=100,
            temp_aware_delay_ms=100,
            thermal_credit_min_delay_ms=50,
            thermal_credit_max_delay_ms=100,
            thermal_credit_prefill_cost_c=1.0,
            thermal_credit_decode_cost_c=0.1,
            prediction_horizon_sec=2.0,
            uncertainty_margin_c=0.0,
        ),
    )
    return LlmServingMatrixConfig(
        experiment_name="advisor_matrix_bundle_unit",
        out_dir=tmp_path / "matrix-unused",
        base=base,
        policies=["fifo", "thermal-credit"],
        seeds=[1],
        arrival_rates_rps=[1.0],
        slo_ms_values=[4000.0],
        safe_temp_limits_c=[64.0],
        decode_chunk_tokens_values=[4],
        max_decode_batch_size_values=[1],
        thermal_credit_max_delay_ms_values=[100],
        token_mixes=[
            LlmServingTokenMixConfig(
                name="tiny",
                prompt_tokens_min=32,
                prompt_tokens_max=48,
                output_tokens_min=8,
                output_tokens_max=12,
            )
        ],
    )


def test_advisor_report_scores_matrix_and_writes_outputs(tmp_path: Path) -> None:
    source = _write_json(
        tmp_path / "matrix_summary.json",
        _matrix_payload(
            [
                _matrix_row(
                    policy_name="slow",
                    goodput=1.0,
                    p95_ms=1000.0,
                    debt=20.0,
                    joules=2.0,
                ),
                _matrix_row(
                    policy_name="fast",
                    goodput=2.0,
                    p95_ms=1000.0,
                    debt=20.0,
                    joules=2.0,
                ),
            ]
        ),
    )
    out_dir = tmp_path / "advisor"

    summary = run_advisor_report(AdvisorConfig(sources=[source], out_dir=out_dir))

    assert summary["candidate_count"] == 2
    assert summary["candidates"][0]["engine_label"] == "fast"
    assert (out_dir / "advisor_summary.json").exists()
    assert (out_dir / "advisor_summary.md").exists()
    assert (out_dir / "suitability_matrix.csv").exists()
    assert (out_dir / "advisor_scores.png").exists()
    assert (out_dir / "advisor_thermal_tradeoff.png").exists()


def test_advisor_score_prefers_lower_thermal_debt_when_goodput_ties(
    tmp_path: Path,
) -> None:
    source = _write_json(
        tmp_path / "matrix_summary.json",
        _matrix_payload(
            [
                _matrix_row(
                    policy_name="hot",
                    goodput=1.5,
                    p95_ms=1000.0,
                    debt=100.0,
                    joules=2.0,
                ),
                _matrix_row(
                    policy_name="cool",
                    goodput=1.5,
                    p95_ms=1000.0,
                    debt=10.0,
                    joules=2.0,
                ),
            ]
        ),
    )

    summary = run_advisor_report(AdvisorConfig(sources=[source], out_dir=tmp_path / "advisor"))

    assert summary["candidates"][0]["engine_label"] == "cool"


def test_advisor_handles_serving_and_analysis_summaries_with_missing_metrics(
    tmp_path: Path,
) -> None:
    serving = _write_json(
        tmp_path / "serving_summary.json",
        {
            "run_id": "serving-run",
            "policy_name": "thermal-headroom-mpc",
            "request_count": 4,
            "completed_request_count": 4,
            "good_request_count": 3,
            "goodput_requests_per_sec": 0.5,
            "latency_ms": {"p95": 1200.0, "p99": 1600.0},
            "thermal": {"thermal_debt_c_s": 5.0, "max_temp_c": 61.0},
            "serving": {},
            "energy": {},
            "facility": {},
        },
    )
    analysis = _write_json(
        tmp_path / "summary.json",
        {
            "run_id": "analysis-run",
            "run_name": "local-5060-smoke",
            "hostname": "unit-host",
            "metrics": {
                "duration_sec": 10.0,
                "completed_job_count": 5,
                "workload_event_count": 5,
                "latency_ms": {"p95": 1000.0, "p99": 1400.0},
                "thermal_debt_c_s": 2.0,
                "temperature_gpu_c": {"max": 58.0},
                "throttle_sample_count": 0,
            },
        },
    )

    summary = run_advisor_report(
        AdvisorConfig(sources=[serving, analysis], out_dir=tmp_path / "advisor")
    )

    assert summary["candidate_count"] == 2
    warnings = {warning for candidate in summary["candidates"] for warning in candidate["warnings"]}
    assert "missing joules/token metric" in warnings


def test_advisor_uses_external_llm_request_latency_for_analysis_summary(
    tmp_path: Path,
) -> None:
    source = _write_json(
        tmp_path / "summary.json",
        {
            "run_id": "analysis-run",
            "run_name": "external-serving-run",
            "metrics": {
                "duration_sec": 10.0,
                "completed_job_count": 5,
                "workload_event_count": 5,
                "latency_ms": {"p95": 1000.0, "p99": 1400.0},
                "thermal_debt_c_s": 2.0,
                "temperature_gpu_c": {"max": 58.0},
                "throttle_sample_count": 0,
            },
            "external_llm_requests": {
                "request_count": 2,
                "completed_request_count": 2,
                "requests_per_sec": 0.2,
                "latency_ms": {"p95": 9000.0, "p99": 11000.0},
            },
            "external_serving": {
                "scheduler": "decode-window",
                "scheduler_reorder_count": 2,
                "scheduler_delay_bypass_count": 1,
                "scheduler_delay_ms_slept": 250,
            },
        },
    )

    summary = run_advisor_report(AdvisorConfig(sources=[source], out_dir=tmp_path / "advisor"))

    candidate = summary["candidates"][0]
    assert candidate["metrics"]["p95_latency_ms"] == 9000.0
    assert candidate["metrics"]["p99_latency_ms"] == 11000.0
    assert candidate["metrics"]["goodput_requests_per_sec"] == 0.2
    assert candidate["policy_name"] == "external-serving-run"
    assert candidate["config_metadata"]["scheduler"] == "decode-window"


def test_advisor_parses_external_serving_comparison_json(tmp_path: Path) -> None:
    source = _write_json(
        tmp_path / "comparison.json",
        {
            "reference_label": "fifo_noop",
            "runs": [
                {
                    "label": "fifo_noop",
                    "run_id": "run-fifo",
                    "run_name": "external_serving_fifo",
                    "external_serving_scheduler": "fifo",
                    "llm_request_count": 3,
                    "llm_completed_request_count": 3,
                    "llm_requests_per_sec": 0.15,
                    "llm_request_p95_latency_ms": 20000.0,
                    "llm_request_p99_latency_ms": 21000.0,
                    "thermal_debt_c_s": 7.0,
                    "max_temp_c": 60.0,
                    "throttle_sample_count": 3,
                    "joules_per_llm_request_estimate": 310.0,
                    "duration_sec": 20.0,
                },
                {
                    "label": "decodewindow_tc54",
                    "run_id": "run-dw",
                    "run_name": "external_serving_decode_window",
                    "external_serving_scheduler": "decode-window",
                    "external_serving_work_conserving_admission": True,
                    "external_serving_work_conserving_admission_mode": "soft-delay",
                    "external_serving_scheduler_work_conserving_admit_count": 1,
                    "llm_request_count": 3,
                    "llm_completed_request_count": 3,
                    "llm_requests_per_sec": 0.12,
                    "llm_request_p95_latency_ms": 14000.0,
                    "llm_request_p99_latency_ms": 15000.0,
                    "thermal_debt_c_s": 7.1,
                    "max_temp_c": 60.0,
                    "throttle_sample_count": 0,
                    "joules_per_llm_request_estimate": 328.0,
                    "duration_sec": 25.0,
                },
            ],
        },
    )

    summary = run_advisor_report(
        AdvisorConfig(
            sources=[source],
            out_dir=tmp_path / "advisor",
            current_policy="fifo_noop",
            slo_ms=22000.0,
            risk_mode="production-safe",
        )
    )

    assert summary["candidate_count"] == 2
    candidates = {candidate["engine_label"]: candidate for candidate in summary["candidates"]}
    fifo = candidates["fifo_noop"]
    decode_window = candidates["decodewindow_tc54"]
    assert fifo["source_type"] == "external_serving_comparison"
    assert fifo["metrics"]["joules_per_request"] == 310.0
    assert fifo["metrics"]["p95_latency_ms"] == 20000.0
    assert decode_window["config_metadata"]["scheduler"] == "decode-window"
    assert decode_window["config_metadata"]["work_conserving_admission"] is True
    assert decode_window["config_metadata"]["work_conserving_admission_mode"] == "soft-delay"
    assert decode_window["config_metadata"]["scheduler_work_conserving_admit_count"] == 1
    assert summary["current_vs_recommended"]


def test_advisor_treats_non_thermal_throttle_as_warning_not_thermal_ineligible(
    tmp_path: Path,
) -> None:
    source = _write_json(
        tmp_path / "comparison.json",
        {
            "reference_label": "reactive54_fifo",
            "runs": [
                {
                    "label": "reactive54_fifo",
                    "run_id": "run-reactive",
                    "run_name": "external_serving_reactive",
                    "external_serving_scheduler": "fifo",
                    "llm_request_count": 12,
                    "llm_completed_request_count": 12,
                    "llm_requests_per_sec": 0.11,
                    "llm_request_p95_latency_ms": 86000.0,
                    "llm_request_p99_latency_ms": 93000.0,
                    "thermal_debt_c_s": 10.0,
                    "max_temp_c": 58.0,
                    "throttle_sample_count": 2,
                    "throttle_thermal_sample_count": 0,
                    "throttle_power_sample_count": 2,
                    "throttle_hw_slowdown_sample_count": 0,
                    "joules_per_llm_request_estimate": 466.0,
                    "duration_sec": 108.0,
                }
            ],
        },
    )

    summary = run_advisor_report(
        AdvisorConfig(
            sources=[source],
            out_dir=tmp_path / "advisor",
            risk_mode="production-safe",
            slo_ms=100000.0,
        )
    )

    candidate = summary["candidates"][0]
    assert candidate["eligible"] is True
    assert "non-thermal throttle signal observed" in candidate["risk_flags"]
    assert "thermal throttle or throttle-risk observed" not in candidate["risk_flags"]
    assert candidate["metrics"]["throttle_thermal_sample_count"] == 0.0
    assert candidate["metrics"]["throttle_power_sample_count"] == 2.0


def test_advisor_does_not_avoid_best_low_risk_candidate(tmp_path: Path) -> None:
    source = _write_json(
        tmp_path / "comparison.json",
        {
            "reference_label": "chunked_fifo_noop",
            "runs": [
                {
                    "label": "chunked_fifo_noop",
                    "run_id": "run-fifo",
                    "llm_request_count": 12,
                    "llm_completed_request_count": 12,
                    "llm_requests_per_sec": 0.114,
                    "llm_request_p95_latency_ms": 83400.0,
                    "llm_request_p99_latency_ms": 90700.0,
                    "thermal_debt_c_s": 99.0,
                    "max_temp_c": 62.0,
                    "joules_per_llm_request_estimate": 462.0,
                    "duration_sec": 105.0,
                },
                {
                    "label": "chunked_reactive54_fifo",
                    "run_id": "run-reactive",
                    "llm_request_count": 12,
                    "llm_completed_request_count": 12,
                    "llm_requests_per_sec": 0.113,
                    "llm_request_p95_latency_ms": 84100.0,
                    "llm_request_p99_latency_ms": 91100.0,
                    "thermal_debt_c_s": 42.0,
                    "max_temp_c": 60.0,
                    "joules_per_llm_request_estimate": 469.0,
                    "duration_sec": 106.0,
                },
            ],
        },
    )

    summary = run_advisor_report(
        AdvisorConfig(
            sources=[source],
            out_dir=tmp_path / "advisor",
            risk_mode="production-safe",
            slo_ms=100000.0,
        )
    )

    low_risk = next(
        item
        for item in summary["recommendations"]
        if item["recommendation_type"] == "best_low_risk_thermal"
    )
    avoid_targets = {
        item["target"]
        for item in summary["recommendations"]
        if item["recommendation_type"] == "avoid_config"
    }
    assert low_risk["target"] not in avoid_targets


def test_advisor_diagnoses_external_serving_tradeoffs(tmp_path: Path) -> None:
    source = _write_json(
        tmp_path / "comparison.json",
        {
            "reference_label": "fifo_noop",
            "runs": [
                {
                    "label": "fifo_noop",
                    "run_id": "run-fifo",
                    "run_name": "external_serving_fifo",
                    "external_serving_scheduler": "fifo",
                    "llm_request_count": 3,
                    "llm_completed_request_count": 3,
                    "llm_requests_per_sec": 0.150,
                    "llm_request_p95_latency_ms": 20000.0,
                    "thermal_debt_c_s": 7.0,
                    "max_temp_c": 60.0,
                    "joules_per_llm_request_estimate": 310.0,
                    "duration_sec": 20.0,
                },
                {
                    "label": "decodewindow_mpc_latency_guard",
                    "run_id": "run-guard",
                    "run_name": "external_serving_guard",
                    "external_serving_scheduler": "decode-window",
                    "external_serving_scheduler_reorder_count": 3,
                    "external_serving_scheduler_delay_bypass_count": 2,
                    "external_serving_scheduler_delay_ms_slept": 0,
                    "llm_request_count": 3,
                    "llm_completed_request_count": 3,
                    "llm_requests_per_sec": 0.1495,
                    "llm_request_p95_latency_ms": 20300.0,
                    "thermal_debt_c_s": 3.0,
                    "max_temp_c": 58.0,
                    "joules_per_llm_request_estimate": 312.0,
                    "duration_sec": 20.1,
                },
            ],
        },
    )

    summary = run_advisor_report(
        AdvisorConfig(
            sources=[source],
            out_dir=tmp_path / "advisor",
            current_policy="fifo_noop",
            risk_mode="production-safe",
        )
    )

    diagnostics = summary["diagnostics"]
    categories = {diagnostic["category"] for diagnostic in diagnostics}
    assert "thermal_gain_near_flat_throughput" in categories
    assert any(
        diagnostic["policy"] == "decodewindow_mpc_latency_guard"
        and diagnostic["scheduler_reorder_count"] == 3.0
        for diagnostic in diagnostics
    )
    markdown = (tmp_path / "advisor" / "advisor_summary.md").read_text(encoding="utf-8")
    assert "## Serving Diagnostics" in markdown
    assert "thermal_gain_near_flat_throughput" in markdown


def test_advisor_parses_live_engine_benchmark_json(tmp_path: Path) -> None:
    source = _write_json(
        tmp_path / "vllm_benchmark.json",
        {
            "backend": "vllm",
            "model_id": "unit-llm",
            "dataset_name": "sharegpt-smoke",
            "request_throughput": 12.5,
            "output_throughput": 2048.0,
            "p95_e2e_latency_ms": 750.0,
            "p99_e2e_latency_ms": 1200.0,
            "p95_ttft_ms": 80.0,
            "p99_tpot_ms": 24.0,
            "num_requests": 100,
            "completed": 98,
            "failed": 2,
            "joules_per_output_token": 0.42,
            "max_temp_c": 61.0,
            "safe_temp_limit_c": 68.0,
        },
    )

    summary = run_advisor_report(AdvisorConfig(sources=[source], out_dir=tmp_path / "advisor"))

    candidate = summary["candidates"][0]
    assert candidate["source_type"] == "live_engine_benchmark"
    assert candidate["engine_label"] == "vllm"
    assert candidate["model_id"] == "unit-llm"
    assert candidate["workload_label"] == "sharegpt-smoke"
    assert candidate["metrics"]["goodput_requests_per_sec"] == 12.5
    assert candidate["metrics"]["useful_tokens_per_sec"] == 2048.0
    assert candidate["metrics"]["p99_latency_ms"] == 1200.0
    assert candidate["metrics"]["success_rate"] == 0.98
    assert candidate["config_metadata"]["safe_temp_limit_c"] == 68.0
    assert candidate["risk_flags"] == []


def test_advisor_parses_prometheus_snapshot_with_latency_histogram(
    tmp_path: Path,
) -> None:
    source = tmp_path / "metrics.prom"
    source.write_text(
        "\n".join(
            [
                "# TYPE vllm:e2e_request_latency_seconds histogram",
                'vllm:e2e_request_latency_seconds_bucket{le="1.0"} 50',
                'vllm:e2e_request_latency_seconds_bucket{le="2.0"} 95',
                'vllm:e2e_request_latency_seconds_bucket{le="4.0"} 100',
                'vllm:e2e_request_latency_seconds_bucket{le="+Inf"} 100',
                "vllm:e2e_request_latency_seconds_count 100",
                "vllm:request_throughput 18",
                "vllm:generation_tokens_throughput 900",
                "vllm:request_success_total 100",
            ]
        ),
        encoding="utf-8",
    )

    summary = run_advisor_report(AdvisorConfig(sources=[source], out_dir=tmp_path / "advisor"))

    candidate = summary["candidates"][0]
    assert candidate["source_type"] == "prometheus_snapshot"
    assert candidate["engine_label"] == "vllm"
    assert candidate["metrics"]["goodput_requests_per_sec"] == 18.0
    assert candidate["metrics"]["useful_tokens_per_sec"] == 900.0
    assert candidate["metrics"]["p95_latency_ms"] == 2000.0
    assert candidate["metrics"]["p99_latency_ms"] == 3600.0
    assert candidate["metrics"]["request_count"] == 100.0


def test_advisor_parses_agent_trace_jsonl_and_writes_workflow_fields(
    tmp_path: Path,
) -> None:
    source = tmp_path / "agent_trace.jsonl"
    events = [
        {
            "workflow_id": "wf-1",
            "session_id": "sess-a",
            "step_id": "plan",
            "span_kind": "llm",
            "workflow_family": "coding-agent",
            "engine": "vllm",
            "model": "unit-coder",
            "gpu_pool": "pool-a",
            "start_time": "2026-06-17T00:00:00Z",
            "end_time": "2026-06-17T00:00:02Z",
            "prompt_tokens": 1200,
            "output_tokens": 80,
            "prefix_hash": "system-tools-v1",
            "prefill_ms": 800,
            "decode_ms": 1200,
            "energy_j": 20,
            "thermal_debt_c_s": 2,
        },
        {
            "workflow_id": "wf-1",
            "session_id": "sess-a",
            "step_id": "shell",
            "span_kind": "tool",
            "workflow_family": "coding-agent",
            "start_time": "2026-06-17T00:00:02Z",
            "end_time": "2026-06-17T00:00:05Z",
            "tool_name": "shell",
        },
        {
            "workflow_id": "wf-1",
            "session_id": "sess-a",
            "step_id": "fix",
            "span_kind": "llm",
            "workflow_family": "coding-agent",
            "engine": "vllm",
            "model": "unit-coder",
            "gpu_pool": "pool-a",
            "start_time": "2026-06-17T00:00:05Z",
            "end_time": "2026-06-17T00:00:08Z",
            "prompt_tokens": 900,
            "output_tokens": 120,
            "prefix_hash": "system-tools-v1",
            "prefill_ms": 900,
            "decode_ms": 2100,
            "prefix_cache_hits": 1,
            "energy_j": 25,
            "thermal_debt_c_s": 3,
        },
        {
            "workflow_id": "wf-2",
            "session_id": "sess-a",
            "step_id": "verify",
            "span_kind": "llm",
            "workflow_family": "coding-agent",
            "engine": "vllm",
            "model": "unit-coder",
            "gpu_pool": "pool-a",
            "start_time": "2026-06-17T00:00:10Z",
            "end_time": "2026-06-17T00:00:14Z",
            "prompt_tokens": 1000,
            "output_tokens": 60,
            "prefix_hash": "system-tools-v1",
            "prefix_cache_hits": 1,
            "energy_j": 18,
            "thermal_debt_c_s": 1,
        },
    ]
    source.write_text(
        "\n".join(json.dumps(event) for event in events),
        encoding="utf-8",
    )

    summary = run_advisor_report(AdvisorConfig(sources=[source], out_dir=tmp_path / "advisor"))

    candidate = summary["candidates"][0]
    assert candidate["source_type"] == "agent_trace"
    assert candidate["workload_label"] == "coding-agent"
    assert candidate["engine_label"] == "vllm / unit-coder / pool-a"
    assert candidate["metrics"]["workflow_count"] == 2.0
    assert candidate["metrics"]["llm_calls_per_workflow"] == 1.5
    assert candidate["metrics"]["repeated_prefix_ratio"] == 2 / 3
    assert candidate["metrics"]["cache_reuse_score"] == 1.0
    assert candidate["metrics"]["session_affinity_value"] > 0.8
    assert candidate["metrics"]["task_p95_ms"] == 7800.0
    assert candidate["metrics"]["joules_per_task"] == 31.5
    assert candidate["metrics"]["thermal_debt_per_task"] == 3.0
    recommendation_types = {
        recommendation["recommendation_type"] for recommendation in summary["recommendations"]
    }
    assert "agent_session_affinity" in recommendation_types
    assert "agent_cache_reuse" in recommendation_types
    assert "agent_tool_wait_window" in recommendation_types
    assert "agent_decode_heavy" in recommendation_types

    csv_text = (tmp_path / "advisor" / "suitability_matrix.csv").read_text(encoding="utf-8")
    assert "workflow_family" in csv_text
    assert "session_affinity_value" in csv_text
    assert "thermal_debt_per_task" in csv_text
    import_diagnostic = summary["agent_trace_import_diagnostics"][0]
    assert import_diagnostic["parsed_span_count"] == 4
    assert "workflow_id" in import_diagnostic["recognized_fields"]
    assert "prefix_key" in import_diagnostic["recognized_fields"]
    assert "duration_ms" in import_diagnostic["inferred_fields"]
    assert import_diagnostic["field_coverage"]["prefix_key"]["observed_count"] == 3
    assert "Agent Trace Import Diagnostics" in (
        tmp_path / "advisor" / "advisor_summary.md"
    ).read_text(encoding="utf-8")


def test_advisor_parses_openinference_nested_attributes(
    tmp_path: Path,
) -> None:
    source = tmp_path / "openinference_trace.json"
    source.write_text(
        json.dumps(
            {
                "spans": [
                    {
                        "name": "ChatCompletion",
                        "context": {"trace_id": "wf-open", "span_id": "span-1"},
                        "start_time": "2026-06-17T00:00:00Z",
                        "end_time": "2026-06-17T00:00:02Z",
                        "attributes": {
                            "workflow": {"family": "coding-agent"},
                            "session": {"id": "sess-open"},
                            "openinference": {"span": {"kind": "LLM"}},
                            "gen_ai": {"request": {"model": "unit-coder"}},
                            "engine": "vllm",
                            "gpu": {"pool": "pool-a"},
                            "llm": {
                                "token_count": {
                                    "prompt": 1500,
                                    "completion": 120,
                                }
                            },
                            "prefix": {"hash": "workspace-prefix-v1"},
                            "kv_cache": {"hits": 1},
                            "prefill": {"duration_ms": 700},
                            "decode": {"duration_ms": 1300},
                            "gpu_energy_j": 21,
                            "thermal_debt_delta_c_s": 2,
                        },
                    },
                    {
                        "name": "ShellTool",
                        "context": {"trace_id": "wf-open", "span_id": "span-2"},
                        "parent_id": "span-1",
                        "start_time": "2026-06-17T00:00:02Z",
                        "end_time": "2026-06-17T00:00:05Z",
                        "attributes": {
                            "workflow": {"family": "coding-agent"},
                            "session": {"id": "sess-open"},
                            "openinference": {"span": {"kind": "TOOL"}},
                            "tool": {"name": "shell"},
                        },
                    },
                    {
                        "name": "ChatCompletion",
                        "context": {"trace_id": "wf-open", "span_id": "span-3"},
                        "parent_id": "span-2",
                        "start_time": "2026-06-17T00:00:05Z",
                        "end_time": "2026-06-17T00:00:09Z",
                        "attributes": {
                            "workflow": {"family": "coding-agent"},
                            "session": {"id": "sess-open"},
                            "openinference": {"span": {"kind": "LLM"}},
                            "gen_ai": {"request": {"model": "unit-coder"}},
                            "engine": "vllm",
                            "gpu": {"pool": "pool-a"},
                            "llm": {
                                "token_count": {
                                    "prompt": 1100,
                                    "completion": 200,
                                }
                            },
                            "prefix": {"hash": "workspace-prefix-v1"},
                            "kv_cache": {"hits": 1},
                            "prefill": {"duration_ms": 900},
                            "decode": {"duration_ms": 3100},
                            "gpu_energy_j": 33,
                            "thermal_debt_delta_c_s": 4,
                        },
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    summary = run_advisor_report(AdvisorConfig(sources=[source], out_dir=tmp_path / "advisor"))

    candidate = summary["candidates"][0]
    assert candidate["source_type"] == "agent_trace"
    assert candidate["workload_label"] == "coding-agent"
    assert candidate["engine_label"] == "vllm / unit-coder / pool-a"
    assert candidate["metrics"]["workflow_count"] == 1.0
    assert candidate["metrics"]["llm_calls_per_workflow"] == 2.0
    assert candidate["metrics"]["tool_wait_ratio"] == 1 / 3
    assert candidate["metrics"]["repeated_prefix_ratio"] == 0.5
    assert candidate["metrics"]["cache_reuse_score"] == 1.0
    assert candidate["metrics"]["prefill_decode_ratio"] == 1600 / 4400
    assert candidate["metrics"]["task_p95_ms"] == 9000.0
    assert candidate["metrics"]["joules_per_task"] == 54.0
    assert candidate["metrics"]["thermal_debt_per_task"] == 6.0
    import_diagnostic = summary["agent_trace_import_diagnostics"][0]
    span_kind_aliases = " ".join(import_diagnostic["field_coverage"]["span_kind"]["aliases"])
    prompt_aliases = " ".join(import_diagnostic["field_coverage"]["prompt_tokens"]["aliases"])
    model_aliases = " ".join(import_diagnostic["field_coverage"]["model_id"]["aliases"])
    assert "attributes.openinference.span.kind" in span_kind_aliases
    assert "attributes.llm.token_count.prompt" in prompt_aliases
    assert "attributes.gen_ai.request.model" in model_aliases


def test_advisor_recommends_agent_locality_leases_from_routing_trace(
    tmp_path: Path,
) -> None:
    source = tmp_path / "agent_trace.jsonl"
    events = [
        {
            "workflow_id": "wf-lease-1",
            "session_id": "sess-lease",
            "step_id": "turn-1",
            "span_kind": "llm",
            "workflow_family": "agent-locality-lease-probe",
            "engine": "vllm",
            "model": "unit-coder",
            "gpu_pool": "pool-a",
            "start_time": "2026-06-17T00:00:00Z",
            "end_time": "2026-06-17T00:00:01Z",
            "prompt_tokens": 1200,
            "output_tokens": 64,
            "prefix_hash": "stable-prefix-lease",
            "cacheable_prefix_tokens_estimated": 1100,
            "routing_policy": "agent-locality-lease",
            "upstream_id": "worker-a",
            "observed_worker_id": "worker-a",
            "agent_locality_lease_active": True,
            "agent_locality_lease_new": True,
            "agent_locality_lease_reused": False,
            "agent_locality_lease_expired": False,
            "agent_locality_lease_ms": 300,
            "agent_locality_lease_expires_at_ms": 300,
            "agent_locality_lease_score": 1100,
            "agent_locality_lease_reason": "stable_prefix_tokens",
        },
        {
            "workflow_id": "wf-lease-1",
            "session_id": "sess-lease",
            "step_id": "turn-2",
            "span_kind": "llm",
            "workflow_family": "agent-locality-lease-probe",
            "engine": "vllm",
            "model": "unit-coder",
            "gpu_pool": "pool-a",
            "start_time": "2026-06-17T00:00:01Z",
            "end_time": "2026-06-17T00:00:02Z",
            "prompt_tokens": 1200,
            "output_tokens": 64,
            "prefix_hash": "stable-prefix-lease",
            "cacheable_prefix_tokens_estimated": 1100,
            "routing_policy": "agent-locality-lease",
            "upstream_id": "worker-a",
            "observed_worker_id": "worker-a",
            "agent_locality_lease_active": True,
            "agent_locality_lease_new": False,
            "agent_locality_lease_reused": True,
            "agent_locality_lease_expired": False,
            "agent_locality_lease_ms": 300,
            "agent_locality_lease_expires_at_ms": 300,
            "agent_locality_lease_score": 1100,
            "agent_locality_lease_reason": "stable_prefix_tokens",
        },
        {
            "workflow_id": "wf-lease-2",
            "session_id": "sess-lease",
            "step_id": "turn-3",
            "span_kind": "llm",
            "workflow_family": "agent-locality-lease-probe",
            "engine": "vllm",
            "model": "unit-coder",
            "gpu_pool": "pool-a",
            "start_time": "2026-06-17T00:00:04Z",
            "end_time": "2026-06-17T00:00:05Z",
            "prompt_tokens": 1200,
            "output_tokens": 64,
            "prefix_hash": "stable-prefix-lease",
            "cacheable_prefix_tokens_estimated": 1100,
            "routing_policy": "agent-locality-lease",
            "upstream_id": "worker-b",
            "observed_worker_id": "worker-b",
            "agent_locality_lease_active": True,
            "agent_locality_lease_new": True,
            "agent_locality_lease_reused": False,
            "agent_locality_lease_expired": True,
            "agent_locality_lease_ms": 300,
            "agent_locality_lease_expires_at_ms": 4300,
            "agent_locality_lease_score": 1100,
            "agent_locality_lease_reason": "stable_prefix_tokens",
        },
    ]
    source.write_text(
        "\n".join(json.dumps(event) for event in events),
        encoding="utf-8",
    )

    summary = run_advisor_report(AdvisorConfig(sources=[source], out_dir=tmp_path / "advisor"))

    candidate = summary["candidates"][0]
    assert candidate["metrics"]["agent_locality_lease_observation_count"] == 3.0
    assert candidate["metrics"]["agent_locality_lease_active_count"] == 3.0
    assert candidate["metrics"]["agent_locality_lease_new_count"] == 2.0
    assert candidate["metrics"]["agent_locality_lease_reused_count"] == 1.0
    assert candidate["metrics"]["agent_locality_lease_expired_count"] == 1.0
    assert candidate["metrics"]["agent_locality_lease_active_ratio"] == 1.0
    assert candidate["metrics"]["agent_locality_lease_reuse_ratio"] == 1 / 3
    assert candidate["metrics"]["agent_locality_lease_ms_median"] == 300.0
    assert candidate["metrics"]["agent_locality_session_worker_switch_count"] == 1.0
    assert candidate["metrics"]["agent_locality_avg_workers_per_session"] == 2.0
    assert candidate["metrics"]["agent_locality_candidate_signal"] == 1.0
    assert candidate["config_metadata"]["routing_policy"] == "agent-locality-lease"
    assert candidate["config_metadata"]["agent_locality_lease_reason_counts"] == {
        "stable_prefix_tokens": 3
    }

    recommendation = next(
        item
        for item in summary["recommendations"]
        if item["recommendation_type"] == "agent_locality_lease_routing"
    )
    assert "Agent Locality Leases" in recommendation["suggested_action"]
    assert "session worker switch" in recommendation["expected_delta"]

    csv_text = (tmp_path / "advisor" / "suitability_matrix.csv").read_text(encoding="utf-8")
    assert "agent_locality_lease_reuse_ratio" in csv_text
    markdown = (tmp_path / "advisor" / "advisor_summary.md").read_text(encoding="utf-8")
    assert "agent_locality_lease_routing" in markdown


def test_advisor_recommends_prompt_layout_canonicalization_for_cache_hostile_context(
    tmp_path: Path,
) -> None:
    source = tmp_path / "agent_trace.jsonl"
    events = [
        {
            "workflow_id": "wf-layout",
            "session_id": "sess-layout",
            "step_id": "plan",
            "span_kind": "llm",
            "workflow_family": "coding-agent",
            "engine": "vllm",
            "model": "unit-coder",
            "gpu_pool": "pool-a",
            "start_time": "2026-06-17T00:00:00Z",
            "end_time": "2026-06-17T00:00:02Z",
            "prompt_tokens": 1500,
            "output_tokens": 64,
            "prefix_hash": "short-dynamic-prefix",
            "static_context_position": "dynamic-before-static",
            "static_context_tokens_estimated": 900,
            "cacheable_prefix_tokens_estimated": 80,
            "prefill_ms": 900,
            "decode_ms": 1000,
        },
        {
            "workflow_id": "wf-layout",
            "session_id": "sess-layout",
            "step_id": "tool-wait",
            "span_kind": "tool",
            "workflow_family": "coding-agent",
            "start_time": "2026-06-17T00:00:02Z",
            "end_time": "2026-06-17T00:00:04Z",
        },
        {
            "workflow_id": "wf-layout",
            "session_id": "sess-layout",
            "step_id": "fix",
            "span_kind": "llm",
            "workflow_family": "coding-agent",
            "engine": "vllm",
            "model": "unit-coder",
            "gpu_pool": "pool-a",
            "start_time": "2026-06-17T00:00:04Z",
            "end_time": "2026-06-17T00:00:06Z",
            "prompt_tokens": 1500,
            "output_tokens": 64,
            "prefix_hash": "short-dynamic-prefix",
            "static_context_position": "dynamic-before-static",
            "static_context_tokens_estimated": 900,
            "cacheable_prefix_tokens_estimated": 80,
            "prefill_ms": 910,
            "decode_ms": 990,
        },
    ]
    source.write_text(
        "\n".join(json.dumps(event) for event in events),
        encoding="utf-8",
    )

    summary = run_advisor_report(AdvisorConfig(sources=[source], out_dir=tmp_path / "advisor"))

    candidate = summary["candidates"][0]
    assert candidate["metrics"]["static_context_tokens_estimated"] == 900.0
    assert candidate["metrics"]["cacheable_prefix_tokens_estimated"] == 80.0
    assert candidate["metrics"]["cache_layout_opportunity_tokens"] == 900.0
    assert candidate["metrics"]["cache_layout_opportunity_ratio"] == 0.6
    assert candidate["config_metadata"]["static_context_position"] == "dynamic-before-static"
    recommendation = next(
        item
        for item in summary["recommendations"]
        if item["recommendation_type"] == "agent_prompt_layout_canonicalization"
    )
    assert "Move stable system/developer/retrieval context" in recommendation["suggested_action"]
    assert "~900 repeated tokens" in recommendation["expected_delta"]

    csv_text = (tmp_path / "advisor" / "suitability_matrix.csv").read_text(encoding="utf-8")
    assert "cache_layout_opportunity_tokens" in csv_text
    markdown = (tmp_path / "advisor" / "advisor_summary.md").read_text(encoding="utf-8")
    assert "agent_prompt_layout_canonicalization" in markdown


def test_advisor_copies_prompt_layout_metadata_from_serving_context(
    tmp_path: Path,
) -> None:
    trace_source = tmp_path / "agent_trace.jsonl"
    trace_events = [
        {
            "workflow_id": "wf-layout",
            "session_id": "sess-layout",
            "step_id": "plan",
            "span_kind": "llm",
            "workflow_family": "coding-agent",
            "engine": "vllm",
            "model": "unit-coder",
            "gpu_pool": "pool-a",
            "start_time": "2026-06-17T00:00:00Z",
            "end_time": "2026-06-17T00:00:02Z",
            "prompt_tokens": 1500,
            "output_tokens": 64,
            "prefix_hash": "short-dynamic-prefix",
        },
        {
            "workflow_id": "wf-layout",
            "session_id": "sess-layout",
            "step_id": "fix",
            "span_kind": "llm",
            "workflow_family": "coding-agent",
            "engine": "vllm",
            "model": "unit-coder",
            "gpu_pool": "pool-a",
            "start_time": "2026-06-17T00:00:04Z",
            "end_time": "2026-06-17T00:00:06Z",
            "prompt_tokens": 1500,
            "output_tokens": 64,
            "prefix_hash": "short-dynamic-prefix",
        },
    ]
    trace_source.write_text(
        "\n".join(json.dumps(event) for event in trace_events),
        encoding="utf-8",
    )
    serving_source = tmp_path / "vllm_request_dump.json"
    serving_source.write_text(
        json.dumps(
            {
                "metadata": {"engine": "vllm"},
                "request_logs": [
                    {
                        "request_id": "req-1",
                        "workload_label": "coding-agent",
                        "engine": "vllm",
                        "model_name": "unit-coder",
                        "gpu_pool": "pool-a",
                        "arrival_time": "2026-06-17T00:00:00Z",
                        "finished_time": "2026-06-17T00:00:02Z",
                        "latency_ms": 2000,
                        "time_to_first_token_ms": 180,
                        "num_prompt_tokens": 1500,
                        "num_generated_tokens": 64,
                        "payload_metadata": {
                            "static_context_position": "dynamic-before-static",
                            "static_context_tokens_estimated": 900,
                            "cacheable_prefix_tokens_estimated": 80,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    summary = run_advisor_report(
        AdvisorConfig(sources=[trace_source, serving_source], out_dir=tmp_path / "advisor")
    )

    agent = next(
        candidate
        for candidate in summary["candidates"]
        if candidate["source_type"] == "agent_trace"
    )
    assert agent["metrics"]["serving_context_count"] == 1.0
    assert agent["metrics"]["cache_layout_opportunity_tokens"] == 900.0
    assert agent["config_metadata"]["static_context_position"] == "dynamic-before-static"
    recommendation_types = {
        recommendation["recommendation_type"] for recommendation in summary["recommendations"]
    }
    assert "agent_prompt_layout_canonicalization" in recommendation_types


def test_advisor_recommends_prefix_prewarm_when_tool_waits_hide_cold_prefill(
    tmp_path: Path,
) -> None:
    source = tmp_path / "agent_trace.jsonl"
    events = [
        {
            "workflow_id": "wf-prewarm",
            "session_id": "sess-prewarm",
            "step_id": "tool-wait",
            "span_kind": "tool",
            "workflow_family": "coding-agent",
            "start_time": "2026-06-17T00:00:00Z",
            "end_time": "2026-06-17T00:00:04Z",
        },
        {
            "workflow_id": "wf-prewarm",
            "session_id": "sess-prewarm",
            "step_id": "post-tool-call",
            "span_kind": "llm",
            "workflow_family": "coding-agent",
            "engine": "vllm",
            "model": "unit-coder",
            "gpu_pool": "pool-a",
            "start_time": "2026-06-17T00:00:04Z",
            "end_time": "2026-06-17T00:00:06Z",
            "prompt_tokens": 1400,
            "output_tokens": 80,
            "prefix_hash": "cold-prefix-a",
            "static_context_position": "stable-prefix",
            "static_context_tokens_estimated": 900,
            "cacheable_prefix_tokens_estimated": 980,
            "prefix_cache_misses": 1,
            "prefill_ms": 900,
            "decode_ms": 1000,
        },
    ]
    source.write_text(
        "\n".join(json.dumps(event) for event in events),
        encoding="utf-8",
    )

    summary = run_advisor_report(AdvisorConfig(sources=[source], out_dir=tmp_path / "advisor"))

    recommendation = next(
        item
        for item in summary["recommendations"]
        if item["recommendation_type"] == "agent_prefix_prewarm_candidate"
    )
    assert "Prewarm stable prefixes during tool waits" in recommendation["suggested_action"]
    assert "900 static tokens" in recommendation["expected_delta"]


def test_advisor_recommends_parallel_fanout_for_marked_sequential_branches(
    tmp_path: Path,
) -> None:
    source = tmp_path / "agent_trace.jsonl"
    events: list[dict[str, object]] = [
        {
            "workflow_id": "wf-fanout",
            "session_id": "sess-fanout",
            "step_id": "pre-fanout-tool-wait",
            "span_kind": "tool",
            "workflow_family": "decode-accel-agent-probe",
            "start_time": "2026-06-17T00:00:00Z",
            "end_time": "2026-06-17T00:00:01Z",
        }
    ]
    for index in range(4):
        events.append(
            {
                "workflow_id": "wf-fanout",
                "session_id": "sess-fanout",
                "step_id": f"branch-{index + 1}",
                "span_kind": "llm",
                "workflow_family": "decode-accel-agent-probe",
                "engine": "vllm",
                "model": "unit-coder",
                "gpu_pool": "pool-a",
                "start_time": f"2026-06-17T00:00:0{index + 1}Z",
                "end_time": f"2026-06-17T00:00:0{index + 2}Z",
                "prompt_tokens": 100,
                "output_tokens": 50,
                "prefix_hash": "fanout-prefix",
                "prefill_ms": 50,
                "decode_ms": 950,
                "fanout_variant": "sequential",
                "batch_window_sec": 0.0,
            }
        )
    source.write_text(
        "\n".join(json.dumps(event) for event in events),
        encoding="utf-8",
    )

    summary = run_advisor_report(AdvisorConfig(sources=[source], out_dir=tmp_path / "advisor"))

    candidate = summary["candidates"][0]
    assert candidate["metrics"]["fanout_sequential_signal"] == 1.0
    assert candidate["config_metadata"]["fanout_variant"] == "sequential"
    recommendation = next(
        item
        for item in summary["recommendations"]
        if item["recommendation_type"] == "agent_parallel_fanout_batching"
    )
    assert "Release independent post-tool LLM branches together" in recommendation[
        "suggested_action"
    ]


def test_advisor_recommends_short_priority_for_mixed_prefill_interference(
    tmp_path: Path,
) -> None:
    source = tmp_path / "agent_trace.jsonl"
    events: list[dict[str, object]] = []
    for index in range(2):
        events.append(
            {
                "workflow_id": f"wf-long-{index + 1}",
                "session_id": f"sess-long-{index + 1}",
                "step_id": f"long-prefill-{index + 1}",
                "span_kind": "llm",
                "workflow_family": "mixed-prefill-default-probe",
                "engine": "vllm",
                "model": "unit-coder",
                "gpu_pool": "pool-a",
                "start_time": "2026-06-17T00:00:00Z",
                "end_time": "2026-06-17T00:00:02Z",
                "prompt_tokens": 3000,
                "output_tokens": 40,
                "request_class": "long-prefill",
                "scheduler_probe": "mixed-prefill",
                "scheduler_variant": "default",
                "dispatch_policy": "long-first",
                "scheduled_delay_sec": 0.0,
                "competing_long_prefill_count": 0,
                "prefill_ms": 900,
                "decode_ms": 800,
            }
        )
    for index in range(3):
        events.append(
            {
                "workflow_id": f"wf-short-{index + 1}",
                "session_id": f"sess-short-{index + 1}",
                "step_id": f"short-followup-{index + 1}",
                "span_kind": "llm",
                "workflow_family": "mixed-prefill-default-probe",
                "engine": "vllm",
                "model": "unit-coder",
                "gpu_pool": "pool-a",
                "start_time": "2026-06-17T00:00:00.050Z",
                "end_time": "2026-06-17T00:00:01.250Z",
                "prompt_tokens": 80,
                "output_tokens": 8,
                "request_class": "short-followup",
                "scheduler_probe": "mixed-prefill",
                "scheduler_variant": "default",
                "dispatch_policy": "long-first",
                "scheduled_delay_sec": 0.05,
                "competing_long_prefill_count": 2,
                "prefill_ms": 50,
                "decode_ms": 1150,
            }
        )
    source.write_text(
        "\n".join(json.dumps(event) for event in events),
        encoding="utf-8",
    )

    summary = run_advisor_report(AdvisorConfig(sources=[source], out_dir=tmp_path / "advisor"))

    candidate = summary["candidates"][0]
    assert candidate["metrics"]["mixed_prefill_signal"] == 1.0
    assert candidate["metrics"]["short_priority_dispatch_signal"] == 1.0
    assert candidate["metrics"]["short_followup_competing_prefill_count"] == 3.0
    assert candidate["config_metadata"]["dispatch_policy"] == "long-first"
    recommendation = next(
        item
        for item in summary["recommendations"]
        if item["recommendation_type"] == "agent_short_priority_dispatch"
    )
    assert "Prioritize short post-tool calls before long prefills" in recommendation[
        "suggested_action"
    ]
    csv_text = (tmp_path / "advisor" / "suitability_matrix.csv").read_text(
        encoding="utf-8"
    )
    assert "short_priority_dispatch_signal" in csv_text


def test_advisor_recommends_response_cache_dedup_for_duplicate_subcalls(
    tmp_path: Path,
) -> None:
    source = tmp_path / "agent_trace.jsonl"
    events: list[dict[str, object]] = []
    for index in range(6):
        key = f"resp-cache-{index % 2}"
        events.append(
            {
                "workflow_id": f"wf-dedup-{index + 1}",
                "session_id": "sess-dedup",
                "step_id": f"duplicate-subcall-{index + 1}",
                "span_kind": "llm",
                "workflow_family": "response-cache-agent-probe",
                "engine": "vllm",
                "model": "unit-coder",
                "gpu_pool": "pool-a",
                "start_time": f"2026-06-17T00:00:0{index}Z",
                "end_time": f"2026-06-17T00:00:0{index + 1}Z",
                "prompt_tokens": 120,
                "output_tokens": 24,
                "response_cache_policy": "baseline",
                "response_cache_key": key,
                "response_cache_hit": False,
                "gpu_call_required": True,
                "duplicate_request_observed": index >= 2,
            }
        )
    source.write_text(
        "\n".join(json.dumps(event) for event in events),
        encoding="utf-8",
    )

    summary = run_advisor_report(AdvisorConfig(sources=[source], out_dir=tmp_path / "advisor"))

    candidate = summary["candidates"][0]
    assert candidate["metrics"]["response_cache_dedup_signal"] == 1.0
    assert candidate["metrics"]["response_cache_hit_ratio"] == 0.0
    assert candidate["metrics"]["response_cache_duplicate_observation_count"] == 4.0
    assert candidate["config_metadata"]["response_cache_policy"] == "baseline"
    recommendation = next(
        item
        for item in summary["recommendations"]
        if item["recommendation_type"] == "agent_response_cache_dedup"
    )
    assert "Deduplicate identical deterministic LLM subcalls" in recommendation[
        "suggested_action"
    ]
    csv_text = (tmp_path / "advisor" / "suitability_matrix.csv").read_text(
        encoding="utf-8"
    )
    assert "response_cache_dedup_signal" in csv_text


def test_advisor_does_not_recommend_response_cache_dedup_when_hits_exist(
    tmp_path: Path,
) -> None:
    source = tmp_path / "agent_trace.jsonl"
    events: list[dict[str, object]] = []
    for index in range(6):
        key = f"resp-cache-{index % 2}"
        events.append(
            {
                "workflow_id": f"wf-dedup-{index + 1}",
                "session_id": "sess-dedup",
                "step_id": f"duplicate-subcall-{index + 1}",
                "span_kind": "llm",
                "workflow_family": "response-cache-agent-probe",
                "engine": "vllm",
                "model": "unit-coder",
                "gpu_pool": "pool-a",
                "start_time": f"2026-06-17T00:00:0{index}Z",
                "end_time": f"2026-06-17T00:00:0{index + 1}Z",
                "prompt_tokens": 120,
                "output_tokens": 24,
                "response_cache_policy": "response-cache",
                "response_cache_key": key,
                "response_cache_hit": index >= 2,
                "gpu_call_required": index < 2,
                "duplicate_request_observed": index >= 2,
            }
        )
    source.write_text(
        "\n".join(json.dumps(event) for event in events),
        encoding="utf-8",
    )

    summary = run_advisor_report(AdvisorConfig(sources=[source], out_dir=tmp_path / "advisor"))

    candidate = summary["candidates"][0]
    assert candidate["metrics"]["response_cache_dedup_signal"] == 0.0
    assert candidate["metrics"]["response_cache_hit_ratio"] == 4 / 6
    recommendation_types = {
        item["recommendation_type"] for item in summary["recommendations"]
    }
    assert "agent_response_cache_dedup" not in recommendation_types


def test_advisor_recommends_context_compaction_for_full_history(
    tmp_path: Path,
) -> None:
    source = tmp_path / "agent_trace.jsonl"
    events: list[dict[str, object]] = []
    for index in range(6):
        raw_tokens = 400 + index * 100
        compact_tokens = 40
        events.append(
            {
                "workflow_id": "wf-context-compaction",
                "session_id": "sess-context-compaction",
                "step_id": f"context-turn-{index + 1}",
                "span_kind": "llm",
                "workflow_family": "context-compaction-agent-probe",
                "engine": "vllm",
                "model": "unit-coder",
                "gpu_pool": "pool-a",
                "start_time": f"2026-06-17T00:00:0{index}Z",
                "end_time": f"2026-06-17T00:00:0{index + 1}Z",
                "prompt_tokens": raw_tokens + 120,
                "output_tokens": 24,
                "context_policy": "full-history",
                "raw_history_tokens_estimated": raw_tokens,
                "compacted_context_tokens_estimated": compact_tokens,
                "context_compaction_opportunity_tokens": raw_tokens - compact_tokens,
                "context_compaction_ratio": compact_tokens / raw_tokens,
            }
        )
    source.write_text(
        "\n".join(json.dumps(event) for event in events),
        encoding="utf-8",
    )

    summary = run_advisor_report(AdvisorConfig(sources=[source], out_dir=tmp_path / "advisor"))

    candidate = summary["candidates"][0]
    assert candidate["metrics"]["context_compaction_signal"] == 1.0
    assert candidate["metrics"]["context_compaction_opportunity_tokens"] > 512.0
    assert candidate["config_metadata"]["context_policy"] == "full-history"
    recommendation = next(
        item
        for item in summary["recommendations"]
        if item["recommendation_type"] == "agent_context_compaction"
    )
    assert "Compact carried tool/history context" in recommendation["suggested_action"]
    csv_text = (tmp_path / "advisor" / "suitability_matrix.csv").read_text(
        encoding="utf-8"
    )
    assert "context_compaction_signal" in csv_text


def test_advisor_does_not_recommend_context_compaction_when_already_compacted(
    tmp_path: Path,
) -> None:
    source = tmp_path / "agent_trace.jsonl"
    events: list[dict[str, object]] = []
    for index in range(6):
        events.append(
            {
                "workflow_id": "wf-context-compaction",
                "session_id": "sess-context-compaction",
                "step_id": f"context-turn-{index + 1}",
                "span_kind": "llm",
                "workflow_family": "context-compaction-agent-probe",
                "engine": "vllm",
                "model": "unit-coder",
                "gpu_pool": "pool-a",
                "start_time": f"2026-06-17T00:00:0{index}Z",
                "end_time": f"2026-06-17T00:00:0{index + 1}Z",
                "prompt_tokens": 180,
                "output_tokens": 24,
                "context_policy": "compacted",
                "raw_history_tokens_estimated": 800,
                "compacted_context_tokens_estimated": 45,
                "context_compaction_opportunity_tokens": 0,
                "context_compaction_ratio": 45 / 800,
            }
        )
    source.write_text(
        "\n".join(json.dumps(event) for event in events),
        encoding="utf-8",
    )

    summary = run_advisor_report(AdvisorConfig(sources=[source], out_dir=tmp_path / "advisor"))

    candidate = summary["candidates"][0]
    assert candidate["metrics"]["context_compaction_signal"] == 0.0
    recommendation_types = {
        item["recommendation_type"] for item in summary["recommendations"]
    }
    assert "agent_context_compaction" not in recommendation_types


def test_advisor_parses_cache_events_jsonl_and_writes_cache_fields(
    tmp_path: Path,
) -> None:
    source = tmp_path / "cache_events.jsonl"
    events = [
        {
            "timestamp": "2026-06-17T00:00:00Z",
            "event_type": "SessionOpened",
            "session_id": "sess-cache",
            "workflow_id": "coding-agent",
            "worker_id": "worker-a",
            "gpu_pool": "pool-a",
            "engine": "vllm",
            "model_id": "unit-coder",
        },
        {
            "timestamp": "2026-06-17T00:00:01Z",
            "event_type": "SessionBound",
            "session_id": "sess-cache",
            "workflow_id": "coding-agent",
            "worker_id": "worker-a",
            "gpu_pool": "pool-a",
            "engine": "vllm",
            "model_id": "unit-coder",
        },
        {
            "timestamp": "2026-06-17T00:00:02Z",
            "event_type": "ArtifactStored",
            "session_id": "sess-cache",
            "workflow_id": "coding-agent",
            "worker_id": "worker-a",
            "gpu_pool": "pool-a",
            "engine": "vllm",
            "model_id": "unit-coder",
            "artifact_type": "kv_prefix",
            "artifact_id": "artifact-a",
            "prefix_hash": "prefix-a",
            "residency": "gpu_hbm",
            "bytes": 100,
        },
        {
            "timestamp": "2026-06-17T00:00:03Z",
            "event_type": "ArtifactMatched",
            "session_id": "sess-cache",
            "workflow_id": "coding-agent",
            "worker_id": "worker-a",
            "gpu_pool": "pool-a",
            "engine": "vllm",
            "model_id": "unit-coder",
            "artifact_type": "kv_prefix",
            "artifact_id": "artifact-a",
            "prefix_hash": "prefix-a",
            "residency": "gpu_hbm",
            "hit": True,
            "latency_ms": 6,
        },
        {
            "timestamp": "2026-06-17T00:00:04Z",
            "event_type": "ArtifactMatched",
            "session_id": "sess-cache",
            "workflow_id": "coding-agent",
            "worker_id": "worker-b",
            "gpu_pool": "pool-b",
            "engine": "vllm",
            "model_id": "unit-coder",
            "artifact_type": "kv_prefix",
            "artifact_id": "artifact-a",
            "prefix_hash": "prefix-a",
            "miss": True,
            "reason": "wrong-worker",
        },
        {
            "timestamp": "2026-06-17T00:00:05Z",
            "event_type": "ArtifactTransferred",
            "session_id": "sess-cache",
            "workflow_id": "coding-agent",
            "worker_id": "worker-b",
            "gpu_pool": "pool-b",
            "engine": "vllm",
            "model_id": "unit-coder",
            "artifact_type": "kv_prefix",
            "artifact_id": "artifact-a",
            "prefix_hash": "prefix-a",
            "previous_residency": "gpu_hbm",
            "target_residency": "remote_cache",
            "bytes": 100,
            "latency_ms": 320,
        },
        {
            "timestamp": "2026-06-17T00:00:06Z",
            "event_type": "ArtifactEvicted",
            "session_id": "sess-cache",
            "workflow_id": "coding-agent",
            "worker_id": "worker-b",
            "gpu_pool": "pool-b",
            "engine": "vllm",
            "model_id": "unit-coder",
            "artifact_type": "kv_prefix",
            "artifact_id": "artifact-a",
            "prefix_hash": "prefix-a",
            "previous_residency": "gpu_hbm",
            "target_residency": "ssd_cache",
            "bytes": 100,
            "reason": "hbm-pressure",
        },
        {
            "timestamp": "2026-06-17T00:00:07Z",
            "event_type": "ArtifactRestored",
            "session_id": "sess-cache",
            "workflow_id": "coding-agent",
            "worker_id": "worker-b",
            "gpu_pool": "pool-b",
            "engine": "vllm",
            "model_id": "unit-coder",
            "artifact_type": "kv_prefix",
            "artifact_id": "artifact-a",
            "prefix_hash": "prefix-a",
            "previous_residency": "remote_cache",
            "target_residency": "gpu_hbm",
            "bytes": 100,
            "latency_ms": 420,
        },
    ]
    source.write_text(
        "\n".join(json.dumps(event) for event in events),
        encoding="utf-8",
    )

    summary = run_advisor_report(AdvisorConfig(sources=[source], out_dir=tmp_path / "advisor"))

    candidate = next(
        item for item in summary["candidates"] if item["source_type"] == "cache_events"
    )
    metrics = candidate["metrics"]
    assert candidate["workload_label"] == "coding-agent"
    assert metrics["session_count"] == 1.0
    assert metrics["artifact_count"] == 1.0
    assert metrics["cache_event_count"] == 8.0
    assert metrics["cache_hit_count"] == 1.0
    assert metrics["cache_miss_count"] == 1.0
    assert metrics["cache_hit_ratio"] == 0.5
    assert metrics["artifact_match_count"] == 2.0
    assert metrics["artifact_eviction_count"] == 1.0
    assert metrics["artifact_restore_count"] == 1.0
    assert metrics["artifact_transfer_count"] == 1.0
    assert metrics["evictions_per_session"] == 1.0
    assert metrics["restores_per_session"] == 1.0
    assert metrics["transfers_per_session"] == 1.0
    assert metrics["bytes_transferred"] == 100.0
    assert metrics["restore_latency_p95_ms"] == 420.0
    assert metrics["transfer_latency_p95_ms"] == 320.0
    assert metrics["worker_count"] == 2.0
    assert metrics["gpu_pool_count"] == 2.0
    assert metrics["session_worker_spread"] == 2.0
    assert metrics["session_gpu_pool_spread"] == 2.0
    assert metrics["residency_gpu_count"] >= 2.0
    assert metrics["residency_ssd_count"] == 1.0
    assert metrics["residency_remote_count"] == 1.0
    recommendation_types = {
        recommendation["recommendation_type"] for recommendation in summary["recommendations"]
    }
    assert "cache_session_affinity_loss" in recommendation_types
    assert "cache_eviction_pressure" in recommendation_types
    assert "cache_transfer_cost_warning" in recommendation_types
    import_diagnostic = summary["cache_event_import_diagnostics"][0]
    assert import_diagnostic["parsed_event_count"] == 8
    assert "artifact_id" in import_diagnostic["recognized_fields"]
    csv_text = (tmp_path / "advisor" / "suitability_matrix.csv").read_text(encoding="utf-8")
    assert "session_worker_spread" in csv_text
    assert "restore_latency_p95_ms" in csv_text
    markdown = (tmp_path / "advisor" / "advisor_summary.md").read_text(encoding="utf-8")
    assert "Cache / Session Diagnostics" in markdown
    assert "Cache Event Import Diagnostics" in markdown


def test_advisor_parses_cache_events_nested_attributes(
    tmp_path: Path,
) -> None:
    source = tmp_path / "cache_events.json"
    source.write_text(
        json.dumps(
            {
                "events": [
                    {
                        "timestamp": "2026-06-17T00:00:00Z",
                        "attributes": {
                            "event": {"name": "ArtifactStored"},
                            "cache": {
                                "artifact_id": "artifact-nested",
                                "artifact_type": "kv_prefix",
                                "prefix_hash": "nested-prefix",
                                "residency": "gpu_hbm",
                                "bytes": 42,
                                "hit": True,
                            },
                            "session": {"id": "sess-nested"},
                            "workflow": {"id": "research-agent"},
                            "request": {"id": "req-nested"},
                            "worker": {"id": "worker-z"},
                            "gpu": {"uuid": "GPU-z", "pool": "pool-z"},
                            "gen_ai": {"request": {"model": "unit-model"}},
                            "engine": {"name": "sglang"},
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    summary = run_advisor_report(AdvisorConfig(sources=[source], out_dir=tmp_path / "advisor"))

    candidate = summary["candidates"][0]
    assert candidate["source_type"] == "cache_events"
    assert candidate["workload_label"] == "research-agent"
    assert candidate["engine_label"] == "sglang / unit-model / pool-z"
    assert candidate["metrics"]["artifact_store_count"] == 1.0
    assert candidate["metrics"]["cache_hit_count"] == 1.0
    import_diagnostic = summary["cache_event_import_diagnostics"][0]
    artifact_aliases = " ".join(import_diagnostic["field_coverage"]["artifact_id"]["aliases"])
    event_aliases = " ".join(import_diagnostic["field_coverage"]["event_type"]["aliases"])
    model_aliases = " ".join(import_diagnostic["field_coverage"]["model_id"]["aliases"])
    assert "attributes.cache.artifact_id" in artifact_aliases
    assert "attributes.event.name" in event_aliases
    assert "attributes.gen_ai.request.model" in model_aliases


def test_advisor_combines_agent_trace_and_cache_events_for_tool_wait_parking(
    tmp_path: Path,
) -> None:
    trace = tmp_path / "agent_trace.jsonl"
    trace_events = [
        {
            "workflow_id": "wf-tool",
            "session_id": "sess-tool",
            "step_id": "plan",
            "span_kind": "llm",
            "workflow_family": "coding-agent",
            "engine": "vllm",
            "model": "unit-coder",
            "gpu_pool": "pool-a",
            "start_time": "2026-06-17T00:00:00Z",
            "end_time": "2026-06-17T00:00:02Z",
            "prompt_tokens": 1200,
            "output_tokens": 80,
            "prefix_hash": "prefix-tool",
        },
        {
            "workflow_id": "wf-tool",
            "session_id": "sess-tool",
            "step_id": "tool",
            "span_kind": "tool",
            "workflow_family": "coding-agent",
            "start_time": "2026-06-17T00:00:02Z",
            "end_time": "2026-06-17T00:00:08Z",
        },
        {
            "workflow_id": "wf-tool",
            "session_id": "sess-tool",
            "step_id": "resume",
            "span_kind": "llm",
            "workflow_family": "coding-agent",
            "engine": "vllm",
            "model": "unit-coder",
            "gpu_pool": "pool-a",
            "start_time": "2026-06-17T00:00:08Z",
            "end_time": "2026-06-17T00:00:10Z",
            "prompt_tokens": 1000,
            "output_tokens": 100,
            "prefix_hash": "prefix-tool",
        },
    ]
    trace.write_text(
        "\n".join(json.dumps(event) for event in trace_events),
        encoding="utf-8",
    )
    cache = tmp_path / "cache_events.jsonl"
    cache_events = [
        {
            "timestamp": "2026-06-17T00:00:02Z",
            "event_type": "ArtifactStored",
            "session_id": "sess-tool",
            "workflow_id": "coding-agent",
            "worker_id": "worker-a",
            "gpu_pool": "pool-a",
            "engine": "vllm",
            "model_id": "unit-coder",
            "artifact_type": "kv_prefix",
            "artifact_id": "artifact-tool",
            "prefix_hash": "prefix-tool",
            "residency": "gpu_hbm",
            "bytes": 128,
        },
        {
            "timestamp": "2026-06-17T00:00:08Z",
            "event_type": "ArtifactRestored",
            "session_id": "sess-tool",
            "workflow_id": "coding-agent",
            "worker_id": "worker-a",
            "gpu_pool": "pool-a",
            "engine": "vllm",
            "model_id": "unit-coder",
            "artifact_type": "kv_prefix",
            "artifact_id": "artifact-tool",
            "prefix_hash": "prefix-tool",
            "previous_residency": "ssd_cache",
            "target_residency": "gpu_hbm",
            "bytes": 128,
            "latency_ms": 300,
        },
    ]
    cache.write_text(
        "\n".join(json.dumps(event) for event in cache_events),
        encoding="utf-8",
    )

    summary = run_advisor_report(
        AdvisorConfig(sources=[trace, cache], out_dir=tmp_path / "advisor")
    )

    recommendation_types = {
        recommendation["recommendation_type"] for recommendation in summary["recommendations"]
    }
    assert "cache_tool_wait_parking_candidate" in recommendation_types


def test_advisor_prefers_llm_gpu_pool_when_tool_spans_lack_pool(
    tmp_path: Path,
) -> None:
    source = tmp_path / "agent_trace.jsonl"
    events = [
        {
            "workflow_id": "wf-pool",
            "session_id": "sess-pool",
            "step_id": "retrieve",
            "span_kind": "retrieval",
            "workflow_family": "research-agent",
            "start_time": "2026-06-17T00:00:00Z",
            "end_time": "2026-06-17T00:00:02Z",
        },
        {
            "workflow_id": "wf-pool",
            "session_id": "sess-pool",
            "step_id": "tool",
            "span_kind": "tool",
            "workflow_family": "research-agent",
            "start_time": "2026-06-17T00:00:02Z",
            "end_time": "2026-06-17T00:00:04Z",
        },
        {
            "workflow_id": "wf-pool",
            "session_id": "sess-pool",
            "step_id": "answer",
            "span_kind": "llm",
            "workflow_family": "research-agent",
            "engine": "sglang",
            "model": "unit-research",
            "gpu_pool": "pool-b",
            "start_time": "2026-06-17T00:00:04Z",
            "end_time": "2026-06-17T00:00:08Z",
            "prompt_tokens": 2048,
            "output_tokens": 256,
        },
    ]
    source.write_text(
        "\n".join(json.dumps(event) for event in events),
        encoding="utf-8",
    )

    summary = run_advisor_report(AdvisorConfig(sources=[source], out_dir=tmp_path / "advisor"))

    candidate = summary["candidates"][0]
    assert candidate["engine_label"] == "sglang / unit-research / pool-b"
    assert candidate["config_metadata"]["gpu_pool"] == "pool-b"


def test_advisor_joins_agent_trace_with_live_engine_context(
    tmp_path: Path,
) -> None:
    trace = tmp_path / "agent_trace.jsonl"
    trace.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "workflow_id": "wf-1",
                        "session_id": "sess-a",
                        "step_id": "plan",
                        "span_kind": "llm",
                        "workflow_family": "coding-agent",
                        "engine": "vllm",
                        "model": "unit-coder",
                        "gpu_pool": "pool-a",
                        "start_time": "2026-06-17T00:00:00Z",
                        "end_time": "2026-06-17T00:00:03Z",
                        "prompt_tokens": 1200,
                        "output_tokens": 100,
                        "prefix_hash": "system-tools-v1",
                        "prefix_cache_hits": 1,
                        "energy_j": 42,
                        "thermal_debt_c_s": 2,
                    }
                )
            ]
        ),
        encoding="utf-8",
    )
    _write_json(
        tmp_path / "vllm_benchmark.json",
        {
            "backend": "vllm",
            "model_id": "unit-coder",
            "request_throughput": 12.0,
            "output_throughput": 512.0,
            "p95_e2e_latency_ms": 900.0,
            "p99_e2e_latency_ms": 1400.0,
            "p95_ttft_ms": 75.0,
            "p95_tpot_ms": 22.0,
            "num_requests": 50,
            "completed": 50,
            "joules_per_output_token": 0.40,
            "max_temp_c": 63.0,
            "safe_temp_limit_c": 68.0,
        },
    )

    summary = run_advisor_report(AdvisorConfig(sources=[tmp_path], out_dir=tmp_path / "advisor"))

    agent = next(
        candidate
        for candidate in summary["candidates"]
        if candidate["source_type"] == "agent_trace"
    )
    assert agent["metrics"]["serving_context_count"] == 1.0
    assert agent["metrics"]["serving_useful_tokens_per_sec"] == 512.0
    assert agent["metrics"]["serving_p95_latency_ms"] == 900.0
    assert agent["metrics"]["serving_p95_ttft_ms"] == 75.0
    assert agent["metrics"]["max_temp_c"] == 63.0
    assert agent["config_metadata"]["safe_temp_limit_c"] == 68.0
    assert agent["config_metadata"]["serving_context"][0]["source_type"] == (
        "live_engine_benchmark"
    )
    recommendation_types = {
        recommendation["recommendation_type"] for recommendation in summary["recommendations"]
    }
    assert "agent_serving_context" in recommendation_types
    markdown = (tmp_path / "advisor" / "advisor_summary.md").read_text(encoding="utf-8")
    assert "## Agent Workflow Signals" in markdown
    assert "Serving context" in markdown


def test_advisor_serving_context_uses_time_window_overlap(
    tmp_path: Path,
) -> None:
    trace = tmp_path / "agent_trace.jsonl"
    trace.write_text(
        json.dumps(
            {
                "workflow_id": "wf-window",
                "session_id": "sess-window",
                "step_id": "plan",
                "span_kind": "llm",
                "workflow_family": "coding-agent",
                "engine": "vllm",
                "model": "unit-coder",
                "gpu_pool": "pool-a",
                "start_time": "2026-06-17T00:00:00Z",
                "end_time": "2026-06-17T00:00:05Z",
                "prompt_tokens": 512,
                "output_tokens": 64,
                "prefix_hash": "window-prefix",
            }
        ),
        encoding="utf-8",
    )
    current = _write_json(
        tmp_path / "current_vllm_benchmark.json",
        {
            "backend": "vllm",
            "model_id": "unit-coder",
            "gpu_pool": "pool-a",
            "observed_start_time": "2026-06-17T00:00:01Z",
            "observed_end_time": "2026-06-17T00:00:06Z",
            "request_throughput": 12.0,
            "output_throughput": 512.0,
            "p95_e2e_latency_ms": 900.0,
            "completed": 40,
            "num_requests": 40,
        },
    )
    stale = _write_json(
        tmp_path / "stale_vllm_benchmark.json",
        {
            "backend": "vllm",
            "model_id": "unit-coder",
            "gpu_pool": "pool-a",
            "observed_start_time": "2026-06-17T00:01:00Z",
            "observed_end_time": "2026-06-17T00:01:05Z",
            "request_throughput": 99.0,
            "output_throughput": 9999.0,
            "p95_e2e_latency_ms": 10.0,
            "completed": 40,
            "num_requests": 40,
        },
    )

    summary = run_advisor_report(
        AdvisorConfig(sources=[trace, stale, current], out_dir=tmp_path / "advisor")
    )

    agent = next(
        candidate
        for candidate in summary["candidates"]
        if candidate["source_type"] == "agent_trace"
    )
    assert agent["metrics"]["serving_context_count"] == 1.0
    assert agent["metrics"]["serving_useful_tokens_per_sec"] == 512.0
    assert agent["metrics"]["serving_context_time_overlap_sec"] == 4.0
    assert agent["metrics"]["serving_context_time_overlap_ratio"] == 0.8
    assert agent["config_metadata"]["serving_context"][0]["source"] == str(current)
    assert agent["config_metadata"]["serving_context"][0]["time_overlap_sec"] == 4.0


def test_advisor_serving_request_trace_adds_cache_context(
    tmp_path: Path,
) -> None:
    trace = tmp_path / "agent_trace.jsonl"
    trace.write_text(
        json.dumps(
            {
                "workflow_id": "wf-cache",
                "session_id": "sess-cache",
                "step_id": "answer",
                "span_kind": "llm",
                "workflow_family": "coding-agent",
                "engine": "vllm",
                "model": "unit-coder",
                "gpu_pool": "pool-a",
                "start_time": "2026-06-17T00:00:00Z",
                "end_time": "2026-06-17T00:00:06Z",
                "prompt_tokens": 2048,
                "output_tokens": 256,
                "prefix_hash": "cache-prefix",
            }
        ),
        encoding="utf-8",
    )
    serving = tmp_path / "serving_requests.jsonl"
    serving_events = [
        {
            "request_id": "req-1",
            "engine": "vllm",
            "model_id": "unit-coder",
            "gpu_pool": "pool-a",
            "workload_label": "coding-agent",
            "start_time": "2026-06-17T00:00:00Z",
            "end_time": "2026-06-17T00:00:02Z",
            "ttft_ms": 100,
            "tpot_ms": 20,
            "prompt_tokens": 1000,
            "output_tokens": 100,
            "prefix_cache_hit": True,
        },
        {
            "request_id": "req-2",
            "engine": "vllm",
            "model_id": "unit-coder",
            "gpu_pool": "pool-a",
            "workload_label": "coding-agent",
            "start_time": "2026-06-17T00:00:03Z",
            "end_time": "2026-06-17T00:00:06Z",
            "ttft_ms": 120,
            "tpot_ms": 25,
            "prompt_tokens": 900,
            "output_tokens": 120,
            "prefix_cache_hit": False,
        },
    ]
    serving.write_text(
        "\n".join(json.dumps(event) for event in serving_events),
        encoding="utf-8",
    )

    summary = run_advisor_report(
        AdvisorConfig(sources=[trace, serving], out_dir=tmp_path / "advisor")
    )

    serving_candidate = next(
        candidate
        for candidate in summary["candidates"]
        if candidate["source_type"] == "serving_request_trace"
    )
    assert serving_candidate["metrics"]["request_count"] == 2.0
    assert serving_candidate["metrics"]["useful_tokens_per_sec"] == 220 / 6
    assert serving_candidate["metrics"]["p95_latency_ms"] == 2950.0
    assert serving_candidate["metrics"]["p95_ttft_ms"] == 119.0
    assert serving_candidate["metrics"]["p95_tpot_ms"] == 24.75
    assert serving_candidate["metrics"]["cache_hit_ratio"] == 0.5

    agent = next(
        candidate
        for candidate in summary["candidates"]
        if candidate["source_type"] == "agent_trace"
    )
    assert agent["metrics"]["serving_context_count"] == 1.0
    assert agent["metrics"]["serving_cache_hit_ratio"] == 0.5
    assert agent["metrics"]["serving_p95_ttft_ms"] == 119.0
    assert agent["metrics"]["serving_p95_tpot_ms"] == 24.75
    assert agent["config_metadata"]["serving_context"][0]["source_type"] == (
        "serving_request_trace"
    )


def test_advisor_vllm_request_dump_normalizes_native_aliases(
    tmp_path: Path,
) -> None:
    source = tmp_path / "vllm_request_dump.json"
    source.write_text(
        json.dumps(
            {
                "request_logs": [
                    {
                        "id": "vllm-req-1",
                        "backend": "vllm-openai",
                        "model_name": "unit-vllm",
                        "worker_id": "worker-a",
                        "arrival_time": 0.0,
                        "finished_time": 1.0,
                        "time_to_first_token_ms": 40,
                        "inter_token_latency_ms": 10,
                        "num_prompt_tokens": 100,
                        "num_generated_tokens": 50,
                        "prefix_cache_hit": True,
                    },
                    {
                        "request_id": "vllm-req-2",
                        "backend": "vllm-openai",
                        "model": "unit-vllm",
                        "worker_id": "worker-a",
                        "start_time": 1.0,
                        "completed_at": 3.0,
                        "first_token_latency_ms": 80,
                        "time_per_output_token_ms": 20,
                        "input_tokens": 200,
                        "completion_tokens": 100,
                        "prefix_cache_miss": True,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    summary = run_advisor_report(AdvisorConfig(sources=[source], out_dir=tmp_path / "advisor"))

    serving_candidate = next(
        candidate
        for candidate in summary["candidates"]
        if candidate["source_type"] == "serving_request_trace"
    )
    assert serving_candidate["engine_label"] == "vllm-openai / unit-vllm / worker-a"
    assert serving_candidate["config_metadata"]["engine"] == "vllm-openai"
    assert serving_candidate["config_metadata"]["model_id"] == "unit-vllm"
    assert serving_candidate["config_metadata"]["gpu_pool"] == "worker-a"
    assert serving_candidate["metrics"]["request_count"] == 2.0
    assert serving_candidate["metrics"]["p95_latency_ms"] == 1950.0
    assert serving_candidate["metrics"]["p95_ttft_ms"] == 78.0
    assert serving_candidate["metrics"]["p95_tpot_ms"] == 19.5
    assert serving_candidate["metrics"]["useful_tokens_per_sec"] == 50.0
    assert serving_candidate["metrics"]["cache_hit_ratio"] == 0.5
    assert serving_candidate["config_metadata"]["prompt_tokens"] == 300.0
    assert serving_candidate["config_metadata"]["output_tokens"] == 150.0


def test_advisor_sglang_request_dump_normalizes_native_aliases(
    tmp_path: Path,
) -> None:
    source = tmp_path / "sglang_request_dump.json"
    source.write_text(
        json.dumps(
            {
                "records": [
                    {
                        "id": "sg-req-1",
                        "server": "sglang",
                        "model_id": "unit-sglang",
                        "instance_id": "sg-worker-0",
                        "started_at": "2026-06-17T00:00:00Z",
                        "completed_at": "2026-06-17T00:00:02Z",
                        "ttft_ms": 70,
                        "tpot_ms": 14,
                        "prompt_tokens": 256,
                        "output_tokens": 40,
                        "cache_hit": True,
                    },
                    {
                        "id": "sg-req-2",
                        "server": "sglang",
                        "model_id": "unit-sglang",
                        "instance_id": "sg-worker-0",
                        "started_at": "2026-06-17T00:00:02Z",
                        "completed_at": "2026-06-17T00:00:06Z",
                        "ttft_ms": 110,
                        "tpot_ms": 22,
                        "input_tokens": 512,
                        "num_generated_tokens": 80,
                        "cache_miss": True,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    summary = run_advisor_report(AdvisorConfig(sources=[source], out_dir=tmp_path / "advisor"))

    serving_candidate = next(
        candidate
        for candidate in summary["candidates"]
        if candidate["source_type"] == "serving_request_trace"
    )
    assert serving_candidate["engine_label"] == "sglang / unit-sglang / sg-worker-0"
    assert serving_candidate["config_metadata"]["engine"] == "sglang"
    assert serving_candidate["config_metadata"]["model_id"] == "unit-sglang"
    assert serving_candidate["config_metadata"]["gpu_pool"] == "sg-worker-0"
    assert serving_candidate["metrics"]["request_count"] == 2.0
    assert serving_candidate["metrics"]["p95_latency_ms"] == 3900.0
    assert serving_candidate["metrics"]["p95_ttft_ms"] == 108.0
    assert serving_candidate["metrics"]["p95_tpot_ms"] == 21.6
    assert serving_candidate["metrics"]["useful_tokens_per_sec"] == 20.0
    assert serving_candidate["metrics"]["cache_hit_ratio"] == 0.5
    assert serving_candidate["config_metadata"]["prompt_tokens"] == 768.0
    assert serving_candidate["config_metadata"]["output_tokens"] == 120.0


def test_advisor_attaches_agent_telemetry_windows(tmp_path: Path) -> None:
    source = tmp_path / "agent_trace.jsonl"
    source.write_text(
        json.dumps(
            {
                "workflow_id": "wf-telemetry",
                "session_id": "sess-telemetry",
                "step_id": "decode",
                "span_kind": "llm",
                "workflow_family": "decode-agent",
                "engine": "vllm",
                "model": "unit-coder",
                "gpu_pool": "pool-a",
                "start_time": "2026-06-17T00:00:00Z",
                "end_time": "2026-06-17T00:00:04Z",
                "prompt_tokens": 256,
                "output_tokens": 256,
                "prefix_hash": "decode-prefix",
                "energy_j": 12,
                "thermal_debt_c_s": 1,
            }
        ),
        encoding="utf-8",
    )
    telemetry_db = tmp_path / "telemetry.sqlite"
    base_ns = int(datetime(2026, 6, 17, tzinfo=UTC).timestamp() * 1_000_000_000)
    with connect(telemetry_db) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="agent-window", run_id="telemetry-run")
        insert_gpu_samples(
            conn,
            run_id,
            [
                GpuSample(
                    ts_ns=base_ns,
                    hostname="unit-host",
                    provider="mock",
                    gpu_index=0,
                    gpu_uuid="GPU-unit",
                    gpu_name="Unit GPU",
                    temperature_gpu_c=55.0,
                    temperature_memory_c=None,
                    temperature_hotspot_c=None,
                    power_draw_w=100.0,
                    power_limit_w=150.0,
                    energy_j=100.0,
                    utilization_gpu_pct=40.0,
                    utilization_memory_pct=20.0,
                    memory_used_mb=1024.0,
                    memory_total_mb=8192.0,
                    graphics_clock_mhz=None,
                    sm_clock_mhz=1500.0,
                    memory_clock_mhz=7000.0,
                    video_clock_mhz=None,
                    pstate="P0",
                    throttle_active=False,
                    throttle_reason_gpu_idle=False,
                    throttle_reason_app_clocks=False,
                    throttle_reason_sw_power_cap=False,
                    throttle_reason_hw_slowdown=False,
                    throttle_reason_hw_thermal=False,
                    throttle_reason_sw_thermal=False,
                    throttle_reason_sync_boost=False,
                    throttle_reason_hw_power_brake=False,
                ),
                GpuSample(
                    ts_ns=base_ns + 2_000_000_000,
                    hostname="unit-host",
                    provider="mock",
                    gpu_index=0,
                    gpu_uuid="GPU-unit",
                    gpu_name="Unit GPU",
                    temperature_gpu_c=60.0,
                    temperature_memory_c=None,
                    temperature_hotspot_c=None,
                    power_draw_w=120.0,
                    power_limit_w=150.0,
                    energy_j=140.0,
                    utilization_gpu_pct=70.0,
                    utilization_memory_pct=30.0,
                    memory_used_mb=2048.0,
                    memory_total_mb=8192.0,
                    graphics_clock_mhz=None,
                    sm_clock_mhz=1600.0,
                    memory_clock_mhz=7000.0,
                    video_clock_mhz=None,
                    pstate="P0",
                    throttle_active=True,
                    throttle_reason_gpu_idle=False,
                    throttle_reason_app_clocks=False,
                    throttle_reason_sw_power_cap=False,
                    throttle_reason_hw_slowdown=False,
                    throttle_reason_hw_thermal=True,
                    throttle_reason_sw_thermal=False,
                    throttle_reason_sync_boost=False,
                    throttle_reason_hw_power_brake=False,
                ),
                GpuSample(
                    ts_ns=base_ns + 4_000_000_000,
                    hostname="unit-host",
                    provider="mock",
                    gpu_index=0,
                    gpu_uuid="GPU-unit",
                    gpu_name="Unit GPU",
                    temperature_gpu_c=58.0,
                    temperature_memory_c=None,
                    temperature_hotspot_c=None,
                    power_draw_w=110.0,
                    power_limit_w=150.0,
                    energy_j=190.0,
                    utilization_gpu_pct=50.0,
                    utilization_memory_pct=25.0,
                    memory_used_mb=1536.0,
                    memory_total_mb=8192.0,
                    graphics_clock_mhz=None,
                    sm_clock_mhz=1550.0,
                    memory_clock_mhz=7000.0,
                    video_clock_mhz=None,
                    pstate="P0",
                    throttle_active=True,
                    throttle_reason_gpu_idle=False,
                    throttle_reason_app_clocks=False,
                    throttle_reason_sw_power_cap=True,
                    throttle_reason_hw_slowdown=False,
                    throttle_reason_hw_thermal=False,
                    throttle_reason_sw_thermal=False,
                    throttle_reason_sync_boost=False,
                    throttle_reason_hw_power_brake=False,
                ),
            ],
        )
        conn.commit()

    summary = run_advisor_report(
        AdvisorConfig(
            sources=[source],
            out_dir=tmp_path / "advisor",
            telemetry_db=telemetry_db,
            telemetry_run_id="latest",
        )
    )

    candidate = summary["candidates"][0]
    assert candidate["metrics"]["telemetry_window_sample_count"] == 3.0
    assert candidate["metrics"]["telemetry_window_max_temp_c"] == 60.0
    assert candidate["metrics"]["telemetry_window_avg_power_w"] == 110.0
    assert candidate["metrics"]["telemetry_window_energy_delta_j"] == 90.0
    assert candidate["metrics"]["telemetry_window_joules_per_task"] == 90.0
    assert candidate["metrics"]["telemetry_window_thermal_throttle_sample_count"] == 1.0
    assert candidate["metrics"]["telemetry_window_power_throttle_sample_count"] == 1.0
    recommendation_types = {
        recommendation["recommendation_type"] for recommendation in summary["recommendations"]
    }
    assert "agent_gpu_telemetry_window" in recommendation_types
    avoid_targets = {
        recommendation["target"]
        for recommendation in summary["recommendations"]
        if recommendation["recommendation_type"] == "avoid_config"
    }
    assert candidate["candidate_id"] not in avoid_targets
    markdown = (tmp_path / "advisor" / "advisor_summary.md").read_text(encoding="utf-8")
    assert "Telemetry samples" in markdown
    assert "90.000" in markdown


def test_advisor_attaches_agent_telemetry_from_dcgm_csv_artifact(
    tmp_path: Path,
) -> None:
    trace = tmp_path / "agent_trace.jsonl"
    trace.write_text(
        json.dumps(
            {
                "workflow_id": "wf-csv-telemetry",
                "session_id": "sess-csv-telemetry",
                "step_id": "answer",
                "span_kind": "llm",
                "workflow_family": "coding-agent",
                "engine": "vllm",
                "model": "unit-coder",
                "gpu_pool": "pool-a",
                "start_time": "2026-06-17T00:00:00Z",
                "end_time": "2026-06-17T00:00:04Z",
                "prompt_tokens": 512,
                "output_tokens": 128,
                "prefix_hash": "csv-telemetry-prefix",
            }
        ),
        encoding="utf-8",
    )
    telemetry = tmp_path / "dcgm_telemetry.csv"
    telemetry.write_text(
        "\n".join(
            [
                "timestamp,gpu_uuid,gpu_name,gpu_pool,DCGM_FI_DEV_GPU_TEMP,DCGM_FI_DEV_POWER_USAGE,DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION,DCGM_FI_DEV_CLOCKS_THROTTLE_REASONS",
                "2026-06-17T00:00:00Z,GPU-a,Unit GPU,pool-a,55,100,100000,0",
                "2026-06-17T00:00:02Z,GPU-a,Unit GPU,pool-a,65,140,150000,1",
                "2026-06-17T00:00:04Z,GPU-a,Unit GPU,pool-a,62,120,190000,0",
                "2026-06-17T00:00:02Z,GPU-b,Other GPU,pool-b,90,300,999000,0",
            ]
        ),
        encoding="utf-8",
    )

    summary = run_advisor_report(
        AdvisorConfig(sources=[trace, telemetry], out_dir=tmp_path / "advisor")
    )

    agent = next(
        candidate
        for candidate in summary["candidates"]
        if candidate["source_type"] == "agent_trace"
    )
    assert agent["metrics"]["telemetry_window_sample_count"] == 3.0
    assert agent["metrics"]["telemetry_window_max_temp_c"] == 65.0
    assert agent["metrics"]["telemetry_window_avg_power_w"] == 120.0
    assert agent["metrics"]["telemetry_window_energy_delta_j"] == 90.0
    assert agent["metrics"]["telemetry_window_joules_per_task"] == 90.0
    assert agent["metrics"]["telemetry_window_throttle_sample_count"] == 1.0
    assert agent["config_metadata"]["telemetry_artifact_context"]["sample_count"] == 3

    telemetry_candidate = next(
        candidate
        for candidate in summary["candidates"]
        if candidate["source_type"] == "telemetry_artifact"
    )
    assert telemetry_candidate["hardware_metadata"]["sample_count"] == 4
    assert telemetry_candidate["hardware_metadata"]["gpu_pools"] == ["pool-a", "pool-b"]
    assert "_telemetry_samples" not in telemetry_candidate["hardware_metadata"]


def test_advisor_parses_native_nvidia_smi_csv_units_and_timestamp(
    tmp_path: Path,
) -> None:
    telemetry = tmp_path / "nvidia_smi.csv"
    telemetry.write_text(
        "\n".join(
            [
                "timestamp, uuid, name, temperature.gpu, power.draw [W], utilization.gpu [%], memory.used [MiB], memory.total [MiB]",
                "2026/06/19 20:22:21.631, GPU-a, NVIDIA GeForce RTX 5060, 43, 22.81 W, 9 %, 2728 MiB, 8151 MiB",
                "2026/06/19 20:22:22.640, GPU-a, NVIDIA GeForce RTX 5060, 46, 46.87 W, 20 %, 2642 MiB, 8151 MiB",
            ]
        ),
        encoding="utf-8",
    )

    summary = run_advisor_report(AdvisorConfig(sources=[telemetry], out_dir=tmp_path / "advisor"))

    candidate = summary["candidates"][0]
    hardware = candidate["hardware_metadata"]
    assert candidate["source_type"] == "telemetry_artifact"
    assert hardware["sample_count"] == 2
    assert hardware["timed_sample_count"] == 2
    assert hardware["gpu_uuids"] == ["GPU-a"]
    assert hardware["gpu_names"] == ["NVIDIA GeForce RTX 5060"]
    assert hardware["max_temp_c"] == 46.0
    assert round(hardware["avg_power_w"], 2) == 34.84
    assert hardware["avg_gpu_utilization_pct"] == 14.5
    assert hardware["max_memory_used_mb"] == 2728.0


def test_advisor_tracks_native_nvidia_smi_utc_timestamp_alternate() -> None:
    utc_ns = int(
        datetime(2026, 6, 21, 0, 34, 22, 574000, tzinfo=UTC).timestamp()
        * 1_000_000_000
    )
    alternates = _telemetry_timestamp_alternate_ns(
        "2026/06/21 00:34:22.574",
        primary_ts_ns=utc_ns + 86_400_000_000_000,
    )

    assert alternates == [utc_ns]
    assert _sample_in_window(
        {"ts_ns": utc_ns + 86_400_000_000_000, "ts_ns_alternates": alternates},
        start_ns=utc_ns - 1_000_000,
        end_ns=utc_ns + 1_000_000,
    )


def test_advisor_attaches_native_nvidia_smi_artifact_window(
    tmp_path: Path,
) -> None:
    trace = tmp_path / "agent_trace.jsonl"
    trace.write_text(
        json.dumps(
            {
                "workflow_id": "wf-modal",
                "session_id": "sess-modal",
                "span_kind": "llm",
                "workflow_family": "coding-agent-probe",
                "engine": "vllm",
                "model": "Qwen/Qwen2.5-1.5B-Instruct",
                "gpu_pool": "local-probe-gpu-pool",
                "start_time": "2026-06-21T00:34:22.545Z",
                "end_time": "2026-06-21T00:34:26.015Z",
                "prompt_tokens": 114,
                "output_tokens": 34,
                "prefix_hash": "prefix-modal",
                "prefix_cache_hits": 1,
                "prefix_cache_misses": 0,
                "latency_ms": 1311.128,
                "prefill_ms": 877.098,
                "decode_ms": 434.03,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    telemetry = tmp_path / "nvidia_smi.csv"
    telemetry.write_text(
        "\n".join(
            [
                "timestamp, uuid, name, temperature.gpu, power.draw [W], utilization.gpu [%], memory.used [MiB], memory.total [MiB]",
                "2026/06/21 00:34:22.574, GPU-a, NVIDIA L4, 53, 29.43 W, 0 %, 18302 MiB, 23034 MiB",
                "2026/06/21 00:34:24.579, GPU-a, NVIDIA L4, 56, 73.02 W, 97 %, 18302 MiB, 23034 MiB",
            ]
        ),
        encoding="utf-8",
    )

    summary = run_advisor_report(AdvisorConfig(sources=[trace, telemetry], out_dir=tmp_path / "advisor"))

    agent = next(candidate for candidate in summary["candidates"] if candidate["source_type"] == "agent_trace")
    assert agent["metrics"]["telemetry_window_sample_count"] == 2.0
    assert agent["metrics"]["telemetry_window_max_temp_c"] == 56.0
    assert agent["config_metadata"]["telemetry_artifact_context"]["sample_count"] == 2


def test_advisor_recognizes_dcgm_openmetrics_as_telemetry_artifact(
    tmp_path: Path,
) -> None:
    source = tmp_path / "dcgm_metrics.prom"
    source.write_text(
        "\n".join(
            [
                'DCGM_FI_DEV_GPU_TEMP{gpu="0",UUID="GPU-a",Hostname="node-a"} 61 1781654400000',
                'DCGM_FI_DEV_POWER_USAGE{gpu="0",UUID="GPU-a",Hostname="node-a"} 180 1781654400000',
                'DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION{gpu="0",UUID="GPU-a",Hostname="node-a"} 250000 1781654400000',
                'DCGM_FI_DEV_GPU_UTIL{gpu="0",UUID="GPU-a",Hostname="node-a"} 77 1781654400000',
            ]
        ),
        encoding="utf-8",
    )

    summary = run_advisor_report(AdvisorConfig(sources=[source], out_dir=tmp_path / "advisor"))

    candidate = summary["candidates"][0]
    assert candidate["source_type"] == "telemetry_artifact"
    assert candidate["hardware_metadata"]["adapter"] == "dcgm-prometheus-openmetrics"
    assert candidate["hardware_metadata"]["sample_count"] == 1
    assert candidate["hardware_metadata"]["max_temp_c"] == 61.0
    assert candidate["hardware_metadata"]["avg_power_w"] == 180.0


def test_advisor_flags_latency_and_throttle_risk(tmp_path: Path) -> None:
    source = _write_json(
        tmp_path / "matrix_summary.json",
        _matrix_payload(
            [
                _matrix_row(
                    policy_name="risky",
                    goodput=1.0,
                    p95_ms=5000.0,
                    debt=20.0,
                    joules=2.0,
                )
                | {"throttle_risk_residency_sec": 1.0}
            ]
        ),
    )

    summary = run_advisor_report(
        AdvisorConfig(sources=[source], out_dir=tmp_path / "advisor", slo_ms=1000.0)
    )

    flags = summary["candidates"][0]["risk_flags"]
    assert "p99 latency exceeds SLO" in flags
    assert "thermal throttle or throttle-risk observed" in flags


def test_advisor_production_safe_mode_ranks_eligible_candidates_first(
    tmp_path: Path,
) -> None:
    source = _write_json(
        tmp_path / "matrix_summary.json",
        _matrix_payload(
            [
                _matrix_row(
                    policy_name="fast-unsafe",
                    goodput=3.0,
                    p95_ms=900.0,
                    debt=20.0,
                    joules=1.0,
                )
                | {
                    "max_temp_c": 70.0,
                    "safe_temp_limit_c": 62.5,
                    "throttle_risk_residency_sec": 1.0,
                },
                _matrix_row(
                    policy_name="slower-safe",
                    goodput=1.2,
                    p95_ms=800.0,
                    debt=8.0,
                    joules=1.4,
                )
                | {
                    "max_temp_c": 60.0,
                    "safe_temp_limit_c": 62.5,
                },
            ]
        ),
    )

    summary = run_advisor_report(
        AdvisorConfig(
            sources=[source],
            out_dir=tmp_path / "advisor",
            risk_mode="production-safe",
            slo_ms=1500.0,
        )
    )

    assert summary["risk_mode"] == "production-safe"
    assert summary["eligible_count"] == 1
    assert summary["candidates"][0]["engine_label"] == "slower-safe"
    assert summary["candidates"][0]["eligible"] is True
    assert summary["candidates"][1]["engine_label"] == "fast-unsafe"
    assert summary["candidates"][1]["eligible"] is False
    assert (
        "thermal throttle or throttle-risk observed"
        in summary["candidates"][1]["eligibility_reasons"]
    )
    best_energy = next(
        recommendation
        for recommendation in summary["recommendations"]
        if recommendation["recommendation_type"] == "best_energy_per_token"
    )
    assert best_energy["target"] == summary["candidates"][0]["candidate_id"]


def test_advisor_energy_per_token_ignores_request_energy_units(
    tmp_path: Path,
) -> None:
    benchmark = _write_json(
        tmp_path / "vllm_benchmark.json",
        {
            "backend": "vllm",
            "model_id": "unit-coder",
            "request_throughput": 10.0,
            "output_throughput": 500.0,
            "p95_e2e_latency_ms": 900.0,
            "completed": 10,
            "num_requests": 10,
            "joules_per_output_token": 0.5,
        },
    )
    requests = tmp_path / "serving_requests.jsonl"
    requests.write_text(
        json.dumps(
            {
                "request_id": "req-energy",
                "engine": "vllm",
                "model_id": "unit-coder",
                "start_time": "2026-06-17T00:00:00Z",
                "end_time": "2026-06-17T00:00:01Z",
                "output_tokens": 10,
                "energy_j": 0.1,
            }
        ),
        encoding="utf-8",
    )

    summary = run_advisor_report(
        AdvisorConfig(sources=[requests, benchmark], out_dir=tmp_path / "advisor")
    )

    best_energy = next(
        recommendation
        for recommendation in summary["recommendations"]
        if recommendation["recommendation_type"] == "best_energy_per_token"
    )
    assert best_energy["target"] == "vllm_benchmark:live-engine:vllm"
    assert best_energy["expected_delta"].endswith("J/output-token vs median")


def test_advisor_infers_current_policy_and_compares_with_recommendation(
    tmp_path: Path,
) -> None:
    source = _write_json(
        tmp_path / "matrix_summary.json",
        _matrix_payload(
            [
                _matrix_row(
                    policy_name="fifo",
                    goodput=1.0,
                    p95_ms=1400.0,
                    debt=40.0,
                    joules=2.0,
                ),
                _matrix_row(
                    policy_name="thermal-headroom-mpc",
                    goodput=1.5,
                    p95_ms=900.0,
                    debt=10.0,
                    joules=1.2,
                ),
            ]
        ),
    )

    out_dir = tmp_path / "advisor"
    summary = run_advisor_report(AdvisorConfig(sources=[source], out_dir=out_dir))

    assert summary["current_policy"] == "fifo"
    assert summary["current_policy_source"] == "inferred"
    comparisons = summary["current_vs_recommended"]
    assert len(comparisons) == 1
    comparison = comparisons[0]
    assert comparison["current_policy"] == "fifo"
    assert comparison["recommended_policy"] == "thermal-headroom-mpc"
    assert comparison["score_delta"] > 0
    assert comparison["goodput_delta_pct"] == 50.0
    assert comparison["latency_delta_pct"] > 0
    assert comparison["energy_delta_pct"] > 0
    assert comparison["thermal_debt_delta_pct"] > 0
    markdown = (out_dir / "advisor_summary.md").read_text(encoding="utf-8")
    assert "## Current vs Recommended" in markdown


def test_advisor_cli_writes_report_with_repeated_sources_and_telemetry(
    tmp_path: Path,
) -> None:
    source_a = _write_json(
        tmp_path / "matrix_summary.json",
        _matrix_payload(
            [
                _matrix_row(
                    policy_name="candidate-a",
                    goodput=1.0,
                    p95_ms=1000.0,
                    debt=20.0,
                    joules=2.0,
                )
            ]
        ),
    )
    source_b = _write_json(
        tmp_path / "serving_summary.json",
        {
            "run_id": "serving-run",
            "policy_name": "candidate-b",
            "request_count": 2,
            "completed_request_count": 2,
            "good_request_count": 2,
            "goodput_requests_per_sec": 0.9,
            "goodput_output_tokens_per_sec": 90.0,
            "latency_ms": {"p95": 900.0, "p99": 1200.0},
            "thermal": {"thermal_debt_c_s": 10.0, "max_temp_c": 60.0},
            "serving": {},
            "energy": {"joules_per_output_token": 1.8},
            "facility": {"good_output_tokens_per_liter": 900_000.0},
        },
    )
    telemetry_db = tmp_path / "local_5060.sqlite"
    with connect(telemetry_db) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="local-5060", run_id="telemetry-run")
        insert_gpu_samples(
            conn,
            run_id,
            [
                GpuSample(
                    ts_ns=1,
                    hostname="unit-host",
                    provider="mock",
                    gpu_index=0,
                    gpu_uuid="GPU-unit",
                    gpu_name="NVIDIA GeForce RTX 5060",
                    temperature_gpu_c=45.0,
                    temperature_memory_c=None,
                    temperature_hotspot_c=None,
                    power_draw_w=80.0,
                    power_limit_w=140.0,
                    energy_j=1000.0,
                    utilization_gpu_pct=50.0,
                    utilization_memory_pct=20.0,
                    memory_used_mb=1024.0,
                    memory_total_mb=8192.0,
                    graphics_clock_mhz=None,
                    sm_clock_mhz=1800.0,
                    memory_clock_mhz=7000.0,
                    video_clock_mhz=None,
                    pstate="P0",
                    throttle_active=False,
                    throttle_reason_gpu_idle=False,
                    throttle_reason_app_clocks=False,
                    throttle_reason_sw_power_cap=False,
                    throttle_reason_hw_slowdown=False,
                    throttle_reason_hw_thermal=False,
                    throttle_reason_sw_thermal=False,
                    throttle_reason_sync_boost=False,
                    throttle_reason_hw_power_brake=False,
                )
            ],
        )
        conn.commit()

    out_dir = tmp_path / "advisor"
    result = CliRunner().invoke(
        app,
        [
            "advisor",
            "report",
            "--source",
            str(source_a),
            "--source",
            str(source_b),
            "--out",
            str(out_dir),
            "--telemetry-db",
            str(telemetry_db),
            "--telemetry-run-id",
            "latest",
            "--slo-ms",
            "1500",
            "--risk-mode",
            "production-safe",
            "--current-policy",
            "candidate-a",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Agent-Aware GPU Fleet Advisor" in result.output
    summary = json.loads((out_dir / "advisor_summary.json").read_text(encoding="utf-8"))
    assert summary["candidate_count"] == 2
    assert summary["risk_mode"] == "production-safe"
    assert summary["current_policy"] == "candidate-a"
    assert summary["current_policy_source"] == "config"
    assert summary["current_vs_recommended"]
    assert summary["telemetry_context"]["gpu_names"] == ["NVIDIA GeForce RTX 5060"]
    assert (out_dir / "advisor_summary.md").exists()
    assert (out_dir / "suitability_matrix.csv").exists()
    assert (out_dir / "advisor_scores.png").exists()


def test_advisor_evidence_bundle_writes_manifest_and_nested_report(
    tmp_path: Path,
) -> None:
    matrix_payload = _matrix_payload(
        [
            _matrix_row(
                policy_name="fifo",
                goodput=1.0,
                p95_ms=1100.0,
                debt=30.0,
                joules=2.0,
            ),
            _matrix_row(
                policy_name="thermal-headroom-mpc",
                goodput=1.4,
                p95_ms=900.0,
                debt=8.0,
                joules=1.2,
            ),
        ]
    )
    matrix_payload["overall"] = {
        "verdict": "supports",
        "scenario_count": 30,
        "support_count": 28,
        "support_rate": 0.933,
        "support_rate_ci95_low": 0.787,
        "hard_baseline_comparison_count": 30,
        "predictive_headroom_comparison_count": 30,
    }
    matrix_payload["config"] = {
        "scenario_mode": "unit",
        "policies": ["fifo", "thermal-headroom-mpc"],
    }
    source = _write_json(
        tmp_path / "matrix_summary.json",
        matrix_payload,
    )
    out_dir = tmp_path / "bundle"

    bundle = run_advisor_evidence_bundle(
        AdvisorEvidenceBundleConfig(
            sources=[source],
            out_dir=out_dir,
            title="Unit Evidence Bundle",
            current_policy="fifo",
            risk_mode="production-safe",
            slo_ms=1500.0,
        )
    )

    assert bundle["title"] == "Unit Evidence Bundle"
    assert bundle["advisor"]["candidate_count"] == 2
    assert bundle["advisor"]["recommendations"]
    assert bundle["advisor"]["current_vs_recommended"]
    assert "diagnostics" in bundle["advisor"]
    assert bundle["matrix_context"]["scenario_count"] == 30
    assert bundle["matrix_context"]["run_count"] == 2
    assert bundle["matrix_context"]["verdict"] == "supports"
    assert bundle["source_inventory"][0]["kind"] == "matrix_summary"
    assert (out_dir / "evidence_bundle.json").exists()
    assert (out_dir / "evidence_bundle.md").exists()
    assert (out_dir / "advisor_report" / "advisor_summary.json").exists()
    assert (out_dir / "advisor_report" / "suitability_matrix.csv").exists()
    validation_names = {check["name"] for check in bundle["validation_checks"]}
    assert "candidate_configurations_parsed" in validation_names
    assert "advisor_artifacts_written" in validation_names


def test_advisor_bundle_cli_writes_evidence_bundle(tmp_path: Path) -> None:
    source = _write_json(
        tmp_path / "vllm_benchmark.json",
        {
            "backend": "vllm",
            "model_id": "unit-llm",
            "dataset_name": "bundle-smoke",
            "request_throughput": 12.0,
            "output_throughput": 1000.0,
            "p95_e2e_latency_ms": 700.0,
            "p99_e2e_latency_ms": 900.0,
            "num_requests": 20,
            "completed": 20,
            "joules_per_output_token": 0.5,
        },
    )
    out_dir = tmp_path / "bundle"

    result = CliRunner().invoke(
        app,
        [
            "advisor",
            "bundle",
            "--source",
            str(source),
            "--out",
            str(out_dir),
            "--title",
            "CLI Bundle",
            "--current-policy",
            "vllm",
            "--slo-ms",
            "1500",
            "--risk-mode",
            "production-safe",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Locality Evidence Bundle" in result.output
    bundle = json.loads((out_dir / "evidence_bundle.json").read_text(encoding="utf-8"))
    assert bundle["title"] == "CLI Bundle"
    assert bundle["advisor"]["candidate_count"] == 1
    assert bundle["artifact_paths"]["advisor_summary_json"].endswith(
        "advisor_report\\advisor_summary.json"
    ) or bundle["artifact_paths"]["advisor_summary_json"].endswith(
        "advisor_report/advisor_summary.json"
    )
    assert (out_dir / "evidence_bundle.md").exists()


def test_advisor_import_check_cli_writes_design_partner_bundle(tmp_path: Path) -> None:
    source_dir = tmp_path / "partner_source"
    source_dir.mkdir()
    (source_dir / "agent_trace.jsonl").write_text(
        json.dumps(
            {
                "workflow_id": "wf-import",
                "session_id": "sess-import",
                "span_kind": "llm",
                "workflow_family": "coding-agent",
                "engine": "vllm",
                "model": "unit-coder",
                "gpu_pool": "pool-a",
                "start_time": "2026-06-17T00:00:00Z",
                "end_time": "2026-06-17T00:00:04Z",
                "prompt_tokens": 1024,
                "output_tokens": 128,
                "prefix_hash": "import-prefix",
            }
        ),
        encoding="utf-8",
    )
    (source_dir / "serving_requests.jsonl").write_text(
        json.dumps(
            {
                "request_id": "req-import",
                "engine": "vllm",
                "model_id": "unit-coder",
                "gpu_pool": "pool-a",
                "workload_label": "coding-agent",
                "start_time": "2026-06-17T00:00:00Z",
                "end_time": "2026-06-17T00:00:04Z",
                "ttft_ms": 80,
                "tpot_ms": 20,
                "output_tokens": 128,
                "prefix_cache_hit": True,
            }
        ),
        encoding="utf-8",
    )
    (source_dir / "cache_events.jsonl").write_text(
        json.dumps(
            {
                "timestamp": "2026-06-17T00:00:01Z",
                "event_type": "ArtifactMatched",
                "session_id": "sess-import",
                "workflow_id": "coding-agent",
                "request_id": "req-import",
                "worker_id": "worker-a",
                "gpu_pool": "pool-a",
                "engine": "vllm",
                "model_id": "unit-coder",
                "artifact_type": "kv_prefix",
                "artifact_id": "artifact-import",
                "prefix_hash": "import-prefix",
                "residency": "gpu_hbm",
                "hit": True,
            }
        ),
        encoding="utf-8",
    )
    (source_dir / "dcgm_telemetry.csv").write_text(
        "\n".join(
            [
                "timestamp,gpu_pool,DCGM_FI_DEV_GPU_TEMP,DCGM_FI_DEV_POWER_USAGE,DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION",
                "2026-06-17T00:00:00Z,pool-a,55,100,100000",
                "2026-06-17T00:00:02Z,pool-a,61,130,150000",
                "2026-06-17T00:00:04Z,pool-a,59,110,180000",
            ]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "import_bundle"

    result = CliRunner().invoke(
        app,
        [
            "advisor",
            "import-check",
            "--source",
            str(source_dir),
            "--out",
            str(out_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Locality Design-Partner Import" in result.output
    assert "Check" in result.output
    assert "Agent trace rows" in result.output
    assert "Cache event rows" in result.output
    assert "Serving context rows" in result.output
    assert "Telemetry artifact rows" in result.output
    assert "Telemetry evidence" in result.output
    assert "Import Readiness Checks" in result.output
    assert "agent_trace_rows_present" in result.output
    assert "serving_context_rows_present" in result.output
    assert "gpu_telemetry_evidence_present" in result.output
    bundle = json.loads((out_dir / "evidence_bundle.json").read_text(encoding="utf-8"))
    assert bundle["title"] == "Locality Design-Partner Import Evidence"
    assert bundle["advisor"]["source_type_counts"]["agent_trace"] == 1
    assert bundle["advisor"]["source_type_counts"]["cache_events"] == 1
    assert bundle["advisor"]["source_type_counts"]["serving_request_trace"] == 1
    assert bundle["advisor"]["source_type_counts"]["telemetry_artifact"] == 1
    import_diagnostic = bundle["advisor"]["agent_trace_import_diagnostics"][0]
    assert import_diagnostic["parsed_span_count"] == 1
    assert "workflow_id" in import_diagnostic["recognized_fields"]
    assert "Agent Trace Import Diagnostics" in (out_dir / "evidence_bundle.md").read_text(
        encoding="utf-8"
    )
    cache_diagnostic = bundle["advisor"]["cache_event_import_diagnostics"][0]
    assert cache_diagnostic["parsed_event_count"] == 1
    assert "artifact_id" in cache_diagnostic["recognized_fields"]
    assert "Cache Event Import Diagnostics" in (out_dir / "evidence_bundle.md").read_text(
        encoding="utf-8"
    )
    validation_statuses = {check["name"]: check["status"] for check in bundle["validation_checks"]}
    assert validation_statuses["agent_trace_rows_present"] == "pass"
    assert validation_statuses["agent_trace_import_diagnostics_present"] == "pass"
    assert validation_statuses["serving_context_rows_present"] == "pass"
    assert validation_statuses["agent_serving_join_present"] == "pass"
    assert validation_statuses["serving_time_overlap_present"] == "pass"
    assert validation_statuses["serving_cache_evidence_present"] == "pass"
    assert validation_statuses["cache_events_present"] == "pass"
    assert validation_statuses["cache_event_import_diagnostics_present"] == "pass"
    assert validation_statuses["gpu_telemetry_evidence_present"] == "pass"
    assert validation_statuses["agent_gpu_telemetry_window_present"] == "pass"
    assert (out_dir / "advisor_report" / "advisor_summary.md").exists()
    assert (out_dir / "advisor_report" / "suitability_matrix.csv").exists()


def test_advisor_import_check_recognizes_native_request_dump_files(
    tmp_path: Path,
) -> None:
    source_dir = tmp_path / "partner_source"
    source_dir.mkdir()
    (source_dir / "agent_trace.jsonl").write_text(
        json.dumps(
            {
                "workflow_id": "wf-native",
                "session_id": "sess-native",
                "span_kind": "llm",
                "workflow_family": "research-agent",
                "engine": "sglang",
                "model": "unit-sglang",
                "gpu_pool": "sg-worker-0",
                "start_time": "2026-06-17T00:00:00Z",
                "end_time": "2026-06-17T00:00:04Z",
                "prompt_tokens": 512,
                "output_tokens": 96,
                "prefix_hash": "native-prefix",
            }
        ),
        encoding="utf-8",
    )
    (source_dir / "sglang_request_dump.json").write_text(
        json.dumps(
            {
                "records": [
                    {
                        "id": "native-req",
                        "server": "sglang",
                        "model_id": "unit-sglang",
                        "instance_id": "sg-worker-0",
                        "started_at": "2026-06-17T00:00:00Z",
                        "completed_at": "2026-06-17T00:00:04Z",
                        "time_to_first_token_ms": 90,
                        "time_per_output_token_ms": 18,
                        "input_tokens": 512,
                        "num_generated_tokens": 96,
                        "cache_hit": True,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "import_bundle"

    result = CliRunner().invoke(
        app,
        [
            "advisor",
            "import-check",
            "--source",
            str(source_dir),
            "--out",
            str(out_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Serving context rows" in result.output
    bundle = json.loads((out_dir / "evidence_bundle.json").read_text(encoding="utf-8"))
    assert bundle["advisor"]["source_type_counts"]["agent_trace"] == 1
    assert bundle["advisor"]["source_type_counts"]["serving_request_trace"] == 1
    validation_statuses = {check["name"]: check["status"] for check in bundle["validation_checks"]}
    assert validation_statuses["serving_context_rows_present"] == "pass"
    assert validation_statuses["agent_serving_join_present"] == "pass"
    assert validation_statuses["serving_cache_evidence_present"] == "pass"


def test_advisor_import_check_strict_readiness_allows_missing_cache_events(
    tmp_path: Path,
) -> None:
    source_dir = tmp_path / "partner_source"
    source_dir.mkdir()
    (source_dir / "agent_trace.jsonl").write_text(
        json.dumps(
            {
                "workflow_id": "wf-import",
                "session_id": "sess-import",
                "span_kind": "llm",
                "workflow_family": "coding-agent",
                "engine": "vllm",
                "model": "unit-coder",
                "gpu_pool": "pool-a",
                "start_time": "2026-06-17T00:00:00Z",
                "end_time": "2026-06-17T00:00:04Z",
                "prompt_tokens": 1024,
                "output_tokens": 128,
                "prefix_hash": "import-prefix",
            }
        ),
        encoding="utf-8",
    )
    (source_dir / "serving_requests.jsonl").write_text(
        json.dumps(
            {
                "request_id": "req-import",
                "engine": "vllm",
                "model_id": "unit-coder",
                "gpu_pool": "pool-a",
                "workload_label": "coding-agent",
                "start_time": "2026-06-17T00:00:00Z",
                "end_time": "2026-06-17T00:00:04Z",
                "ttft_ms": 80,
                "tpot_ms": 20,
                "output_tokens": 128,
                "prefix_cache_hit": True,
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "import_bundle"

    result = CliRunner().invoke(
        app,
        [
            "advisor",
            "import-check",
            "--source",
            str(source_dir),
            "--out",
            str(out_dir),
            "--strict-readiness",
        ],
    )

    assert result.exit_code == 0, result.output
    bundle = json.loads((out_dir / "evidence_bundle.json").read_text(encoding="utf-8"))
    validation_statuses = {check["name"]: check["status"] for check in bundle["validation_checks"]}
    assert validation_statuses["cache_events_present"] == "warn"
    assert validation_statuses["cache_event_import_diagnostics_present"] == "warn"


def test_advisor_import_check_strict_readiness_fails_incomplete_packet(
    tmp_path: Path,
) -> None:
    source_dir = tmp_path / "partner_source"
    source_dir.mkdir()
    (source_dir / "agent_trace.jsonl").write_text(
        json.dumps(
            {
                "workflow_id": "wf-incomplete",
                "session_id": "sess-incomplete",
                "span_kind": "llm",
                "workflow_family": "coding-agent",
                "engine": "vllm",
                "model": "unit-coder",
                "gpu_pool": "pool-a",
                "start_time": "2026-06-17T00:00:00Z",
                "end_time": "2026-06-17T00:00:04Z",
                "prompt_tokens": 512,
                "output_tokens": 64,
                "prefix_hash": "incomplete-prefix",
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "import_bundle"

    result = CliRunner().invoke(
        app,
        [
            "advisor",
            "import-check",
            "--source",
            str(source_dir),
            "--out",
            str(out_dir),
            "--strict-readiness",
        ],
    )

    assert result.exit_code == 2, result.output
    assert "Strict import readiness failed" in result.output
    assert "serving_context_rows_present" in result.output
    bundle = json.loads((out_dir / "evidence_bundle.json").read_text(encoding="utf-8"))
    validation_statuses = {check["name"]: check["status"] for check in bundle["validation_checks"]}
    assert validation_statuses["agent_trace_rows_present"] == "pass"
    assert validation_statuses["agent_trace_import_diagnostics_present"] == "pass"
    assert validation_statuses["serving_context_rows_present"] == "warn"
    assert validation_statuses["agent_serving_join_present"] == "warn"


def test_advisor_local_bundle_collects_analyzes_and_bundles_mock_telemetry(
    tmp_path: Path,
) -> None:
    source = _write_json(
        tmp_path / "matrix_summary.json",
        _matrix_payload(
            [
                _matrix_row(
                    policy_name="fifo",
                    goodput=1.0,
                    p95_ms=1000.0,
                    debt=20.0,
                    joules=2.0,
                )
            ]
        ),
    )
    out_dir = tmp_path / "local_bundle"

    bundle = run_advisor_local_bundle(
        AdvisorLocalBundleConfig(
            sources=[source],
            out_dir=out_dir,
            provider="mock",
            duration_sec=0.0,
            interval_sec=0.01,
            current_policy="fifo",
            slo_ms=1500.0,
            risk_mode="production-safe",
        )
    )

    assert bundle["local_context"]["provider_used"] == "mock"
    assert bundle["local_context"]["gpu_sample_count"] >= 1
    assert bundle["advisor"]["candidate_count"] == 1
    assert (out_dir / "local_telemetry.sqlite").exists()
    assert (out_dir / "local_analysis" / "summary.json").exists()
    assert (out_dir / "advisor_report" / "advisor_summary.json").exists()
    markdown = (out_dir / "evidence_bundle.md").read_text(encoding="utf-8")
    assert "## Local Telemetry Context" in markdown


def test_advisor_local_bundle_cli_writes_local_evidence(tmp_path: Path) -> None:
    out_dir = tmp_path / "local_cli_bundle"

    result = CliRunner().invoke(
        app,
        [
            "advisor",
            "local-bundle",
            "--provider",
            "mock",
            "--duration-sec",
            "0",
            "--interval-sec",
            "0.01",
            "--out",
            str(out_dir),
            "--title",
            "Local CLI Bundle",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Locality Local Evidence Bundle" in result.output
    bundle = json.loads((out_dir / "evidence_bundle.json").read_text(encoding="utf-8"))
    assert bundle["title"] == "Local CLI Bundle"
    assert bundle["local_context"]["provider_used"] == "mock"
    assert bundle["advisor"]["candidate_count"] == 1
    assert (out_dir / "local_analysis" / "summary.md").exists()


def test_advisor_matrix_bundle_runs_matrix_and_bundles_evidence(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "matrix_bundle"

    bundle = run_advisor_matrix_bundle(
        AdvisorMatrixBundleConfig(
            matrix=_tiny_llm_matrix_config(tmp_path),
            out_dir=out_dir,
            title="Matrix Unit Bundle",
            current_policy="fifo",
            slo_ms=4000.0,
            risk_mode="production-safe",
        )
    )

    assert bundle["title"] == "Matrix Unit Bundle"
    assert bundle["matrix_context"]["scenario_count"] == 1
    assert bundle["matrix_context"]["run_count"] == 2
    assert bundle["advisor"]["candidate_count"] == 2
    assert (out_dir / "matrix_report" / "matrix_summary.json").exists()
    assert (out_dir / "advisor_report" / "advisor_summary.json").exists()
    markdown = (out_dir / "evidence_bundle.md").read_text(encoding="utf-8")
    assert "## Matrix Run Context" in markdown


def test_advisor_matrix_bundle_cli_runs_tiny_config(tmp_path: Path) -> None:
    matrix_config = _tiny_llm_matrix_config(tmp_path)
    config_path = tmp_path / "matrix.yaml"
    config_path.write_text(
        "\n".join(
            [
                "experiment_name: advisor_matrix_bundle_cli",
                "scenario_mode: full_product",
                "policies:",
                "  - fifo",
                "  - thermal-credit",
                "seeds: [1]",
                "arrival_rates_rps: [1.0]",
                "slo_ms_values: [4000.0]",
                "safe_temp_limits_c: [64.0]",
                "decode_chunk_tokens_values: [4]",
                "max_decode_batch_size_values: [1]",
                "thermal_credit_max_delay_ms_values: [100]",
                "token_mixes:",
                "  - name: tiny",
                "    prompt_tokens_min: 32",
                "    prompt_tokens_max: 48",
                "    output_tokens_min: 8",
                "    output_tokens_max: 12",
                "base:",
                "  experiment_name: advisor_matrix_bundle_cli_base",
                f"  output_db: {matrix_config.base.output_db.as_posix()}",
                f"  out_dir: {matrix_config.base.out_dir.as_posix()}",
                "  random_seed: 1",
                "  policies:",
                "    - fifo",
                "    - thermal-credit",
                "  request:",
                "    arrival_rate_rps: 1.0",
                "    duration_sec: 2.0",
                "    max_requests: 3",
                "    prompt_tokens_min: 32",
                "    prompt_tokens_max: 48",
                "    output_tokens_min: 8",
                "    output_tokens_max: 12",
                "    slo_ms: 4000.0",
                "    drain_timeout_sec: 4.0",
                "  thermal:",
                "    initial_temp_c: 50.0",
                "    safe_temp_limit_c: 64.0",
                "    debt_threshold_c: 62.0",
                "    throttle_temp_c: 76.0",
                "    prefill_tokens_per_sec: 500.0",
                "    decode_tokens_per_sec: 120.0",
                "    decode_chunk_tokens: 4",
                "    sample_interval_sec: 0.5",
                "  scheduler:",
                "    reactive_delay_ms: 100",
                "    temp_aware_delay_ms: 100",
                "    thermal_credit_min_delay_ms: 50",
                "    thermal_credit_max_delay_ms: 100",
                "    thermal_credit_prefill_cost_c: 1.0",
                "    thermal_credit_decode_cost_c: 0.1",
                "    prediction_horizon_sec: 2.0",
                "    uncertainty_margin_c: 0.0",
            ]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "matrix_cli_bundle"

    result = CliRunner().invoke(
        app,
        [
            "advisor",
            "matrix-bundle",
            "--config",
            str(config_path),
            "--out",
            str(out_dir),
            "--title",
            "Matrix CLI Bundle",
            "--current-policy",
            "fifo",
            "--slo-ms",
            "4000",
            "--risk-mode",
            "production-safe",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Locality Matrix Evidence Bundle" in result.output
    bundle = json.loads((out_dir / "evidence_bundle.json").read_text(encoding="utf-8"))
    assert bundle["title"] == "Matrix CLI Bundle"
    assert bundle["matrix_context"]["run_count"] == 2
    assert bundle["advisor"]["candidate_count"] == 2
    assert (out_dir / "matrix_report" / "matrix_summary.md").exists()


def test_advisor_claim_report_synthesizes_supported_and_guardrail_claims(
    tmp_path: Path,
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    _write_json(
        bundle_dir / "evidence_bundle.json",
        _bundle_payload(title="unit-evidence", matrix_verdict="not-supported"),
    )
    out_dir = tmp_path / "claims"

    report = run_advisor_claim_report(
        AdvisorClaimReportConfig(bundles=[bundle_dir], out_dir=out_dir)
    )

    claims = {claim["claim"]: claim for claim in report["claims"]}
    assert (
        claims["Evidence bundles are structurally complete and reproducible."]["status"]
        == "supported"
    )
    assert (
        claims["A recommended configuration improves over the declared current policy."]["status"]
        == "supported"
    )
    assert (
        claims["The evidence proves a broad breakthrough-level throughput result."]["status"]
        == "not_supported"
    )
    assert (out_dir / "claim_report.json").exists()
    markdown = (out_dir / "claim_report.md").read_text(encoding="utf-8")
    assert "## Claim Summary" in markdown
    assert "not_supported" in markdown


def test_advisor_claim_report_supports_replicated_matrix_claim(
    tmp_path: Path,
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    matrix_summary = _write_json(
        bundle_dir / "matrix_summary.json",
        _matrix_overall_payload(
            verdict="supports",
            scenario_count=30,
            support_count=28,
            support_rate=0.933,
            support_rate_ci95_low=0.787,
        ),
    )
    bundle = _bundle_payload(title="matrix-supported", matrix_verdict="supports")
    bundle["matrix_context"]["matrix_summary"] = str(matrix_summary)
    _write_json(bundle_dir / "evidence_bundle.json", bundle)
    out_dir = tmp_path / "claims"

    report = run_advisor_claim_report(
        AdvisorClaimReportConfig(bundles=[bundle_dir], out_dir=out_dir)
    )

    claims = {claim["claim"]: claim for claim in report["claims"]}
    claim = claims[
        "Replicated matrix evidence supports a phase-aware thermal scheduling advantage."
    ]
    assert claim["status"] == "supported"
    assert "28/30 scenarios supported" in claim["evidence"]
    assert "95% CI lower 0.787" in claim["evidence"]


def test_advisor_claim_report_rejects_weak_matrix_claim(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    matrix_summary = _write_json(
        bundle_dir / "matrix_summary.json",
        _matrix_overall_payload(
            verdict="not-supported",
            scenario_count=12,
            support_count=2,
            support_rate=0.167,
            support_rate_ci95_low=0.047,
        ),
    )
    bundle = _bundle_payload(title="matrix-weak", matrix_verdict="not-supported")
    bundle["matrix_context"]["matrix_summary"] = str(matrix_summary)
    _write_json(bundle_dir / "evidence_bundle.json", bundle)
    out_dir = tmp_path / "claims"

    report = run_advisor_claim_report(
        AdvisorClaimReportConfig(bundles=[bundle_dir], out_dir=out_dir)
    )

    claims = {claim["claim"]: claim for claim in report["claims"]}
    claim = claims[
        "Replicated matrix evidence supports a phase-aware thermal scheduling advantage."
    ]
    assert claim["status"] == "not_supported"
    assert "12 scenario(s)" in claim["evidence"]


def test_advisor_claim_report_surfaces_external_serving_evidence(
    tmp_path: Path,
) -> None:
    bundle_dir = tmp_path / "external-bundle"
    bundle_dir.mkdir()
    _write_json(bundle_dir / "evidence_bundle.json", _external_serving_bundle_payload())
    out_dir = tmp_path / "claims"

    report = run_advisor_claim_report(
        AdvisorClaimReportConfig(bundles=[bundle_dir], out_dir=out_dir)
    )

    claims = {claim["claim"]: claim for claim in report["claims"]}
    claim = claims["The evidence includes controlled external-serving prefill/decode runs."]
    assert claim["status"] == "supported"
    assert "2 candidate run(s)" in claim["evidence"]


def test_advisor_claim_report_accepts_robustness_report(
    tmp_path: Path,
) -> None:
    bundle_dir = tmp_path / "external-bundle"
    bundle_dir.mkdir()
    _write_json(bundle_dir / "evidence_bundle.json", _external_serving_bundle_payload())
    robustness_dir = tmp_path / "robustness"
    robustness_dir.mkdir()
    _write_json(
        robustness_dir / "comparison_robustness.json",
        {
            "comparison_count": 3,
            "summary": [
                {
                    "label": "decodewindow_mpc_recent",
                    "report_count": 2,
                    "paired_n": 2,
                    "llm_requests_per_sec_delta_pct_weighted_mean": 1.25,
                    "llm_requests_per_sec_report_count": 2,
                    "llm_throughput_positive_report_count": 2,
                    "llm_throughput_positive_report_rate": 1.0,
                    "llm_request_p95_latency_delta_pct_weighted_mean": 8.0,
                    "thermal_debt_delta_c_s_weighted_mean": -12.5,
                    "debt_clean_report_count": 2,
                    "debt_clean_report_rate": 1.0,
                    "max_temp_delta_c_mean": -3.0,
                    "max_temp_clean_report_count": 2,
                    "max_temp_clean_report_rate": 1.0,
                    "joules_per_llm_request_delta_pct_weighted_mean": -1.5,
                }
            ],
        },
    )
    out_dir = tmp_path / "claims"

    report = run_advisor_claim_report(
        AdvisorClaimReportConfig(
            bundles=[bundle_dir],
            robustness_reports=[robustness_dir],
            out_dir=out_dir,
        )
    )

    assert report["robustness_report_count"] == 1
    claims = {claim["claim"]: claim for claim in report["claims"]}
    claim = claims[
        "Repeated external-serving comparisons show a request-level thermal-scheduling signal."
    ]
    assert claim["status"] == "supported"
    assert "decodewindow_mpc_recent" in claim["evidence"]
    markdown = (out_dir / "claim_report.md").read_text(encoding="utf-8")
    assert "## Robustness Reports" in markdown
    assert "decodewindow_mpc_recent" in markdown


def test_advisor_claim_report_downgrades_inconsistent_robustness(
    tmp_path: Path,
) -> None:
    bundle_dir = tmp_path / "external-bundle"
    bundle_dir.mkdir()
    _write_json(bundle_dir / "evidence_bundle.json", _external_serving_bundle_payload())
    robustness_dir = tmp_path / "robustness"
    robustness_dir.mkdir()
    _write_json(
        robustness_dir / "comparison_robustness.json",
        {
            "comparison_count": 3,
            "summary": [
                {
                    "label": "chunked_decodewindow_mpc_latency_guard",
                    "report_count": 3,
                    "paired_n": 3,
                    "llm_requests_per_sec_delta_pct_weighted_mean": 0.054,
                    "llm_requests_per_sec_report_count": 3,
                    "llm_throughput_positive_report_count": 1,
                    "llm_throughput_positive_report_rate": 1 / 3,
                    "llm_request_p95_latency_delta_pct_weighted_mean": 1.23,
                    "thermal_debt_delta_c_s_weighted_mean": -0.904,
                    "debt_clean_report_count": 3,
                    "debt_clean_report_rate": 1.0,
                    "max_temp_delta_c_mean": -0.667,
                    "max_temp_clean_report_count": 3,
                    "max_temp_clean_report_rate": 1.0,
                    "joules_per_llm_request_delta_pct_weighted_mean": 0.49,
                }
            ],
        },
    )

    report = run_advisor_claim_report(
        AdvisorClaimReportConfig(
            bundles=[bundle_dir],
            robustness_reports=[robustness_dir],
            out_dir=tmp_path / "claims",
        )
    )

    claims = {claim["claim"]: claim for claim in report["claims"]}
    claim = claims[
        "Repeated external-serving comparisons show a request-level thermal-scheduling signal."
    ]
    assert claim["status"] == "partial"
    assert "1/3" in claim["evidence"]
    assert "sign-consistency" in claim["rationale"]


def test_advisor_serving_study_builds_verified_packet(tmp_path: Path) -> None:
    report_a = tmp_path / "comparison-a"
    report_b = tmp_path / "comparison-b"
    report_a.mkdir()
    report_b.mkdir()
    _write_json(report_a / "comparison.json", _serving_comparison_payload())
    _write_json(
        report_b / "comparison.json",
        _serving_comparison_payload(
            request_delta_pct=5.0,
            p95_latency_delta_pct=2.0,
            debt_delta_c_s=-20.0,
            max_temp_delta_c=-4.0,
            joules_request_delta_pct=-4.0,
        ),
    )
    out_dir = tmp_path / "serving-study"

    study = run_advisor_serving_study(
        AdvisorServingStudyConfig(
            comparisons=[report_a, report_b],
            out_dir=out_dir,
            title="Unit Serving Study",
            current_policy="fifo",
            slo_ms=1500.0,
        )
    )

    assert study["title"] == "Unit Serving Study"
    assert study["comparison_count"] == 2
    assert study["serving_candidate_count"] == 4
    assert study["top_robustness_policy"] == "decodewindow_mpc_recent"
    assert study["verification_overall_status"] in {"pass", "warn"}
    assert (out_dir / "comparison_robustness" / "comparison_robustness.json").exists()
    assert (out_dir / "serving_bundle" / "evidence_bundle.json").exists()
    assert (out_dir / "claim_report" / "claim_report.json").exists()
    assert (out_dir / "dossier" / "dossier_summary.json").exists()
    assert (out_dir / "dossier_verification" / "verification_summary.json").exists()
    assert (out_dir / "serving_study_summary.md").exists()
    claim_report = json.loads(
        (out_dir / "claim_report" / "claim_report.json").read_text(encoding="utf-8")
    )
    claims = {claim["claim"]: claim for claim in claim_report["claims"]}
    assert (
        claims[
            "Repeated external-serving comparisons show a request-level thermal-scheduling signal."
        ]["status"]
        == "supported"
    )


def test_advisor_serving_study_prefers_supported_signal_over_most_repeated() -> None:
    selected = _select_supported_serving_robustness(
        [
            {
                "label": "chunked_decodewindow_mpc_recent",
                "report_count": 5,
                "paired_n": 5,
                "llm_requests_per_sec_delta_pct_weighted_mean": -16.9,
                "llm_requests_per_sec_report_count": 5,
                "llm_throughput_positive_report_count": 2,
                "llm_request_p95_latency_delta_pct_weighted_mean": 16.9,
                "thermal_debt_delta_c_s_weighted_mean": -1.58,
                "debt_clean_report_count": 5,
                "max_temp_delta_c_mean": 0.2,
                "max_temp_clean_report_count": 2,
                "joules_per_llm_request_delta_pct_weighted_mean": 9.1,
            },
            {
                "label": "chunked_decodewindow_mpc_latency_guard",
                "report_count": 3,
                "paired_n": 3,
                "llm_requests_per_sec_delta_pct_weighted_mean": 0.054,
                "llm_requests_per_sec_report_count": 3,
                "llm_throughput_positive_report_count": 2,
                "llm_throughput_positive_report_rate": 2 / 3,
                "llm_request_p95_latency_delta_pct_weighted_mean": 1.23,
                "thermal_debt_delta_c_s_weighted_mean": -0.904,
                "debt_clean_report_count": 3,
                "max_temp_delta_c_mean": -0.667,
                "max_temp_clean_report_count": 3,
                "joules_per_llm_request_delta_pct_weighted_mean": 0.49,
            },
        ]
    )

    assert selected is not None
    assert selected["label"] == "chunked_decodewindow_mpc_latency_guard"


def test_advisor_serving_study_rejects_nonmajority_throughput_signal() -> None:
    rows = [
        {
            "label": "chunked_decodewindow_mpc_latency_guard",
            "report_count": 3,
            "paired_n": 3,
            "llm_requests_per_sec_delta_pct_weighted_mean": 0.054,
            "llm_requests_per_sec_report_count": 3,
            "llm_throughput_positive_report_count": 1,
            "llm_throughput_positive_report_rate": 1 / 3,
            "llm_request_p95_latency_delta_pct_weighted_mean": 1.23,
            "thermal_debt_delta_c_s_weighted_mean": -0.904,
            "debt_clean_report_count": 3,
            "max_temp_delta_c_mean": -0.667,
            "max_temp_clean_report_count": 3,
            "joules_per_llm_request_delta_pct_weighted_mean": 0.49,
        }
    ]

    assert _select_supported_serving_robustness(rows) is None
    available = _select_available_serving_robustness(rows)
    assert available is not None
    assert available["label"] == "chunked_decodewindow_mpc_latency_guard"


def test_advisor_serving_study_cli_writes_packet(tmp_path: Path) -> None:
    report_a = tmp_path / "comparison-a"
    report_b = tmp_path / "comparison-b"
    report_a.mkdir()
    report_b.mkdir()
    _write_json(report_a / "comparison.json", _serving_comparison_payload())
    _write_json(
        report_b / "comparison.json",
        _serving_comparison_payload(request_delta_pct=4.0, debt_delta_c_s=-15.0),
    )
    out_dir = tmp_path / "serving-study-cli"

    result = CliRunner().invoke(
        app,
        [
            "advisor",
            "serving-study",
            "--comparison",
            str(report_a),
            "--comparison",
            str(report_b),
            "--out",
            str(out_dir),
            "--title",
            "CLI Serving Study",
            "--current-policy",
            "fifo",
            "--slo-ms",
            "1500",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Locality Serving Study" in result.output
    summary = json.loads((out_dir / "serving_study_summary.json").read_text(encoding="utf-8"))
    assert summary["title"] == "CLI Serving Study"
    assert summary["comparison_count"] == 2
    assert (out_dir / "dossier_verification" / "verification_summary.json").exists()


def test_advisor_study_brief_writes_operator_summary(tmp_path: Path) -> None:
    report_a = tmp_path / "comparison-a"
    report_b = tmp_path / "comparison-b"
    report_a.mkdir()
    report_b.mkdir()
    _write_json(
        report_a / "comparison.json",
        _serving_comparison_payload(p95_latency_delta_pct=5.0),
    )
    _write_json(
        report_b / "comparison.json",
        _serving_comparison_payload(
            request_delta_pct=4.0,
            p95_latency_delta_pct=8.0,
            debt_delta_c_s=-15.0,
        ),
    )
    study_dir = tmp_path / "serving-study"
    run_advisor_serving_study(
        AdvisorServingStudyConfig(
            comparisons=[report_a, report_b],
            out_dir=study_dir,
            title="Brief Source Study",
            current_policy="fifo",
            slo_ms=1500.0,
        )
    )
    out_dir = tmp_path / "brief"

    brief = run_advisor_study_brief(
        AdvisorStudyBriefConfig(
            study=study_dir,
            out_dir=out_dir,
            title="Unit Study Brief",
        )
    )

    assert brief["title"] == "Unit Study Brief"
    assert "improved request throughput" in brief["headline"]
    assert "reduced thermal debt" in brief["headline"]
    assert brief["key_result"]["policy"] == "decodewindow_mpc_recent"
    assert any("p95 request latency" in item for item in brief["limitations"])
    assert any("stable44-chunked-matrix" in item for item in brief["recommended_next_actions"])
    assert (out_dir / "study_brief.json").exists()
    markdown = (out_dir / "study_brief.md").read_text(encoding="utf-8")
    assert "## Decision" in markdown
    assert "## Next Actions" in markdown


def test_advisor_study_brief_headline_reports_negative_throughput(
    tmp_path: Path,
) -> None:
    report_a = tmp_path / "comparison-a"
    report_b = tmp_path / "comparison-b"
    report_a.mkdir()
    report_b.mkdir()
    _write_json(
        report_a / "comparison.json",
        _serving_comparison_payload(
            request_delta_pct=-2.0,
            p95_latency_delta_pct=6.0,
            debt_delta_c_s=-10.0,
        ),
    )
    _write_json(
        report_b / "comparison.json",
        _serving_comparison_payload(
            request_delta_pct=-4.0,
            p95_latency_delta_pct=8.0,
            debt_delta_c_s=-12.0,
        ),
    )
    study_dir = tmp_path / "serving-study"
    run_advisor_serving_study(
        AdvisorServingStudyConfig(
            comparisons=[report_a, report_b],
            out_dir=study_dir,
            title="Negative Throughput Brief Source",
            current_policy="fifo",
            slo_ms=1500.0,
        )
    )

    brief = run_advisor_study_brief(
        AdvisorStudyBriefConfig(
            study=study_dir,
            out_dir=tmp_path / "brief",
            title="Negative Throughput Brief",
        )
    )

    assert "reduced request throughput" in brief["headline"]
    assert "reduced thermal debt" in brief["headline"]
    assert "preserved or improved request throughput" not in brief["headline"]


def test_advisor_study_brief_replicate_command_preserves_guard_flags(
    tmp_path: Path,
) -> None:
    labels = [
        "chunked_decodewindow_mpc_latency_guard",
        "chunked_decodewindow_mpc_balanced_guard",
        "chunked_decodewindow_mpc_soft_guard",
    ]
    comparisons: list[Path] = []
    for index, label in enumerate(labels):
        report_dir = tmp_path / f"comparison-{index}"
        report_dir.mkdir()
        _write_json(
            report_dir / "comparison.json",
            _serving_comparison_payload(candidate_label=label),
        )
        comparisons.append(report_dir)
    study_dir = tmp_path / "serving-study"
    run_advisor_serving_study(
        AdvisorServingStudyConfig(
            comparisons=comparisons,
            out_dir=study_dir,
            title="Guard Flag Brief Source",
            current_policy="fifo",
            slo_ms=1500.0,
        )
    )

    brief = run_advisor_study_brief(
        AdvisorStudyBriefConfig(
            study=study_dir,
            out_dir=tmp_path / "brief",
            title="Guard Flag Brief",
        )
    )

    replicate_action = brief["recommended_next_actions"][0]
    assert "--include-latency-guard" in replicate_action
    assert "--include-balanced-guard" in replicate_action
    assert "--include-soft-guard" in replicate_action


def test_advisor_brief_cli_writes_summary(tmp_path: Path) -> None:
    report_a = tmp_path / "comparison-a"
    report_b = tmp_path / "comparison-b"
    report_a.mkdir()
    report_b.mkdir()
    _write_json(report_a / "comparison.json", _serving_comparison_payload())
    _write_json(
        report_b / "comparison.json",
        _serving_comparison_payload(request_delta_pct=3.0, debt_delta_c_s=-12.0),
    )
    study_dir = tmp_path / "serving-study"
    run_advisor_serving_study(
        AdvisorServingStudyConfig(
            comparisons=[report_a, report_b],
            out_dir=study_dir,
            title="CLI Brief Source",
            current_policy="fifo",
            slo_ms=1500.0,
        )
    )
    out_dir = tmp_path / "brief-cli"

    result = CliRunner().invoke(
        app,
        [
            "advisor",
            "brief",
            "--study",
            str(study_dir),
            "--out",
            str(out_dir),
            "--title",
            "CLI Study Brief",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Locality Study Brief" in result.output
    brief = json.loads((out_dir / "study_brief.json").read_text(encoding="utf-8"))
    assert brief["title"] == "CLI Study Brief"
    assert brief["evidence_status"]["comparison_count"] == 2


def test_advisor_claim_report_cli_accepts_repeated_bundles(tmp_path: Path) -> None:
    bundle_a = tmp_path / "bundle-a"
    bundle_b = tmp_path / "bundle-b"
    bundle_a.mkdir()
    bundle_b.mkdir()
    _write_json(
        bundle_a / "evidence_bundle.json",
        _bundle_payload(title="positive", score_delta=5.0, telemetry=True),
    )
    _write_json(
        bundle_b / "evidence_bundle.json",
        _bundle_payload(
            title="weak",
            score_delta=0.0,
            confidence=0.5,
            telemetry=False,
        ),
    )
    out_dir = tmp_path / "claim-cli"

    result = CliRunner().invoke(
        app,
        [
            "advisor",
            "claim-report",
            "--bundle",
            str(bundle_a),
            "--bundle",
            str(bundle_b / "evidence_bundle.json"),
            "--out",
            str(out_dir),
            "--title",
            "CLI Claim Report",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Locality Claim Report" in result.output
    report = json.loads((out_dir / "claim_report.json").read_text(encoding="utf-8"))
    assert report["title"] == "CLI Claim Report"
    assert report["bundle_count"] == 2
    assert (out_dir / "claim_report.md").exists()


def test_advisor_dossier_writes_shareable_study_packet(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    matrix_summary = _write_json(
        bundle_dir / "matrix_summary.json",
        _matrix_overall_payload(
            verdict="supports",
            scenario_count=30,
            support_count=28,
            support_rate=0.933,
            support_rate_ci95_low=0.787,
        ),
    )
    bundle = _bundle_payload(title="dossier-bundle", matrix_verdict="supports")
    bundle["matrix_context"]["matrix_summary"] = str(matrix_summary)
    _write_json(bundle_dir / "evidence_bundle.json", bundle)
    claim_dir = tmp_path / "claims"
    run_advisor_claim_report(AdvisorClaimReportConfig(bundles=[bundle_dir], out_dir=claim_dir))
    out_dir = tmp_path / "dossier"

    dossier = run_advisor_dossier(
        AdvisorDossierConfig(
            claim_report=claim_dir,
            bundles=[bundle_dir],
            out_dir=out_dir,
            title="Unit Dossier",
        )
    )

    assert dossier["title"] == "Unit Dossier"
    assert dossier["dossier_verdict"] == "bounded-evidence-ready"
    assert dossier["matrix_evidence"][0]["support_count"] == 28
    assert dossier["local_telemetry"][0]["gpu_names"] == ["Unit GPU"]
    assert dossier["recommendation_highlights"]
    assert dossier["reproduction_commands"]
    assert (out_dir / "dossier_summary.json").exists()
    markdown = (out_dir / "dossier.md").read_text(encoding="utf-8")
    assert "## Bottom Line" in markdown
    assert "Replicated matrix evidence supports" in markdown


def test_advisor_dossier_cli_infers_bundles_from_claim_report(
    tmp_path: Path,
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    matrix_summary = _write_json(
        bundle_dir / "matrix_summary.json",
        _matrix_overall_payload(
            verdict="supports",
            scenario_count=30,
            support_count=28,
            support_rate=0.933,
            support_rate_ci95_low=0.787,
        ),
    )
    bundle = _bundle_payload(title="dossier-cli-bundle", matrix_verdict="supports")
    bundle["matrix_context"]["matrix_summary"] = str(matrix_summary)
    _write_json(bundle_dir / "evidence_bundle.json", bundle)
    claim_dir = tmp_path / "claims"
    run_advisor_claim_report(
        AdvisorClaimReportConfig(
            bundles=[bundle_dir],
            out_dir=claim_dir,
            title="CLI Source Claim Report",
        )
    )
    out_dir = tmp_path / "dossier-cli"

    result = CliRunner().invoke(
        app,
        [
            "advisor",
            "dossier",
            "--claim-report",
            str(claim_dir),
            "--out",
            str(out_dir),
            "--title",
            "CLI Dossier",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Locality Evidence Dossier" in result.output
    dossier = json.loads((out_dir / "dossier_summary.json").read_text(encoding="utf-8"))
    assert dossier["title"] == "CLI Dossier"
    assert dossier["dossier_verdict"] == "bounded-evidence-ready"
    assert dossier["matrix_evidence"][0]["scenario_count"] == 30
    assert (out_dir / "dossier.md").exists()


def test_advisor_dossier_verification_hashes_artifacts(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    matrix_summary = _write_json(
        bundle_dir / "matrix_summary.json",
        _matrix_overall_payload(
            verdict="supports",
            scenario_count=30,
            support_count=28,
            support_rate=0.933,
            support_rate_ci95_low=0.787,
        ),
    )
    bundle = _bundle_payload(title="verify-bundle", matrix_verdict="supports")
    bundle["matrix_context"]["matrix_summary"] = str(matrix_summary)
    _write_json(bundle_dir / "evidence_bundle.json", bundle)
    claim_dir = tmp_path / "claims"
    run_advisor_claim_report(AdvisorClaimReportConfig(bundles=[bundle_dir], out_dir=claim_dir))
    dossier_dir = tmp_path / "dossier"
    run_advisor_dossier(
        AdvisorDossierConfig(
            claim_report=claim_dir,
            out_dir=dossier_dir,
            title="Verification Source Dossier",
        )
    )
    out_dir = tmp_path / "verification"

    verification = run_advisor_dossier_verification(
        AdvisorDossierVerificationConfig(dossier=dossier_dir, out_dir=out_dir)
    )

    assert verification["overall_status"] == "pass"
    assert verification["status_counts"]["pass"] >= 5
    assert any(check.get("sha256") for check in verification["checks"])
    assert (out_dir / "verification_summary.json").exists()
    markdown = (out_dir / "verification_summary.md").read_text(encoding="utf-8")
    assert "Overall status" in markdown


def test_advisor_verify_dossier_cli_reports_missing_artifact(
    tmp_path: Path,
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    matrix_summary = _write_json(
        bundle_dir / "matrix_summary.json",
        _matrix_overall_payload(
            verdict="supports",
            scenario_count=30,
            support_count=28,
            support_rate=0.933,
            support_rate_ci95_low=0.787,
        ),
    )
    bundle = _bundle_payload(title="verify-cli-bundle", matrix_verdict="supports")
    bundle["matrix_context"]["matrix_summary"] = str(matrix_summary)
    _write_json(bundle_dir / "evidence_bundle.json", bundle)
    claim_dir = tmp_path / "claims"
    run_advisor_claim_report(AdvisorClaimReportConfig(bundles=[bundle_dir], out_dir=claim_dir))
    dossier_dir = tmp_path / "dossier"
    run_advisor_dossier(AdvisorDossierConfig(claim_report=claim_dir, out_dir=dossier_dir))
    dossier_path = dossier_dir / "dossier_summary.json"
    dossier = json.loads(dossier_path.read_text(encoding="utf-8"))
    dossier["artifact_manifest"][0]["path"] = str(tmp_path / "missing.json")
    dossier_path.write_text(json.dumps(dossier), encoding="utf-8")
    out_dir = tmp_path / "verification-cli"

    result = CliRunner().invoke(
        app,
        [
            "advisor",
            "verify-dossier",
            "--dossier",
            str(dossier_dir),
            "--out",
            str(out_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Overall status" in result.output
    verification = json.loads((out_dir / "verification_summary.json").read_text(encoding="utf-8"))
    assert verification["overall_status"] == "fail"
    assert verification["status_counts"]["fail"] >= 1


def test_advisor_evidence_suite_runs_matrix_local_and_claim_report(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "suite"

    suite = run_advisor_evidence_suite(
        AdvisorEvidenceSuiteConfig(
            matrix=_tiny_llm_matrix_config(tmp_path),
            out_dir=out_dir,
            title="Unit Evidence Suite",
            include_local=True,
            local_provider="mock",
            local_duration_sec=0.0,
            local_interval_sec=0.01,
            current_policy="fifo",
            slo_ms=4000.0,
            risk_mode="production-safe",
        )
    )

    assert suite["title"] == "Unit Evidence Suite"
    assert suite["matrix_context"]["run_count"] == 2
    assert len(suite["claim_bundles"]) == 2
    assert suite["local_context"]["provider_used"] == "mock"
    assert (out_dir / "matrix_bundle" / "evidence_bundle.json").exists()
    assert (out_dir / "local_bundle" / "evidence_bundle.json").exists()
    assert (out_dir / "claim_report" / "claim_report.json").exists()
    markdown = (out_dir / "suite_summary.md").read_text(encoding="utf-8")
    assert "## Claim Status" in markdown


def test_advisor_evidence_suite_cli_runs_without_local_when_disabled(
    tmp_path: Path,
) -> None:
    matrix_config = _tiny_llm_matrix_config(tmp_path)
    config_path = tmp_path / "matrix.yaml"
    config_path.write_text(
        "\n".join(
            [
                "experiment_name: advisor_suite_cli",
                "scenario_mode: full_product",
                "policies:",
                "  - fifo",
                "  - thermal-credit",
                "seeds: [1]",
                "arrival_rates_rps: [1.0]",
                "slo_ms_values: [4000.0]",
                "safe_temp_limits_c: [64.0]",
                "decode_chunk_tokens_values: [4]",
                "max_decode_batch_size_values: [1]",
                "thermal_credit_max_delay_ms_values: [100]",
                "token_mixes:",
                "  - name: tiny",
                "    prompt_tokens_min: 32",
                "    prompt_tokens_max: 48",
                "    output_tokens_min: 8",
                "    output_tokens_max: 12",
                "base:",
                "  experiment_name: advisor_suite_cli_base",
                f"  output_db: {matrix_config.base.output_db.as_posix()}",
                f"  out_dir: {matrix_config.base.out_dir.as_posix()}",
                "  random_seed: 1",
                "  policies:",
                "    - fifo",
                "    - thermal-credit",
                "  request:",
                "    arrival_rate_rps: 1.0",
                "    duration_sec: 2.0",
                "    max_requests: 3",
                "    prompt_tokens_min: 32",
                "    prompt_tokens_max: 48",
                "    output_tokens_min: 8",
                "    output_tokens_max: 12",
                "    slo_ms: 4000.0",
                "    drain_timeout_sec: 4.0",
                "  thermal:",
                "    initial_temp_c: 50.0",
                "    safe_temp_limit_c: 64.0",
                "    debt_threshold_c: 62.0",
                "    throttle_temp_c: 76.0",
                "    prefill_tokens_per_sec: 500.0",
                "    decode_tokens_per_sec: 120.0",
                "    decode_chunk_tokens: 4",
                "    sample_interval_sec: 0.5",
                "  scheduler:",
                "    reactive_delay_ms: 100",
                "    temp_aware_delay_ms: 100",
                "    thermal_credit_min_delay_ms: 50",
                "    thermal_credit_max_delay_ms: 100",
                "    thermal_credit_prefill_cost_c: 1.0",
                "    thermal_credit_decode_cost_c: 0.1",
                "    prediction_horizon_sec: 2.0",
                "    uncertainty_margin_c: 0.0",
            ]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "suite-cli"

    result = CliRunner().invoke(
        app,
        [
            "advisor",
            "evidence-suite",
            "--config",
            str(config_path),
            "--out",
            str(out_dir),
            "--title",
            "CLI Evidence Suite",
            "--current-policy",
            "fifo",
            "--slo-ms",
            "4000",
            "--risk-mode",
            "production-safe",
            "--no-local",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Locality Evidence Suite" in result.output
    suite = json.loads((out_dir / "suite_summary.json").read_text(encoding="utf-8"))
    assert suite["title"] == "CLI Evidence Suite"
    assert len(suite["claim_bundles"]) == 1
    assert suite["local_context"] is None
    assert (out_dir / "claim_report" / "claim_report.md").exists()
