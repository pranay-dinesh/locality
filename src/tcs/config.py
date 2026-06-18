from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class CollectConfig(BaseModel):
    """Configuration for Phase 1 telemetry collection."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    run_name: str = "local_collect"
    provider: str = "mock"
    interval_sec: float = Field(default=1.0, gt=0)
    duration_sec: float = Field(default=10.0, ge=0)
    output_db: Path = Path("runs/local_collect.sqlite")
    notes: str | None = None


class AdvisorScoreWeights(BaseModel):
    goodput: float = Field(default=0.35, ge=0)
    latency: float = Field(default=0.20, ge=0)
    energy: float = Field(default=0.15, ge=0)
    thermal: float = Field(default=0.15, ge=0)
    water: float = Field(default=0.10, ge=0)
    reliability: float = Field(default=0.05, ge=0)


class AdvisorConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    sources: list[Path] = Field(default_factory=list)
    out_dir: Path = Path("reports/advisor")
    telemetry_db: Path | None = None
    telemetry_run_id: str = "latest"
    cost_per_gpu_hour_usd: float = Field(default=0.0, ge=0)
    facility_pue: float = Field(default=1.20, ge=1.0)
    facility_wue_l_per_kwh: float = Field(default=1.0, ge=0)
    slo_ms: float | None = Field(default=None, gt=0)
    current_policy: str | None = None
    risk_mode: Literal[
        "balanced",
        "thermal-safe",
        "slo-safe",
        "production-safe",
    ] = "balanced"
    weights: AdvisorScoreWeights = Field(default_factory=AdvisorScoreWeights)


class AdvisorEvidenceBundleConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    sources: list[Path] = Field(default_factory=list)
    out_dir: Path = Path("reports/advisor_evidence_bundle")
    title: str = "GPUalpha Evidence Bundle"
    advisor_report_dir_name: str = "advisor_report"
    telemetry_db: Path | None = None
    telemetry_run_id: str = "latest"
    cost_per_gpu_hour_usd: float = Field(default=0.0, ge=0)
    facility_pue: float = Field(default=1.20, ge=1.0)
    facility_wue_l_per_kwh: float = Field(default=1.0, ge=0)
    slo_ms: float | None = Field(default=None, gt=0)
    current_policy: str | None = None
    risk_mode: Literal[
        "balanced",
        "thermal-safe",
        "slo-safe",
        "production-safe",
    ] = "balanced"
    weights: AdvisorScoreWeights = Field(default_factory=AdvisorScoreWeights)


class AdvisorLocalBundleConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    sources: list[Path] = Field(default_factory=list)
    out_dir: Path = Path("reports/advisor_local_bundle")
    title: str = "GPUalpha Local Evidence Bundle"
    provider: str = "auto"
    interval_sec: float = Field(default=1.0, gt=0)
    duration_sec: float = Field(default=30.0, ge=0)
    run_name: str = "advisor_local_smoke"
    telemetry_db: Path | None = None
    telemetry_run_id: str = "latest"
    analysis_dir_name: str = "local_analysis"
    debt_threshold_c: float = Field(default=75.0, ge=0)
    cost_per_gpu_hour_usd: float = Field(default=0.0, ge=0)
    facility_pue: float = Field(default=1.20, ge=1.0)
    facility_wue_l_per_kwh: float = Field(default=1.0, ge=0)
    slo_ms: float | None = Field(default=None, gt=0)
    current_policy: str | None = None
    risk_mode: Literal[
        "balanced",
        "thermal-safe",
        "slo-safe",
        "production-safe",
    ] = "balanced"
    weights: AdvisorScoreWeights = Field(default_factory=AdvisorScoreWeights)


class AdvisorCandidate(BaseModel):
    candidate_id: str
    source: str
    source_type: str
    workload_label: str
    engine_label: str
    policy_name: str | None = None
    model_id: str | None = None
    config_metadata: dict[str, Any] = Field(default_factory=dict)
    hardware_metadata: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, float | None] = Field(default_factory=dict)
    score: float = 0.0
    score_components: dict[str, float] = Field(default_factory=dict)
    risk_flags: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    eligible: bool = True
    eligibility_reasons: list[str] = Field(default_factory=list)
    confidence: float = 1.0


class AdvisorRecommendation(BaseModel):
    recommendation_type: str
    target: str
    suggested_action: str
    expected_delta: str
    confidence: float
    rationale: str


class AdvisorCurrentComparison(BaseModel):
    workload_label: str
    current_candidate: str
    recommended_candidate: str
    current_policy: str
    recommended_policy: str
    score_delta: float
    goodput_delta_pct: float | None = None
    latency_delta_pct: float | None = None
    energy_delta_pct: float | None = None
    thermal_debt_delta_pct: float | None = None
    recommended_eligible: bool
    confidence: float
    rationale: str


class SyntheticTracePhaseYamlConfig(BaseModel):
    mode: str
    duration_sec: float = Field(gt=0)
    label: str | None = None
    repeat: int = Field(default=1, gt=0)
    matrix_size: int | None = Field(default=None, gt=0)


class SyntheticWorkloadYamlConfig(BaseModel):
    type: str = "synthetic"
    mode: str = "idle"
    duration_sec: float | None = None
    matrix_size: int = 2048
    precision: str = "fp16"
    duty_cycle: float = 1.0
    hot_sec: float = 5.0
    matmul_sec: float | None = None
    memory_sec: float | None = None
    cool_sec: float = 5.0
    cycles: int | None = None
    batch_size: int = 1
    shuffle_phases: bool = False
    phase_seed: int | None = None
    stochastic_seed: int | None = None
    stochastic_matmul_probability: float = 0.5
    stochastic_idle_probability: float = 0.2
    stochastic_min_hot_sec: float = 2.0
    stochastic_max_hot_sec: float = 8.0
    stochastic_min_idle_sec: float = 0.0
    stochastic_max_idle_sec: float = 2.0
    stochastic_min_matrix_size: int | None = None
    stochastic_max_matrix_size: int | None = None
    trace_phases: list[SyntheticTracePhaseYamlConfig] = Field(default_factory=list)


class AnalysisConfig(BaseModel):
    debt_threshold_c: float = 75.0
    slo_ms: float | None = None
    out_dir: Path = Path("reports/synthetic")


class SyntheticExperimentConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    experiment_name: str = "synthetic_experiment"
    output_db: Path = Path("runs/synthetic.sqlite")
    provider: str = "auto"
    interval_sec: float = Field(default=1.0, gt=0)
    workload: SyntheticWorkloadYamlConfig = Field(default_factory=SyntheticWorkloadYamlConfig)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)


class LlmServingRequestConfig(BaseModel):
    arrival_rate_rps: float = Field(default=0.75, gt=0)
    duration_sec: float = Field(default=60.0, gt=0)
    max_requests: int | None = Field(default=70, gt=0)
    prompt_tokens_min: int = Field(default=384, gt=0)
    prompt_tokens_max: int = Field(default=1024, gt=0)
    output_tokens_min: int = Field(default=64, gt=0)
    output_tokens_max: int = Field(default=160, gt=0)
    slo_ms: float = Field(default=45_000.0, gt=0)
    drain_timeout_sec: float = Field(default=80.0, ge=0)


class LlmServingThermalConfig(BaseModel):
    ambient_temp_c: float = 44.0
    initial_temp_c: float = 56.0
    safe_temp_limit_c: float = 64.0
    debt_threshold_c: float = 62.0
    throttle_temp_c: float = 76.0
    throttle_hysteresis_c: float = Field(default=0.0, ge=0)
    throttle_risk_margin_c: float = 2.0
    idle_power_w: float = Field(default=45.0, ge=0)
    prefill_power_w: float = Field(default=235.0, ge=0)
    decode_power_w: float = Field(default=135.0, ge=0)
    prefill_tokens_per_sec: float = Field(default=850.0, gt=0)
    decode_tokens_per_sec: float = Field(default=135.0, gt=0)
    prefill_chunk_tokens: int | None = Field(default=None, gt=0)
    decode_chunk_tokens: int = Field(default=8, gt=0)
    max_decode_batch_size: int = Field(default=1, gt=0)
    decode_batch_efficiency: float = Field(default=0.65, ge=0)
    decode_batch_extra_power_w: float = Field(default=18.0, ge=0)
    mixed_batch_overlap_fraction: float = Field(default=0.65, ge=0, le=1)
    mixed_batch_extra_power_fraction: float = Field(default=0.35, ge=0, le=1)
    prefill_base_ms: float = Field(default=25.0, ge=0)
    decode_base_ms: float = Field(default=8.0, ge=0)
    heat_gain_c_per_s_at_100w: float = Field(default=0.45, ge=0)
    cooling_coeff_per_sec: float = Field(default=0.018, ge=0)
    sample_interval_sec: float = Field(default=0.5, gt=0)
    throttle_slowdown_factor: float = Field(default=1.35, ge=1.0)
    facility_pue: float = Field(default=1.20, ge=1.0)
    facility_wue_l_per_kwh: float = Field(default=1.0, ge=0)
    facility_ambient_ref_c: float = 20.0
    facility_pue_per_c_above_ref: float = Field(default=0.0, ge=0)
    facility_pue_per_hotspot_c: float = Field(default=0.0, ge=0)
    facility_wue_per_c_above_ref_l_per_kwh: float = Field(default=0.0, ge=0)
    facility_wue_per_hotspot_c_l_per_kwh: float = Field(default=0.0, ge=0)


class LlmServingSchedulerConfig(BaseModel):
    reactive_delay_ms: int = Field(default=500, gt=0)
    temp_aware_delay_ms: int = Field(default=500, gt=0)
    thermal_credit_min_delay_ms: int = Field(default=250, gt=0)
    thermal_credit_max_delay_ms: int = Field(default=1500, gt=0)
    thermal_credit_prefill_cost_c: float = Field(default=1.20, ge=0)
    thermal_credit_decode_cost_c: float = Field(default=0.20, ge=0)
    thermal_credit_debt_penalty_coeff: float = Field(default=0.005, ge=0)
    thermal_credit_window_max_mixed_prefill_items: int = Field(default=1, gt=0)
    thermal_credit_window_nonfinal_prefill_decode_ratio: float = Field(
        default=1.25,
        ge=0,
    )
    thermal_credit_window_headroom_ratio_bonus_per_c: float = Field(
        default=2.50,
        ge=0,
    )
    thermal_credit_window_headroom_ratio_bonus_floor_c: float = Field(
        default=0.0,
        ge=0,
    )
    thermal_headroom_mpc_decode_value_c: float = Field(default=0.35, ge=0)
    thermal_headroom_mpc_unlock_prefill_value_c: float = Field(default=0.90, ge=0)
    thermal_headroom_mpc_nonfinal_prefill_value_c: float = Field(default=0.25, ge=0)
    thermal_headroom_mpc_slo_urgency_value_c: float = Field(default=0.35, ge=0)
    thermal_headroom_mpc_score_mode: Literal[
        "heuristic",
        "max_weight",
        "virtual_queue",
    ] = "heuristic"
    thermal_headroom_mpc_max_weight_phase_value: float = Field(default=4.0, ge=0)
    thermal_headroom_mpc_max_weight_queue: float = Field(default=1.0, ge=0)
    thermal_headroom_mpc_max_weight_deadline: float = Field(default=4.0, ge=0)
    thermal_headroom_mpc_max_weight_headroom: float = Field(default=0.25, ge=0)
    thermal_headroom_mpc_max_weight_debt: float = Field(default=0.10, ge=0)
    thermal_headroom_mpc_max_weight_energy: float = Field(default=0.02, ge=0)
    thermal_headroom_mpc_vq_decay: float = Field(default=0.90, ge=0, le=1)
    thermal_headroom_mpc_vq_max: float = Field(default=8.0, ge=0)
    thermal_headroom_mpc_vq_debt_target_c_s: float = Field(default=12.0, ge=0)
    thermal_headroom_mpc_vq_slo_target: float = Field(default=0.25, ge=0)
    thermal_headroom_mpc_vq_energy_target_w: float = Field(default=165.0, gt=0)
    thermal_headroom_mpc_vq_debt_weight: float = Field(default=0.20, ge=0)
    thermal_headroom_mpc_vq_slo_weight: float = Field(default=4.0, ge=0)
    thermal_headroom_mpc_vq_energy_weight: float = Field(default=0.01, ge=0)
    thermal_headroom_mpc_power_capping: bool = False
    thermal_headroom_mpc_power_cap_min_fraction: float = Field(
        default=0.45,
        gt=0,
        le=1,
    )
    thermal_headroom_mpc_power_cap_speed_exponent: float = Field(
        default=0.75,
        gt=0,
        le=1,
    )
    thermal_headroom_mpc_fifo_power_cap_bypass: bool = False
    thermal_headroom_mpc_fifo_power_cap_min_deadline_pressure: float = Field(
        default=0.60,
        ge=0,
        le=2,
    )
    thermal_headroom_mpc_fifo_power_cap_min_utility_ratio: float = Field(
        default=1.0,
        ge=0,
    )
    thermal_headroom_mpc_fifo_power_cap_debt_epsilon_c_s: float = Field(
        default=0.25,
        gt=0,
    )
    thermal_headroom_mpc_fifo_power_cap_max_ready_decodes: int = Field(default=0, ge=0)
    thermal_headroom_mpc_fifo_power_cap_max_decode_deadline_pressure: float = Field(
        default=0.0,
        ge=0,
        le=2,
    )
    thermal_headroom_mpc_fifo_power_cap_max_bypasses: int = Field(default=0, ge=0)
    thermal_headroom_mpc_serving_power_cap_candidate: bool = False
    thermal_headroom_mpc_serving_power_cap_min_utility_ratio: float = Field(
        default=1.0,
        ge=0,
    )
    thermal_headroom_mpc_serving_power_cap_max_extra_debt_c_s: float = Field(
        default=0.0,
        ge=0,
    )
    thermal_headroom_mpc_serving_power_cap_max_schedules: int = Field(
        default=0,
        ge=0,
    )
    thermal_headroom_mpc_serving_power_cap_stall_gate: bool = False
    thermal_headroom_mpc_serving_power_cap_min_decode_deadline_pressure: float = Field(
        default=0.0,
        ge=0,
        le=2,
    )
    thermal_headroom_mpc_serving_power_cap_min_selected_duration_sec: float = Field(
        default=0.0,
        ge=0,
    )
    thermal_headroom_mpc_serving_power_cap_min_avoided_decode_tokens: float = Field(
        default=0.0,
        ge=0,
    )
    thermal_headroom_mpc_serving_power_cap_min_avoided_slack_sec: float = Field(
        default=0.0,
        ge=0,
    )
    thermal_headroom_mpc_blocked_decode_power_cap_bypass: bool = False
    thermal_headroom_mpc_blocked_decode_power_cap_min_utility_ratio: float = Field(
        default=1.0,
        ge=0,
    )
    thermal_headroom_mpc_blocked_decode_power_cap_max_bypasses: int = Field(
        default=0,
        ge=0,
    )
    thermal_headroom_mpc_decode_cooling_recovery: bool = False
    thermal_headroom_mpc_decode_cooling_recovery_batch_planning: bool = False
    thermal_headroom_mpc_decode_cooling_recovery_max_delay_ms: int = Field(
        default=0,
        ge=0,
    )
    thermal_headroom_mpc_decode_cooling_recovery_step_ms: int = Field(
        default=100,
        gt=0,
    )
    thermal_headroom_mpc_decode_cooling_recovery_min_utility_ratio: float = Field(
        default=1.0,
        ge=0,
    )
    thermal_headroom_mpc_decode_cooling_recovery_delay_cost_c_s_per_sec: float = Field(
        default=1.0,
        ge=0,
    )
    thermal_headroom_mpc_decode_cooling_recovery_max_schedules: int = Field(
        default=0,
        ge=0,
    )
    thermal_headroom_mpc_sparse_fifo_power_cap_mode: bool = False
    thermal_headroom_mpc_sparse_fifo_observation_sec: float = Field(default=5.0, ge=0)
    thermal_headroom_mpc_sparse_fifo_max_arrival_rate_rps: float = Field(
        default=0.0,
        ge=0,
    )
    thermal_headroom_mpc_sparse_fifo_max_ready_items: int = Field(default=0, ge=0)
    thermal_headroom_mpc_sparse_fifo_full_speed_when_safe: bool = False
    thermal_headroom_mpc_sparse_fifo_full_speed_margin_c: float = Field(
        default=0.0,
        ge=0,
    )
    thermal_headroom_mpc_sparse_fifo_full_speed_temp_source: Literal[
        "effective",
        "raw",
    ] = "effective"
    thermal_headroom_mpc_debt_soft_cap_c_s: float = Field(default=45.0, ge=0)
    thermal_headroom_mpc_debt_recovery_threshold_c_s: float = Field(default=0.0, ge=0)
    thermal_headroom_mpc_debt_recovery_max_pressure_c_s: float = Field(default=30.0, gt=0)
    thermal_headroom_mpc_debt_recovery_headroom_c: float = Field(default=0.0, ge=0)
    thermal_headroom_mpc_queue_pressure_value_c: float = Field(default=0.0, ge=0)
    thermal_headroom_mpc_prefill_utility_credit_c: float = Field(default=0.0, ge=0)
    thermal_headroom_mpc_prefill_utility_score_weight: float = Field(default=0.0, ge=0)
    thermal_headroom_mpc_prefill_utility_debt_epsilon_c_s: float = Field(
        default=0.25,
        gt=0,
    )
    thermal_headroom_mpc_prefill_utility_deadline_weight: float = Field(
        default=1.0,
        ge=0,
    )
    thermal_headroom_mpc_prefill_utility_batch_join_weight: float = Field(
        default=0.50,
        ge=0,
    )
    thermal_headroom_mpc_prefill_target_chunk_tokens: int | None = Field(
        default=None,
        gt=0,
    )
    thermal_headroom_mpc_prefill_target_mode: Literal[
        "gate",
        "candidate",
        "marginal",
    ] = "gate"
    thermal_headroom_mpc_prefill_target_max_ready_decodes: int = Field(
        default=0,
        ge=0,
    )
    thermal_headroom_mpc_prefill_target_max_debt_recovery_pressure: float = Field(
        default=0.05,
        ge=0,
        le=1,
    )
    thermal_headroom_mpc_prefill_target_max_arrival_rate_rps: float = Field(
        default=0.0,
        ge=0,
    )
    thermal_headroom_mpc_prefill_target_temp_margin_c: float = Field(
        default=0.0,
        ge=0,
    )
    thermal_headroom_mpc_prefill_marginal_occupancy_cost_c_s_per_sec: float = Field(
        default=0.0,
        ge=0,
    )
    thermal_headroom_mpc_prefill_marginal_decode_opportunity_cost_c_s_per_slot: float = (
        Field(
            default=0.0,
            ge=0,
        )
    )
    thermal_headroom_mpc_prefill_marginal_opportunity_cost_mode: Literal[
        "absolute",
        "extra_duration",
        "decode_unlock_delta",
        "decode_batch_value",
    ] = "absolute"
    thermal_headroom_mpc_prefill_marginal_ready_prefill_weight: float = Field(
        default=0.50,
        ge=0,
    )
    thermal_headroom_mpc_prefill_marginal_future_arrival_weight: float = Field(
        default=1.0,
        ge=0,
    )
    thermal_headroom_mpc_adaptive_prefill_chunking: bool = False
    thermal_headroom_mpc_min_prefill_chunk_tokens: int = Field(default=16, gt=0)
    thermal_headroom_mpc_prefill_chunk_headroom_margin_c: float = Field(
        default=0.0,
        ge=0,
    )
    thermal_headroom_mpc_sensor_lag_sec: float = Field(default=0.0, ge=0)
    thermal_headroom_mpc_model_margin_c: float = Field(default=0.0, ge=0)
    thermal_headroom_mpc_soft_debt_guard_debt_source: Literal[
        "total",
        "recent",
    ] = "total"
    prediction_horizon_sec: float = Field(default=8.0, ge=0)
    uncertainty_margin_c: float = Field(default=0.20, ge=0)
    recent_window_sec: float = Field(default=6.0, gt=0)
    debt_window_sec: float = Field(default=30.0, gt=0)
    policy_config: dict[str, Any] = Field(default_factory=dict)


class LlmServingExperimentConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    experiment_name: str = "llm_serving_sim"
    output_db: Path = Path("runs/llm_serving_sim.sqlite")
    out_dir: Path = Path("reports/llm_serving_sim")
    random_seed: int = 7
    policies: list[str] = Field(
        default_factory=lambda: ["fifo", "reactive-threshold", "thermal-credit"]
    )
    request: LlmServingRequestConfig = Field(default_factory=LlmServingRequestConfig)
    thermal: LlmServingThermalConfig = Field(default_factory=LlmServingThermalConfig)
    scheduler: LlmServingSchedulerConfig = Field(default_factory=LlmServingSchedulerConfig)


class LlmServingTokenMixConfig(BaseModel):
    name: str = "balanced"
    prompt_tokens_min: int = Field(default=384, gt=0)
    prompt_tokens_max: int = Field(default=1024, gt=0)
    output_tokens_min: int = Field(default=64, gt=0)
    output_tokens_max: int = Field(default=160, gt=0)


class LlmServingMatrixConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    experiment_name: str = "llm_serving_matrix"
    out_dir: Path = Path("reports/llm_serving_matrix")
    scenario_mode: Literal["full_product", "baseline_plus_sensitivities"] = "full_product"
    base: LlmServingExperimentConfig = Field(default_factory=LlmServingExperimentConfig)
    policies: list[str] = Field(
        default_factory=lambda: [
            "fifo",
            "slo-fifo",
            "cheapest-phase-first",
            "temp-aware",
            "reactive-threshold",
            "thermal-credit",
        ]
    )
    seeds: list[int] = Field(default_factory=lambda: [7, 11])
    arrival_rates_rps: list[float] = Field(default_factory=lambda: [0.65, 0.75, 0.85])
    slo_ms_values: list[float] = Field(default_factory=lambda: [45_000.0])
    safe_temp_limits_c: list[float] = Field(default_factory=lambda: [64.0])
    ambient_temp_values_c: list[float] = Field(default_factory=list)
    prefill_chunk_tokens_values: list[int | None] = Field(default_factory=list)
    decode_chunk_tokens_values: list[int] = Field(default_factory=lambda: [8])
    max_decode_batch_size_values: list[int] = Field(default_factory=lambda: [1, 4])
    thermal_credit_max_delay_ms_values: list[int] = Field(default_factory=lambda: [1500])
    token_mixes: list[LlmServingTokenMixConfig] = Field(
        default_factory=lambda: [
            LlmServingTokenMixConfig(name="balanced"),
            LlmServingTokenMixConfig(
                name="decode_heavy",
                prompt_tokens_min=256,
                prompt_tokens_max=768,
                output_tokens_min=128,
                output_tokens_max=256,
            ),
        ]
    )
    calibration_summary_paths: list[Path] = Field(default_factory=list)


class AdvisorMatrixBundleConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    matrix: LlmServingMatrixConfig = Field(default_factory=LlmServingMatrixConfig)
    extra_sources: list[Path] = Field(default_factory=list)
    out_dir: Path = Path("reports/advisor_matrix_bundle")
    title: str = "GPUalpha Matrix Evidence Bundle"
    matrix_report_dir_name: str = "matrix_report"
    telemetry_db: Path | None = None
    telemetry_run_id: str = "latest"
    cost_per_gpu_hour_usd: float = Field(default=0.0, ge=0)
    facility_pue: float = Field(default=1.20, ge=1.0)
    facility_wue_l_per_kwh: float = Field(default=1.0, ge=0)
    slo_ms: float | None = Field(default=None, gt=0)
    current_policy: str | None = None
    risk_mode: Literal[
        "balanced",
        "thermal-safe",
        "slo-safe",
        "production-safe",
    ] = "balanced"
    weights: AdvisorScoreWeights = Field(default_factory=AdvisorScoreWeights)


class AdvisorClaimReportConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    bundles: list[Path] = Field(default_factory=list)
    robustness_reports: list[Path] = Field(default_factory=list)
    out_dir: Path = Path("reports/advisor_claim_report")
    title: str = "GPUalpha Claim Report"
    min_score_delta: float = Field(default=1.0, ge=0)
    min_confidence: float = Field(default=0.75, ge=0, le=1)


class AdvisorDossierConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    claim_report: Path
    bundles: list[Path] = Field(default_factory=list)
    out_dir: Path = Path("reports/advisor_dossier")
    title: str = "GPUalpha Evidence Dossier"


class AdvisorDossierVerificationConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    dossier: Path
    out_dir: Path = Path("reports/advisor_dossier_verification")
    title: str = "GPUalpha Dossier Verification"


class AdvisorEvidenceSuiteConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    matrix: LlmServingMatrixConfig = Field(default_factory=LlmServingMatrixConfig)
    extra_sources: list[Path] = Field(default_factory=list)
    out_dir: Path = Path("reports/advisor_evidence_suite")
    title: str = "GPUalpha Evidence Suite"
    matrix_bundle_dir_name: str = "matrix_bundle"
    local_bundle_dir_name: str = "local_bundle"
    claim_report_dir_name: str = "claim_report"
    include_local: bool = True
    local_provider: str = "auto"
    local_interval_sec: float = Field(default=1.0, gt=0)
    local_duration_sec: float = Field(default=30.0, ge=0)
    local_run_name: str = "advisor_suite_local_smoke"
    local_debt_threshold_c: float = Field(default=75.0, ge=0)
    cost_per_gpu_hour_usd: float = Field(default=0.0, ge=0)
    facility_pue: float = Field(default=1.20, ge=1.0)
    facility_wue_l_per_kwh: float = Field(default=1.0, ge=0)
    slo_ms: float | None = Field(default=None, gt=0)
    current_policy: str | None = None
    risk_mode: Literal[
        "balanced",
        "thermal-safe",
        "slo-safe",
        "production-safe",
    ] = "balanced"
    claim_min_score_delta: float = Field(default=1.0, ge=0)
    claim_min_confidence: float = Field(default=0.75, ge=0, le=1)
    weights: AdvisorScoreWeights = Field(default_factory=AdvisorScoreWeights)


class AdvisorServingStudyConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    comparisons: list[Path] = Field(default_factory=list)
    bundles: list[Path] = Field(default_factory=list)
    out_dir: Path = Path("reports/advisor_serving_study")
    title: str = "GPUalpha Serving Study"
    robustness_dir_name: str = "comparison_robustness"
    serving_bundle_dir_name: str = "serving_bundle"
    claim_report_dir_name: str = "claim_report"
    dossier_dir_name: str = "dossier"
    verification_dir_name: str = "dossier_verification"
    matched_threshold_c: float = Field(default=2.0, ge=0)
    post_warmup_threshold_c: float = Field(default=2.0, ge=0)
    telemetry_db: Path | None = None
    telemetry_run_id: str = "latest"
    cost_per_gpu_hour_usd: float = Field(default=0.0, ge=0)
    facility_pue: float = Field(default=1.20, ge=1.0)
    facility_wue_l_per_kwh: float = Field(default=1.0, ge=0)
    slo_ms: float | None = Field(default=None, gt=0)
    current_policy: str | None = None
    risk_mode: Literal[
        "balanced",
        "thermal-safe",
        "slo-safe",
        "production-safe",
    ] = "production-safe"
    claim_min_score_delta: float = Field(default=1.0, ge=0)
    claim_min_confidence: float = Field(default=0.75, ge=0, le=1)
    weights: AdvisorScoreWeights = Field(default_factory=AdvisorScoreWeights)


class AdvisorStudyBriefConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    study: Path
    out_dir: Path = Path("reports/advisor_study_brief")
    title: str = "GPUalpha Study Brief"


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML mapping from disk."""

    if not path.exists():
        raise FileNotFoundError(f"Config file does not exist: {path}")

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {path}")
    return data


def load_collect_config(path: Path | None = None) -> CollectConfig:
    """Load collection config, returning defaults when no path is supplied."""

    if path is None:
        return CollectConfig()
    return CollectConfig.model_validate(load_yaml(path))


def load_synthetic_experiment_config(path: Path) -> SyntheticExperimentConfig:
    return SyntheticExperimentConfig.model_validate(load_yaml(path))


def load_llm_serving_experiment_config(path: Path | None = None) -> LlmServingExperimentConfig:
    if path is None:
        return LlmServingExperimentConfig()
    return LlmServingExperimentConfig.model_validate(load_yaml(path))


def load_llm_serving_matrix_config(path: Path | None = None) -> LlmServingMatrixConfig:
    if path is None:
        return LlmServingMatrixConfig()
    return LlmServingMatrixConfig.model_validate(load_yaml(path))
