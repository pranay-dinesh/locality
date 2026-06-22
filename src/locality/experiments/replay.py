from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from locality.analysis.metrics import recent_temperature_change_c, thermal_debt_c_s
from locality.config import load_yaml
from locality.control.noop_policy import NoopPolicy
from locality.control.phase_history import PhaseHistoryTracker
from locality.control.policy_base import ControlDecision, ControlPolicy, JobDescriptor, SystemState
from locality.control.reactive_threshold_policy import ReactiveThresholdConfig, ReactiveThresholdPolicy
from locality.control.thermal_credit_policy import (
    ThermalCreditConfig,
    ThermalCreditPhaseGuardConfig,
    ThermalCreditPolicy,
)
from locality.control.thermal_headroom_mpc_policy import (
    ThermalHeadroomMpcConfig,
    ThermalHeadroomMpcPolicy,
)
from locality.models.slope_predictor import predict_temperature_from_samples
from locality.telemetry.schema import ControllerDecisionRecord
from locality.telemetry.storage import (
    connect,
    fetch_gpu_samples,
    fetch_workload_events,
    get_run,
    delete_controller_decisions,
    insert_controller_decisions,
    initialize_schema,
    resolve_run_id,
)


@dataclass(frozen=True, slots=True)
class ReplayResult:
    run_id: str
    policy_name: str
    decision_count: int
    admitted_count: int
    delayed_count: int
    out_dir: Path


def _config_section(config: dict[str, Any], name: str) -> dict[str, Any]:
    section = config.get(name, {})
    return section if isinstance(section, dict) else {}


def _string_set(section: dict[str, Any], name: str) -> set[str]:
    return {str(value) for value in section.get(name, [])}


def _optional_string_set(section: dict[str, Any], name: str) -> set[str] | None:
    if section.get(name) is None:
        return None
    return {str(value) for value in section[name]}


def _optional_float(section: dict[str, Any], name: str) -> float | None:
    return float(section[name]) if section.get(name) is not None else None


def _optional_int(section: dict[str, Any], name: str) -> int | None:
    return int(section[name]) if section.get(name) is not None else None


def _phase_guard_config(section: dict[str, Any]) -> ThermalCreditPhaseGuardConfig:
    return ThermalCreditPhaseGuardConfig(
        delay_ms=_optional_int(section, "delay_ms"),
        classes=_optional_string_set(section, "classes"),
        phase_keys=_string_set(section, "phase_keys"),
        after_classes=_string_set(section, "after_classes"),
        after_phase_keys=_string_set(section, "after_phase_keys"),
        min_current_temp_c=_optional_float(section, "min_current_temp_c"),
        min_headroom_c=_optional_float(section, "min_headroom_c"),
        min_total_debt_c_s=_optional_float(section, "min_total_debt_c_s"),
        min_recent_debt_c_s=_optional_float(section, "min_recent_debt_c_s"),
        min_temp_change_c=_optional_float(section, "min_temp_change_c"),
        min_slope_c_per_sec=_optional_float(section, "min_slope_c_per_sec"),
    )


def _phase_guard_configs(section: dict[str, Any]) -> list[ThermalCreditPhaseGuardConfig]:
    raw_guards = section.get("phase_guards", [])
    if not isinstance(raw_guards, list):
        return []
    return [
        _phase_guard_config(guard)
        for guard in raw_guards
        if isinstance(guard, dict)
    ]


def _int_mapping(section: dict[str, Any], name: str) -> dict[str, int]:
    values = section.get(name, {})
    if not isinstance(values, dict):
        return {}
    return {str(key): int(value) for key, value in values.items()}


def _float_mapping(section: dict[str, Any], name: str) -> dict[str, float]:
    values = section.get(name, {})
    if not isinstance(values, dict):
        return {}
    return {str(key): float(value) for key, value in values.items()}


def build_policy(policy_name: str, config: dict[str, Any]) -> ControlPolicy:
    normalized = policy_name.lower().strip().replace("_", "-")
    if normalized in {"noop", "no-op"}:
        return NoopPolicy()
    if normalized in {"reactive", "reactive-threshold"}:
        section = _config_section(config, "reactive_threshold")
        return ReactiveThresholdPolicy(
            ReactiveThresholdConfig(
                temp_limit_c=float(section.get("temp_limit_c", 82.0)),
                delay_ms=int(section.get("delay_ms", 1000)),
            )
        )
    if normalized == "thermal-credit":
        section = _config_section(config, "thermal_credit")
        return ThermalCreditPolicy(
            ThermalCreditConfig(
                safe_temp_limit_c=float(section.get("safe_temp_limit_c", 82.0)),
                default_job_cost_c=float(section.get("default_job_cost_c", 2.0)),
                debt_penalty_coeff=float(section.get("debt_penalty_coeff", 0.005)),
                min_delay_ms=int(section.get("min_delay_ms", 250)),
                max_delay_ms=int(section.get("max_delay_ms", 3000)),
                current_temp_limit_c=(
                    float(section["current_temp_limit_c"])
                    if section.get("current_temp_limit_c") is not None
                    else None
                ),
                current_temp_delay_ms=(
                    int(section["current_temp_delay_ms"])
                    if section.get("current_temp_delay_ms") is not None
                    else None
                ),
                current_temp_guard_classes=(
                    {str(value) for value in section["current_temp_guard_classes"]}
                    if section.get("current_temp_guard_classes") is not None
                    else None
                ),
                debt_guard_threshold_c_s=(
                    float(section["debt_guard_threshold_c_s"])
                    if section.get("debt_guard_threshold_c_s") is not None
                    else None
                ),
                debt_guard_delay_ms=(
                    int(section["debt_guard_delay_ms"])
                    if section.get("debt_guard_delay_ms") is not None
                    else None
                ),
                debt_guard_delay_per_c_s_ms=(
                    float(section["debt_guard_delay_per_c_s_ms"])
                    if section.get("debt_guard_delay_per_c_s_ms") is not None
                    else None
                ),
                debt_guard_max_delay_ms=(
                    int(section["debt_guard_max_delay_ms"])
                    if section.get("debt_guard_max_delay_ms") is not None
                    else None
                ),
                debt_guard_classes=(
                    {str(value) for value in section["debt_guard_classes"]}
                    if section.get("debt_guard_classes") is not None
                    else None
                ),
                debt_guard_window_sec=(
                    float(section["debt_guard_window_sec"])
                    if section.get("debt_guard_window_sec") is not None
                    else None
                ),
                debt_guard_min_current_temp_c=(
                    float(section["debt_guard_min_current_temp_c"])
                    if section.get("debt_guard_min_current_temp_c") is not None
                    else None
                ),
                response_guard_delay_ms=(
                    int(section["response_guard_delay_ms"])
                    if section.get("response_guard_delay_ms") is not None
                    else None
                ),
                response_guard_delay_by_phase_key_ms=_int_mapping(
                    section, "response_guard_delay_by_phase_key_ms"
                ),
                response_guard_delay_by_class_ms=_int_mapping(
                    section, "response_guard_delay_by_class_ms"
                ),
                response_guard_classes=(
                    {str(value) for value in section["response_guard_classes"]}
                    if section.get("response_guard_classes") is not None
                    else None
                ),
                response_guard_temp_limit_c=(
                    float(section["response_guard_temp_limit_c"])
                    if section.get("response_guard_temp_limit_c") is not None
                    else None
                ),
                response_guard_min_headroom_c=(
                    float(section["response_guard_min_headroom_c"])
                    if section.get("response_guard_min_headroom_c") is not None
                    else None
                ),
                response_guard_min_temp_change_c=(
                    float(section["response_guard_min_temp_change_c"])
                    if section.get("response_guard_min_temp_change_c") is not None
                    else None
                ),
                response_guard_min_slope_c_per_sec=(
                    float(section["response_guard_min_slope_c_per_sec"])
                    if section.get("response_guard_min_slope_c_per_sec") is not None
                    else None
                ),
                response_guard_window_sec=(
                    float(section["response_guard_window_sec"])
                    if section.get("response_guard_window_sec") is not None
                    else None
                ),
                phase_guard_delay_ms=(
                    int(section["phase_guard_delay_ms"])
                    if section.get("phase_guard_delay_ms") is not None
                    else None
                ),
                phase_guard_classes=(
                    {str(value) for value in section["phase_guard_classes"]}
                    if section.get("phase_guard_classes") is not None
                    else None
                ),
                phase_guard_after_classes={
                    str(value) for value in section.get("phase_guard_after_classes", [])
                },
                phase_guard_min_current_temp_c=(
                    float(section["phase_guard_min_current_temp_c"])
                    if section.get("phase_guard_min_current_temp_c") is not None
                    else None
                ),
                phase_guard_min_headroom_c=(
                    float(section["phase_guard_min_headroom_c"])
                    if section.get("phase_guard_min_headroom_c") is not None
                    else None
                ),
                phase_guard_min_total_debt_c_s=(
                    float(section["phase_guard_min_total_debt_c_s"])
                    if section.get("phase_guard_min_total_debt_c_s") is not None
                    else None
                ),
                phase_guard_min_recent_debt_c_s=(
                    float(section["phase_guard_min_recent_debt_c_s"])
                    if section.get("phase_guard_min_recent_debt_c_s") is not None
                    else None
                ),
                phase_guard_min_temp_change_c=(
                    float(section["phase_guard_min_temp_change_c"])
                    if section.get("phase_guard_min_temp_change_c") is not None
                    else None
                ),
                phase_guard_min_slope_c_per_sec=(
                    float(section["phase_guard_min_slope_c_per_sec"])
                    if section.get("phase_guard_min_slope_c_per_sec") is not None
                    else None
                ),
                phase_guard_phase_keys={
                    str(value) for value in section.get("phase_guard_phase_keys", [])
                },
                phase_guard_after_phase_keys={
                    str(value)
                    for value in section.get("phase_guard_after_phase_keys", [])
                },
                phase_guards=_phase_guard_configs(section),
                hysteresis_classes={
                    str(value) for value in section.get("hysteresis_classes", [])
                },
                hysteresis_release_temp_c=(
                    float(section["hysteresis_release_temp_c"])
                    if section.get("hysteresis_release_temp_c") is not None
                    else None
                ),
                hysteresis_release_debt_c_s=(
                    float(section["hysteresis_release_debt_c_s"])
                    if section.get("hysteresis_release_debt_c_s") is not None
                    else None
                ),
                hysteresis_delay_ms=(
                    int(section["hysteresis_delay_ms"])
                    if section.get("hysteresis_delay_ms") is not None
                    else None
                ),
                always_admit_classes={
                    str(value) for value in section.get("always_admit_classes", [])
                },
                cooling_admit_classes={
                    str(value) for value in section.get("cooling_admit_classes", [])
                },
                cooling_admit_temp_limit_c=(
                    float(section["cooling_admit_temp_limit_c"])
                    if section.get("cooling_admit_temp_limit_c") is not None
                    else None
                ),
                cooling_admit_max_slope_c_per_sec=(
                    float(section["cooling_admit_max_slope_c_per_sec"])
                    if section.get("cooling_admit_max_slope_c_per_sec") is not None
                    else None
                ),
                cooling_admit_after_classes={
                    str(value) for value in section.get("cooling_admit_after_classes", [])
                },
                job_costs={
                    str(key): float(value)
                    for key, value in _config_section(section, "job_costs").items()
                },
            )
        )
    if normalized in {"thermal-headroom-mpc", "thermal-mpc", "mpc"}:
        section = _config_section(config, "thermal_headroom_mpc")
        return ThermalHeadroomMpcPolicy(
            ThermalHeadroomMpcConfig(
                safe_temp_limit_c=float(section.get("safe_temp_limit_c", 82.0)),
                default_action_temp_rise_c=float(
                    section.get("default_action_temp_rise_c", 0.5)
                ),
                action_temp_rise_by_class_c=_float_mapping(
                    section,
                    "action_temp_rise_by_class_c",
                ),
                action_temp_rise_by_phase_key_c=_float_mapping(
                    section,
                    "action_temp_rise_by_phase_key_c",
                ),
                default_job_cost_c=float(section.get("default_job_cost_c", 0.2)),
                job_costs=_float_mapping(section, "job_costs"),
                debt_penalty_coeff=float(section.get("debt_penalty_coeff", 0.005)),
                min_delay_ms=int(section.get("min_delay_ms", 250)),
                max_delay_ms=int(section.get("max_delay_ms", 1500)),
                decode_value_c=float(section.get("decode_value_c", 0.35)),
                unlock_prefill_value_c=float(
                    section.get("unlock_prefill_value_c", 0.90)
                ),
                nonfinal_prefill_value_c=float(
                    section.get("nonfinal_prefill_value_c", 0.25)
                ),
                slo_urgency_value_c=float(section.get("slo_urgency_value_c", 0.0)),
                slo_urgency_wait_ms=_optional_float(section, "slo_urgency_wait_ms"),
                slo_urgency_classes=_string_set(section, "slo_urgency_classes")
                or {"decode"},
                slo_urgency_max_recent_debt_c_s=_optional_float(
                    section,
                    "slo_urgency_max_recent_debt_c_s",
                ),
                slo_urgency_max_total_debt_c_s=_optional_float(
                    section,
                    "slo_urgency_max_total_debt_c_s",
                ),
                slo_urgency_min_predicted_headroom_c=_optional_float(
                    section,
                    "slo_urgency_min_predicted_headroom_c",
                ),
                slo_urgency_recent_debt_taper_c_s=_optional_float(
                    section,
                    "slo_urgency_recent_debt_taper_c_s",
                ),
                slo_urgency_total_debt_taper_c_s=_optional_float(
                    section,
                    "slo_urgency_total_debt_taper_c_s",
                ),
                slo_urgency_headroom_taper_c=_optional_float(
                    section,
                    "slo_urgency_headroom_taper_c",
                ),
                debt_soft_cap_c_s=float(section.get("debt_soft_cap_c_s", 45.0)),
                soft_debt_guard_classes=_string_set(
                    section,
                    "soft_debt_guard_classes",
                ),
                soft_debt_guard_debt_source=str(
                    section.get("soft_debt_guard_debt_source", "total")
                ),
                decode_classes=_string_set(section, "decode_classes") or {"decode"},
                unlock_prefill_classes=_string_set(
                    section,
                    "unlock_prefill_classes",
                ),
                unlock_prefill_phase_keys=_string_set(
                    section,
                    "unlock_prefill_phase_keys",
                ),
            )
        )
    raise ValueError(f"Unsupported replay policy: {policy_name}")


def job_from_event(
    event: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> JobDescriptor:
    metadata_raw = event.get("metadata_json")
    event_metadata = json.loads(metadata_raw) if metadata_raw else {}
    return JobDescriptor(
        job_id=event.get("job_id"),
        workload_name=event.get("workload_name"),
        workload_class=event.get("workload_class"),
        batch_size=event.get("batch_size"),
        concurrency=event.get("concurrency"),
        metadata={**event_metadata, **(metadata or {})},
    )


def state_at_event(
    samples_before_event: list[dict[str, Any]],
    event_ts_ns: int,
    config: dict[str, Any],
) -> SystemState:
    predictor_config = _config_section(config, "thermal_credit")
    if not predictor_config:
        predictor_config = _config_section(config, "thermal_headroom_mpc")
    horizon_sec = float(predictor_config.get("horizon_sec", 30.0))
    history_sec = float(predictor_config.get("history_sec", 60.0))
    uncertainty_margin_c = float(predictor_config.get("uncertainty_margin_c", 2.0))
    min_history_samples = int(predictor_config.get("min_history_samples", 5))
    min_history_sec = float(predictor_config.get("min_history_sec", 10.0))
    max_warming_slope_c_per_sec = float(
        predictor_config.get("max_warming_slope_c_per_sec", 0.25)
    )
    debt_threshold_c = float(predictor_config.get("debt_threshold_c", 75.0))
    debt_window_sec = float(predictor_config.get("debt_window_sec", 120.0))
    response_window_sec = float(predictor_config.get("response_guard_window_sec", 4.0))

    latest = samples_before_event[-1] if samples_before_event else {}
    current_temp_c = (
        float(latest["temperature_gpu_c"])
        if latest.get("temperature_gpu_c") is not None
        else None
    )
    current_temp_limit_c = (
        float(predictor_config["current_temp_limit_c"])
        if predictor_config.get("current_temp_limit_c") is not None
        else None
    )
    recent_temp_change_c = recent_temperature_change_c(
        samples_before_event,
        window_sec=response_window_sec,
        end_ts_ns=event_ts_ns,
    )
    prediction = predict_temperature_from_samples(
        samples_before_event,
        horizon_sec=horizon_sec,
        history_sec=history_sec,
        uncertainty_margin_c=uncertainty_margin_c,
        min_history_samples=min_history_samples,
        min_history_sec=min_history_sec,
        max_warming_slope_c_per_sec=max_warming_slope_c_per_sec,
    )
    return SystemState(
        ts_ns=event_ts_ns,
        gpu_uuid=latest.get("gpu_uuid"),
        current_temp_c=current_temp_c,
        predicted_temp_c=prediction.predicted_temp_c if prediction else None,
        uncertainty_c=prediction.uncertainty_c if prediction else None,
        throttle_active=bool(latest.get("throttle_active") == 1),
        thermal_debt_c_s=thermal_debt_c_s(samples_before_event, threshold_c=debt_threshold_c),
        metadata={
            "temperature_slope_c_per_sec": prediction.slope_c_per_sec
            if prediction
            else None,
            "recent_thermal_debt_c_s": thermal_debt_c_s(
                samples_before_event,
                threshold_c=debt_threshold_c,
                window_sec=debt_window_sec,
                end_ts_ns=event_ts_ns,
            ),
            "thermal_debt_window_sec": debt_window_sec,
            "recent_temperature_change_c": recent_temp_change_c,
            "recent_temperature_slope_c_per_sec": (
                recent_temp_change_c / response_window_sec
                if recent_temp_change_c is not None and response_window_sec > 0
                else None
            ),
            "temperature_response_window_sec": response_window_sec,
            "current_temp_headroom_c": (
                current_temp_limit_c - current_temp_c
                if current_temp_limit_c is not None and current_temp_c is not None
                else None
            ),
        },
    )


def record_decision(
    *,
    policy_name: str,
    state: SystemState,
    job: JobDescriptor,
    decision: ControlDecision,
) -> ControllerDecisionRecord:
    return ControllerDecisionRecord(
        ts_ns=state.ts_ns,
        policy_name=policy_name,
        decision=decision.decision,
        gpu_uuid=state.gpu_uuid,
        job_id=job.job_id,
        delay_ms=decision.delay_ms,
        predicted_temp_c=state.predicted_temp_c,
        thermal_credit_c=decision.metadata.get("credit_c"),
        thermal_debt_c_s=state.thermal_debt_c_s,
        reason=decision.reason,
        metadata={
            **decision.metadata,
            "workload_class": job.workload_class,
            "phase_key": job.metadata.get("phase_key"),
            "phase_job_index": job.metadata.get("phase_job_index"),
            "previous_phase_class": job.metadata.get("previous_phase_class"),
            "previous_phase_key": job.metadata.get("previous_phase_key"),
            "request_id": job.metadata.get("request_id"),
            "request_wait_ms": job.metadata.get("request_wait_ms"),
            "request_age_ms": job.metadata.get("request_age_ms"),
            "phase_type": job.metadata.get("phase_type"),
            "phase_index": job.metadata.get("phase_index"),
            "current_temp_c": state.current_temp_c,
            "temperature_slope_c_per_sec": state.metadata.get(
                "temperature_slope_c_per_sec"
            ),
            "recent_thermal_debt_c_s": state.metadata.get(
                "recent_thermal_debt_c_s"
            ),
            "thermal_debt_window_sec": state.metadata.get(
                "thermal_debt_window_sec"
            ),
            "recent_temperature_change_c": state.metadata.get(
                "recent_temperature_change_c"
            ),
            "recent_temperature_slope_c_per_sec": state.metadata.get(
                "recent_temperature_slope_c_per_sec"
            ),
            "temperature_response_window_sec": state.metadata.get(
                "temperature_response_window_sec"
            ),
            "current_temp_headroom_c": state.metadata.get(
                "current_temp_headroom_c"
            ),
        },
    )


def replay_control(
    *,
    db_path: Path,
    run_id: str,
    policy_name: str,
    config_path: Path | None,
    out_dir: Path,
    temperature_offset_c: float = 0.0,
) -> ReplayResult:
    config = load_yaml(config_path) if config_path else {}
    policy = build_policy(policy_name, config)
    replay_policy_name = _replay_policy_name(
        policy.name,
        temperature_offset_c=temperature_offset_c,
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    with connect(db_path) as conn:
        initialize_schema(conn)
        resolved_run_id = resolve_run_id(conn, run_id)
        run = get_run(conn, resolved_run_id)
        samples = fetch_gpu_samples(conn, resolved_run_id)
        events = fetch_workload_events(conn, resolved_run_id)

        decisions: list[ControllerDecisionRecord] = []
        sample_cursor = 0
        phase_history = PhaseHistoryTracker()
        job_events = [event for event in events if event.get("event_type") == "job_start"]
        for event in job_events:
            event_ts_ns = int(event["ts_ns"])
            while sample_cursor < len(samples) and int(samples[sample_cursor]["ts_ns"]) <= event_ts_ns:
                sample_cursor += 1
            visible_samples = _offset_gpu_sample_temps(
                samples[:sample_cursor],
                temperature_offset_c=temperature_offset_c,
            )
            phase_context = phase_history.context_for_job(
                job_id=event.get("job_id"),
                workload_class=event.get("workload_class"),
            )
            job = job_from_event(
                event,
                {
                    "phase_key": phase_context.phase_key,
                    "phase_job_index": phase_context.phase_job_index,
                    "previous_phase_class": phase_context.previous_phase_class,
                    "previous_phase_key": phase_context.previous_phase_key,
                },
            )
            state = state_at_event(visible_samples, event_ts_ns, config)
            decision = policy.decide(state, job)
            decisions.append(
                record_decision(
                    policy_name=replay_policy_name,
                    state=state,
                    job=job,
                    decision=decision,
                )
            )

        delete_controller_decisions(conn, resolved_run_id, replay_policy_name)
        insert_controller_decisions(conn, resolved_run_id, decisions)
        conn.commit()

    admitted_count = sum(1 for decision in decisions if decision.decision == "admit")
    delayed_count = sum(1 for decision in decisions if decision.decision == "delay")
    summary = {
        "run_id": resolved_run_id,
        "run_name": run["run_name"],
        "policy_name": replay_policy_name,
        "base_policy_name": policy.name,
        "temperature_offset_c": temperature_offset_c,
        "decision_count": len(decisions),
        "admitted_count": admitted_count,
        "delayed_count": delayed_count,
        "delay_rate": delayed_count / len(decisions) if decisions else 0.0,
    }
    decision_rows = _replay_decision_rows(decisions)
    (out_dir / "replay_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (out_dir / "replay_decisions.json").write_text(
        json.dumps({"decisions": decision_rows}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (out_dir / "replay_summary.md").write_text(
        "\n".join(
            [
                f"# Replay Summary: {policy.name}",
                "",
                f"- Run ID: `{resolved_run_id}`",
                f"- Replay policy: `{replay_policy_name}`",
                f"- Temperature offset: {temperature_offset_c:.3f} C",
                f"- Decisions: {len(decisions)}",
                f"- Admitted: {admitted_count}",
                f"- Delayed: {delayed_count}",
                f"- Delay rate: {summary['delay_rate']:.3f}",
                "",
                "## Decisions",
                "",
                "| Job | Class | Phase key | Decision | Delay ms | Current C | "
                "Action rise C | Action credit C | Debt C*s | Reason |",
                "|---|---|---|---|---:|---:|---:|---:|---:|---|",
                *[
                    "| {job_id} | {workload_class} | {phase_key} | {decision} | "
                    "{delay_ms} | {current_temp_c} | {action_temp_rise_c} | "
                    "{action_credit_c} | {thermal_debt_c_s} | {reason} |".format(
                        **{
                            **row,
                            "current_temp_c": _fmt_optional(
                                row["current_temp_c"]
                            ),
                            "action_temp_rise_c": _fmt_optional(
                                row["action_temp_rise_c"]
                            ),
                            "action_credit_c": _fmt_optional(
                                row["action_credit_c"]
                            ),
                            "thermal_debt_c_s": _fmt_optional(
                                row["thermal_debt_c_s"]
                            ),
                        }
                    )
                    for row in decision_rows
                ],
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    return ReplayResult(
        run_id=resolved_run_id,
        policy_name=replay_policy_name,
        decision_count=len(decisions),
        admitted_count=admitted_count,
        delayed_count=delayed_count,
        out_dir=out_dir,
    )


def _offset_gpu_sample_temps(
    samples: list[dict[str, Any]],
    *,
    temperature_offset_c: float,
) -> list[dict[str, Any]]:
    if temperature_offset_c == 0:
        return samples
    offset_samples: list[dict[str, Any]] = []
    for sample in samples:
        offset_sample = dict(sample)
        if offset_sample.get("temperature_gpu_c") is not None:
            offset_sample["temperature_gpu_c"] = (
                float(offset_sample["temperature_gpu_c"]) + temperature_offset_c
            )
        offset_samples.append(offset_sample)
    return offset_samples


def _replay_policy_name(policy_name: str, *, temperature_offset_c: float) -> str:
    if temperature_offset_c == 0:
        return policy_name
    sign = "p" if temperature_offset_c > 0 else "m"
    magnitude = f"{abs(temperature_offset_c):g}".replace(".", "p")
    return f"{policy_name}-temp-offset-{sign}{magnitude}c"


def _replay_decision_rows(
    decisions: list[ControllerDecisionRecord],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for decision in decisions:
        metadata = decision.metadata
        rows.append(
            {
                "ts_ns": decision.ts_ns,
                "job_id": decision.job_id,
                "workload_class": metadata.get("workload_class"),
                "phase_key": metadata.get("phase_key"),
                "decision": decision.decision,
                "delay_ms": decision.delay_ms or 0,
                "current_temp_c": metadata.get("current_temp_c"),
                "phase_predicted_temp_c": metadata.get("phase_predicted_temp_c"),
                "horizon_predicted_temp_c": metadata.get("horizon_predicted_temp_c"),
                "action_temp_rise_c": metadata.get("action_temp_rise_c"),
                "action_credit_c": metadata.get("action_credit_c"),
                "job_cost_c": metadata.get("job_cost_c"),
                "value_credit_c": metadata.get("value_credit_c"),
                "debt_penalty_c": metadata.get("debt_penalty_c"),
                "thermal_debt_c_s": decision.thermal_debt_c_s,
                "recent_thermal_debt_c_s": metadata.get("recent_thermal_debt_c_s"),
                "reason": decision.reason,
            }
        )
    return rows


def _fmt_optional(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.3f}"
