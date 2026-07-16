from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from locality.policy_replay import ReplayPolicy, _shareable_path_label
from locality.trace_check import RAW_TEXT_KEYS, SECRET_PATTERNS

ValidationPolicy = ReplayPolicy | Literal["resume-aware-locality-lease"]
ValidationVerdict = Literal[
    "confirmed",
    "confirmed_refinement",
    "partially_confirmed",
    "failed",
    "inconclusive",
]


@dataclass(frozen=True)
class PolicyValidationObservation:
    policy: ValidationPolicy
    lease_ms: int | None
    min_prefix_tokens: int | None
    session_worker_switch_count: int | None
    worker_distribution_imbalance: int | None
    locality_hit_ratio: float | None
    ttft_p50_ms: float | None
    ttft_p95_ms: float | None
    warm_ttft_p50_ms: float | None
    useful_tokens_per_sec: float | None
    estimated_cold_prefix_recompute_tokens: int | None
    estimated_worker_prefix_cache_value_tokens: int | None


@dataclass(frozen=True)
class PolicyValidationPlannedRefinement:
    policy: ValidationPolicy
    lease_ms: int | None
    min_prefix_tokens: int | None
    status: str | None
    reason: str | None


@dataclass(frozen=True)
class PolicyValidationLedger:
    prediction_path: Path
    validation_path: Path
    out_dir: Path
    prediction_scenario: str | None
    predicted_policy: ValidationPolicy
    predicted_lease_ms: int | None
    prediction_context_phase_signals: dict[str, Any] | None
    planned_refinement: PolicyValidationPlannedRefinement | None
    observed_winner: PolicyValidationObservation | None
    observations: tuple[PolicyValidationObservation, ...]
    verdict: ValidationVerdict
    reason: str


def run_policy_validation_ledger(
    *,
    prediction_path: Path,
    validation_path: Path,
    out_dir: Path,
    prediction_scenario: str | None = None,
) -> PolicyValidationLedger:
    prediction = _load_json(prediction_path)
    validation = _load_json(validation_path)
    _raise_for_unsafe_validation_inputs(
        prediction=prediction,
        validation=validation,
    )
    predicted_policy, predicted_lease_ms = _predicted_policy_from_report(
        prediction,
        scenario_name=prediction_scenario,
    )
    prediction_context_phase_signals = _prediction_context_phase_signals(
        prediction,
        scenario_name=prediction_scenario,
    )
    planned_refinement = _planned_refinement_from_report(
        prediction,
        scenario_name=prediction_scenario,
    )
    observations = _observations_from_validation(validation)
    observed_winner = _select_observed_winner(observations)
    verdict, reason = _validation_verdict(
        predicted_policy=predicted_policy,
        predicted_lease_ms=predicted_lease_ms,
        planned_refinement=planned_refinement,
        observed_winner=observed_winner,
        observations=observations,
    )
    ledger = PolicyValidationLedger(
        prediction_path=prediction_path,
        validation_path=validation_path,
        out_dir=out_dir,
        prediction_scenario=prediction_scenario,
        predicted_policy=predicted_policy,
        predicted_lease_ms=predicted_lease_ms,
        prediction_context_phase_signals=prediction_context_phase_signals,
        planned_refinement=planned_refinement,
        observed_winner=observed_winner,
        observations=observations,
        verdict=verdict,
        reason=reason,
    )
    write_policy_validation_ledger(ledger)
    return ledger


def write_policy_validation_ledger(ledger: PolicyValidationLedger) -> None:
    ledger.out_dir.mkdir(parents=True, exist_ok=True)
    payload = policy_validation_ledger_to_dict(ledger)
    (ledger.out_dir / "policy_validation_ledger.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (ledger.out_dir / "policy_validation_ledger.md").write_text(
        render_policy_validation_ledger_markdown(ledger),
        encoding="utf-8",
    )


def policy_validation_ledger_to_dict(ledger: PolicyValidationLedger) -> dict[str, Any]:
    return {
        "schema": "locality-policy-validation-ledger-v1",
        "prediction_path": _shareable_path_label(
            ledger.prediction_path,
            placeholder="<redacted-prediction-path>",
        ),
        "validation_path": _shareable_path_label(
            ledger.validation_path,
            placeholder="<redacted-validation-evidence>",
        ),
        "prediction_scenario": ledger.prediction_scenario,
        "prediction": {
            "policy": ledger.predicted_policy,
            "lease_ms": ledger.predicted_lease_ms,
            "label": _policy_label(ledger.predicted_policy, ledger.predicted_lease_ms),
        },
        "prediction_context_phase_signals": ledger.prediction_context_phase_signals,
        "planned_refinement": (
            _planned_refinement_to_dict(ledger.planned_refinement)
            if ledger.planned_refinement is not None
            else None
        ),
        "observed_winner": (
            _observation_to_dict(ledger.observed_winner)
            if ledger.observed_winner is not None
            else None
        ),
        "verdict": ledger.verdict,
        "reason": ledger.reason,
        "observations": [_observation_to_dict(item) for item in ledger.observations],
        "validation_metrics": _validation_metric_summary(ledger),
        "privacy": {
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
            "report_fields": "policy labels, routing metrics, latency summaries, and token rates only",
        },
    }


def render_policy_validation_ledger_markdown(ledger: PolicyValidationLedger) -> str:
    predicted_label = _policy_label(ledger.predicted_policy, ledger.predicted_lease_ms)
    observed_label = (
        _observation_label(ledger.observed_winner)
        if ledger.observed_winner is not None
        else "none"
    )
    planned_refinement_label = (
        _planned_refinement_label(ledger.planned_refinement)
        if ledger.planned_refinement is not None
        else None
    )
    lines = [
        "# Locality Policy Validation Ledger",
        "",
        "Prediction report: `"
        + _shareable_path_label(
            ledger.prediction_path,
            placeholder="<redacted-prediction-path>",
        )
        + "`",
        "Validation evidence: `"
        + _shareable_path_label(
            ledger.validation_path,
            placeholder="<redacted-validation-evidence>",
        )
        + "`",
        *(
            [f"Prediction scenario: `{ledger.prediction_scenario}`"]
            if ledger.prediction_scenario is not None
            else []
        ),
        "",
        "## Verdict",
        "",
        f"**{ledger.verdict}**",
        "",
        f"Predicted winner: `{predicted_label}`",
        *(
            [f"Planned refinement: `{planned_refinement_label}`"]
            if planned_refinement_label is not None
            else []
        ),
        f"Observed winner: `{observed_label}`",
        "",
        ledger.reason,
        "",
        "## Observed Policy Metrics",
        "",
        (
            "| Policy | Switches | Imbalance | Prefix hit ratio | "
            "TTFT p50 | TTFT p95 | Warm TTFT p50 | Tokens/sec |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for observation in ledger.observations:
        lines.append(
            f"| {_observation_label(observation)} | "
            f"{_format_optional_int(observation.session_worker_switch_count)} | "
            f"{_format_optional_int(observation.worker_distribution_imbalance)} | "
            f"{_format_optional_float(observation.locality_hit_ratio)} | "
            f"{_format_optional_float(observation.ttft_p50_ms)} | "
            f"{_format_optional_float(observation.ttft_p95_ms)} | "
            f"{_format_optional_float(observation.warm_ttft_p50_ms)} | "
            f"{_format_optional_float(observation.useful_tokens_per_sec)} |"
        )

    metric_summary = _validation_metric_summary(ledger)
    metric_deltas = [
        item
        for item in _list_value(metric_summary.get("baseline_deltas"))
        if isinstance(item, dict)
    ]
    lines.extend(
        [
            "",
            "## Validation Deltas",
            "",
            f"Direction: `{metric_summary['delta_direction']}`.",
            "",
            (
                "| Baseline | Prefix hit | Warm TTFT | p95 TTFT | Tokens/sec | "
                "Switches | Imbalance |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for item in metric_deltas:
        lines.append(
            "| {baseline} | {prefix} | {warm} | {ttft} | {tps} | {switches} | {imbalance} |".format(
                baseline=item.get("baseline_label"),
                prefix=_format_delta(item.get("locality_hit_ratio_delta")),
                warm=_format_delta(item.get("warm_ttft_p50_ms_delta")),
                ttft=_format_delta(item.get("ttft_p95_ms_delta")),
                tps=_format_delta(item.get("useful_tokens_per_sec_delta")),
                switches=_format_delta(item.get("session_worker_switch_count_delta")),
                imbalance=_format_delta(item.get("worker_distribution_imbalance_delta")),
            )
        )

    if ledger.prediction_context_phase_signals is not None:
        phase = ledger.prediction_context_phase_signals
        lines.extend(
            [
                "",
                "## Prediction Context Phase Signals",
                "",
                "| Signal | Value |",
                "|---|---:|",
                f"| Distinct context phases | {phase.get('phase_count')} |",
                f"| Same-session phase shifts | {phase.get('phase_shift_count')} |",
                f"| Phase-entry prefix tokens | {phase.get('phase_entry_prefix_tokens')} |",
                f"| Cache-hot follow-up prefix tokens | {phase.get('cache_hot_followup_prefix_tokens')} |",
                f"| Prefill-bound proxy rows | {phase.get('prefill_bound_proxy_row_count')} |",
                f"| Decode-bound proxy rows | {phase.get('decode_bound_proxy_row_count')} |",
                f"| Response-cache saved token proxy | {phase.get('response_cache_saved_tokens_proxy')} |",
                f"| Missed duplicate-response token proxy | {phase.get('response_cache_missed_duplicate_tokens_proxy')} |",
                f"| Compaction opportunity tokens | {phase.get('compaction_opportunity_tokens')} |",
            ]
        )

    lines.extend(
        [
            "",
            "## Privacy",
            "",
            (
                "This ledger joins a replay prediction to live or recorded probe metrics. "
                "It does not include prompts, completions, tool outputs, code, logs, secrets, "
                "or customer text."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _raise_for_unsafe_validation_inputs(
    *,
    prediction: dict[str, Any],
    validation: dict[str, Any],
) -> None:
    findings = [
        *_raw_text_and_secret_findings(prediction, path="prediction"),
        *_raw_text_and_secret_findings(validation, path="validation"),
    ]
    if findings:
        raise ValueError(
            "validation ledger input contains raw text or secret-like fields: "
            + "; ".join(findings[:5])
        )


def _predicted_policy_from_report(
    payload: dict[str, Any],
    *,
    scenario_name: str | None = None,
) -> tuple[ValidationPolicy, int | None]:
    schema = str(payload.get("schema") or "")
    if schema == "locality-policy-sweep-v1":
        recommendation = _dict_value(payload.get("recommendation"))
        return (
            _coerce_policy(recommendation.get("preferred_policy")),
            _optional_int(recommendation.get("preferred_lease_ms")),
        )
    if schema == "locality-policy-autotune-v1":
        recommendation = _dict_value(payload.get("recommendation"))
        return (
            _coerce_policy(recommendation.get("preferred_policy")),
            _optional_int(recommendation.get("lease_ms")),
        )
    if schema == "locality-autolocality-best-policy-v1":
        policy = _dict_value(payload.get("policy"))
        return (
            _coerce_policy(policy.get("replay_policy") or policy.get("policy_name")),
            _optional_int(policy.get("lease_ms")),
        )
    if schema == "locality-autolocality-suite-v1":
        scenario = _prediction_scenario_from_autolocality_suite(
            payload,
            scenario_name=scenario_name,
        )
        winner = _dict_value(scenario.get("winner"))
        return (
            _coerce_policy(winner.get("replay_policy") or winner.get("policy_name")),
            _optional_int(winner.get("lease_ms")),
        )
    if schema == "locality-policy-replay-lab-v1":
        recommendation = _dict_value(payload.get("recommendation"))
        return _coerce_policy(recommendation.get("preferred_policy")), None
    if schema == "locality-policy-discovery-suite-v1":
        scenarios = _list_value(payload.get("scenarios"))
        if len(scenarios) != 1:
            raise ValueError(
                "validation ledger needs a single-scenario prediction; use a replay or sweep report"
            )
        scenario = _dict_value(scenarios[0])
        winner = _dict_value(scenario.get("winner"))
        return _coerce_policy(winner.get("policy")), _optional_int(winner.get("lease_ms"))
    raise ValueError(f"unsupported prediction schema: {schema or '<missing>'}")


def _planned_refinement_from_report(
    payload: dict[str, Any],
    *,
    scenario_name: str | None = None,
) -> PolicyValidationPlannedRefinement | None:
    scoped_payload = _prediction_scope(payload, scenario_name=scenario_name)
    pause_resume = _dict_value(scoped_payload.get("pause_resume_validation"))
    if pause_resume.get("include_in_live_plan") is not True:
        return None
    candidate = _dict_value(pause_resume.get("candidate"))
    if not candidate:
        return None
    return PolicyValidationPlannedRefinement(
        policy=_coerce_policy(candidate.get("replay_policy") or candidate.get("policy_name")),
        lease_ms=_optional_int(candidate.get("lease_ms")),
        min_prefix_tokens=_optional_int(candidate.get("min_prefix_tokens")),
        status=_optional_str(pause_resume.get("status")),
        reason=_optional_str(pause_resume.get("why")),
    )


def _prediction_scope(
    payload: dict[str, Any],
    *,
    scenario_name: str | None,
) -> dict[str, Any]:
    if str(payload.get("schema") or "") == "locality-autolocality-suite-v1":
        return _prediction_scenario_from_autolocality_suite(
            payload,
            scenario_name=scenario_name,
        )
    return payload


def _prediction_context_phase_signals(
    payload: dict[str, Any],
    *,
    scenario_name: str | None = None,
) -> dict[str, Any] | None:
    signals = payload.get("context_phase_signals")
    if isinstance(signals, dict):
        return _shareable_context_phase_signals(signals)
    if str(payload.get("schema") or "") == "locality-autolocality-suite-v1":
        scenario = _prediction_scenario_from_autolocality_suite(
            payload,
            scenario_name=scenario_name,
        )
        scenario_signals = scenario.get("context_phase_signals")
        if isinstance(scenario_signals, dict):
            return _shareable_context_phase_signals(scenario_signals)
    return None


def _shareable_context_phase_signals(signals: dict[str, Any]) -> dict[str, Any]:
    allowed_keys = (
        "phase_key_source",
        "phase_count",
        "phase_shift_count",
        "phase_shift_session_count",
        "phase_entry_prefix_tokens",
        "cache_hot_followup_row_count",
        "cache_hot_followup_prefix_tokens",
        "prefill_bound_proxy_row_count",
        "decode_bound_proxy_row_count",
        "response_cache_saved_tokens_proxy",
        "response_cache_missed_duplicate_tokens_proxy",
        "compaction_opportunity_tokens",
        "policy_opportunities",
        "signal_boundary",
    )
    return {key: signals.get(key) for key in allowed_keys if key in signals}


def _prediction_scenario_from_autolocality_suite(
    payload: dict[str, Any],
    *,
    scenario_name: str | None,
) -> dict[str, Any]:
    scenarios = [_dict_value(item) for item in _list_value(payload.get("scenarios"))]
    if not scenarios:
        raise ValueError("AutoLocality suite prediction has no scenarios")
    if scenario_name is None:
        if len(scenarios) == 1:
            return scenarios[0]
        names = ", ".join(str(scenario.get("name")) for scenario in scenarios)
        raise ValueError(
            "AutoLocality suite predictions require --scenario when multiple "
            f"scenarios are present: {names}"
        )
    for scenario in scenarios:
        if str(scenario.get("name")) == scenario_name:
            return scenario
    raise ValueError(f"scenario {scenario_name!r} not found in AutoLocality suite prediction")


def _observations_from_validation(payload: dict[str, Any]) -> tuple[PolicyValidationObservation, ...]:
    summaries = payload.get("summaries")
    if isinstance(summaries, dict):
        return tuple(
            _observation_from_summary(policy_name, _dict_value(summary))
            for policy_name, summary in sorted(summaries.items())
        )

    observations = payload.get("observations")
    if isinstance(observations, list):
        return tuple(
            _observation_from_summary(
                str(_dict_value(item).get("policy") or _dict_value(item).get("label") or ""),
                _dict_value(item),
            )
            for item in observations
        )
    raise ValueError(
        "validation evidence must contain a summaries object or observations array"
    )


def _observation_from_summary(
    policy_name: str,
    summary: dict[str, Any],
) -> PolicyValidationObservation:
    policy = _coerce_policy(summary.get("policy") or policy_name)
    has_lease_parameters = policy in {
        "agent-locality-lease",
        "resume-aware-locality-lease",
    }
    return PolicyValidationObservation(
        policy=policy,
        lease_ms=_optional_int(summary.get("lease_ms")) if has_lease_parameters else None,
        min_prefix_tokens=(
            _summary_min_prefix_tokens(summary) if has_lease_parameters else None
        ),
        session_worker_switch_count=_optional_int(summary.get("session_worker_switch_count")),
        worker_distribution_imbalance=_worker_distribution_imbalance(summary),
        locality_hit_ratio=_optional_float(summary.get("expected_worker_prefix_hit_ratio")),
        ttft_p50_ms=_optional_float(summary.get("ttft_p50_ms")),
        ttft_p95_ms=_optional_float(summary.get("ttft_p95_ms")),
        warm_ttft_p50_ms=_optional_float(summary.get("warm_ttft_p50_ms")),
        useful_tokens_per_sec=_optional_float(summary.get("useful_tokens_per_sec")),
        estimated_cold_prefix_recompute_tokens=_optional_int(
            summary.get("estimated_cold_prefix_recompute_tokens")
        ),
        estimated_worker_prefix_cache_value_tokens=_optional_int(
            summary.get("estimated_worker_prefix_cache_value_tokens")
        ),
    )


def _select_observed_winner(
    observations: tuple[PolicyValidationObservation, ...],
) -> PolicyValidationObservation | None:
    if not observations:
        return None
    return min(observations, key=_observed_winner_rank)


def _observed_winner_rank(
    observation: PolicyValidationObservation,
) -> tuple[float, float, int, int, float, int]:
    return (
        -_float_or_negative_one(observation.locality_hit_ratio),
        _float_or_large(observation.warm_ttft_p50_ms),
        observation.session_worker_switch_count
        if observation.session_worker_switch_count is not None
        else 1_000_000,
        observation.worker_distribution_imbalance
        if observation.worker_distribution_imbalance is not None
        else 1_000_000,
        _float_or_large(observation.ttft_p95_ms),
        _policy_complexity_rank(observation),
    )


def _validation_verdict(
    *,
    predicted_policy: ValidationPolicy,
    predicted_lease_ms: int | None,
    planned_refinement: PolicyValidationPlannedRefinement | None,
    observed_winner: PolicyValidationObservation | None,
    observations: tuple[PolicyValidationObservation, ...],
) -> tuple[ValidationVerdict, str]:
    if observed_winner is None:
        return "inconclusive", "No validation observations were present."

    predicted_label = _policy_label(predicted_policy, predicted_lease_ms)
    observed_label = _observation_label(observed_winner)
    predicted_observation = _matching_observation(
        observations,
        policy=predicted_policy,
        lease_ms=predicted_lease_ms,
    )
    if predicted_observation is None:
        return (
            "inconclusive",
            f"Prediction `{predicted_label}` was not present in validation evidence.",
        )
    if _policy_matches_observation(
        observed_winner,
        policy=predicted_policy,
        lease_ms=predicted_lease_ms,
    ):
        return (
            "confirmed",
            (
                f"Replay predicted `{predicted_label}`, and validation selected "
                f"`{observed_label}` using locality hit ratio, warm TTFT, switches, and balance."
            ),
        )

    if planned_refinement is not None and _policy_matches_observation(
        observed_winner,
        policy=planned_refinement.policy,
        lease_ms=planned_refinement.lease_ms,
        min_prefix_tokens=planned_refinement.min_prefix_tokens,
    ):
        planned_label = _planned_refinement_label(planned_refinement)
        return (
            "confirmed_refinement",
            (
                f"Replay predicted `{predicted_label}`. AutoLocality's pause/resume "
                f"sidecar predeclared `{planned_label}` as an extra live validation arm, "
                f"and validation selected `{observed_label}`. Treat this as a live-selected "
                "refinement of the offline hypothesis, not proof that the original replay "
                "winner alone was sufficient."
            ),
        )

    if observed_winner.policy == predicted_policy:
        return (
            "partially_confirmed",
            (
                f"Replay predicted `{predicted_label}`. Validation favored the same policy family "
                f"as `{observed_label}`, but the lease duration differed or was not recorded."
            ),
        )

    predicted_hit_ratio = _float_or_negative_one(predicted_observation.locality_hit_ratio)
    winner_hit_ratio = _float_or_negative_one(observed_winner.locality_hit_ratio)
    if predicted_hit_ratio >= winner_hit_ratio and predicted_observation.session_worker_switch_count == (
        observed_winner.session_worker_switch_count
    ):
        return (
            "partially_confirmed",
            (
                f"Replay predicted `{predicted_label}`. Validation selected `{observed_label}`, "
                "but the predicted policy matched the winner on primary locality/switch metrics."
            ),
        )

    return (
        "failed",
        f"Replay predicted `{predicted_label}`, but validation selected `{observed_label}`.",
    )


def _matching_observation(
    observations: tuple[PolicyValidationObservation, ...],
    *,
    policy: ValidationPolicy,
    lease_ms: int | None,
    min_prefix_tokens: int | None = None,
) -> PolicyValidationObservation | None:
    policy_only_match: PolicyValidationObservation | None = None
    for observation in observations:
        if observation.policy != policy:
            continue
        lease_matches = lease_ms is None or observation.lease_ms in {None, lease_ms}
        min_prefix_matches = (
            min_prefix_tokens is None
            or observation.min_prefix_tokens in {None, min_prefix_tokens}
        )
        if lease_matches and min_prefix_matches:
            return observation
        policy_only_match = observation
    return policy_only_match


def _validation_metric_summary(ledger: PolicyValidationLedger) -> dict[str, Any]:
    predicted = _matching_observation(
        ledger.observations,
        policy=ledger.predicted_policy,
        lease_ms=ledger.predicted_lease_ms,
    )
    planned_refinement = (
        _matching_observation(
            ledger.observations,
            policy=ledger.planned_refinement.policy,
            lease_ms=ledger.planned_refinement.lease_ms,
            min_prefix_tokens=ledger.planned_refinement.min_prefix_tokens,
        )
        if ledger.planned_refinement is not None
        else None
    )
    subject = (
        ledger.observed_winner
        if ledger.verdict == "confirmed_refinement"
        else predicted
    )
    return {
        "delta_direction": (
            "selected_minus_baseline"
            if ledger.verdict == "confirmed_refinement"
            else "prediction_minus_baseline"
        ),
        "predicted_observation": (
            _observation_to_dict(predicted) if predicted is not None else None
        ),
        "planned_refinement_observation": (
            _observation_to_dict(planned_refinement)
            if planned_refinement is not None
            else None
        ),
        "selected_observation": (
            _observation_to_dict(subject) if subject is not None else None
        ),
        "baseline_deltas": (
            [
                _observation_delta(predicted=subject, baseline=baseline)
                for baseline in ledger.observations
                if baseline is not subject
            ]
            if subject is not None
            else []
        ),
    }


def _observation_delta(
    *,
    predicted: PolicyValidationObservation,
    baseline: PolicyValidationObservation,
) -> dict[str, Any]:
    return {
        "baseline_label": _observation_label(baseline),
        "locality_hit_ratio_delta": _optional_number_delta(
            predicted.locality_hit_ratio,
            baseline.locality_hit_ratio,
        ),
        "warm_ttft_p50_ms_delta": _optional_number_delta(
            predicted.warm_ttft_p50_ms,
            baseline.warm_ttft_p50_ms,
        ),
        "ttft_p95_ms_delta": _optional_number_delta(
            predicted.ttft_p95_ms,
            baseline.ttft_p95_ms,
        ),
        "useful_tokens_per_sec_delta": _optional_number_delta(
            predicted.useful_tokens_per_sec,
            baseline.useful_tokens_per_sec,
        ),
        "estimated_cold_prefix_recompute_tokens_delta": _optional_number_delta(
            predicted.estimated_cold_prefix_recompute_tokens,
            baseline.estimated_cold_prefix_recompute_tokens,
        ),
        "estimated_worker_prefix_cache_value_tokens_delta": _optional_number_delta(
            predicted.estimated_worker_prefix_cache_value_tokens,
            baseline.estimated_worker_prefix_cache_value_tokens,
        ),
        "resume_cold_prefix_recompute_tokens_delta": _optional_number_delta(
            predicted.estimated_cold_prefix_recompute_tokens,
            baseline.estimated_cold_prefix_recompute_tokens,
        ),
        "resume_warm_prefix_tokens_delta": _optional_number_delta(
            predicted.estimated_worker_prefix_cache_value_tokens,
            baseline.estimated_worker_prefix_cache_value_tokens,
        ),
        "session_worker_switch_count_delta": _optional_number_delta(
            predicted.session_worker_switch_count,
            baseline.session_worker_switch_count,
        ),
        "worker_distribution_imbalance_delta": _optional_number_delta(
            predicted.worker_distribution_imbalance,
            baseline.worker_distribution_imbalance,
        ),
    }


def _optional_number_delta(
    predicted: float | int | None,
    baseline: float | int | None,
) -> float | int | None:
    if predicted is None or baseline is None:
        return None
    delta = predicted - baseline
    return round(delta, 6) if isinstance(delta, float) else delta


def _policy_matches_observation(
    observation: PolicyValidationObservation,
    *,
    policy: ValidationPolicy,
    lease_ms: int | None,
    min_prefix_tokens: int | None = None,
) -> bool:
    if observation.policy != policy:
        return False
    lease_matches = lease_ms is None or observation.lease_ms in {None, lease_ms}
    min_prefix_matches = (
        min_prefix_tokens is None
        or observation.min_prefix_tokens in {None, min_prefix_tokens}
    )
    return lease_matches and min_prefix_matches


def _worker_distribution_imbalance(summary: dict[str, Any]) -> int | None:
    direct = _optional_int(summary.get("worker_distribution_imbalance"))
    if direct is not None:
        return direct
    counts = summary.get("upstream_counts") or summary.get("worker_counts")
    if not isinstance(counts, dict) or not counts:
        return None
    values = [_optional_int(value) for value in counts.values()]
    numeric = [value for value in values if value is not None]
    if not numeric:
        return None
    return max(numeric) - min(numeric)


def _observation_to_dict(observation: PolicyValidationObservation) -> dict[str, Any]:
    return {
        "label": _observation_label(observation),
        "policy": observation.policy,
        "lease_ms": observation.lease_ms,
        "min_prefix_tokens": observation.min_prefix_tokens,
        "session_worker_switch_count": observation.session_worker_switch_count,
        "worker_distribution_imbalance": observation.worker_distribution_imbalance,
        "locality_hit_ratio": observation.locality_hit_ratio,
        "ttft_p50_ms": observation.ttft_p50_ms,
        "ttft_p95_ms": observation.ttft_p95_ms,
        "warm_ttft_p50_ms": observation.warm_ttft_p50_ms,
        "useful_tokens_per_sec": observation.useful_tokens_per_sec,
        "estimated_cold_prefix_recompute_tokens": (
            observation.estimated_cold_prefix_recompute_tokens
        ),
        "estimated_worker_prefix_cache_value_tokens": (
            observation.estimated_worker_prefix_cache_value_tokens
        ),
    }


def _observation_label(observation: PolicyValidationObservation) -> str:
    return _policy_label(
        observation.policy,
        observation.lease_ms,
        observation.min_prefix_tokens,
    )


def _planned_refinement_to_dict(
    planned_refinement: PolicyValidationPlannedRefinement,
) -> dict[str, Any]:
    return {
        "label": _planned_refinement_label(planned_refinement),
        "policy": planned_refinement.policy,
        "lease_ms": planned_refinement.lease_ms,
        "min_prefix_tokens": planned_refinement.min_prefix_tokens,
        "source": "pause_resume_validation",
        "status": planned_refinement.status,
        "reason": planned_refinement.reason,
    }


def _planned_refinement_label(
    planned_refinement: PolicyValidationPlannedRefinement,
) -> str:
    return _policy_label(
        planned_refinement.policy,
        planned_refinement.lease_ms,
        planned_refinement.min_prefix_tokens,
    )


def _raw_text_and_secret_findings(value: Any, *, path: str) -> list[str]:
    findings: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            key_path = f"{path}.{key}"
            if key in RAW_TEXT_KEYS and not _allowed_structural_text_key(key, item):
                findings.append(f"{key_path}: raw-text field")
            findings.extend(_raw_text_and_secret_findings(item, path=key_path))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            findings.extend(_raw_text_and_secret_findings(item, path=f"{path}[{index}]"))
    elif isinstance(value, str):
        for pattern in SECRET_PATTERNS:
            if re.search(pattern, value):
                findings.append(f"{path}: secret-like string")
                break
    return findings


def _allowed_structural_text_key(key: str, value: Any) -> bool:
    return key == "outputs" and isinstance(value, dict)


def _policy_label(
    policy: ValidationPolicy,
    lease_ms: int | None,
    min_prefix_tokens: int | None = None,
) -> str:
    if policy == "agent-locality-lease" and lease_ms is not None:
        return f"{policy}@{lease_ms}ms"
    if policy == "resume-aware-locality-lease":
        label = f"{policy}@{lease_ms}ms" if lease_ms is not None else policy
        if min_prefix_tokens is not None:
            return f"{label}/min_prefix={min_prefix_tokens}"
        return label
    return policy


def _policy_complexity_rank(observation: PolicyValidationObservation) -> int:
    if observation.policy == "round-robin":
        return 0
    if observation.policy == "session-affinity":
        return 1
    if observation.policy == "prefix-aware-load-fallback":
        return 2
    if observation.policy == "agent-locality-lease":
        return 3
    if observation.policy == "resume-aware-locality-lease":
        return 4
    return 5


def _coerce_policy(value: Any) -> ValidationPolicy:
    if isinstance(value, str):
        normalized = value.strip().lower().replace("_", "-")
        if normalized in {
            "round-robin",
            "session-affinity",
            "prefix-aware-load-fallback",
            "agent-locality-lease",
            "resume-aware-locality-lease",
        }:
            return cast(ValidationPolicy, normalized)
        if normalized == "affinity":
            return "session-affinity"
    raise ValueError(f"unsupported policy: {value!r}")


def _dict_value(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return {}


def _list_value(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    return []


def _optional_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return int(stripped)
        except ValueError:
            return None
    return None


def _optional_str(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    return None


def _summary_min_prefix_tokens(summary: dict[str, Any]) -> int | None:
    direct = _optional_int(summary.get("agent_locality_min_prefix_tokens"))
    if direct is not None:
        return direct
    return _optional_int(summary.get("min_prefix_tokens"))


def _optional_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return float(stripped)
        except ValueError:
            return None
    return None


def _float_or_large(value: float | None) -> float:
    if value is None:
        return 1_000_000_000.0
    return value


def _float_or_negative_one(value: float | None) -> float:
    if value is None:
        return -1.0
    return value


def _format_optional_int(value: int | None) -> str:
    if value is None:
        return "n/a"
    return str(value)


def _format_optional_float(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}"


def _format_delta(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)
