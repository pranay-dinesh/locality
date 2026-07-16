from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean, median
from typing import Any, Literal, cast

from locality.policy_proof import (
    POLICY_ORDER,
    _load_comparison_summary,
    _shareable_evidence_member_label,
)
from locality.policy_replay import _shareable_path_label

REPEAT_SUMMARY_SCHEMA = "locality-agent-locality-repeat-summary-v1"
REPEAT_SUMMARY_JSON = "agent_locality_repeat_summary.json"
REPEAT_SUMMARY_MARKDOWN = "agent_locality_repeat_summary.md"
REPEAT_RESULTS_TSV = "agent_locality_repeat_results.tsv"

LOWER_IS_BETTER_METRICS = (
    "latency_p95_ms",
    "duration_sec",
    "session_worker_switch_count",
    "worker_request_imbalance",
    "estimated_prefill_token_imbalance",
    "estimated_cold_prefix_recompute_tokens",
)
HIGHER_IS_BETTER_METRICS = (
    "expected_worker_prefix_hit_ratio",
    "estimated_worker_prefix_cache_value_tokens",
    "useful_tokens_per_sec",
)
PROMOTION_STATUSES = ("repeatable-candidate", "candidate-with-variance")
ControlExpectation = Literal["auto", "negative-control"]


@dataclass(frozen=True)
class RepeatPolicyMetrics:
    policy: str
    session_worker_switch_count: int
    worker_request_imbalance: int
    expected_worker_prefix_hit_ratio: float
    estimated_cold_prefix_recompute_tokens: int
    estimated_worker_prefix_cache_value_tokens: int
    estimated_prefill_token_imbalance: int
    latency_p95_ms: float
    duration_sec: float
    useful_tokens_per_sec: float


@dataclass(frozen=True)
class RepeatRunObservation:
    index: int
    evidence_path: Path
    evidence_member: str
    model: str
    workload_shape: str
    sessions: int
    turns: int
    lease_ms: int
    min_prefix_tokens: int
    static_context_repetitions: int
    caveat: str
    policies: dict[str, RepeatPolicyMetrics]
    lease_vs_session_affinity: dict[str, dict[str, float | int | None]]
    lease_vs_round_robin: dict[str, dict[str, float | int | None]]
    lease_p95_rank: int
    lease_duration_rank: int


@dataclass(frozen=True)
class AgentLocalityRepeatSummary:
    evidence_paths: tuple[Path, ...]
    out_dir: Path
    expected_control: ControlExpectation
    runs: tuple[RepeatRunObservation, ...]
    common_context: dict[str, Any]
    caveats: tuple[str, ...]
    win_counts: dict[str, int]
    routing_mechanics: dict[str, int]
    delta_stats: dict[str, dict[str, dict[str, float | int | None]]]
    recommendation: dict[str, Any]
    control_assessment: dict[str, Any]

    @property
    def run_count(self) -> int:
        return len(self.runs)


def run_agent_locality_repeat_summary(
    *,
    evidence_paths: list[Path],
    out_dir: Path,
    expected_control: ControlExpectation = "auto",
) -> AgentLocalityRepeatSummary:
    if len(evidence_paths) < 2:
        raise ValueError("agent-locality repeat summary requires at least two evidence inputs")

    runs = tuple(
        _run_observation_from_evidence(index=index, evidence_path=evidence_path)
        for index, evidence_path in enumerate(evidence_paths, start=1)
    )
    summary = AgentLocalityRepeatSummary(
        evidence_paths=tuple(evidence_paths),
        out_dir=out_dir,
        expected_control=expected_control,
        runs=runs,
        common_context=_common_context(runs),
        caveats=_unique_caveats(runs),
        win_counts=_build_win_counts(runs),
        routing_mechanics=_build_routing_mechanics(runs),
        delta_stats=_build_delta_stats(runs),
        recommendation={},
        control_assessment={},
    )
    summary = replace(summary, recommendation=_build_recommendation(summary))
    summary = replace(summary, control_assessment=_build_control_assessment(summary))
    write_agent_locality_repeat_summary(summary)
    return summary


def write_agent_locality_repeat_summary(summary: AgentLocalityRepeatSummary) -> None:
    summary.out_dir.mkdir(parents=True, exist_ok=True)
    (summary.out_dir / REPEAT_SUMMARY_JSON).write_text(
        json.dumps(agent_locality_repeat_summary_to_dict(summary), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (summary.out_dir / REPEAT_SUMMARY_MARKDOWN).write_text(
        render_agent_locality_repeat_summary_markdown(summary),
        encoding="utf-8",
    )
    (summary.out_dir / REPEAT_RESULTS_TSV).write_text(
        render_agent_locality_repeat_results_tsv(summary),
        encoding="utf-8",
    )


def agent_locality_repeat_summary_to_dict(
    summary: AgentLocalityRepeatSummary,
) -> dict[str, Any]:
    return {
        "schema": REPEAT_SUMMARY_SCHEMA,
        "run_count": summary.run_count,
        "expected_control": summary.expected_control,
        "evidence_paths": [
            _shareable_path_label(path, placeholder="<redacted-evidence-source>")
            for path in summary.evidence_paths
        ],
        "common_context": summary.common_context,
        "caveats": list(summary.caveats),
        "recommendation": summary.recommendation,
        "control_assessment": summary.control_assessment,
        "win_counts": summary.win_counts,
        "routing_mechanics": summary.routing_mechanics,
        "delta_stats": summary.delta_stats,
        "runs": [_run_observation_to_dict(run) for run in summary.runs],
        "privacy": {
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
            "report_fields": (
                "evidence labels, policy labels, routing counters, latency summaries, "
                "token-count-derived cache counters, and aggregate deltas only"
            ),
        },
    }


def render_agent_locality_repeat_summary_markdown(
    summary: AgentLocalityRepeatSummary,
) -> str:
    recommendation = summary.recommendation
    control = summary.control_assessment
    locality_signal = _dict_value(control.get("locality_signal"))
    context = summary.common_context
    out_label = _shareable_path_label(summary.out_dir, placeholder="<repeat-summary-dir>")
    lines = [
        "# Agent Locality Repeat Summary",
        "",
        (
            "Purpose: aggregate repeated skewed-agent validation packets into one "
            "evidence-backed readout. This is a hypothesis generator for live "
            "validation, not a production performance claim."
        ),
        "",
        "## Context",
        "",
        f"Runs: `{summary.run_count}`",
        f"Model: `{context.get('model', 'mixed')}`",
        f"Workload shape: `{context.get('workload_shape', 'mixed')}`",
        (
            "Policy knobs: lease "
            f"`{context.get('lease_ms', 'mixed')}` ms, min prefix "
            f"`{context.get('agent_locality_min_prefix_tokens', 'mixed')}` tokens"
        ),
        f"Sessions/turns: `{context.get('sessions', 'mixed')}` / `{context.get('turns', 'mixed')}`",
        "",
        "## Recommendation",
        "",
        f"Status: `{recommendation['status']}`",
        "",
        str(recommendation["why"]),
        "",
        "Interpretation: " + str(recommendation["interpretation"]),
        "",
        "## Control Assessment",
        "",
        f"Expectation: `{control['expectation']}`",
        f"Status: `{control['status']}`",
        "",
        str(control["why"]),
        "",
        (
            "Observed locality signal: "
            f"`{locality_signal['classification']}` "
            f"(max prefix value `{locality_signal['max_worker_prefix_cache_value_tokens']}`, "
            f"max lease prefix-hit ratio "
            f"`{_format_ratio(locality_signal['max_lease_prefix_hit_ratio'])}`)."
        ),
        "",
        "## Repeat Outcomes",
        "",
        (
            "| Run | Lease p95 rank | Lease duration rank | "
            "Lease vs affinity p95 | Lease vs affinity duration | "
            "Lease vs round-robin switches | Lease vs affinity imbalance |"
        ),
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in summary.runs:
        affinity = run.lease_vs_session_affinity
        round_robin = run.lease_vs_round_robin
        lines.append(
            f"| {run.index} | "
            f"{run.lease_p95_rank} | "
            f"{run.lease_duration_rank} | "
            f"{_format_delta_pct(affinity['latency_p95_ms']['delta_pct'])} | "
            f"{_format_delta_pct(affinity['duration_sec']['delta_pct'])} | "
            f"{_format_delta_pct(round_robin['session_worker_switch_count']['delta_pct'])} | "
            f"{_format_delta_pct(affinity['worker_request_imbalance']['delta_pct'])} |"
        )

    lines.extend(
        [
            "",
            "## Aggregate Counts",
            "",
            (
                f"- Lease p95 best: "
                f"{summary.win_counts['lease_p95_best_count']}/{summary.run_count}"
            ),
            (
                f"- Lease duration best: "
                f"{summary.win_counts['lease_duration_best_count']}/{summary.run_count}"
            ),
            (
                f"- Lease p95 better than session affinity: "
                f"{summary.win_counts['lease_p95_better_than_session_affinity_count']}/"
                f"{summary.run_count}"
            ),
            (
                f"- Lease duration better than session affinity: "
                f"{summary.win_counts['lease_duration_better_than_session_affinity_count']}/"
                f"{summary.run_count}"
            ),
            (
                f"- Lease p95 better than round-robin: "
                f"{summary.win_counts['lease_p95_better_than_round_robin_count']}/"
                f"{summary.run_count}"
            ),
            (
                f"- Lease duration better than round-robin: "
                f"{summary.win_counts['lease_duration_better_than_round_robin_count']}/"
                f"{summary.run_count}"
            ),
            "",
            "## Routing Mechanics",
            "",
            (
                f"- Lease switches lower than round-robin: "
                f"{summary.routing_mechanics['lease_switches_better_than_round_robin_count']}/"
                f"{summary.run_count}"
            ),
            (
                f"- Lease worker imbalance lower than session affinity: "
                f"{summary.routing_mechanics['lease_worker_imbalance_better_than_session_affinity_count']}/"
                f"{summary.run_count}"
            ),
            (
                f"- Lease prefill imbalance lower than session affinity: "
                f"{summary.routing_mechanics['lease_prefill_imbalance_better_than_session_affinity_count']}/"
                f"{summary.run_count}"
            ),
            (
                f"- Lease cold recompute lower than round-robin: "
                f"{summary.routing_mechanics['lease_cold_recompute_better_than_round_robin_count']}/"
                f"{summary.run_count}"
            ),
            (
                f"- Lease cold recompute higher than session affinity: "
                f"{summary.routing_mechanics['lease_cold_recompute_worse_than_session_affinity_count']}/"
                f"{summary.run_count}"
            ),
            "",
            "## Delta Distributions",
            "",
            (
                "| Comparison | Metric | Count | Mean delta | Median delta | "
                "Min delta | Max delta |"
            ),
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for comparison_name, metrics in summary.delta_stats.items():
        for metric_name, stats in metrics.items():
            lines.append(
                f"| `{comparison_name}` | `{metric_name}` | "
                f"{stats['count']} | "
                f"{_format_delta_pct(stats['mean'])} | "
                f"{_format_delta_pct(stats['median'])} | "
                f"{_format_delta_pct(stats['min'])} | "
                f"{_format_delta_pct(stats['max'])} |"
            )

    if summary.caveats:
        lines.extend(["", "## Caveats", ""])
        for caveat in summary.caveats:
            lines.append(f"- {caveat}")

    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            f"- JSON: `{out_label}/{REPEAT_SUMMARY_JSON}`",
            f"- Markdown: `{out_label}/{REPEAT_SUMMARY_MARKDOWN}`",
            f"- TSV: `{out_label}/{REPEAT_RESULTS_TSV}`",
            "",
            "## Reproduce",
            "",
            "```powershell",
            (
                "locality agent-locality-repeat-summary "
                + (
                    "--expect-negative-control "
                    if summary.expected_control == "negative-control"
                    else ""
                )
                + " ".join(
                    "--evidence "
                    + _shareable_path_label(path, placeholder="<redacted-evidence-source>")
                    for path in summary.evidence_paths
                )
                + f" --out {out_label}"
            ),
            "```",
            "",
            "## Privacy",
            "",
            (
                "This repeat summary reads comparison summaries only. It does not store "
                "prompts, completions, tool outputs, logs, secrets, code, or customer text."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def render_agent_locality_repeat_results_tsv(
    summary: AgentLocalityRepeatSummary,
) -> str:
    columns = (
        "run_index",
        "evidence",
        "model",
        "workload_shape",
        "sessions",
        "turns",
        "lease_ms",
        "min_prefix_tokens",
        "rr_latency_p95_ms",
        "affinity_latency_p95_ms",
        "lease_latency_p95_ms",
        "lease_vs_affinity_latency_p95_delta_pct",
        "lease_vs_rr_latency_p95_delta_pct",
        "rr_duration_sec",
        "affinity_duration_sec",
        "lease_duration_sec",
        "lease_vs_affinity_duration_delta_pct",
        "lease_vs_rr_duration_delta_pct",
        "rr_switches",
        "affinity_switches",
        "lease_switches",
        "lease_vs_rr_switch_delta_pct",
        "rr_worker_imbalance",
        "affinity_worker_imbalance",
        "lease_worker_imbalance",
        "lease_vs_affinity_worker_imbalance_delta_pct",
        "rr_cold_recompute_tokens",
        "affinity_cold_recompute_tokens",
        "lease_cold_recompute_tokens",
        "lease_p95_rank",
        "lease_duration_rank",
    )
    rows = ["\t".join(columns)]
    for run in summary.runs:
        rr = run.policies["round-robin"]
        affinity = run.policies["session-affinity"]
        lease = run.policies["agent-locality-lease"]
        rows.append(
            "\t".join(
                _tsv_value(value)
                for value in (
                    run.index,
                    _shareable_path_label(
                        run.evidence_path,
                        placeholder="<redacted-evidence-source>",
                    ),
                    run.model,
                    run.workload_shape,
                    run.sessions,
                    run.turns,
                    run.lease_ms,
                    run.min_prefix_tokens,
                    rr.latency_p95_ms,
                    affinity.latency_p95_ms,
                    lease.latency_p95_ms,
                    run.lease_vs_session_affinity["latency_p95_ms"]["delta_pct"],
                    run.lease_vs_round_robin["latency_p95_ms"]["delta_pct"],
                    rr.duration_sec,
                    affinity.duration_sec,
                    lease.duration_sec,
                    run.lease_vs_session_affinity["duration_sec"]["delta_pct"],
                    run.lease_vs_round_robin["duration_sec"]["delta_pct"],
                    rr.session_worker_switch_count,
                    affinity.session_worker_switch_count,
                    lease.session_worker_switch_count,
                    run.lease_vs_round_robin["session_worker_switch_count"]["delta_pct"],
                    rr.worker_request_imbalance,
                    affinity.worker_request_imbalance,
                    lease.worker_request_imbalance,
                    run.lease_vs_session_affinity["worker_request_imbalance"][
                        "delta_pct"
                    ],
                    rr.estimated_cold_prefix_recompute_tokens,
                    affinity.estimated_cold_prefix_recompute_tokens,
                    lease.estimated_cold_prefix_recompute_tokens,
                    run.lease_p95_rank,
                    run.lease_duration_rank,
                )
            )
        )
    return "\n".join(rows) + "\n"


def _run_observation_from_evidence(
    *,
    index: int,
    evidence_path: Path,
) -> RepeatRunObservation:
    comparison, member = _load_comparison_summary(evidence_path)
    summaries = _dict_value(comparison.get("summaries"))
    missing = sorted(set(POLICY_ORDER).difference(summaries))
    if missing:
        raise ValueError(
            f"{evidence_path} is missing policy summaries: {', '.join(missing)}"
        )

    policies = {
        policy: _policy_metrics_from_summary(policy, _dict_value(summaries[policy]))
        for policy in POLICY_ORDER
    }
    return RepeatRunObservation(
        index=index,
        evidence_path=evidence_path,
        evidence_member=member,
        model=str(comparison.get("model") or "unknown"),
        workload_shape=str(comparison.get("workload_shape") or "unknown"),
        sessions=_int_value(comparison.get("sessions")),
        turns=_int_value(comparison.get("turns")),
        lease_ms=_int_value(comparison.get("lease_ms")),
        min_prefix_tokens=_int_value(comparison.get("agent_locality_min_prefix_tokens")),
        static_context_repetitions=_int_value(comparison.get("static_context_repetitions")),
        caveat=str(comparison.get("caveat") or ""),
        policies=policies,
        lease_vs_session_affinity=_metric_delta_group(
            policies=policies,
            baseline_policy="session-affinity",
            candidate_policy="agent-locality-lease",
        ),
        lease_vs_round_robin=_metric_delta_group(
            policies=policies,
            baseline_policy="round-robin",
            candidate_policy="agent-locality-lease",
        ),
        lease_p95_rank=_policy_rank(
            policies=policies,
            metric_name="latency_p95_ms",
            target_policy="agent-locality-lease",
            lower_is_better=True,
        ),
        lease_duration_rank=_policy_rank(
            policies=policies,
            metric_name="duration_sec",
            target_policy="agent-locality-lease",
            lower_is_better=True,
        ),
    )


def _policy_metrics_from_summary(
    policy: str,
    summary: dict[str, Any],
) -> RepeatPolicyMetrics:
    return RepeatPolicyMetrics(
        policy=policy,
        session_worker_switch_count=_int_value(summary.get("session_worker_switch_count")),
        worker_request_imbalance=_int_value(summary.get("worker_request_imbalance")),
        expected_worker_prefix_hit_ratio=_float_value(
            summary.get("expected_worker_prefix_hit_ratio")
        ),
        estimated_cold_prefix_recompute_tokens=_int_value(
            summary.get("estimated_cold_prefix_recompute_tokens")
        ),
        estimated_worker_prefix_cache_value_tokens=_int_value(
            summary.get("estimated_worker_prefix_cache_value_tokens")
        ),
        estimated_prefill_token_imbalance=_int_value(
            summary.get("estimated_prefill_token_imbalance")
        ),
        latency_p95_ms=_float_value(summary.get("latency_p95_ms")),
        duration_sec=_float_value(summary.get("duration_sec")),
        useful_tokens_per_sec=_float_value(summary.get("useful_tokens_per_sec")),
    )


def _metric_delta_group(
    *,
    policies: dict[str, RepeatPolicyMetrics],
    baseline_policy: str,
    candidate_policy: str,
) -> dict[str, dict[str, float | int | None]]:
    group: dict[str, dict[str, float | int | None]] = {}
    for metric_name in LOWER_IS_BETTER_METRICS + HIGHER_IS_BETTER_METRICS:
        baseline = _metric_value(policies[baseline_policy], metric_name)
        candidate = _metric_value(policies[candidate_policy], metric_name)
        group[metric_name] = {
            "baseline": baseline,
            "candidate": candidate,
            "delta_pct": _delta_pct(baseline=baseline, candidate=candidate),
        }
    return group


def _common_context(runs: tuple[RepeatRunObservation, ...]) -> dict[str, Any]:
    fields = (
        ("model", tuple(run.model for run in runs)),
        ("workload_shape", tuple(run.workload_shape for run in runs)),
        ("sessions", tuple(run.sessions for run in runs)),
        ("turns", tuple(run.turns for run in runs)),
        ("lease_ms", tuple(run.lease_ms for run in runs)),
        (
            "agent_locality_min_prefix_tokens",
            tuple(run.min_prefix_tokens for run in runs),
        ),
        (
            "static_context_repetitions",
            tuple(run.static_context_repetitions for run in runs),
        ),
    )
    context: dict[str, Any] = {}
    for field_name, values in fields:
        unique_values = tuple(dict.fromkeys(values))
        context[field_name] = unique_values[0] if len(unique_values) == 1 else "mixed"
        if len(unique_values) > 1:
            context[f"{field_name}_values"] = list(unique_values)
    return context


def _unique_caveats(runs: tuple[RepeatRunObservation, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(run.caveat for run in runs if run.caveat))


def _build_win_counts(runs: tuple[RepeatRunObservation, ...]) -> dict[str, int]:
    return {
        "lease_p95_best_count": _count_best(runs, "latency_p95_ms"),
        "lease_duration_best_count": _count_best(runs, "duration_sec"),
        "lease_p95_better_than_session_affinity_count": _count_lower_than_baseline(
            runs,
            "latency_p95_ms",
            "session-affinity",
        ),
        "lease_duration_better_than_session_affinity_count": _count_lower_than_baseline(
            runs,
            "duration_sec",
            "session-affinity",
        ),
        "lease_p95_better_than_round_robin_count": _count_lower_than_baseline(
            runs,
            "latency_p95_ms",
            "round-robin",
        ),
        "lease_duration_better_than_round_robin_count": _count_lower_than_baseline(
            runs,
            "duration_sec",
            "round-robin",
        ),
    }


def _build_routing_mechanics(runs: tuple[RepeatRunObservation, ...]) -> dict[str, int]:
    return {
        "lease_switches_better_than_round_robin_count": _count_lower_than_baseline(
            runs,
            "session_worker_switch_count",
            "round-robin",
        ),
        "lease_worker_imbalance_better_than_session_affinity_count": (
            _count_lower_than_baseline(runs, "worker_request_imbalance", "session-affinity")
        ),
        "lease_prefill_imbalance_better_than_session_affinity_count": (
            _count_lower_than_baseline(
                runs,
                "estimated_prefill_token_imbalance",
                "session-affinity",
            )
        ),
        "lease_cold_recompute_better_than_round_robin_count": _count_lower_than_baseline(
            runs,
            "estimated_cold_prefix_recompute_tokens",
            "round-robin",
        ),
        "lease_cold_recompute_worse_than_session_affinity_count": (
            _count_higher_than_baseline(
                runs,
                "estimated_cold_prefix_recompute_tokens",
                "session-affinity",
            )
        ),
    }


def _build_delta_stats(
    runs: tuple[RepeatRunObservation, ...],
) -> dict[str, dict[str, dict[str, float | int | None]]]:
    groups = {
        "lease_vs_session_affinity": tuple(
            run.lease_vs_session_affinity for run in runs
        ),
        "lease_vs_round_robin": tuple(run.lease_vs_round_robin for run in runs),
    }
    return {
        group_name: {
            metric_name: _distribution(
                _delta_value(group[metric_name]) for group in delta_groups
            )
            for metric_name in (
                "latency_p95_ms",
                "duration_sec",
                "session_worker_switch_count",
                "worker_request_imbalance",
                "estimated_prefill_token_imbalance",
                "estimated_cold_prefix_recompute_tokens",
                "expected_worker_prefix_hit_ratio",
            )
        }
        for group_name, delta_groups in groups.items()
    }


def _build_recommendation(summary: AgentLocalityRepeatSummary) -> dict[str, Any]:
    run_count = summary.run_count
    routing = summary.routing_mechanics
    wins = summary.win_counts
    stable_mechanics = (
        routing["lease_switches_better_than_round_robin_count"] == run_count
        and routing["lease_worker_imbalance_better_than_session_affinity_count"] == run_count
        and routing["lease_prefill_imbalance_better_than_session_affinity_count"] == run_count
    )
    latency_support = (
        wins["lease_p95_better_than_session_affinity_count"] >= _majority(run_count)
        and wins["lease_p95_better_than_round_robin_count"] >= _majority(run_count)
    )
    affinity_support = (
        wins["lease_p95_better_than_session_affinity_count"] >= _majority(run_count)
        or wins["lease_duration_better_than_session_affinity_count"] >= _majority(run_count)
    )
    duration_support = (
        wins["lease_duration_better_than_session_affinity_count"] >= _majority(run_count)
        and wins["lease_duration_better_than_round_robin_count"] >= _majority(run_count)
    )
    if stable_mechanics and latency_support and duration_support:
        status = "repeatable-candidate"
        why = (
            "The lease repeatedly improved routing/cache mechanics and won latency "
            "and duration against both baselines in a majority of repeats."
        )
        interpretation = (
            "Promote this policy as the next live-validation candidate, while keeping "
            "per-provider validation attached to every claim."
        )
    elif stable_mechanics and affinity_support:
        status = "candidate-with-variance"
        why = (
            "The lease repeatedly improved the intended routing/cache counters, but "
            "latency and duration are noisy across repeats."
        )
        interpretation = (
            "Treat this as a strong mechanism result and a guarded policy candidate, "
            "not as a blanket speedup claim."
        )
    elif stable_mechanics:
        status = "mechanism-only"
        why = (
            "The lease repeatedly changed routing behavior in the intended direction, "
            "but latency support did not clear the majority threshold."
        )
        interpretation = (
            "Use the result to refine the policy/search space before claiming a "
            "serving-performance win."
        )
    else:
        status = "inconclusive"
        why = (
            "The repeated packets do not yet show stable routing/cache mechanics for "
            "the lease policy."
        )
        interpretation = (
            "Do not promote the candidate; add a negative control or rerun with a "
            "cleaner workload/provider setup."
        )

    return {
        "policy": "agent-locality-lease",
        "status": status,
        "why": why,
        "interpretation": interpretation,
        "thresholds": {
            "repeat_count": run_count,
            "majority_count": _majority(run_count),
            "stable_mechanics_required": (
                "lease switches lower than round-robin, worker imbalance lower than "
                "session affinity, and prefill imbalance lower than session affinity"
            ),
        },
        "observed": {
            "win_counts": summary.win_counts,
            "routing_mechanics": summary.routing_mechanics,
        },
    }


def _build_control_assessment(summary: AgentLocalityRepeatSummary) -> dict[str, Any]:
    locality_signal = _locality_signal(summary.runs)
    recommendation_status = str(summary.recommendation.get("status") or "unknown")
    promoted = recommendation_status in PROMOTION_STATUSES
    if summary.expected_control == "negative-control":
        if locality_signal["classification"] != "weak-or-absent":
            status = "fail"
            why = (
                "Expected a negative control, but the evidence contains reusable "
                "prefix/cache signal. Use a no-locality holdout before trusting "
                "this as a control."
            )
        elif promoted:
            status = "fail"
            why = (
                "Expected a negative control, but the repeat summary promoted the "
                "lease policy. The policy gate is too permissive for weak-locality "
                "traffic."
            )
        else:
            status = "pass"
            why = (
                "The no-locality control stayed below the promotion threshold: "
                "observed prefix/cache signal is weak or absent, and the lease was "
                "not promoted."
            )
    elif locality_signal["classification"] == "weak-or-absent" and promoted:
        status = "warn"
        why = (
            "The evidence looks like weak-locality traffic, but the lease was "
            "promoted. Rerun as an explicit negative control before making a claim."
        )
    else:
        status = "not-applicable"
        why = (
            "No explicit control expectation was requested. Use "
            "`--expect-negative-control` for no-locality holdout runs."
        )
    return {
        "expectation": summary.expected_control,
        "status": status,
        "why": why,
        "recommendation_status": recommendation_status,
        "promotion_statuses": list(PROMOTION_STATUSES),
        "locality_signal": locality_signal,
    }


def _locality_signal(runs: tuple[RepeatRunObservation, ...]) -> dict[str, Any]:
    lease_prefix_values = [
        run.policies["agent-locality-lease"].estimated_worker_prefix_cache_value_tokens
        for run in runs
    ]
    lease_hit_ratios = [
        run.policies["agent-locality-lease"].expected_worker_prefix_hit_ratio
        for run in runs
    ]
    all_prefix_values = [
        metrics.estimated_worker_prefix_cache_value_tokens
        for run in runs
        for metrics in run.policies.values()
    ]
    all_cold_recompute = [
        metrics.estimated_cold_prefix_recompute_tokens
        for run in runs
        for metrics in run.policies.values()
    ]
    max_prefix_value = max(all_prefix_values, default=0)
    max_lease_hit_ratio = max(lease_hit_ratios, default=0.0)
    classification = (
        "weak-or-absent"
        if max_prefix_value <= 0 and max_lease_hit_ratio <= 0.05
        else "present"
    )
    return {
        "classification": classification,
        "max_worker_prefix_cache_value_tokens": max_prefix_value,
        "mean_lease_worker_prefix_cache_value_tokens": (
            mean(lease_prefix_values) if lease_prefix_values else 0.0
        ),
        "max_lease_prefix_hit_ratio": max_lease_hit_ratio,
        "mean_lease_prefix_hit_ratio": mean(lease_hit_ratios) if lease_hit_ratios else 0.0,
        "max_estimated_cold_prefix_recompute_tokens": max(all_cold_recompute, default=0),
    }


def _run_observation_to_dict(run: RepeatRunObservation) -> dict[str, Any]:
    return {
        "index": run.index,
        "evidence_path": _shareable_path_label(
            run.evidence_path,
            placeholder="<redacted-evidence-source>",
        ),
        "evidence_member": _shareable_evidence_member_label(run.evidence_member),
        "model": run.model,
        "workload_shape": run.workload_shape,
        "sessions": run.sessions,
        "turns": run.turns,
        "lease_ms": run.lease_ms,
        "agent_locality_min_prefix_tokens": run.min_prefix_tokens,
        "static_context_repetitions": run.static_context_repetitions,
        "caveat": run.caveat,
        "lease_p95_rank": run.lease_p95_rank,
        "lease_duration_rank": run.lease_duration_rank,
        "lease_vs_session_affinity": run.lease_vs_session_affinity,
        "lease_vs_round_robin": run.lease_vs_round_robin,
        "policies": {
            policy: _policy_metrics_to_dict(run.policies[policy])
            for policy in POLICY_ORDER
        },
    }


def _policy_metrics_to_dict(metrics: RepeatPolicyMetrics) -> dict[str, float | int | str]:
    return {
        "policy": metrics.policy,
        "session_worker_switch_count": metrics.session_worker_switch_count,
        "worker_request_imbalance": metrics.worker_request_imbalance,
        "expected_worker_prefix_hit_ratio": metrics.expected_worker_prefix_hit_ratio,
        "estimated_cold_prefix_recompute_tokens": (
            metrics.estimated_cold_prefix_recompute_tokens
        ),
        "estimated_worker_prefix_cache_value_tokens": (
            metrics.estimated_worker_prefix_cache_value_tokens
        ),
        "estimated_prefill_token_imbalance": (
            metrics.estimated_prefill_token_imbalance
        ),
        "latency_p95_ms": metrics.latency_p95_ms,
        "duration_sec": metrics.duration_sec,
        "useful_tokens_per_sec": metrics.useful_tokens_per_sec,
    }


def _count_best(
    runs: tuple[RepeatRunObservation, ...],
    metric_name: str,
) -> int:
    return sum(
        1
        for run in runs
        if _metric_value(run.policies["agent-locality-lease"], metric_name)
        <= min(_metric_value(metrics, metric_name) for metrics in run.policies.values())
    )


def _count_lower_than_baseline(
    runs: tuple[RepeatRunObservation, ...],
    metric_name: str,
    baseline_policy: str,
) -> int:
    return sum(
        1
        for run in runs
        if _metric_value(run.policies["agent-locality-lease"], metric_name)
        < _metric_value(run.policies[baseline_policy], metric_name)
    )


def _count_higher_than_baseline(
    runs: tuple[RepeatRunObservation, ...],
    metric_name: str,
    baseline_policy: str,
) -> int:
    return sum(
        1
        for run in runs
        if _metric_value(run.policies["agent-locality-lease"], metric_name)
        > _metric_value(run.policies[baseline_policy], metric_name)
    )


def _policy_rank(
    *,
    policies: dict[str, RepeatPolicyMetrics],
    metric_name: str,
    target_policy: str,
    lower_is_better: bool,
) -> int:
    ranked = sorted(
        policies.values(),
        key=lambda metrics: _metric_value(metrics, metric_name),
        reverse=not lower_is_better,
    )
    for index, metrics in enumerate(ranked, start=1):
        if metrics.policy == target_policy:
            return index
    raise ValueError(f"missing target policy {target_policy}")


def _metric_value(metrics: RepeatPolicyMetrics, metric_name: str) -> float | int:
    value = getattr(metrics, metric_name)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{metric_name} is not numeric")
    return cast(float | int, value)


def _delta_pct(
    *,
    baseline: float | int,
    candidate: float | int,
) -> float | None:
    if baseline == 0:
        return None
    return ((float(candidate) - float(baseline)) / abs(float(baseline))) * 100.0


def _delta_value(delta: dict[str, float | int | None]) -> float | None:
    value = delta["delta_pct"]
    if value is None:
        return None
    return float(value)


def _distribution(values: Any) -> dict[str, float | int | None]:
    finite = [float(value) for value in values if value is not None]
    if not finite:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
        }
    return {
        "count": len(finite),
        "mean": mean(finite),
        "median": median(finite),
        "min": min(finite),
        "max": max(finite),
    }


def _majority(count: int) -> int:
    return (count // 2) + 1


def _format_delta_pct(value: float | int | None) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):+.1f}%"


def _format_ratio(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return "n/a"
    return f"{float(value) * 100:.1f}%"


def _tsv_value(value: object) -> str:
    if value is None:
        return ""
    return str(value).replace("\t", " ").replace("\r", " ").replace("\n", " ")


def _dict_value(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    raise ValueError("expected a JSON object")


def _int_value(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("expected an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise ValueError(f"expected an integer, got {value!r}")


def _float_value(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("expected a number")
    if isinstance(value, int | float):
        return float(value)
    raise ValueError(f"expected a number, got {value!r}")
