from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

from locality.agent_gateway import DEFAULT_AGENT_LOCALITY_LEASE_MS
from locality.policy_autotune import (
    DEFAULT_AUTOTUNE_MIN_PREFIX_TOKENS,
    PolicyAutotuneReport,
    autolocality_best_policy_to_dict,
    run_policy_autotune,
)
from locality.policy_replay import (
    DEFAULT_POLICY_SWEEP_LEASE_MS,
    discover_policy_suite_traces,
    _shareable_path_label,
)

AUTOLOCALITY_SUITE_SCHEMA = "locality-autolocality-suite-v1"

SUITE_RESULTS_FIELDS: tuple[str, ...] = (
    "scenario",
    "winner_label",
    "winner_policy_name",
    "replay_policy",
    "lease_ms",
    "min_prefix_tokens",
    "best_baseline_label",
    "locality_cache_tokens",
    "locality_tokens_vs_best_baseline",
    "worker_distribution_imbalance",
    "worker_imbalance_vs_best_baseline",
    "session_worker_switch_count",
    "session_switches_vs_best_baseline",
    "locality_lease_reuse_count",
    "request_count",
    "routed_request_count",
    "worker_count",
    "context_phase_count",
    "context_phase_shift_count",
    "phase_entry_prefix_tokens",
    "cache_hot_followup_prefix_tokens",
    "prefill_bound_proxy_row_count",
    "response_cache_saved_tokens_proxy",
    "compaction_opportunity_tokens",
    "candidate_count",
    "scenario_report_dir",
)


@dataclass(frozen=True)
class AutoLocalitySuiteScenario:
    name: str
    trace_path: Path
    out_dir: Path
    autotune: PolicyAutotuneReport
    best_policy: dict[str, Any]


@dataclass(frozen=True)
class AutoLocalitySuiteReport:
    trace_dir: Path
    out_dir: Path
    scenario_count: int
    scenarios: tuple[AutoLocalitySuiteScenario, ...]
    winner_counts: dict[str, int]
    recommendation: dict[str, Any]


def run_autolocality_suite(
    *,
    trace_dir: Path,
    out_dir: Path,
    workers: Iterable[str] = (),
    lease_ms_candidates: Iterable[int] = DEFAULT_POLICY_SWEEP_LEASE_MS,
    min_prefix_tokens_candidates: Iterable[int] = DEFAULT_AUTOTUNE_MIN_PREFIX_TOKENS,
    default_lease_ms: int = DEFAULT_AGENT_LOCALITY_LEASE_MS,
) -> AutoLocalitySuiteReport:
    """Run the offline AutoLocality search across a scenario directory."""

    out_dir.mkdir(parents=True, exist_ok=True)
    trace_paths = discover_policy_suite_traces(trace_dir)
    scenarios = tuple(
        _run_suite_scenario(
            trace_path=trace_path,
            suite_root=trace_dir,
            out_dir=out_dir,
            workers=workers,
            lease_ms_candidates=lease_ms_candidates,
            min_prefix_tokens_candidates=min_prefix_tokens_candidates,
            default_lease_ms=default_lease_ms,
        )
        for trace_path in trace_paths
    )
    winner_counts = _winner_counts(scenarios)
    recommendation = _suite_recommendation(scenarios=scenarios, winner_counts=winner_counts)
    report = AutoLocalitySuiteReport(
        trace_dir=trace_dir,
        out_dir=out_dir,
        scenario_count=len(scenarios),
        scenarios=scenarios,
        winner_counts=winner_counts,
        recommendation=recommendation,
    )
    write_autolocality_suite_report(report)
    return report


def write_autolocality_suite_report(report: AutoLocalitySuiteReport) -> None:
    report.out_dir.mkdir(parents=True, exist_ok=True)
    (report.out_dir / "autolocality_suite_report.json").write_text(
        json.dumps(autolocality_suite_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (report.out_dir / "autolocality_suite_report.md").write_text(
        render_autolocality_suite_markdown(report),
        encoding="utf-8",
    )
    write_autolocality_suite_results_tsv(report)
    (report.out_dir / "failure_modes.md").write_text(
        render_autolocality_failure_modes_markdown(report),
        encoding="utf-8",
    )


def write_autolocality_suite_results_tsv(report: AutoLocalitySuiteReport) -> None:
    with (report.out_dir / "suite_results.tsv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=SUITE_RESULTS_FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(_suite_result_row(scenario) for scenario in report.scenarios)


def autolocality_suite_report_to_dict(report: AutoLocalitySuiteReport) -> dict[str, Any]:
    return {
        "schema": AUTOLOCALITY_SUITE_SCHEMA,
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "trace_dir": _shareable_path_label(
            report.trace_dir,
            placeholder="<redacted-trace-dir>",
        ),
        "scenario_count": report.scenario_count,
        "winner_counts": report.winner_counts,
        "recommendation": report.recommendation,
        "scenarios": [_suite_scenario_to_dict(scenario) for scenario in report.scenarios],
        "artifacts": {
            "report_json": "autolocality_suite_report.json",
            "report_markdown": "autolocality_suite_report.md",
            "suite_results_tsv": "suite_results.tsv",
            "failure_modes_markdown": "failure_modes.md",
            "scenario_reports": "scenarios/",
        },
        "privacy": {
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
            "report_fields": "sanitized identifiers, hashes, counts, token estimates, and policy parameters only",
        },
    }


def render_autolocality_suite_markdown(report: AutoLocalitySuiteReport) -> str:
    lines = [
        "# Locality AutoLocality Suite",
        "",
        f"Input suite: `{_shareable_path_label(report.trace_dir, placeholder='<redacted-trace-dir>')}`",
        f"Scenarios: {report.scenario_count}",
        "",
        "## Recommendation",
        "",
        str(report.recommendation["headline"]),
        "",
        "This is an offline hypothesis suite. Treat phase-locality winners as live-validation candidates, not production routing changes.",
        "",
        "## Scenario Winners",
        "",
        "| Scenario | Winner | Best Baseline | Locality Delta | Phase Shifts | Phase-Entry Prefix | Imbalance Delta | Switch Delta |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for scenario in report.scenarios:
        best_policy = scenario.best_policy
        delta = best_policy["baseline_deltas"]["best_baseline"]
        phase = _dict_value(best_policy.get("context_phase_signals"))
        lines.append(
            "| "
            f"{scenario.name} | "
            f"`{best_policy['policy']['label']}` | "
            f"`{best_policy['best_baseline']['label']}` | "
            f"{delta['estimated_locality_cache_value_tokens_delta']} | "
            f"{phase.get('phase_shift_count', 0)} | "
            f"{phase.get('phase_entry_prefix_tokens', 0)} | "
            f"{delta['worker_distribution_imbalance_delta']} | "
            f"{delta['session_worker_switch_count_delta']} |"
        )
    lines.extend(
        [
            "",
            "## Winner Counts",
            "",
            "| Winner | Scenarios |",
            "|---|---:|",
        ]
    )
    for winner, count in sorted(report.winner_counts.items()):
        lines.append(f"| `{winner}` | {count} |")
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            "- `suite_results.tsv`: one row per scenario with winner-vs-baseline deltas.",
            "- `failure_modes.md`: when AutoLocality should say yes, no, or validate first.",
            "- `scenarios/<name>/`: full single-trace autotune artifacts for each scenario.",
            "",
            "## Privacy",
            "",
            (
                "This suite uses sanitized identifiers, prefix hashes, counts, token "
                "estimates, and policy parameters. It does not write prompts, "
                "completions, tool outputs, code, logs, secrets, or customer text."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def render_autolocality_failure_modes_markdown(report: AutoLocalitySuiteReport) -> str:
    lines = [
        "# AutoLocality Failure Modes",
        "",
        "This file is the suite's refusal surface: it explains when offline policy discovery should avoid or defer a routing change.",
        "",
        "| Scenario | Outcome | Why |",
        "|---|---|---|",
    ]
    for scenario in report.scenarios:
        lines.append(
            "| "
            f"{scenario.name} | "
            f"{_scenario_outcome(scenario)} | "
            f"{_scenario_failure_mode(scenario)} |"
        )

    validation_candidates = [
        scenario
        for scenario in report.scenarios
        if scenario.best_policy["policy"]["policy_name"] == "phase-locality-lease"
    ]
    no_change_scenarios = [
        scenario
        for scenario in report.scenarios
        if scenario.best_policy["policy"]["policy_name"] == "round-robin"
    ]
    baseline_scenarios = [
        scenario
        for scenario in report.scenarios
        if scenario.best_policy["policy"]["policy_name"]
        in {"session-affinity", "prefix-aware-load-fallback"}
    ]
    lines.extend(["", "## Live-Validation Candidates", ""])
    if validation_candidates:
        lines.extend(
            f"- `{scenario.name}`: `{scenario.best_policy['policy']['label']}`"
            for scenario in validation_candidates
        )
    else:
        lines.append("- None. The suite did not find a phase-locality candidate.")

    lines.extend(["", "## No-Routing-Change Cases", ""])
    if no_change_scenarios:
        lines.extend(
            f"- `{scenario.name}`: round-robin won; do not add lease complexity from this trace alone."
            for scenario in no_change_scenarios
        )
    else:
        lines.append("- None.")

    lines.extend(["", "## Baseline-Won Cases", ""])
    if baseline_scenarios:
        lines.extend(
            (
                f"- `{scenario.name}`: `{scenario.best_policy['policy']['label']}` "
                "beat or tied the searched lease family."
            )
            for scenario in baseline_scenarios
        )
    else:
        lines.append("- None.")

    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            (
                "A suite winner is an offline replay result over sanitized counters. "
                "It can select the next validation candidate, but it is not evidence "
                "that a live backend will improve latency, cold-prefix recompute, or cost."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _run_suite_scenario(
    *,
    trace_path: Path,
    suite_root: Path,
    out_dir: Path,
    workers: Iterable[str],
    lease_ms_candidates: Iterable[int],
    min_prefix_tokens_candidates: Iterable[int],
    default_lease_ms: int,
) -> AutoLocalitySuiteScenario:
    name = _suite_scenario_name(trace_path, suite_root)
    scenario_out = out_dir / "scenarios" / _safe_scenario_dir_name(name)
    autotune = run_policy_autotune(
        trace_path=trace_path,
        out_dir=scenario_out,
        workers=workers,
        lease_ms_candidates=lease_ms_candidates,
        min_prefix_tokens_candidates=min_prefix_tokens_candidates,
        default_lease_ms=default_lease_ms,
    )
    return AutoLocalitySuiteScenario(
        name=name,
        trace_path=trace_path,
        out_dir=scenario_out,
        autotune=autotune,
        best_policy=autolocality_best_policy_to_dict(autotune),
    )


def _suite_result_row(scenario: AutoLocalitySuiteScenario) -> dict[str, Any]:
    best_policy = scenario.best_policy
    winner = scenario.autotune.winner
    result = winner.result
    delta = best_policy["baseline_deltas"]["best_baseline"]
    phase = _dict_value(best_policy.get("context_phase_signals"))
    return {
        "scenario": scenario.name,
        "winner_label": best_policy["policy"]["label"],
        "winner_policy_name": best_policy["policy"]["policy_name"],
        "replay_policy": best_policy["policy"]["replay_policy"],
        "lease_ms": best_policy["policy"]["lease_ms"],
        "min_prefix_tokens": best_policy["policy"]["min_prefix_tokens"],
        "best_baseline_label": best_policy["best_baseline"]["label"],
        "locality_cache_tokens": result.estimated_locality_cache_value_tokens,
        "locality_tokens_vs_best_baseline": (
            delta["estimated_locality_cache_value_tokens_delta"]
        ),
        "worker_distribution_imbalance": result.worker_distribution_imbalance,
        "worker_imbalance_vs_best_baseline": (
            delta["worker_distribution_imbalance_delta"]
        ),
        "session_worker_switch_count": result.session_worker_switch_count,
        "session_switches_vs_best_baseline": (
            delta["session_worker_switch_count_delta"]
        ),
        "locality_lease_reuse_count": result.locality_lease_reuse_count,
        "request_count": scenario.autotune.request_count,
        "routed_request_count": scenario.autotune.routed_request_count,
        "worker_count": len(scenario.autotune.worker_ids),
        "context_phase_count": phase.get("phase_count", 0),
        "context_phase_shift_count": phase.get("phase_shift_count", 0),
        "phase_entry_prefix_tokens": phase.get("phase_entry_prefix_tokens", 0),
        "cache_hot_followup_prefix_tokens": phase.get(
            "cache_hot_followup_prefix_tokens",
            0,
        ),
        "prefill_bound_proxy_row_count": phase.get("prefill_bound_proxy_row_count", 0),
        "response_cache_saved_tokens_proxy": phase.get(
            "response_cache_saved_tokens_proxy",
            0,
        ),
        "compaction_opportunity_tokens": phase.get(
            "compaction_opportunity_tokens",
            0,
        ),
        "candidate_count": len(scenario.autotune.candidates),
        "scenario_report_dir": _relative_suite_path(
            suite_dir=scenario.out_dir.parent.parent,
            path=scenario.out_dir,
        ),
    }


def _suite_scenario_to_dict(scenario: AutoLocalitySuiteScenario) -> dict[str, Any]:
    return {
        "name": scenario.name,
        "trace_path": _shareable_path_label(scenario.trace_path),
        "scenario_report_dir": _relative_suite_path(
            suite_dir=scenario.out_dir.parent.parent,
            path=scenario.out_dir,
        ),
        "request_count": scenario.autotune.request_count,
        "routed_request_count": scenario.autotune.routed_request_count,
        "worker_ids": list(scenario.autotune.worker_ids),
        "winner": scenario.best_policy["winner"],
        "best_baseline": scenario.best_policy["best_baseline"],
        "baseline_deltas": scenario.best_policy["baseline_deltas"],
        "context_phase_signals": scenario.best_policy.get("context_phase_signals"),
        "pause_resume_validation": scenario.best_policy.get("pause_resume_validation"),
        "outcome": _scenario_outcome(scenario),
        "failure_mode": _scenario_failure_mode(scenario),
    }


def _suite_recommendation(
    *,
    scenarios: tuple[AutoLocalitySuiteScenario, ...],
    winner_counts: dict[str, int],
) -> dict[str, Any]:
    phase_wins = winner_counts.get("phase-locality-lease", 0)
    round_robin_wins = winner_counts.get("round-robin", 0)
    affinity_wins = winner_counts.get("session-affinity", 0)
    prefix_wins = winner_counts.get("prefix-aware-load-fallback", 0)
    return {
        "headline": (
            f"Evaluated {len(scenarios)} scenarios: phase-locality-lease won "
            f"{phase_wins}, round-robin won {round_robin_wins}, session-affinity "
            f"won {affinity_wins}, and prefix-aware-load-fallback won {prefix_wins}."
        ),
        "winner_counts": winner_counts,
        "scenario_winners": {
            scenario.name: scenario.best_policy["policy"]["label"]
            for scenario in scenarios
        },
        "decision_basis": [
            "run the same offline AutoLocality search for every scenario",
            "treat phase-locality winners as live-validation candidates",
            "treat round-robin winners as negative controls",
            "record baseline-won cases as failure modes for the searched lease family",
        ],
    }


def _winner_counts(scenarios: tuple[AutoLocalitySuiteScenario, ...]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for scenario in scenarios:
        policy_name = str(scenario.best_policy["policy"]["policy_name"])
        counts[policy_name] = counts.get(policy_name, 0) + 1
    return dict(sorted(counts.items()))


def _scenario_outcome(scenario: AutoLocalitySuiteScenario) -> str:
    policy_name = scenario.best_policy["policy"]["policy_name"]
    if policy_name == "phase-locality-lease":
        return "phase-locality candidate"
    if policy_name == "round-robin":
        return "no routing change"
    return "baseline won"


def _scenario_failure_mode(scenario: AutoLocalitySuiteScenario) -> str:
    policy_name = scenario.best_policy["policy"]["policy_name"]
    delta = scenario.best_policy["baseline_deltas"]["best_baseline"]
    if policy_name == "phase-locality-lease":
        return (
            "Lease candidate beat the searched baselines offline; validate cold-prefix, "
            "latency, and imbalance tradeoffs live."
        )
    if policy_name == "round-robin":
        return (
            "No reusable worker-local locality signal earned lease complexity; keep "
            "routing simple unless live evidence says otherwise."
        )
    if policy_name == "session-affinity":
        return (
            "Static affinity preserved locality better than the searched lease family; "
            "look for whale imbalance before recommending a lease."
        )
    if delta["estimated_locality_cache_value_tokens_delta"] <= 0:
        return (
            "Prefix-aware load fallback matched or beat the lease family; use this as "
            "a prior-art baseline before claiming lease value."
        )
    return "Baseline won under the deterministic ranking; inspect scenario artifacts."


def _suite_scenario_name(trace_path: Path, suite_root: Path) -> str:
    if trace_path.parent == suite_root:
        return trace_path.stem
    try:
        return trace_path.parent.relative_to(suite_root).as_posix()
    except ValueError:
        return trace_path.parent.name


def _safe_scenario_dir_name(name: str) -> str:
    return name.replace("/", "__").replace("\\", "__").replace(" ", "_")


def _relative_suite_path(*, suite_dir: Path, path: Path) -> str:
    try:
        return path.relative_to(suite_dir).as_posix()
    except ValueError:
        return _shareable_path_label(path, placeholder="<redacted-suite-artifact>")


def _dict_value(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}
