from __future__ import annotations

import csv
import json
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, Literal

from locality.agent_gateway import DEFAULT_AGENT_LOCALITY_LEASE_MS
from locality.policy_replay import (
    DEFAULT_POLICY_SWEEP_LEASE_MS,
    PolicyReplayResult,
    ReplayPolicy,
    ReplayRequest,
    infer_replay_workers,
    load_replay_requests,
    resolve_agent_trace_path,
    simulate_policy,
    _shareable_path_label,
)

AutotunePolicyName = Literal[
    "round-robin",
    "session-affinity",
    "prefix-aware-load-fallback",
    "phase-locality-lease",
]

DEFAULT_AUTOTUNE_MIN_PREFIX_TOKENS: tuple[int, ...] = (0, 256, 512, 1000, 1200, 1600, 2000)
POLICY_AUTOTUNE_SCHEMA = "locality-policy-autotune-v1"
AUTOLOCALITY_PROGRESS_SCHEMA = "locality-autolocality-progress-v1"
AUTOLOCALITY_BEST_POLICY_SCHEMA = "locality-autolocality-best-policy-v1"

AUTOTUNE_RESULTS_FIELDS: tuple[str, ...] = (
    "rank",
    "label",
    "policy_family",
    "policy_name",
    "replay_policy",
    "lease_ms",
    "min_prefix_tokens",
    "estimated_locality_cache_value_tokens",
    "estimated_missed_locality_cache_value_tokens",
    "estimated_response_cache_saved_tokens",
    "estimated_compaction_saved_tokens",
    "estimated_total_token_value",
    "worker_distribution_imbalance",
    "worker_distribution_imbalance_ratio",
    "session_worker_switch_count",
    "locality_reuse_count",
    "missed_locality_reuse_count",
    "locality_lease_reuse_count",
    "locality_retention_ratio",
    "locality_tokens_vs_round_robin",
    "locality_tokens_vs_best_baseline",
    "worker_imbalance_vs_session_affinity",
    "worker_imbalance_vs_best_baseline",
    "session_switches_vs_round_robin",
    "session_switches_vs_best_baseline",
    "worker_counts",
)


@dataclass(frozen=True)
class PolicyAutotuneCandidate:
    policy_name: AutotunePolicyName
    replay_policy: ReplayPolicy
    lease_ms: int | None
    min_prefix_tokens: int | None
    result: PolicyReplayResult
    locality_retention_ratio: float | None
    locality_tokens_vs_round_robin: int
    worker_imbalance_vs_session_affinity: int
    session_switches_vs_round_robin: int


@dataclass(frozen=True)
class PolicyAutotuneReport:
    trace_path: Path
    out_dir: Path
    worker_ids: tuple[str, ...]
    request_count: int
    routed_request_count: int
    skipped_non_llm_count: int
    inferred_worker_count: int | None
    worker_inference_warnings: tuple[str, ...]
    candidates: tuple[PolicyAutotuneCandidate, ...]
    winner: PolicyAutotuneCandidate
    recommendation: dict[str, Any]
    context_phase_signals: dict[str, Any]


def run_policy_autotune(
    *,
    trace_path: Path,
    out_dir: Path,
    workers: Iterable[str] = (),
    lease_ms_candidates: Iterable[int] = DEFAULT_POLICY_SWEEP_LEASE_MS,
    min_prefix_tokens_candidates: Iterable[int] = DEFAULT_AUTOTUNE_MIN_PREFIX_TOKENS,
    default_lease_ms: int = DEFAULT_AGENT_LOCALITY_LEASE_MS,
) -> PolicyAutotuneReport:
    """Search a small phase-locality policy space against sanitized agent traces."""

    lease_candidates = _normalize_nonnegative_candidates(
        lease_ms_candidates,
        label="lease candidates",
    )
    min_prefix_candidates = _normalize_nonnegative_candidates(
        min_prefix_tokens_candidates,
        label="minimum prefix-token candidates",
    )
    resolved_trace_path = resolve_agent_trace_path(trace_path)
    requests, skipped_non_llm_count = load_replay_requests(
        resolved_trace_path,
        default_lease_ms=default_lease_ms,
    )
    if not requests:
        raise ValueError("agent trace does not contain any LLM rows to autotune")

    worker_ids, warnings, inferred_worker_count = infer_replay_workers(requests, workers)
    round_robin = simulate_policy(policy="round-robin", requests=requests, worker_ids=worker_ids)
    session_affinity = simulate_policy(
        policy="session-affinity",
        requests=requests,
        worker_ids=worker_ids,
    )
    prefix_aware = simulate_policy(
        policy="prefix-aware-load-fallback",
        requests=requests,
        worker_ids=worker_ids,
    )
    max_static_locality = max(
        round_robin.estimated_locality_cache_value_tokens,
        session_affinity.estimated_locality_cache_value_tokens,
        prefix_aware.estimated_locality_cache_value_tokens,
    )
    baseline_candidates = (
        _candidate_from_result(
            policy_name="round-robin",
            replay_policy="round-robin",
            lease_ms=None,
            min_prefix_tokens=None,
            result=round_robin,
            round_robin=round_robin,
            session_affinity=session_affinity,
            max_static_locality=max_static_locality,
        ),
        _candidate_from_result(
            policy_name="session-affinity",
            replay_policy="session-affinity",
            lease_ms=None,
            min_prefix_tokens=None,
            result=session_affinity,
            round_robin=round_robin,
            session_affinity=session_affinity,
            max_static_locality=max_static_locality,
        ),
        _candidate_from_result(
            policy_name="prefix-aware-load-fallback",
            replay_policy="prefix-aware-load-fallback",
            lease_ms=None,
            min_prefix_tokens=None,
            result=prefix_aware,
            round_robin=round_robin,
            session_affinity=session_affinity,
            max_static_locality=max_static_locality,
        ),
    )
    phase_candidates = tuple(
        _candidate_from_result(
            policy_name="phase-locality-lease",
            replay_policy="agent-locality-lease",
            lease_ms=lease_ms,
            min_prefix_tokens=min_prefix_tokens,
            result=simulate_policy(
                policy="agent-locality-lease",
                requests=_requests_for_phase_locality(
                    requests,
                    lease_ms=lease_ms,
                    min_prefix_tokens=min_prefix_tokens,
                ),
                worker_ids=worker_ids,
            ),
            round_robin=round_robin,
            session_affinity=session_affinity,
            max_static_locality=max_static_locality,
        )
        for lease_ms in lease_candidates
        for min_prefix_tokens in min_prefix_candidates
    )
    candidates = baseline_candidates + phase_candidates
    winner = min(
        candidates,
        key=lambda candidate: _autotune_candidate_rank(
            candidate,
            max_static_locality=max_static_locality,
        ),
    )
    recommendation = recommend_policy_autotune(
        winner=winner,
        round_robin=round_robin,
        session_affinity=session_affinity,
        max_static_locality=max_static_locality,
    )
    report = PolicyAutotuneReport(
        trace_path=resolved_trace_path,
        out_dir=out_dir,
        worker_ids=worker_ids,
        request_count=len(requests),
        routed_request_count=sum(1 for request in requests if request.gpu_call_required),
        skipped_non_llm_count=skipped_non_llm_count,
        inferred_worker_count=inferred_worker_count,
        worker_inference_warnings=tuple(warnings),
        candidates=candidates,
        winner=winner,
        recommendation=recommendation,
        context_phase_signals=_autotune_context_phase_signals(requests),
    )
    write_policy_autotune_report(report)
    return report


def recommend_policy_autotune(
    *,
    winner: PolicyAutotuneCandidate,
    round_robin: PolicyReplayResult,
    session_affinity: PolicyReplayResult,
    max_static_locality: int,
) -> dict[str, Any]:
    if max_static_locality <= 0:
        reason = (
            f"Prefer {winner.policy_name}: the trace has no reusable locality signal, "
            f"so {winner.policy_name} is the safest low-complexity policy."
        )
    elif winner.policy_name == "phase-locality-lease":
        reason = (
            "Discovered phase-locality-lease parameters: "
            f"lease_ms={winner.lease_ms}, min_prefix_tokens={winner.min_prefix_tokens}. "
            f"This preserves {winner.result.estimated_locality_cache_value_tokens} "
            "estimated worker-local prefix tokens while changing worker-count imbalance "
            f"by {winner.worker_imbalance_vs_session_affinity:+d} versus static "
            "session affinity."
        )
    else:
        reason = (
            f"Prefer {winner.policy_name}: it matches the best observed locality value "
            "without requiring a phase-locality lease."
        )
    return {
        "preferred_policy": winner.replay_policy,
        "policy_name": winner.policy_name,
        "lease_ms": winner.lease_ms,
        "min_prefix_tokens": winner.min_prefix_tokens,
        "reason": reason,
        "decision_basis": [
            "choose round-robin when there is no reusable locality signal",
            "otherwise maximize estimated worker-local prefix-cache token value",
            "then minimize worker distribution imbalance",
            "then minimize session worker switches",
            "then prefer simpler baselines on exact ties",
        ],
        "deltas": {
            "locality_cache_tokens_vs_round_robin": winner.locality_tokens_vs_round_robin,
            "locality_retention_ratio_vs_best_static": winner.locality_retention_ratio,
            "worker_imbalance_vs_session_affinity": winner.worker_imbalance_vs_session_affinity,
            "session_worker_switches_vs_round_robin": winner.session_switches_vs_round_robin,
            "round_robin_locality_cache_tokens": (
                round_robin.estimated_locality_cache_value_tokens
            ),
            "session_affinity_locality_cache_tokens": (
                session_affinity.estimated_locality_cache_value_tokens
            ),
        },
    }


def write_policy_autotune_report(report: PolicyAutotuneReport) -> None:
    report.out_dir.mkdir(parents=True, exist_ok=True)
    payload = policy_autotune_report_to_dict(report)
    (report.out_dir / "policy_autotune_report.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (report.out_dir / "policy_autotune_report.md").write_text(
        render_policy_autotune_markdown(report),
        encoding="utf-8",
    )
    write_autolocality_results_tsv(report)
    (report.out_dir / "progress.json").write_text(
        json.dumps(autolocality_progress_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (report.out_dir / "best_policy.json").write_text(
        json.dumps(autolocality_best_policy_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def policy_autotune_report_to_dict(report: PolicyAutotuneReport) -> dict[str, Any]:
    return {
        "schema": POLICY_AUTOTUNE_SCHEMA,
        "trace_path": _shareable_path_label(report.trace_path),
        "worker_ids": list(report.worker_ids),
        "request_count": report.request_count,
        "routed_request_count": report.routed_request_count,
        "skipped_non_llm_count": report.skipped_non_llm_count,
        "inferred_worker_count": report.inferred_worker_count,
        "worker_inference_warnings": list(report.worker_inference_warnings),
        "recommendation": report.recommendation,
        "context_phase_signals": report.context_phase_signals,
        "winner": _autotune_candidate_to_dict(report.winner),
        "best_baseline": _autotune_candidate_to_dict(_best_baseline_candidate(report)),
        "winner_baseline_deltas": _baseline_deltas_for_candidate(report, report.winner),
        "candidates": [_autotune_candidate_to_dict(candidate) for candidate in report.candidates],
        "artifacts": {
            "results_tsv": "results.tsv",
            "progress_json": "progress.json",
            "best_policy_json": "best_policy.json",
            "report_json": "policy_autotune_report.json",
            "report_markdown": "policy_autotune_report.md",
        },
        "privacy": {
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
            "report_fields": "sanitized identifiers, hashes, counts, token estimates, and policy parameters only",
        },
    }


def write_autolocality_results_tsv(report: PolicyAutotuneReport) -> None:
    rows = list(_autolocality_ranked_result_rows(report))
    with (report.out_dir / "results.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUTOTUNE_RESULTS_FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def autolocality_progress_to_dict(report: PolicyAutotuneReport) -> dict[str, Any]:
    ranked_candidates = _ranked_candidates(report)
    phase_candidates = [
        candidate for candidate in report.candidates if candidate.policy_name == "phase-locality-lease"
    ]
    return {
        "schema": AUTOLOCALITY_PROGRESS_SCHEMA,
        "status": "complete",
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "trace_path": _shareable_path_label(report.trace_path),
        "request_count": report.request_count,
        "routed_request_count": report.routed_request_count,
        "worker_ids": list(report.worker_ids),
        "search_space": {
            "baselines": [
                candidate.policy_name for candidate in report.candidates
                if candidate.policy_name != "phase-locality-lease"
            ],
            "phase_policy": "phase-locality-lease",
            "lease_ms_candidates": sorted(
                {
                    candidate.lease_ms
                    for candidate in phase_candidates
                    if candidate.lease_ms is not None
                }
            ),
            "min_prefix_tokens_candidates": sorted(
                {
                    candidate.min_prefix_tokens
                    for candidate in phase_candidates
                    if candidate.min_prefix_tokens is not None
                }
            ),
            "candidate_count": len(report.candidates),
            "ranking": report.recommendation["decision_basis"],
        },
        "evaluated_count": len(report.candidates),
        "winner_label": _candidate_label(report.winner),
        "best_baseline_label": _candidate_label(_best_baseline_candidate(report)),
        "context_phase_signals": report.context_phase_signals,
        "events": [
            {
                "event": "candidate_evaluated",
                "rank": rank,
                "candidate": _candidate_label(candidate),
                "policy_name": candidate.policy_name,
                "replay_policy": candidate.replay_policy,
                "lease_ms": candidate.lease_ms,
                "min_prefix_tokens": candidate.min_prefix_tokens,
                "metrics": _candidate_metrics_to_dict(candidate),
            }
            for rank, candidate in enumerate(ranked_candidates, start=1)
        ],
        "privacy": {
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
        },
    }


def autolocality_best_policy_to_dict(report: PolicyAutotuneReport) -> dict[str, Any]:
    winner = report.winner
    best_baseline = _best_baseline_candidate(report)
    return {
        "schema": AUTOLOCALITY_BEST_POLICY_SCHEMA,
        "mode": "offline-hypothesis",
        "validation_required": True,
        "trace_path": _shareable_path_label(report.trace_path),
        "policy": {
            "policy_name": winner.policy_name,
            "replay_policy": winner.replay_policy,
            "lease_ms": winner.lease_ms,
            "min_prefix_tokens": winner.min_prefix_tokens,
            "label": _candidate_label(winner),
        },
        "best_baseline": _autotune_candidate_to_dict(best_baseline),
        "winner": _autotune_candidate_to_dict(winner),
        "baseline_deltas": _baseline_deltas_for_candidate(report, winner),
        "recommendation": report.recommendation,
        "context_phase_signals": report.context_phase_signals,
        "evidence_boundary": (
            "Offline replay over sanitized counters only. Treat this as a policy "
            "hypothesis generator; validate against vLLM, Ollama, SGLang, Modal, "
            "or local serving traces before changing production routing."
        ),
        "suggested_validation": {
            "command": (
                "locality policy-validation-ledger --prediction "
                "policy_autotune_report.json --validation <live-summary.json> "
                "--out <validation-report-dir>"
            ),
            "compare_against": [
                "round-robin",
                "session-affinity",
                "prefix-aware-load-fallback",
            ],
            "watch_metrics": [
                "worker-local prefix-cache value or hit ratio",
                "cold-prefix recompute tokens",
                "p95 latency",
                "worker distribution imbalance",
                "session worker switches",
            ],
        },
    }


def render_policy_autotune_markdown(report: PolicyAutotuneReport) -> str:
    best_baseline = _best_baseline_candidate(report)
    best_baseline_delta = _candidate_delta_to_dict(
        candidate=report.winner,
        baseline=best_baseline,
    )
    phase = report.context_phase_signals
    lines = [
        "# Locality AutoLocality Offline Experiment",
        "",
        f"Input trace: `{_shareable_path_label(report.trace_path)}`",
        f"LLM requests: {report.request_count}",
        f"Routed GPU calls: {report.routed_request_count}",
        f"Workers: {', '.join(report.worker_ids)}",
        "",
        "## Recommendation",
        "",
        f"**Winner:** `{_candidate_label(report.winner)}`",
        "",
        str(report.recommendation["reason"]),
        "",
        (
            "This is an offline hypothesis generator. Validate the winner against "
            "live or recorded serving evidence before changing production routing."
        ),
        "",
        "## Winner Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Locality/cache tokens | {report.winner.result.estimated_locality_cache_value_tokens} |",
        f"| Worker-count imbalance | {report.winner.result.worker_distribution_imbalance} |",
        f"| Session worker switches | {report.winner.result.session_worker_switch_count} |",
        f"| Lease reuse count | {report.winner.result.locality_lease_reuse_count} |",
        f"| Locality retention ratio | {_format_ratio(report.winner.locality_retention_ratio)} |",
        f"| Locality tokens vs round-robin | {report.winner.locality_tokens_vs_round_robin} |",
        f"| Imbalance vs session-affinity | {report.winner.worker_imbalance_vs_session_affinity} |",
        "",
        "## Baseline Delta",
        "",
        f"Best baseline: `{_candidate_label(best_baseline)}`",
        "",
        "| Metric | Winner vs best baseline |",
        "|---|---:|",
        (
            "| Locality/cache tokens | "
            f"{best_baseline_delta['estimated_locality_cache_value_tokens_delta']} |"
        ),
        (
            "| Missed locality/cache tokens | "
            f"{best_baseline_delta['estimated_missed_locality_cache_value_tokens_delta']} |"
        ),
        (
            "| Worker-count imbalance | "
            f"{best_baseline_delta['worker_distribution_imbalance_delta']} |"
        ),
        (
            "| Session worker switches | "
            f"{best_baseline_delta['session_worker_switch_count_delta']} |"
        ),
        (
            "| Lease reuse count | "
            f"{best_baseline_delta['locality_lease_reuse_count_delta']} |"
        ),
        "",
        "## Context Phase Signals",
        "",
        "| Signal | Value |",
        "|---|---:|",
        f"| Distinct context phases | {phase['phase_count']} |",
        f"| Same-session phase shifts | {phase['phase_shift_count']} |",
        f"| Phase-entry prefix tokens | {phase['phase_entry_prefix_tokens']} |",
        f"| Cache-hot follow-up prefix tokens | {phase['cache_hot_followup_prefix_tokens']} |",
        f"| Prefill-bound proxy rows | {phase['prefill_bound_proxy_row_count']} |",
        f"| Decode-bound proxy rows | {phase['decode_bound_proxy_row_count']} |",
        f"| Response-cache saved token proxy | {phase['response_cache_saved_tokens_proxy']} |",
        f"| Missed duplicate-response token proxy | {phase['response_cache_missed_duplicate_tokens_proxy']} |",
        f"| Compaction opportunity tokens | {phase['compaction_opportunity_tokens']} |",
        "",
        "## Top Candidates",
        "",
        (
            "| Candidate | Locality/cache tokens | vs best baseline | Imbalance | "
            "Switches | Lease reuse | Retention |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for candidate in _ranked_candidates(report)[:12]:
        vs_best_baseline = (
            candidate.result.estimated_locality_cache_value_tokens
            - best_baseline.result.estimated_locality_cache_value_tokens
        )
        lines.append(
            f"| {_candidate_label(candidate)} | "
            f"{candidate.result.estimated_locality_cache_value_tokens} | "
            f"{vs_best_baseline} | "
            f"{candidate.result.worker_distribution_imbalance} | "
            f"{candidate.result.session_worker_switch_count} | "
            f"{candidate.result.locality_lease_reuse_count} | "
            f"{_format_ratio(candidate.locality_retention_ratio)} |"
        )

    lines.extend(
        [
            "",
            "## Machine-Readable Artifacts",
            "",
            "- `results.tsv`: ranked candidates and baseline deltas.",
            "- `progress.json`: completed candidate-evaluation log and search space.",
            "- `best_policy.json`: winner, baseline comparison, and validation boundary.",
        ]
    )

    if report.worker_inference_warnings:
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {warning}" for warning in report.worker_inference_warnings)

    lines.extend(
        [
            "",
            "## Privacy",
            "",
            (
                "This report uses sanitized identifiers, prefix hashes, counts, token "
                "estimates, and policy parameters. It does not write prompts, completions, "
                "tool outputs, code, logs, secrets, or customer text."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _candidate_from_result(
    *,
    policy_name: AutotunePolicyName,
    replay_policy: ReplayPolicy,
    lease_ms: int | None,
    min_prefix_tokens: int | None,
    result: PolicyReplayResult,
    round_robin: PolicyReplayResult,
    session_affinity: PolicyReplayResult,
    max_static_locality: int,
) -> PolicyAutotuneCandidate:
    return PolicyAutotuneCandidate(
        policy_name=policy_name,
        replay_policy=replay_policy,
        lease_ms=lease_ms,
        min_prefix_tokens=min_prefix_tokens,
        result=result,
        locality_retention_ratio=_ratio_or_none(
            result.estimated_locality_cache_value_tokens,
            max_static_locality,
        ),
        locality_tokens_vs_round_robin=(
            result.estimated_locality_cache_value_tokens
            - round_robin.estimated_locality_cache_value_tokens
        ),
        worker_imbalance_vs_session_affinity=(
            result.worker_distribution_imbalance
            - session_affinity.worker_distribution_imbalance
        ),
        session_switches_vs_round_robin=(
            result.session_worker_switch_count - round_robin.session_worker_switch_count
        ),
    )


def _ranked_candidates(report: PolicyAutotuneReport) -> tuple[PolicyAutotuneCandidate, ...]:
    max_static_locality = _max_static_locality(report)
    return tuple(
        sorted(
            report.candidates,
            key=lambda candidate: _autotune_candidate_rank(
                candidate,
                max_static_locality=max_static_locality,
            ),
        )
    )


def _baseline_candidates(report: PolicyAutotuneReport) -> tuple[PolicyAutotuneCandidate, ...]:
    return tuple(
        candidate
        for candidate in report.candidates
        if candidate.policy_name != "phase-locality-lease"
    )


def _best_baseline_candidate(report: PolicyAutotuneReport) -> PolicyAutotuneCandidate:
    baselines = _baseline_candidates(report)
    if not baselines:
        raise ValueError("policy autotune report has no baseline candidates")
    max_static_locality = _max_static_locality(report)
    return min(
        baselines,
        key=lambda candidate: _autotune_candidate_rank(
            candidate,
            max_static_locality=max_static_locality,
        ),
    )


def _max_static_locality(report: PolicyAutotuneReport) -> int:
    baselines = _baseline_candidates(report)
    if not baselines:
        return 0
    return max(
        candidate.result.estimated_locality_cache_value_tokens
        for candidate in baselines
    )


def _candidate_metrics_to_dict(candidate: PolicyAutotuneCandidate) -> dict[str, Any]:
    result = candidate.result
    return {
        "estimated_locality_cache_value_tokens": (
            result.estimated_locality_cache_value_tokens
        ),
        "estimated_missed_locality_cache_value_tokens": (
            result.estimated_missed_locality_cache_value_tokens
        ),
        "estimated_response_cache_saved_tokens": result.estimated_response_cache_saved_tokens,
        "estimated_compaction_saved_tokens": result.estimated_compaction_saved_tokens,
        "estimated_total_token_value": result.estimated_total_token_value,
        "worker_distribution_imbalance": result.worker_distribution_imbalance,
        "worker_distribution_imbalance_ratio": result.worker_distribution_imbalance_ratio,
        "session_worker_switch_count": result.session_worker_switch_count,
        "locality_reuse_count": result.locality_reuse_count,
        "missed_locality_reuse_count": result.missed_locality_reuse_count,
        "locality_lease_reuse_count": result.locality_lease_reuse_count,
        "locality_retention_ratio": candidate.locality_retention_ratio,
        "worker_counts": result.worker_counts,
    }


def _baseline_deltas_for_candidate(
    report: PolicyAutotuneReport,
    candidate: PolicyAutotuneCandidate,
) -> dict[str, Any]:
    deltas: dict[str, Any] = {
        baseline.policy_name: _candidate_delta_to_dict(
            candidate=candidate,
            baseline=baseline,
        )
        for baseline in _baseline_candidates(report)
    }
    deltas["best_baseline"] = _candidate_delta_to_dict(
        candidate=candidate,
        baseline=_best_baseline_candidate(report),
    )
    return deltas


def _candidate_delta_to_dict(
    *,
    candidate: PolicyAutotuneCandidate,
    baseline: PolicyAutotuneCandidate,
) -> dict[str, Any]:
    result = candidate.result
    baseline_result = baseline.result
    return {
        "baseline_label": _candidate_label(baseline),
        "estimated_locality_cache_value_tokens_delta": (
            result.estimated_locality_cache_value_tokens
            - baseline_result.estimated_locality_cache_value_tokens
        ),
        "estimated_locality_cache_value_tokens_ratio": _ratio_or_none(
            result.estimated_locality_cache_value_tokens,
            baseline_result.estimated_locality_cache_value_tokens,
        ),
        "estimated_missed_locality_cache_value_tokens_delta": (
            result.estimated_missed_locality_cache_value_tokens
            - baseline_result.estimated_missed_locality_cache_value_tokens
        ),
        "worker_distribution_imbalance_delta": (
            result.worker_distribution_imbalance
            - baseline_result.worker_distribution_imbalance
        ),
        "session_worker_switch_count_delta": (
            result.session_worker_switch_count
            - baseline_result.session_worker_switch_count
        ),
        "locality_lease_reuse_count_delta": (
            result.locality_lease_reuse_count
            - baseline_result.locality_lease_reuse_count
        ),
        "estimated_total_token_value_delta": (
            result.estimated_total_token_value - baseline_result.estimated_total_token_value
        ),
    }


def _autolocality_ranked_result_rows(
    report: PolicyAutotuneReport,
) -> Iterable[dict[str, Any]]:
    best_baseline = _best_baseline_candidate(report)
    for rank, candidate in enumerate(_ranked_candidates(report), start=1):
        result = candidate.result
        yield {
            "rank": rank,
            "label": _candidate_label(candidate),
            "policy_family": (
                "phase-locality" if candidate.policy_name == "phase-locality-lease" else "baseline"
            ),
            "policy_name": candidate.policy_name,
            "replay_policy": candidate.replay_policy,
            "lease_ms": candidate.lease_ms,
            "min_prefix_tokens": candidate.min_prefix_tokens,
            "estimated_locality_cache_value_tokens": (
                result.estimated_locality_cache_value_tokens
            ),
            "estimated_missed_locality_cache_value_tokens": (
                result.estimated_missed_locality_cache_value_tokens
            ),
            "estimated_response_cache_saved_tokens": (
                result.estimated_response_cache_saved_tokens
            ),
            "estimated_compaction_saved_tokens": result.estimated_compaction_saved_tokens,
            "estimated_total_token_value": result.estimated_total_token_value,
            "worker_distribution_imbalance": result.worker_distribution_imbalance,
            "worker_distribution_imbalance_ratio": result.worker_distribution_imbalance_ratio,
            "session_worker_switch_count": result.session_worker_switch_count,
            "locality_reuse_count": result.locality_reuse_count,
            "missed_locality_reuse_count": result.missed_locality_reuse_count,
            "locality_lease_reuse_count": result.locality_lease_reuse_count,
            "locality_retention_ratio": candidate.locality_retention_ratio,
            "locality_tokens_vs_round_robin": candidate.locality_tokens_vs_round_robin,
            "locality_tokens_vs_best_baseline": (
                result.estimated_locality_cache_value_tokens
                - best_baseline.result.estimated_locality_cache_value_tokens
            ),
            "worker_imbalance_vs_session_affinity": (
                candidate.worker_imbalance_vs_session_affinity
            ),
            "worker_imbalance_vs_best_baseline": (
                result.worker_distribution_imbalance
                - best_baseline.result.worker_distribution_imbalance
            ),
            "session_switches_vs_round_robin": (
                candidate.session_switches_vs_round_robin
            ),
            "session_switches_vs_best_baseline": (
                result.session_worker_switch_count
                - best_baseline.result.session_worker_switch_count
            ),
            "worker_counts": _format_worker_counts(result.worker_counts),
        }


def _autotune_context_phase_signals(
    requests: list[ReplayRequest],
) -> dict[str, Any]:
    phases: dict[str, dict[str, Any]] = {}
    previous_phase_by_session: dict[str, str] = {}
    phase_shift_sessions: set[str] = set()
    phase_shift_count = 0
    phase_entry_prefix_tokens = 0
    cache_hot_followup_row_count = 0
    cache_hot_followup_prefix_tokens = 0
    response_cache_saved_tokens_proxy = 0
    response_cache_missed_duplicate_tokens_proxy = 0
    prefill_bound_proxy_row_count = 0
    decode_bound_proxy_row_count = 0
    compaction_opportunity_tokens = 0

    for request in requests:
        phase_key = request.locality_key
        if request.response_cache_hit:
            response_cache_saved_tokens_proxy += (
                request.prompt_tokens + request.output_tokens
            )
        elif request.duplicate_request_observed and request.gpu_call_required:
            response_cache_missed_duplicate_tokens_proxy += (
                request.prompt_tokens + request.output_tokens
            )
        compaction_opportunity_tokens += request.compaction_opportunity_tokens
        if request.gpu_call_required and _request_prefill_bound_proxy(request):
            prefill_bound_proxy_row_count += 1
        if request.gpu_call_required and _request_decode_bound_proxy(request):
            decode_bound_proxy_row_count += 1

        if phase_key is None:
            continue
        phase = phases.setdefault(
            phase_key,
            {
                "phase_key": phase_key,
                "row_count": 0,
                "worker_ids": set(),
                "cacheable_prefix_tokens_total": 0,
                "cache_hot_followup_row_count": 0,
                "response_cache_hit_count": 0,
            },
        )
        phase["row_count"] += 1
        phase["cacheable_prefix_tokens_total"] += request.cacheable_prefix_tokens
        if request.source_worker_id is not None:
            phase["worker_ids"].add(request.source_worker_id)
        if request.response_cache_hit:
            phase["response_cache_hit_count"] += 1

        previous_phase = previous_phase_by_session.get(request.session_key)
        same_phase_followup = previous_phase == phase_key
        if same_phase_followup or request.response_cache_hit:
            cache_hot_followup_row_count += 1
            cache_hot_followup_prefix_tokens += request.cacheable_prefix_tokens
            phase["cache_hot_followup_row_count"] += 1
        else:
            phase_entry_prefix_tokens += request.cacheable_prefix_tokens
            if previous_phase is not None:
                phase_shift_count += 1
                phase_shift_sessions.add(request.session_key)
        previous_phase_by_session[request.session_key] = phase_key

    top_phases = [
        {
            "phase_key": str(value["phase_key"]),
            "row_count": int(value["row_count"]),
            "worker_count": len(value["worker_ids"]),
            "cacheable_prefix_tokens_total": int(
                value["cacheable_prefix_tokens_total"]
            ),
            "cache_hot_followup_row_count": int(value["cache_hot_followup_row_count"]),
            "response_cache_hit_count": int(value["response_cache_hit_count"]),
        }
        for value in sorted(
            phases.values(),
            key=lambda item: (
                -int(item["cacheable_prefix_tokens_total"]),
                -int(item["row_count"]),
                str(item["phase_key"]),
            ),
        )[:5]
    ]
    return {
        "phase_key_source": "replay_request.locality_key",
        "phase_count": len(phases),
        "phase_shift_count": phase_shift_count,
        "phase_shift_session_count": len(phase_shift_sessions),
        "phase_entry_prefix_tokens": phase_entry_prefix_tokens,
        "cache_hot_followup_row_count": cache_hot_followup_row_count,
        "cache_hot_followup_prefix_tokens": cache_hot_followup_prefix_tokens,
        "prefill_bound_proxy_row_count": prefill_bound_proxy_row_count,
        "decode_bound_proxy_row_count": decode_bound_proxy_row_count,
        "response_cache_saved_tokens_proxy": response_cache_saved_tokens_proxy,
        "response_cache_missed_duplicate_tokens_proxy": (
            response_cache_missed_duplicate_tokens_proxy
        ),
        "compaction_opportunity_tokens": compaction_opportunity_tokens,
        "top_phases": top_phases,
        "policy_opportunities": _autotune_context_phase_policy_opportunities(
            phase_count=len(phases),
            phase_shift_count=phase_shift_count,
            cache_hot_followup_prefix_tokens=cache_hot_followup_prefix_tokens,
            compaction_opportunity_tokens=compaction_opportunity_tokens,
            response_cache_missed_duplicate_tokens_proxy=(
                response_cache_missed_duplicate_tokens_proxy
            ),
            decode_bound_proxy_row_count=decode_bound_proxy_row_count,
        ),
        "signal_boundary": (
            "Offline context phases are inferred from sanitized locality keys, token "
            "counts, duplicate/cache flags, and compaction counters. They are policy "
            "discovery hypotheses, not exact engine KV-cache events."
        ),
    }


def _autotune_context_phase_policy_opportunities(
    *,
    phase_count: int,
    phase_shift_count: int,
    cache_hot_followup_prefix_tokens: int,
    compaction_opportunity_tokens: int,
    response_cache_missed_duplicate_tokens_proxy: int,
    decode_bound_proxy_row_count: int,
) -> list[dict[str, Any]]:
    opportunities: list[dict[str, Any]] = []
    if phase_count > 0 and cache_hot_followup_prefix_tokens > 0:
        opportunities.append(
            {
                "name": "phase_locality_lease",
                "status": "present",
                "evidence": (
                    f"{cache_hot_followup_prefix_tokens} cache-hot follow-up "
                    f"prefix tokens across {phase_count} inferred phases"
                ),
            }
        )
    if phase_shift_count > 0:
        opportunities.append(
            {
                "name": "phase_release_boundary",
                "status": "present",
                "evidence": f"{phase_shift_count} same-session phase shifts",
            }
        )
    if compaction_opportunity_tokens > 0:
        opportunities.append(
            {
                "name": "context_compaction",
                "status": "present",
                "evidence": f"{compaction_opportunity_tokens} opportunity tokens",
            }
        )
    if response_cache_missed_duplicate_tokens_proxy > 0:
        opportunities.append(
            {
                "name": "response_cache_dedup",
                "status": "present",
                "evidence": (
                    f"{response_cache_missed_duplicate_tokens_proxy} duplicate "
                    "tokens still routed to GPU"
                ),
            }
        )
    if decode_bound_proxy_row_count > 0:
        opportunities.append(
            {
                "name": "decode_batching_review",
                "status": "review",
                "evidence": f"{decode_bound_proxy_row_count} decode-bound proxy rows",
            }
        )
    return opportunities


def _request_prefill_bound_proxy(request: ReplayRequest) -> bool:
    return (
        request.cacheable_prefix_tokens >= 1024
        and request.cacheable_prefix_tokens >= request.output_tokens * 4
    )


def _request_decode_bound_proxy(request: ReplayRequest) -> bool:
    return (
        request.output_tokens >= 128
        and request.output_tokens >= request.cacheable_prefix_tokens
    )


def _requests_for_phase_locality(
    requests: Iterable[ReplayRequest],
    *,
    lease_ms: int,
    min_prefix_tokens: int,
) -> list[ReplayRequest]:
    tuned: list[ReplayRequest] = []
    for request in requests:
        if request.cacheable_prefix_tokens >= min_prefix_tokens and request.locality_score > 0:
            tuned.append(
                replace(
                    request,
                    lease_ms=lease_ms,
                    locality_reason=_append_threshold_reason(
                        request.locality_reason,
                        min_prefix_tokens=min_prefix_tokens,
                    ),
                )
            )
            continue
        tuned.append(
            replace(
                request,
                lease_ms=lease_ms,
                locality_score=0,
                locality_reason="below_min_prefix_tokens",
            )
        )
    return tuned


def _autotune_candidate_rank(
    candidate: PolicyAutotuneCandidate,
    *,
    max_static_locality: int,
) -> tuple[int, int, int, int, int, int]:
    result = candidate.result
    if max_static_locality <= 0:
        return (
            result.worker_distribution_imbalance,
            result.session_worker_switch_count,
            _no_locality_policy_complexity(candidate),
            0,
            candidate.lease_ms or 0,
            -(candidate.min_prefix_tokens or 0),
        )
    return (
        -result.estimated_locality_cache_value_tokens,
        result.worker_distribution_imbalance,
        result.session_worker_switch_count,
        _locality_policy_complexity(candidate),
        candidate.lease_ms or 0,
        -(candidate.min_prefix_tokens or 0),
    )


def _locality_policy_complexity(candidate: PolicyAutotuneCandidate) -> int:
    if candidate.policy_name == "round-robin":
        return 0
    if candidate.policy_name == "session-affinity":
        return 1
    if candidate.policy_name == "prefix-aware-load-fallback":
        return 2
    return 3


def _no_locality_policy_complexity(candidate: PolicyAutotuneCandidate) -> int:
    if candidate.policy_name == "round-robin":
        return 0
    if candidate.policy_name == "prefix-aware-load-fallback":
        return 1
    if candidate.policy_name == "phase-locality-lease":
        return 2
    return 3


def _autotune_candidate_to_dict(candidate: PolicyAutotuneCandidate) -> dict[str, Any]:
    return {
        "label": _candidate_label(candidate),
        "policy_family": (
            "phase-locality" if candidate.policy_name == "phase-locality-lease" else "baseline"
        ),
        "policy_name": candidate.policy_name,
        "replay_policy": candidate.replay_policy,
        "lease_ms": candidate.lease_ms,
        "min_prefix_tokens": candidate.min_prefix_tokens,
        "estimated_locality_cache_value_tokens": (
            candidate.result.estimated_locality_cache_value_tokens
        ),
        "worker_distribution_imbalance": candidate.result.worker_distribution_imbalance,
        "session_worker_switch_count": candidate.result.session_worker_switch_count,
        "locality_lease_reuse_count": candidate.result.locality_lease_reuse_count,
        "locality_retention_ratio": candidate.locality_retention_ratio,
        "locality_tokens_vs_round_robin": candidate.locality_tokens_vs_round_robin,
        "worker_imbalance_vs_session_affinity": (
            candidate.worker_imbalance_vs_session_affinity
        ),
        "session_switches_vs_round_robin": candidate.session_switches_vs_round_robin,
        "worker_counts": candidate.result.worker_counts,
    }


def _candidate_label(candidate: PolicyAutotuneCandidate) -> str:
    if candidate.policy_name != "phase-locality-lease":
        return candidate.policy_name
    return (
        f"phase-locality-lease@{candidate.lease_ms}ms"
        f"/min_prefix={candidate.min_prefix_tokens}"
    )


def _append_threshold_reason(reason: str, *, min_prefix_tokens: int) -> str:
    if min_prefix_tokens <= 0:
        return reason
    return f"{reason}+min_prefix_tokens_{min_prefix_tokens}"


def _normalize_nonnegative_candidates(
    candidates: Iterable[int],
    *,
    label: str,
) -> tuple[int, ...]:
    normalized: list[int] = []
    for candidate in candidates:
        if candidate < 0:
            raise ValueError(f"{label} must be >= 0")
        if candidate not in normalized:
            normalized.append(candidate)
    if not normalized:
        raise ValueError(f"at least one {label} value is required")
    return tuple(sorted(normalized))


def _ratio_or_none(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round(numerator / denominator, 6)


def _format_ratio(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}"


def _format_worker_counts(worker_counts: dict[str, int]) -> str:
    return "|".join(f"{worker}:{count}" for worker, count in sorted(worker_counts.items()))
