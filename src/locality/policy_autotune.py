from __future__ import annotations

import json
from dataclasses import dataclass, replace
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


def policy_autotune_report_to_dict(report: PolicyAutotuneReport) -> dict[str, Any]:
    return {
        "schema": "locality-policy-autotune-v1",
        "trace_path": _shareable_path_label(report.trace_path),
        "worker_ids": list(report.worker_ids),
        "request_count": report.request_count,
        "routed_request_count": report.routed_request_count,
        "skipped_non_llm_count": report.skipped_non_llm_count,
        "inferred_worker_count": report.inferred_worker_count,
        "worker_inference_warnings": list(report.worker_inference_warnings),
        "recommendation": report.recommendation,
        "winner": _autotune_candidate_to_dict(report.winner),
        "candidates": [_autotune_candidate_to_dict(candidate) for candidate in report.candidates],
        "privacy": {
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
            "report_fields": "sanitized identifiers, hashes, counts, token estimates, and policy parameters only",
        },
    }


def render_policy_autotune_markdown(report: PolicyAutotuneReport) -> str:
    lines = [
        "# Locality Policy Autotune",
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
        "## Top Candidates",
        "",
        (
            "| Candidate | Locality/cache tokens | Imbalance | Switches | "
            "Lease reuse | Retention |"
        ),
        "|---|---:|---:|---:|---:|---:|",
    ]
    for candidate in sorted(
        report.candidates,
        key=lambda item: _autotune_candidate_rank(
            item,
            max_static_locality=max(
                report.recommendation["deltas"]["round_robin_locality_cache_tokens"],
                report.recommendation["deltas"]["session_affinity_locality_cache_tokens"],
            ),
        ),
    )[:12]:
        lines.append(
            f"| {_candidate_label(candidate)} | "
            f"{candidate.result.estimated_locality_cache_value_tokens} | "
            f"{candidate.result.worker_distribution_imbalance} | "
            f"{candidate.result.session_worker_switch_count} | "
            f"{candidate.result.locality_lease_reuse_count} | "
            f"{_format_ratio(candidate.locality_retention_ratio)} |"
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
