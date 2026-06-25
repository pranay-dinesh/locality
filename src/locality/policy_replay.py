from __future__ import annotations

import json
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, Literal

from locality.agent_gateway import DEFAULT_AGENT_LOCALITY_LEASE_MS

ReplayPolicy = Literal[
    "round-robin",
    "session-affinity",
    "prefix-aware-load-fallback",
    "agent-locality-lease",
]

REPLAY_POLICIES: tuple[ReplayPolicy, ...] = (
    "round-robin",
    "session-affinity",
    "prefix-aware-load-fallback",
    "agent-locality-lease",
)
DEFAULT_POLICY_SWEEP_LEASE_MS: tuple[int, ...] = (0, 50, 100, 250, 400, 500, 1000, 2000)
DEFAULT_PREFIX_AWARE_LOAD_FALLBACK_MAX_IMBALANCE = 1


def _shareable_path_label(path: Path, *, placeholder: str = "<redacted-trace-source>") -> str:
    if path.is_absolute() or ".." in path.parts:
        return placeholder
    return path.as_posix()


@dataclass(frozen=True)
class ReplayRequest:
    row_index: int
    session_key: str
    request_id: str
    workflow_id: str
    step_id: str
    routing_time_ms: int
    source_worker_id: str | None
    upstream_count: int | None
    locality_key: str | None
    cacheable_prefix_tokens: int
    prompt_tokens: int
    output_tokens: int
    response_cache_hit: bool
    gpu_call_required: bool
    duplicate_request_observed: bool
    compaction_saved_tokens: int
    compaction_opportunity_tokens: int
    lease_ms: int
    locality_score: int
    locality_reason: str


@dataclass(frozen=True)
class PolicyReplayResult:
    policy: ReplayPolicy
    request_count: int
    routed_request_count: int
    session_count: int
    worker_count: int
    worker_counts: dict[str, int]
    worker_distribution_imbalance: int
    worker_distribution_imbalance_ratio: float | None
    session_worker_switch_count: int
    session_worker_switches_by_session: dict[str, int]
    locality_reuse_count: int
    missed_locality_reuse_count: int
    locality_lease_active_count: int
    locality_lease_new_count: int
    locality_lease_reuse_count: int
    locality_lease_expired_count: int
    locality_no_lease_count: int
    estimated_locality_cache_value_tokens: int
    estimated_missed_locality_cache_value_tokens: int
    estimated_response_cache_saved_tokens: int
    estimated_compaction_saved_tokens: int
    estimated_compaction_opportunity_tokens: int
    estimated_total_token_value: int
    locality_reason_counts: dict[str, int]


@dataclass(frozen=True)
class PolicyReplayReport:
    trace_path: Path
    out_dir: Path
    worker_ids: tuple[str, ...]
    request_count: int
    routed_request_count: int
    skipped_non_llm_count: int
    inferred_worker_count: int | None
    worker_inference_warnings: tuple[str, ...]
    policies: dict[ReplayPolicy, PolicyReplayResult]
    recommendation: dict[str, Any]


@dataclass(frozen=True)
class PolicySweepCandidate:
    lease_ms: int
    result: PolicyReplayResult


@dataclass(frozen=True)
class PolicySweepReport:
    trace_path: Path
    out_dir: Path
    worker_ids: tuple[str, ...]
    request_count: int
    routed_request_count: int
    skipped_non_llm_count: int
    inferred_worker_count: int | None
    worker_inference_warnings: tuple[str, ...]
    baselines: dict[ReplayPolicy, PolicyReplayResult]
    candidates: tuple[PolicySweepCandidate, ...]
    winner: PolicySweepCandidate
    recommendation: dict[str, Any]


@dataclass(frozen=True)
class PolicyDiscoveryChoice:
    policy: ReplayPolicy
    lease_ms: int | None
    result: PolicyReplayResult


@dataclass(frozen=True)
class PolicyDiscoveryScenario:
    name: str
    trace_path: Path
    worker_ids: tuple[str, ...]
    request_count: int
    routed_request_count: int
    skipped_non_llm_count: int
    inferred_worker_count: int | None
    worker_inference_warnings: tuple[str, ...]
    choices: tuple[PolicyDiscoveryChoice, ...]
    winner: PolicyDiscoveryChoice
    explanation: str


@dataclass(frozen=True)
class PolicyDiscoverySuiteReport:
    trace_dir: Path
    out_dir: Path
    scenario_count: int
    scenarios: tuple[PolicyDiscoveryScenario, ...]
    winner_counts: dict[str, int]
    recommendation: dict[str, Any]


@dataclass(frozen=True)
class _RawReplayRow:
    row_index: int
    row: dict[str, Any]
    explicit_routing_time_ms: int | None
    start_time_ms: int | None


@dataclass(frozen=True)
class _LeaseState:
    worker_id: str
    expires_at_ms: int
    score: int
    reason: str
    lease_ms: int


def run_policy_replay_lab(
    *,
    trace_path: Path,
    out_dir: Path,
    workers: Iterable[str] = (),
    default_lease_ms: int = DEFAULT_AGENT_LOCALITY_LEASE_MS,
) -> PolicyReplayReport:
    """Replay sanitized gateway agent traces through local routing policies."""

    resolved_trace_path = resolve_agent_trace_path(trace_path)
    requests, skipped_non_llm_count = load_replay_requests(
        resolved_trace_path,
        default_lease_ms=default_lease_ms,
    )
    if not requests:
        raise ValueError("agent trace does not contain any LLM rows to replay")

    worker_ids, warnings, inferred_worker_count = infer_replay_workers(requests, workers)
    policies = {
        policy: simulate_policy(policy=policy, requests=requests, worker_ids=worker_ids)
        for policy in REPLAY_POLICIES
    }
    recommendation = recommend_policy(policies)
    report = PolicyReplayReport(
        trace_path=resolved_trace_path,
        out_dir=out_dir,
        worker_ids=worker_ids,
        request_count=len(requests),
        routed_request_count=sum(1 for request in requests if request.gpu_call_required),
        skipped_non_llm_count=skipped_non_llm_count,
        inferred_worker_count=inferred_worker_count,
        worker_inference_warnings=tuple(warnings),
        policies=policies,
        recommendation=recommendation,
    )
    write_policy_replay_report(report)
    return report


def run_policy_sweep(
    *,
    trace_path: Path,
    out_dir: Path,
    workers: Iterable[str] = (),
    lease_ms_candidates: Iterable[int] = DEFAULT_POLICY_SWEEP_LEASE_MS,
    default_lease_ms: int = DEFAULT_AGENT_LOCALITY_LEASE_MS,
) -> PolicySweepReport:
    """Search bounded locality-lease durations against sanitized agent traces."""

    candidates_ms = _normalize_lease_ms_candidates(lease_ms_candidates)
    resolved_trace_path = resolve_agent_trace_path(trace_path)
    requests, skipped_non_llm_count = load_replay_requests(
        resolved_trace_path,
        default_lease_ms=default_lease_ms,
    )
    if not requests:
        raise ValueError("agent trace does not contain any LLM rows to sweep")

    worker_ids, warnings, inferred_worker_count = infer_replay_workers(requests, workers)
    baseline_policies: tuple[ReplayPolicy, ...] = (
        "round-robin",
        "session-affinity",
        "prefix-aware-load-fallback",
    )
    baselines = {
        policy: simulate_policy(policy=policy, requests=requests, worker_ids=worker_ids)
        for policy in baseline_policies
    }
    candidates = tuple(
        PolicySweepCandidate(
            lease_ms=lease_ms,
            result=simulate_policy(
                policy="agent-locality-lease",
                requests=_requests_with_lease_ms(requests, lease_ms),
                worker_ids=worker_ids,
            ),
        )
        for lease_ms in candidates_ms
    )
    winner = min(candidates, key=_policy_sweep_candidate_rank)
    recommendation = recommend_policy_sweep(baselines=baselines, candidates=candidates)
    report = PolicySweepReport(
        trace_path=resolved_trace_path,
        out_dir=out_dir,
        worker_ids=worker_ids,
        request_count=len(requests),
        routed_request_count=sum(1 for request in requests if request.gpu_call_required),
        skipped_non_llm_count=skipped_non_llm_count,
        inferred_worker_count=inferred_worker_count,
        worker_inference_warnings=tuple(warnings),
        baselines=baselines,
        candidates=candidates,
        winner=winner,
        recommendation=recommendation,
    )
    write_policy_sweep_report(report)
    return report


def run_policy_discovery_suite(
    *,
    trace_dir: Path,
    out_dir: Path,
    workers: Iterable[str] = (),
    lease_ms_candidates: Iterable[int] = DEFAULT_POLICY_SWEEP_LEASE_MS,
    default_lease_ms: int = DEFAULT_AGENT_LOCALITY_LEASE_MS,
) -> PolicyDiscoverySuiteReport:
    """Evaluate policy choices across a suite of sanitized agent trace scenarios."""

    candidates_ms = _normalize_lease_ms_candidates(lease_ms_candidates)
    trace_paths = discover_policy_suite_traces(trace_dir)
    scenarios = tuple(
        _run_policy_discovery_scenario(
            trace_path=trace_path,
            suite_root=trace_dir,
            workers=workers,
            lease_ms_candidates=candidates_ms,
            default_lease_ms=default_lease_ms,
        )
        for trace_path in trace_paths
    )
    winner_counts = _policy_discovery_winner_counts(scenarios)
    recommendation = recommend_policy_discovery_suite(scenarios, winner_counts)
    report = PolicyDiscoverySuiteReport(
        trace_dir=trace_dir,
        out_dir=out_dir,
        scenario_count=len(scenarios),
        scenarios=scenarios,
        winner_counts=winner_counts,
        recommendation=recommendation,
    )
    write_policy_discovery_suite_report(report)
    return report


def discover_policy_suite_traces(trace_dir: Path) -> tuple[Path, ...]:
    direct_trace = resolve_agent_trace_path(trace_dir)
    if direct_trace.exists():
        return (direct_trace,)
    if not trace_dir.exists():
        raise FileNotFoundError(trace_dir)
    if not trace_dir.is_dir():
        raise ValueError(f"policy discovery suite path is not a directory: {trace_dir}")

    trace_paths = tuple(
        child / "agent_trace.jsonl"
        for child in sorted(trace_dir.iterdir(), key=lambda path: path.name)
        if child.is_dir() and (child / "agent_trace.jsonl").exists()
    )
    if not trace_paths:
        raise ValueError(
            "policy discovery suite requires an agent_trace.jsonl file or child "
            "directories containing agent_trace.jsonl"
        )
    return trace_paths


def resolve_agent_trace_path(trace_path: Path) -> Path:
    if trace_path.is_dir():
        return trace_path / "agent_trace.jsonl"
    return trace_path


def load_replay_requests(
    trace_path: Path,
    *,
    default_lease_ms: int = DEFAULT_AGENT_LOCALITY_LEASE_MS,
) -> tuple[list[ReplayRequest], int]:
    if not trace_path.exists():
        raise FileNotFoundError(trace_path)

    raw_rows = _read_raw_rows(trace_path)
    llm_rows = [raw for raw in raw_rows if _is_llm_trace_row(raw.row)]
    skipped_non_llm_count = len(raw_rows) - len(llm_rows)
    base_start_ms = _base_start_time_ms(llm_rows)

    requests = [
        _coerce_replay_request(
            raw,
            base_start_ms=base_start_ms,
            default_lease_ms=default_lease_ms,
        )
        for raw in llm_rows
    ]
    return (
        sorted(requests, key=lambda request: (request.routing_time_ms, request.row_index)),
        skipped_non_llm_count,
    )


def infer_replay_workers(
    requests: Iterable[ReplayRequest],
    workers: Iterable[str] = (),
) -> tuple[tuple[str, ...], list[str], int | None]:
    explicit_workers = tuple(dict.fromkeys(worker.strip() for worker in workers if worker.strip()))
    if explicit_workers:
        return explicit_workers, [], None

    observed_workers: list[str] = []
    inferred_worker_count: int | None = None
    for request in requests:
        if request.source_worker_id and request.source_worker_id not in observed_workers:
            observed_workers.append(request.source_worker_id)
        if request.upstream_count is not None:
            inferred_worker_count = max(inferred_worker_count or 0, request.upstream_count)

    warnings: list[str] = []
    if not observed_workers:
        observed_workers.append("worker-01")
        warnings.append("No worker ids were present; using a single synthetic worker.")

    if inferred_worker_count is not None and inferred_worker_count > len(observed_workers):
        missing_count = inferred_worker_count - len(observed_workers)
        for index in range(missing_count):
            observed_workers.append(f"synthetic-worker-{index + 1:02d}")
        warnings.append(
            "Trace reported more upstream workers than were observed; "
            "added deterministic synthetic worker ids. Pass --worker to override."
        )

    return tuple(observed_workers), warnings, inferred_worker_count


def simulate_policy(
    *,
    policy: ReplayPolicy,
    requests: list[ReplayRequest],
    worker_ids: tuple[str, ...],
) -> PolicyReplayResult:
    if not worker_ids:
        raise ValueError("at least one worker id is required")

    round_robin_index = 0
    session_workers: dict[str, str] = {}
    leases: dict[str, _LeaseState] = {}
    worker_seen_keys: dict[str, set[str]] = {worker_id: set() for worker_id in worker_ids}
    globally_seen_keys: set[str] = set()
    session_sequences: dict[str, list[str]] = {}
    worker_counts: dict[str, int] = {worker_id: 0 for worker_id in worker_ids}
    locality_reason_values: list[str] = []

    routed_request_count = 0
    locality_reuse_count = 0
    missed_locality_reuse_count = 0
    lease_active_count = 0
    lease_new_count = 0
    lease_reuse_count = 0
    lease_expired_count = 0
    no_lease_count = 0
    estimated_locality_value = 0
    estimated_missed_locality_value = 0
    estimated_response_cache_savings = 0
    estimated_compaction_savings = 0
    estimated_compaction_opportunity = 0

    for request in requests:
        estimated_response_cache_savings += _response_cache_saved_tokens(request)
        estimated_compaction_savings += request.compaction_saved_tokens
        estimated_compaction_opportunity += request.compaction_opportunity_tokens

        if not request.gpu_call_required:
            continue

        worker_id: str
        lease_active = False
        routed_request_count += 1
        if policy == "round-robin":
            worker_id = worker_ids[round_robin_index % len(worker_ids)]
            round_robin_index += 1
            no_lease_count += 1
        elif policy == "session-affinity":
            worker_id = session_workers.get(request.session_key, "")
            if not worker_id:
                worker_id = worker_ids[round_robin_index % len(worker_ids)]
                round_robin_index += 1
                session_workers[request.session_key] = worker_id
            no_lease_count += 1
        elif policy == "prefix-aware-load-fallback":
            worker_id = _select_prefix_aware_load_fallback_worker(
                request=request,
                worker_ids=worker_ids,
                worker_counts=worker_counts,
                worker_seen_keys=worker_seen_keys,
                round_robin_index=round_robin_index,
            )
            round_robin_index += 1
            no_lease_count += 1
        else:
            worker_id, lease_active, lease_was_new, lease_was_reused, lease_expired = (
                _select_lease_worker(
                    request=request,
                    worker_ids=worker_ids,
                    round_robin_index=round_robin_index,
                    leases=leases,
                )
            )
            if not lease_was_reused:
                round_robin_index += 1
            if lease_active:
                lease_active_count += 1
                locality_reason_values.append(request.locality_reason)
            else:
                no_lease_count += 1
            if lease_was_new:
                lease_new_count += 1
            if lease_was_reused:
                lease_reuse_count += 1
            if lease_expired:
                lease_expired_count += 1

        worker_counts[worker_id] = worker_counts.get(worker_id, 0) + 1
        session_sequences.setdefault(request.session_key, []).append(worker_id)

        if request.locality_key is None:
            continue
        seen_on_worker = request.locality_key in worker_seen_keys.setdefault(worker_id, set())
        seen_globally = request.locality_key in globally_seen_keys
        if seen_on_worker:
            locality_reuse_count += 1
            estimated_locality_value += request.cacheable_prefix_tokens
        elif seen_globally:
            missed_locality_reuse_count += 1
            estimated_missed_locality_value += request.cacheable_prefix_tokens
        worker_seen_keys[worker_id].add(request.locality_key)
        globally_seen_keys.add(request.locality_key)

    switches_by_session = {
        session_key: _count_switches(sequence)
        for session_key, sequence in sorted(session_sequences.items())
    }
    imbalance = _worker_distribution_imbalance(worker_counts)
    imbalance_ratio = _worker_distribution_imbalance_ratio(worker_counts)
    total_token_value = (
        estimated_locality_value
        + estimated_response_cache_savings
        + estimated_compaction_savings
    )
    return PolicyReplayResult(
        policy=policy,
        request_count=len(requests),
        routed_request_count=routed_request_count,
        session_count=len({request.session_key for request in requests}),
        worker_count=len(worker_ids),
        worker_counts={worker_id: worker_counts.get(worker_id, 0) for worker_id in worker_ids},
        worker_distribution_imbalance=imbalance,
        worker_distribution_imbalance_ratio=imbalance_ratio,
        session_worker_switch_count=sum(switches_by_session.values()),
        session_worker_switches_by_session=switches_by_session,
        locality_reuse_count=locality_reuse_count,
        missed_locality_reuse_count=missed_locality_reuse_count,
        locality_lease_active_count=lease_active_count,
        locality_lease_new_count=lease_new_count,
        locality_lease_reuse_count=lease_reuse_count,
        locality_lease_expired_count=lease_expired_count,
        locality_no_lease_count=no_lease_count,
        estimated_locality_cache_value_tokens=estimated_locality_value,
        estimated_missed_locality_cache_value_tokens=estimated_missed_locality_value,
        estimated_response_cache_saved_tokens=estimated_response_cache_savings,
        estimated_compaction_saved_tokens=estimated_compaction_savings,
        estimated_compaction_opportunity_tokens=estimated_compaction_opportunity,
        estimated_total_token_value=total_token_value,
        locality_reason_counts=_count_values(locality_reason_values),
    )


def recommend_policy(
    policies: dict[ReplayPolicy, PolicyReplayResult],
) -> dict[str, Any]:
    if set(policies) != set(REPLAY_POLICIES):
        raise ValueError("recommendation requires all replay policies")

    max_locality_value = max(
        result.estimated_locality_cache_value_tokens for result in policies.values()
    )
    if max_locality_value > 0:
        tie_order: dict[ReplayPolicy, int] = {
            "round-robin": 0,
            "session-affinity": 1,
            "prefix-aware-load-fallback": 2,
            "agent-locality-lease": 3,
        }
    else:
        tie_order = {
            "round-robin": 0,
            "prefix-aware-load-fallback": 1,
            "agent-locality-lease": 2,
            "session-affinity": 3,
        }

    preferred = min(
        policies.values(),
        key=lambda result: (
            -result.estimated_locality_cache_value_tokens,
            result.worker_distribution_imbalance,
            result.session_worker_switch_count,
            tie_order[result.policy],
        ),
    )
    runner_up = min(
        (result for result in policies.values() if result.policy != preferred.policy),
        key=lambda result: (
            -result.estimated_locality_cache_value_tokens,
            result.worker_distribution_imbalance,
            result.session_worker_switch_count,
            tie_order[result.policy],
        ),
    )
    round_robin = policies["round-robin"]
    session_affinity = policies["session-affinity"]
    locality_multiplier = _ratio_float(
        preferred.estimated_locality_cache_value_tokens,
        round_robin.estimated_locality_cache_value_tokens,
    )
    locality_delta_vs_round_robin = (
        preferred.estimated_locality_cache_value_tokens
        - round_robin.estimated_locality_cache_value_tokens
    )
    switch_delta_vs_round_robin = (
        preferred.session_worker_switch_count
        - round_robin.session_worker_switch_count
    )
    imbalance_delta_vs_session_affinity = (
        preferred.worker_distribution_imbalance
        - session_affinity.worker_distribution_imbalance
    )
    if max_locality_value > 0:
        multiplier_text = (
            f" ({locality_multiplier:.2f}x round-robin)"
            if locality_multiplier is not None
            else ""
        )
        reason = (
            f"Prefer {preferred.policy}: it preserves "
            f"{preferred.estimated_locality_cache_value_tokens} estimated "
            f"worker-local prefix tokens{multiplier_text} while recording "
            f"a session worker switch count of {preferred.session_worker_switch_count} and "
            f"{preferred.worker_distribution_imbalance} worker-count imbalance. "
            f"Runner-up {runner_up.policy} preserves "
            f"{runner_up.estimated_locality_cache_value_tokens} tokens."
        )
    else:
        reason = (
            f"Prefer {preferred.policy}: the trace has no reusable locality key, "
            f"so the lowest worker-count imbalance ({preferred.worker_distribution_imbalance}) "
            "is the safest first policy."
        )

    return {
        "preferred_policy": preferred.policy,
        "reason": reason,
        "decision_basis": [
            "maximize estimated worker-local prefix-cache token value",
            "then minimize worker distribution imbalance",
            "then minimize session worker switches",
            "then prefer simpler baselines on exact ties",
        ],
        "runner_up_policy": runner_up.policy,
        "headline": _recommendation_headline(
            preferred=preferred,
            round_robin=round_robin,
            session_affinity=session_affinity,
            locality_multiplier=locality_multiplier,
        ),
        "deltas": {
            "locality_cache_tokens_vs_round_robin": locality_delta_vs_round_robin,
            "locality_cache_multiplier_vs_round_robin": locality_multiplier,
            "session_worker_switches_vs_round_robin": switch_delta_vs_round_robin,
            "worker_imbalance_vs_session_affinity": imbalance_delta_vs_session_affinity,
        },
        "policy_scores": {
            policy: {
                "estimated_locality_cache_value_tokens": (
                    result.estimated_locality_cache_value_tokens
                ),
                "worker_distribution_imbalance": result.worker_distribution_imbalance,
                "session_worker_switch_count": result.session_worker_switch_count,
                "locality_lease_reuse_count": result.locality_lease_reuse_count,
            }
            for policy, result in sorted(policies.items())
        },
    }


def recommend_policy_sweep(
    *,
    baselines: dict[ReplayPolicy, PolicyReplayResult],
    candidates: tuple[PolicySweepCandidate, ...],
) -> dict[str, Any]:
    if not candidates:
        raise ValueError("policy sweep requires at least one lease candidate")
    required_baselines = {
        "round-robin",
        "session-affinity",
        "prefix-aware-load-fallback",
    }
    if set(baselines) != required_baselines:
        raise ValueError(
            "policy sweep requires round-robin, session-affinity, and "
            "prefix-aware-load-fallback baselines"
        )

    winner = min(candidates, key=_policy_sweep_candidate_rank)
    runner_up = min(
        (candidate for candidate in candidates if candidate != winner),
        key=_policy_sweep_candidate_rank,
        default=None,
    )
    round_robin = baselines["round-robin"]
    session_affinity = baselines["session-affinity"]
    locality_multiplier = _ratio_float(
        winner.result.estimated_locality_cache_value_tokens,
        round_robin.estimated_locality_cache_value_tokens,
    )
    deltas = _policy_sweep_candidate_deltas(
        candidate=winner,
        round_robin=round_robin,
        session_affinity=session_affinity,
    )
    multiplier_text = (
        f"{locality_multiplier:.2f}x round-robin"
        if locality_multiplier is not None
        else "new worker-local cache signal versus round-robin"
    )
    reason = (
        f"Discovered {winner.lease_ms} ms agent-locality lease: it preserves "
        f"{winner.result.estimated_locality_cache_value_tokens} estimated "
        f"worker-local prefix tokens ({multiplier_text}), records "
        f"{winner.result.session_worker_switch_count} session worker switches, and changes "
        f"worker-count imbalance by {deltas['worker_imbalance_vs_session_affinity']:+d} "
        "versus static session affinity."
    )
    if runner_up is not None:
        reason += (
            f" Runner-up {runner_up.lease_ms} ms preserves "
            f"{runner_up.result.estimated_locality_cache_value_tokens} tokens with "
            f"{runner_up.result.worker_distribution_imbalance} worker-count imbalance."
        )

    return {
        "preferred_policy": "agent-locality-lease",
        "preferred_lease_ms": winner.lease_ms,
        "reason": reason,
        "decision_basis": [
            "maximize estimated worker-local prefix-cache token value",
            "then minimize worker distribution imbalance",
            "then minimize session worker switches",
            "then prefer the shortest lease that achieves the same result",
        ],
        "runner_up_lease_ms": runner_up.lease_ms if runner_up is not None else None,
        "headline": (
            f"agent-locality-lease discovered a {winner.lease_ms} ms lease that preserves "
            f"{winner.result.estimated_locality_cache_value_tokens} estimated "
            f"worker-local prefix tokens ({multiplier_text}) while changing worker-count "
            f"imbalance by {deltas['worker_imbalance_vs_session_affinity']:+d} versus "
            "static session affinity."
        ),
        "deltas": deltas,
        "candidate_scores": {
            str(candidate.lease_ms): {
                "estimated_locality_cache_value_tokens": (
                    candidate.result.estimated_locality_cache_value_tokens
                ),
                "worker_distribution_imbalance": (
                    candidate.result.worker_distribution_imbalance
                ),
                "session_worker_switch_count": candidate.result.session_worker_switch_count,
                "locality_lease_reuse_count": candidate.result.locality_lease_reuse_count,
            }
            for candidate in candidates
        },
    }


def recommend_policy_discovery_suite(
    scenarios: tuple[PolicyDiscoveryScenario, ...],
    winner_counts: dict[str, int],
) -> dict[str, Any]:
    if not scenarios:
        raise ValueError("policy discovery suite requires at least one scenario")

    lease_wins = winner_counts.get("agent-locality-lease", 0)
    round_robin_wins = winner_counts.get("round-robin", 0)
    prefix_aware_wins = winner_counts.get("prefix-aware-load-fallback", 0)
    affinity_wins = winner_counts.get("session-affinity", 0)
    return {
        "headline": (
            f"Evaluated {len(scenarios)} sanitized agent workload scenarios: "
            f"agent-locality-lease won {lease_wins}, round-robin won "
            f"{round_robin_wins}, prefix-aware-load-fallback won "
            f"{prefix_aware_wins}, and session-affinity won {affinity_wins}."
        ),
        "winner_counts": winner_counts,
        "scenario_winners": {
            scenario.name: _policy_discovery_choice_label(scenario.winner)
            for scenario in scenarios
        },
        "decision_basis": [
            "choose round-robin when there is no reusable locality signal",
            "otherwise maximize estimated worker-local prefix-cache token value",
            "then minimize worker distribution imbalance",
            "then minimize session worker switches",
            "then prefer simpler baselines on exact ties",
        ],
    }


def write_policy_replay_report(report: PolicyReplayReport) -> None:
    report.out_dir.mkdir(parents=True, exist_ok=True)
    payload = policy_replay_report_to_dict(report)
    (report.out_dir / "policy_replay_report.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (report.out_dir / "policy_replay_report.md").write_text(
        render_policy_replay_markdown(report),
        encoding="utf-8",
    )


def write_policy_sweep_report(report: PolicySweepReport) -> None:
    report.out_dir.mkdir(parents=True, exist_ok=True)
    payload = policy_sweep_report_to_dict(report)
    (report.out_dir / "policy_sweep_report.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (report.out_dir / "policy_sweep_report.md").write_text(
        render_policy_sweep_markdown(report),
        encoding="utf-8",
    )


def write_policy_discovery_suite_report(report: PolicyDiscoverySuiteReport) -> None:
    report.out_dir.mkdir(parents=True, exist_ok=True)
    payload = policy_discovery_suite_report_to_dict(report)
    (report.out_dir / "policy_discovery_suite_report.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (report.out_dir / "policy_discovery_suite_report.md").write_text(
        render_policy_discovery_suite_markdown(report),
        encoding="utf-8",
    )


def policy_replay_report_to_dict(report: PolicyReplayReport) -> dict[str, Any]:
    return {
        "schema": "locality-policy-replay-lab-v1",
        "trace_path": _shareable_path_label(report.trace_path),
        "worker_ids": list(report.worker_ids),
        "request_count": report.request_count,
        "routed_request_count": report.routed_request_count,
        "skipped_non_llm_count": report.skipped_non_llm_count,
        "inferred_worker_count": report.inferred_worker_count,
        "worker_inference_warnings": list(report.worker_inference_warnings),
        "recommendation": report.recommendation,
        "policies": {
            policy: _policy_result_to_dict(result)
            for policy, result in sorted(report.policies.items())
        },
        "privacy": {
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
            "report_fields": "sanitized identifiers, hashes, counts, and token estimates only",
        },
    }


def policy_discovery_suite_report_to_dict(
    report: PolicyDiscoverySuiteReport,
) -> dict[str, Any]:
    return {
        "schema": "locality-policy-discovery-suite-v1",
        "trace_dir": _shareable_path_label(report.trace_dir, placeholder="<redacted-trace-dir>"),
        "scenario_count": report.scenario_count,
        "recommendation": report.recommendation,
        "winner_counts": report.winner_counts,
        "scenarios": [
            _policy_discovery_scenario_to_dict(scenario)
            for scenario in report.scenarios
        ],
        "privacy": {
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
            "report_fields": "sanitized identifiers, hashes, counts, and token estimates only",
        },
    }


def policy_sweep_report_to_dict(report: PolicySweepReport) -> dict[str, Any]:
    round_robin = report.baselines["round-robin"]
    session_affinity = report.baselines["session-affinity"]
    return {
        "schema": "locality-policy-sweep-v1",
        "trace_path": _shareable_path_label(report.trace_path),
        "worker_ids": list(report.worker_ids),
        "request_count": report.request_count,
        "routed_request_count": report.routed_request_count,
        "skipped_non_llm_count": report.skipped_non_llm_count,
        "inferred_worker_count": report.inferred_worker_count,
        "worker_inference_warnings": list(report.worker_inference_warnings),
        "recommendation": report.recommendation,
        "winner": _policy_sweep_candidate_to_dict(
            report.winner,
            round_robin=round_robin,
            session_affinity=session_affinity,
        ),
        "baselines": {
            policy: _policy_result_to_dict(result)
            for policy, result in sorted(report.baselines.items())
        },
        "candidates": [
            _policy_sweep_candidate_to_dict(
                candidate,
                round_robin=round_robin,
                session_affinity=session_affinity,
            )
            for candidate in report.candidates
        ],
        "privacy": {
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
            "report_fields": "sanitized identifiers, hashes, counts, and token estimates only",
        },
    }


def _recommendation_headline(
    *,
    preferred: PolicyReplayResult,
    round_robin: PolicyReplayResult,
    session_affinity: PolicyReplayResult,
    locality_multiplier: float | None,
) -> str:
    multiplier_text = (
        f"{locality_multiplier:.2f}x round-robin"
        if locality_multiplier is not None
        else "new worker-local cache signal versus round-robin"
    )
    switch_delta = preferred.session_worker_switch_count - round_robin.session_worker_switch_count
    imbalance_delta = (
        preferred.worker_distribution_imbalance
        - session_affinity.worker_distribution_imbalance
    )
    return (
        f"{preferred.policy} preserves "
        f"{preferred.estimated_locality_cache_value_tokens} estimated worker-local "
        f"prefix tokens ({multiplier_text}), changes session worker switches by "
        f"{switch_delta:+d} versus round-robin, and changes worker-count imbalance "
        f"by {imbalance_delta:+d} versus static session affinity."
    )


def render_policy_replay_markdown(report: PolicyReplayReport) -> str:
    lines = [
        "# Locality Policy Replay Lab",
        "",
        f"Input trace: `{_shareable_path_label(report.trace_path)}`",
        f"LLM requests: {report.request_count}",
        f"Routed GPU calls: {report.routed_request_count}",
        f"Workers: {', '.join(report.worker_ids)}",
        "",
        "## Recommendation",
        "",
        f"**Winner:** `{report.recommendation['preferred_policy']}`",
        "",
        str(report.recommendation["headline"]),
        "",
        str(report.recommendation["reason"]),
        "",
        "## Proof Snapshot",
        "",
        "| Metric | Winner | Round-robin | Session-affinity |",
        "|---|---:|---:|---:|",
        _snapshot_row(
            "Estimated worker-local prefix tokens",
            report.recommendation["preferred_policy"],
            report.policies,
            "estimated_locality_cache_value_tokens",
        ),
        _snapshot_row(
            "Session worker switches",
            report.recommendation["preferred_policy"],
            report.policies,
            "session_worker_switch_count",
        ),
        _snapshot_row(
            "Worker-count imbalance",
            report.recommendation["preferred_policy"],
            report.policies,
            "worker_distribution_imbalance",
        ),
        _snapshot_row(
            "Lease reuse count",
            report.recommendation["preferred_policy"],
            report.policies,
            "locality_lease_reuse_count",
        ),
        "",
        "## Policy Metrics",
        "",
        (
            "| Policy | Routed | Switches | Worker counts | Imbalance | Lease reuse | "
            "Locality/cache tokens | Compaction saved | Response-cache saved |"
        ),
        "|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for policy in REPLAY_POLICIES:
        result = report.policies[policy]
        worker_counts = ", ".join(
            f"{worker_id}={count}" for worker_id, count in result.worker_counts.items()
        )
        lines.append(
            f"| {policy} | {result.routed_request_count} | "
            f"{result.session_worker_switch_count} | {worker_counts} | "
            f"{result.worker_distribution_imbalance} | "
            f"{result.locality_lease_reuse_count} | "
            f"{result.estimated_locality_cache_value_tokens} | "
            f"{result.estimated_compaction_saved_tokens} | "
            f"{result.estimated_response_cache_saved_tokens} |"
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
                "This report uses sanitized identifiers, prefix hashes, counts, and token "
                "estimates. It does not write prompts, completions, tool outputs, code, logs, "
                "secrets, or customer text."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def render_policy_sweep_markdown(report: PolicySweepReport) -> str:
    round_robin = report.baselines["round-robin"]
    session_affinity = report.baselines["session-affinity"]
    prefix_aware = report.baselines["prefix-aware-load-fallback"]
    lines = [
        "# Locality Policy Sweep",
        "",
        f"Input trace: `{_shareable_path_label(report.trace_path)}`",
        f"LLM requests: {report.request_count}",
        f"Routed GPU calls: {report.routed_request_count}",
        f"Workers: {', '.join(report.worker_ids)}",
        "",
        "## Discovery",
        "",
        f"**Winner:** `agent-locality-lease` at `{report.winner.lease_ms} ms`",
        "",
        str(report.recommendation["headline"]),
        "",
        str(report.recommendation["reason"]),
        "",
        "## Baselines",
        "",
        (
            "| Policy | Switches | Worker counts | Imbalance | "
            "Locality/cache tokens |"
        ),
        "|---|---:|---|---:|---:|",
        _policy_sweep_policy_row(round_robin),
        _policy_sweep_policy_row(session_affinity),
        _policy_sweep_policy_row(prefix_aware),
        "",
        "## Lease Candidates",
        "",
        (
            "| Lease ms | Switches | Worker counts | Imbalance | Lease reuse | "
            "Locality/cache tokens | Delta vs RR | Imbalance vs affinity |"
        ),
        "|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for candidate in report.candidates:
        deltas = _policy_sweep_candidate_deltas(
            candidate=candidate,
            round_robin=round_robin,
            session_affinity=session_affinity,
        )
        worker_counts = _format_worker_counts(candidate.result.worker_counts)
        lines.append(
            f"| {candidate.lease_ms} | "
            f"{candidate.result.session_worker_switch_count} | "
            f"{worker_counts} | "
            f"{candidate.result.worker_distribution_imbalance} | "
            f"{candidate.result.locality_lease_reuse_count} | "
            f"{candidate.result.estimated_locality_cache_value_tokens} | "
            f"{deltas['locality_cache_tokens_vs_round_robin']} | "
            f"{deltas['worker_imbalance_vs_session_affinity']} |"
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
                "This sweep uses sanitized identifiers, prefix hashes, counts, and token "
                "estimates. It does not write prompts, completions, tool outputs, code, logs, "
                "secrets, or customer text."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def render_policy_discovery_suite_markdown(report: PolicyDiscoverySuiteReport) -> str:
    lines = [
        "# Locality Policy Discovery Suite",
        "",
        f"Input suite: `{report.trace_dir}`",
        f"Scenarios: {report.scenario_count}",
        "",
        "## Headline",
        "",
        str(report.recommendation["headline"]),
        "",
        "## Scenario Winners",
        "",
        (
            "| Scenario | Winner | Requests | Routed | Switches | Imbalance | "
            "Locality/cache tokens | Why |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for scenario in report.scenarios:
        winner = scenario.winner
        lines.append(
            f"| {scenario.name} | {_policy_discovery_choice_label(winner)} | "
            f"{scenario.request_count} | "
            f"{scenario.routed_request_count} | "
            f"{winner.result.session_worker_switch_count} | "
            f"{winner.result.worker_distribution_imbalance} | "
            f"{winner.result.estimated_locality_cache_value_tokens} | "
            f"{scenario.explanation} |"
        )

    lines.extend(
        [
            "",
            "## Winner Counts",
            "",
            "| Winner | Scenario count |",
            "|---|---:|",
        ]
    )
    for winner_label, count in sorted(report.winner_counts.items()):
        lines.append(f"| {winner_label} | {count} |")

    for scenario in report.scenarios:
        lines.extend(
            [
                "",
                f"## Scenario: {scenario.name}",
                "",
                f"Trace: `{_shareable_path_label(scenario.trace_path)}`",
                "",
                "| Choice | Switches | Worker counts | Imbalance | Lease reuse | Locality/cache tokens |",
                "|---|---:|---|---:|---:|---:|",
            ]
        )
        for choice in scenario.choices:
            lines.append(
                f"| {_policy_discovery_choice_label(choice)} | "
                f"{choice.result.session_worker_switch_count} | "
                f"{_format_worker_counts(choice.result.worker_counts)} | "
                f"{choice.result.worker_distribution_imbalance} | "
                f"{choice.result.locality_lease_reuse_count} | "
                f"{choice.result.estimated_locality_cache_value_tokens} |"
            )
        if scenario.worker_inference_warnings:
            lines.extend(["", "Warnings:"])
            lines.extend(f"- {warning}" for warning in scenario.worker_inference_warnings)

    lines.extend(
        [
            "",
            "## Privacy",
            "",
            (
                "This suite uses sanitized identifiers, prefix hashes, counts, and token "
                "estimates. It does not write prompts, completions, tool outputs, code, logs, "
                "secrets, or customer text."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _snapshot_row(
    label: str,
    preferred_policy: Any,
    policies: dict[ReplayPolicy, PolicyReplayResult],
    metric_name: str,
) -> str:
    preferred_key: ReplayPolicy = "agent-locality-lease"
    if preferred_policy == "round-robin":
        preferred_key = "round-robin"
    elif preferred_policy == "session-affinity":
        preferred_key = "session-affinity"
    elif preferred_policy == "prefix-aware-load-fallback":
        preferred_key = "prefix-aware-load-fallback"
    preferred = policies[preferred_key]
    round_robin = policies["round-robin"]
    session_affinity = policies["session-affinity"]
    return (
        f"| {label} | {_metric_value(preferred, metric_name)} | "
        f"{_metric_value(round_robin, metric_name)} | "
        f"{_metric_value(session_affinity, metric_name)} |"
    )


def _metric_value(result: PolicyReplayResult, metric_name: str) -> str:
    value = getattr(result, metric_name)
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _policy_sweep_policy_row(result: PolicyReplayResult) -> str:
    return (
        f"| {result.policy} | "
        f"{result.session_worker_switch_count} | "
        f"{_format_worker_counts(result.worker_counts)} | "
        f"{result.worker_distribution_imbalance} | "
        f"{result.estimated_locality_cache_value_tokens} |"
    )


def _policy_sweep_candidate_rank(candidate: PolicySweepCandidate) -> tuple[int, int, int, int]:
    result = candidate.result
    return (
        -result.estimated_locality_cache_value_tokens,
        result.worker_distribution_imbalance,
        result.session_worker_switch_count,
        candidate.lease_ms,
    )


def _policy_sweep_candidate_deltas(
    *,
    candidate: PolicySweepCandidate,
    round_robin: PolicyReplayResult,
    session_affinity: PolicyReplayResult,
) -> dict[str, Any]:
    return {
        "locality_cache_tokens_vs_round_robin": (
            candidate.result.estimated_locality_cache_value_tokens
            - round_robin.estimated_locality_cache_value_tokens
        ),
        "locality_cache_multiplier_vs_round_robin": _ratio_float(
            candidate.result.estimated_locality_cache_value_tokens,
            round_robin.estimated_locality_cache_value_tokens,
        ),
        "session_worker_switches_vs_round_robin": (
            candidate.result.session_worker_switch_count
            - round_robin.session_worker_switch_count
        ),
        "worker_imbalance_vs_session_affinity": (
            candidate.result.worker_distribution_imbalance
            - session_affinity.worker_distribution_imbalance
        ),
    }


def _policy_sweep_candidate_to_dict(
    candidate: PolicySweepCandidate,
    *,
    round_robin: PolicyReplayResult,
    session_affinity: PolicyReplayResult,
) -> dict[str, Any]:
    payload = _policy_result_to_dict(candidate.result)
    payload["lease_ms"] = candidate.lease_ms
    payload["rank_key"] = list(_policy_sweep_candidate_rank(candidate))
    payload["deltas"] = _policy_sweep_candidate_deltas(
        candidate=candidate,
        round_robin=round_robin,
        session_affinity=session_affinity,
    )
    return payload


def _requests_with_lease_ms(
    requests: Iterable[ReplayRequest],
    lease_ms: int,
) -> list[ReplayRequest]:
    return [replace(request, lease_ms=lease_ms) for request in requests]


def _normalize_lease_ms_candidates(candidates: Iterable[int]) -> tuple[int, ...]:
    normalized: list[int] = []
    for candidate in candidates:
        if candidate < 0:
            raise ValueError("lease candidates must be >= 0 ms")
        if candidate not in normalized:
            normalized.append(candidate)
    if not normalized:
        raise ValueError("at least one lease candidate is required")
    return tuple(sorted(normalized))


def _format_worker_counts(worker_counts: dict[str, int]) -> str:
    return ", ".join(f"{worker_id}={count}" for worker_id, count in worker_counts.items())


def _run_policy_discovery_scenario(
    *,
    trace_path: Path,
    suite_root: Path,
    workers: Iterable[str],
    lease_ms_candidates: tuple[int, ...],
    default_lease_ms: int,
) -> PolicyDiscoveryScenario:
    requests, skipped_non_llm_count = load_replay_requests(
        trace_path,
        default_lease_ms=default_lease_ms,
    )
    if not requests:
        raise ValueError(f"agent trace does not contain any LLM rows: {trace_path}")

    worker_ids, warnings, inferred_worker_count = infer_replay_workers(requests, workers)
    baseline_choices = (
        PolicyDiscoveryChoice(
            policy="round-robin",
            lease_ms=None,
            result=simulate_policy(
                policy="round-robin",
                requests=requests,
                worker_ids=worker_ids,
            ),
        ),
        PolicyDiscoveryChoice(
            policy="session-affinity",
            lease_ms=None,
            result=simulate_policy(
                policy="session-affinity",
                requests=requests,
                worker_ids=worker_ids,
            ),
        ),
        PolicyDiscoveryChoice(
            policy="prefix-aware-load-fallback",
            lease_ms=None,
            result=simulate_policy(
                policy="prefix-aware-load-fallback",
                requests=requests,
                worker_ids=worker_ids,
            ),
        ),
    )
    lease_choices = tuple(
        PolicyDiscoveryChoice(
            policy="agent-locality-lease",
            lease_ms=lease_ms,
            result=simulate_policy(
                policy="agent-locality-lease",
                requests=_requests_with_lease_ms(requests, lease_ms),
                worker_ids=worker_ids,
            ),
        )
        for lease_ms in lease_ms_candidates
    )
    choices = baseline_choices + lease_choices
    winner = _select_policy_discovery_winner(choices)
    return PolicyDiscoveryScenario(
        name=_policy_discovery_scenario_name(trace_path, suite_root),
        trace_path=trace_path,
        worker_ids=worker_ids,
        request_count=len(requests),
        routed_request_count=sum(1 for request in requests if request.gpu_call_required),
        skipped_non_llm_count=skipped_non_llm_count,
        inferred_worker_count=inferred_worker_count,
        worker_inference_warnings=tuple(warnings),
        choices=choices,
        winner=winner,
        explanation=_policy_discovery_explanation(choices, winner),
    )


def _select_policy_discovery_winner(
    choices: tuple[PolicyDiscoveryChoice, ...],
) -> PolicyDiscoveryChoice:
    max_locality_value = max(
        choice.result.estimated_locality_cache_value_tokens for choice in choices
    )
    return min(
        choices,
        key=lambda choice: _policy_discovery_choice_rank(
            choice,
            max_locality_value=max_locality_value,
        ),
    )


def _policy_discovery_choice_rank(
    choice: PolicyDiscoveryChoice,
    *,
    max_locality_value: int,
) -> tuple[int, int, int, int, int]:
    result = choice.result
    if max_locality_value <= 0:
        no_locality_tie_order = {
            "round-robin": 0,
            "prefix-aware-load-fallback": 1,
            "agent-locality-lease": 2,
            "session-affinity": 3,
        }
        return (
            result.worker_distribution_imbalance,
            result.session_worker_switch_count,
            no_locality_tie_order[choice.policy],
            choice.lease_ms or 0,
            0,
        )

    locality_tie_order = {
        "round-robin": 0,
        "session-affinity": 1,
        "prefix-aware-load-fallback": 2,
        "agent-locality-lease": 3,
    }
    return (
        -result.estimated_locality_cache_value_tokens,
        result.worker_distribution_imbalance,
        result.session_worker_switch_count,
        locality_tie_order[choice.policy],
        choice.lease_ms or 0,
    )


def _policy_discovery_explanation(
    choices: tuple[PolicyDiscoveryChoice, ...],
    winner: PolicyDiscoveryChoice,
) -> str:
    round_robin = _policy_discovery_choice_for_policy(choices, "round-robin")
    session_affinity = _policy_discovery_choice_for_policy(choices, "session-affinity")
    max_locality_value = max(
        choice.result.estimated_locality_cache_value_tokens for choice in choices
    )
    if winner.policy == "round-robin" and max_locality_value <= 0:
        return "No reusable locality signal; round-robin keeps the safest balance."
    if winner.policy == "round-robin":
        return "Round-robin has the best balance after locality and switch tradeoffs."
    if winner.policy == "session-affinity":
        return "Static affinity preserves locality and the lease sweep found no balance gain."
    if winner.policy == "prefix-aware-load-fallback":
        locality_delta = (
            winner.result.estimated_locality_cache_value_tokens
            - round_robin.result.estimated_locality_cache_value_tokens
        )
        imbalance_delta = (
            winner.result.worker_distribution_imbalance
            - session_affinity.result.worker_distribution_imbalance
        )
        return (
            "Prefix-aware load fallback keeps "
            f"{locality_delta:+d} locality tokens versus round-robin and changes "
            f"imbalance by {imbalance_delta:+d} versus static affinity."
        )

    locality_delta = (
        winner.result.estimated_locality_cache_value_tokens
        - round_robin.result.estimated_locality_cache_value_tokens
    )
    imbalance_delta = (
        winner.result.worker_distribution_imbalance
        - session_affinity.result.worker_distribution_imbalance
    )
    return (
        f"Lease keeps {locality_delta:+d} locality tokens versus round-robin "
        f"and changes imbalance by {imbalance_delta:+d} versus static affinity."
    )


def _policy_discovery_choice_for_policy(
    choices: tuple[PolicyDiscoveryChoice, ...],
    policy: ReplayPolicy,
) -> PolicyDiscoveryChoice:
    for choice in choices:
        if choice.policy == policy and choice.lease_ms is None:
            return choice
    raise ValueError(f"missing policy discovery baseline: {policy}")


def _policy_discovery_choice_label(choice: PolicyDiscoveryChoice) -> str:
    if choice.lease_ms is None:
        return choice.policy
    return f"{choice.policy}@{choice.lease_ms}ms"


def _policy_discovery_scenario_name(trace_path: Path, suite_root: Path) -> str:
    if trace_path.parent == suite_root:
        return trace_path.stem
    return trace_path.parent.name


def _policy_discovery_winner_counts(
    scenarios: tuple[PolicyDiscoveryScenario, ...],
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for scenario in scenarios:
        counts[scenario.winner.policy] = counts.get(scenario.winner.policy, 0) + 1
    return dict(sorted(counts.items()))


def _policy_discovery_scenario_to_dict(
    scenario: PolicyDiscoveryScenario,
) -> dict[str, Any]:
    return {
        "name": scenario.name,
        "trace_path": _shareable_path_label(scenario.trace_path),
        "worker_ids": list(scenario.worker_ids),
        "request_count": scenario.request_count,
        "routed_request_count": scenario.routed_request_count,
        "skipped_non_llm_count": scenario.skipped_non_llm_count,
        "inferred_worker_count": scenario.inferred_worker_count,
        "worker_inference_warnings": list(scenario.worker_inference_warnings),
        "winner": _policy_discovery_choice_to_dict(scenario.winner),
        "explanation": scenario.explanation,
        "choices": [_policy_discovery_choice_to_dict(choice) for choice in scenario.choices],
    }


def _policy_discovery_choice_to_dict(choice: PolicyDiscoveryChoice) -> dict[str, Any]:
    payload = _policy_result_to_dict(choice.result)
    payload["label"] = _policy_discovery_choice_label(choice)
    payload["policy"] = choice.policy
    payload["lease_ms"] = choice.lease_ms
    return payload


def _read_raw_rows(trace_path: Path) -> list[_RawReplayRow]:
    if trace_path.suffix.lower() == ".json":
        return _read_raw_rows_from_json(trace_path)

    rows: list[_RawReplayRow] = []
    for row_index, line in enumerate(trace_path.read_text(encoding="utf-8-sig").splitlines()):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON on line {row_index + 1}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"agent trace line {row_index + 1} must be a JSON object")
        row = _normalize_replay_trace_row(payload)
        rows.append(
            _RawReplayRow(
                row_index=row_index,
                row=row,
                explicit_routing_time_ms=_optional_int(row.get("agent_locality_routing_time_ms")),
                start_time_ms=_parse_time_ms(row.get("start_time")),
            )
        )
    return rows


def _read_raw_rows_from_json(trace_path: Path) -> list[_RawReplayRow]:
    try:
        payload = json.loads(trace_path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {trace_path}: {exc}") from exc

    events = _replay_trace_events_from_payload(payload)
    rows: list[_RawReplayRow] = []
    for row_index, event in enumerate(events):
        if not isinstance(event, dict):
            raise ValueError(f"agent trace event {row_index + 1} must be a JSON object")
        row = _normalize_replay_trace_row(event)
        rows.append(
            _RawReplayRow(
                row_index=row_index,
                row=row,
                explicit_routing_time_ms=_optional_int(row.get("agent_locality_routing_time_ms")),
                start_time_ms=_parse_time_ms(row.get("start_time")),
            )
        )
    return rows


def _replay_trace_events_from_payload(payload: Any) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        raise ValueError("agent trace JSON must be an object or list of objects")
    for key in ("agent_trace", "agent_spans", "spans", "events", "traces", "records"):
        value = payload.get(key)
        if isinstance(value, list):
            return value
    return [payload]


def _normalize_replay_trace_row(row: dict[str, Any]) -> dict[str, Any]:
    flat = _flatten_replay_trace_row(row)
    normalized = dict(row)
    alias_groups: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("workflow_id", ("workflow_id", "context.trace_id", "attributes.workflow.id")),
        ("session_id", ("session_id", "attributes.session.id")),
        (
            "session_affinity_key",
            ("session_affinity_key", "attributes.session_affinity_key", "attributes.session.id"),
        ),
        ("step_id", ("step_id", "context.span_id", "span_id", "name")),
        ("span_kind", ("span_kind", "attributes.openinference.span.kind")),
        ("start_time", ("start_time", "startTime", "start_time_unix_nano")),
        ("end_time", ("end_time", "endTime", "end_time_unix_nano")),
        ("request_id", ("request_id", "attributes.request.id", "context.span_id", "span_id")),
        ("model", ("model", "attributes.gen_ai.request.model", "attributes.llm.model_name")),
        ("engine", ("engine", "attributes.engine", "attributes.engine.name")),
        ("gpu_pool", ("gpu_pool", "attributes.gpu.pool")),
        ("upstream_id", ("upstream_id", "attributes.worker.id", "attributes.upstream.id")),
        ("upstream_count", ("upstream_count", "attributes.upstream.count")),
        ("prompt_tokens", ("prompt_tokens", "attributes.llm.token_count.prompt")),
        (
            "output_tokens",
            (
                "output_tokens",
                "completion_tokens",
                "attributes.llm.token_count.completion",
            ),
        ),
        ("prefix_hash", ("prefix_hash", "attributes.prefix.hash")),
        (
            "cacheable_prefix_tokens_estimated",
            (
                "cacheable_prefix_tokens_estimated",
                "attributes.cacheable_prefix_tokens_estimated",
            ),
        ),
        ("response_cache_hit", ("response_cache_hit", "attributes.response_cache.hit")),
        ("gpu_call_required", ("gpu_call_required", "attributes.gpu_call_required")),
        (
            "duplicate_request_observed",
            ("duplicate_request_observed", "attributes.duplicate_request_observed"),
        ),
        (
            "context_compaction_saved_tokens_estimated",
            (
                "context_compaction_saved_tokens_estimated",
                "attributes.context_compaction.saved_tokens_estimated",
            ),
        ),
        (
            "context_compaction_opportunity_tokens",
            (
                "context_compaction_opportunity_tokens",
                "attributes.context_compaction.opportunity_tokens",
            ),
        ),
        ("agent_locality_lease_ms", ("agent_locality_lease_ms", "attributes.locality.lease_ms")),
        (
            "agent_locality_tool_wait_expected_ms",
            (
                "agent_locality_tool_wait_expected_ms",
                "attributes.locality.tool_wait_expected_ms",
            ),
        ),
        (
            "agent_locality_lease_score",
            ("agent_locality_lease_score", "attributes.locality.lease_score"),
        ),
        (
            "agent_locality_lease_reason",
            ("agent_locality_lease_reason", "attributes.locality.lease_reason"),
        ),
    )
    for target_key, aliases in alias_groups:
        _set_first_replay_alias(normalized, target_key, flat, aliases)
    return normalized


def _flatten_replay_trace_row(row: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}

    def visit(prefix: str, value: Any) -> None:
        if isinstance(value, dict):
            for child_key, child_value in value.items():
                if not isinstance(child_key, str):
                    continue
                child_prefix = child_key if not prefix else f"{prefix}.{child_key}"
                visit(child_prefix, child_value)
            return
        flat[prefix] = value

    visit("", row)
    return flat


def _set_first_replay_alias(
    row: dict[str, Any],
    target_key: str,
    flat: dict[str, Any],
    aliases: tuple[str, ...],
) -> None:
    if row.get(target_key) not in (None, ""):
        return
    for alias in aliases:
        value = flat.get(alias)
        if value not in (None, ""):
            row[target_key] = value
            return


def _coerce_replay_request(
    raw: _RawReplayRow,
    *,
    base_start_ms: int | None,
    default_lease_ms: int,
) -> ReplayRequest:
    row = raw.row
    session_key = _first_string(
        row,
        ("session_affinity_key", "session_id", "workflow_id"),
        default=f"session-row-{raw.row_index}",
    )
    routing_time_ms = _routing_time_ms(raw, base_start_ms=base_start_ms)
    cacheable_prefix_tokens = _first_nonnegative_int(
        row,
        (
            "cacheable_prefix_tokens_estimated",
            "static_context_tokens_estimated",
            "prompt_tokens",
        ),
        default=0,
    )
    prompt_tokens = _first_nonnegative_int(row, ("prompt_tokens",), default=0)
    output_tokens = _first_nonnegative_int(row, ("output_tokens",), default=0)
    response_cache_hit = _optional_bool(row.get("response_cache_hit")) is True
    gpu_call_required = _optional_bool(row.get("gpu_call_required"))
    if gpu_call_required is None:
        gpu_call_required = not response_cache_hit

    compaction_saved_tokens = _first_nonnegative_int(
        row,
        (
            "agent_locality_context_compaction_saved_tokens",
            "context_compaction_saved_tokens_estimated",
        ),
        default=0,
    )
    compaction_opportunity_tokens = _first_nonnegative_int(
        row,
        ("context_compaction_opportunity_tokens",),
        default=0,
    )
    tool_wait_expected_ms = _first_nonnegative_int(
        row,
        ("agent_locality_tool_wait_expected_ms",),
        default=0,
    )
    locality_score = _first_nonnegative_int(
        row,
        ("agent_locality_lease_score",),
        default=0,
    )
    if locality_score <= 0:
        locality_score = (
            cacheable_prefix_tokens
            + compaction_saved_tokens
            + max(0, tool_wait_expected_ms // 100)
        )
    computed_locality_reason = _computed_locality_reason(
        cacheable_prefix_tokens=cacheable_prefix_tokens,
        compaction_saved_tokens=compaction_saved_tokens,
        tool_wait_expected_ms=tool_wait_expected_ms,
    )
    raw_locality_reason = _optional_string(row.get("agent_locality_lease_reason"))
    locality_reason = raw_locality_reason or computed_locality_reason
    if locality_score > 0 and locality_reason in {
        "not_evaluated",
        "no_positive_locality_signal",
    }:
        locality_reason = computed_locality_reason

    return ReplayRequest(
        row_index=raw.row_index,
        session_key=session_key,
        request_id=_first_string(row, ("request_id", "id"), default=f"row-{raw.row_index}"),
        workflow_id=_string_or_default(row.get("workflow_id"), "unknown-workflow"),
        step_id=_string_or_default(row.get("step_id"), f"row-{raw.row_index}"),
        routing_time_ms=routing_time_ms,
        source_worker_id=_optional_worker_id(row),
        upstream_count=_optional_positive_int(row.get("upstream_count")),
        locality_key=_optional_locality_key(row),
        cacheable_prefix_tokens=cacheable_prefix_tokens,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        response_cache_hit=response_cache_hit,
        gpu_call_required=gpu_call_required,
        duplicate_request_observed=_optional_bool(row.get("duplicate_request_observed")) is True,
        compaction_saved_tokens=compaction_saved_tokens,
        compaction_opportunity_tokens=compaction_opportunity_tokens,
        lease_ms=_first_nonnegative_int(
            row,
            ("agent_locality_lease_ms", "affinity_lease_ms"),
            default=default_lease_ms,
        ),
        locality_score=locality_score,
        locality_reason=locality_reason,
    )


def _select_lease_worker(
    *,
    request: ReplayRequest,
    worker_ids: tuple[str, ...],
    round_robin_index: int,
    leases: dict[str, _LeaseState],
) -> tuple[str, bool, bool, bool, bool]:
    existing = leases.get(request.session_key)
    if existing is not None and existing.expires_at_ms > request.routing_time_ms:
        if request.locality_score > 0 and request.lease_ms > 0:
            renewed = _LeaseState(
                worker_id=existing.worker_id,
                expires_at_ms=request.routing_time_ms + request.lease_ms,
                score=request.locality_score,
                reason=request.locality_reason,
                lease_ms=request.lease_ms,
            )
            leases[request.session_key] = renewed
        return existing.worker_id, True, False, True, False

    lease_expired = existing is not None
    worker_id = worker_ids[round_robin_index % len(worker_ids)]
    if request.locality_score > 0 and request.lease_ms > 0:
        leases[request.session_key] = _LeaseState(
            worker_id=worker_id,
            expires_at_ms=request.routing_time_ms + request.lease_ms,
            score=request.locality_score,
            reason=request.locality_reason,
            lease_ms=request.lease_ms,
        )
        return worker_id, True, True, False, lease_expired

    leases.pop(request.session_key, None)
    return worker_id, False, False, False, lease_expired


def _select_prefix_aware_load_fallback_worker(
    *,
    request: ReplayRequest,
    worker_ids: tuple[str, ...],
    worker_counts: dict[str, int],
    worker_seen_keys: dict[str, set[str]],
    round_robin_index: int,
) -> str:
    rotated_workers = _rotated_workers(worker_ids, round_robin_index)
    if request.locality_key is not None:
        hot_workers = tuple(
            worker_id
            for worker_id in rotated_workers
            if request.locality_key in worker_seen_keys.get(worker_id, set())
        )
        if hot_workers:
            hot_worker = min(
                hot_workers,
                key=lambda worker_id: worker_counts.get(worker_id, 0),
            )
            if (
                _projected_worker_imbalance(
                    worker_id=hot_worker,
                    worker_ids=worker_ids,
                    worker_counts=worker_counts,
                )
                <= DEFAULT_PREFIX_AWARE_LOAD_FALLBACK_MAX_IMBALANCE
            ):
                return hot_worker

    return _least_loaded_worker(
        worker_ids=worker_ids,
        worker_counts=worker_counts,
        round_robin_index=round_robin_index,
    )


def _least_loaded_worker(
    *,
    worker_ids: tuple[str, ...],
    worker_counts: dict[str, int],
    round_robin_index: int,
) -> str:
    return min(
        _rotated_workers(worker_ids, round_robin_index),
        key=lambda worker_id: worker_counts.get(worker_id, 0),
    )


def _rotated_workers(worker_ids: tuple[str, ...], round_robin_index: int) -> tuple[str, ...]:
    if not worker_ids:
        return ()
    offset = round_robin_index % len(worker_ids)
    return worker_ids[offset:] + worker_ids[:offset]


def _projected_worker_imbalance(
    *,
    worker_id: str,
    worker_ids: tuple[str, ...],
    worker_counts: dict[str, int],
) -> int:
    projected = {candidate: worker_counts.get(candidate, 0) for candidate in worker_ids}
    projected[worker_id] = projected.get(worker_id, 0) + 1
    return _worker_distribution_imbalance(projected)


def _is_llm_trace_row(row: dict[str, Any]) -> bool:
    span_kind = row.get("span_kind")
    if isinstance(span_kind, str):
        return span_kind.lower() == "llm"
    return any(key in row for key in ("prompt_tokens", "prefix_hash", "response_cache_hit"))


def _routing_time_ms(raw: _RawReplayRow, *, base_start_ms: int | None) -> int:
    if raw.explicit_routing_time_ms is not None:
        return raw.explicit_routing_time_ms
    if raw.start_time_ms is not None and base_start_ms is not None:
        return max(0, raw.start_time_ms - base_start_ms)
    return raw.row_index


def _base_start_time_ms(rows: Iterable[_RawReplayRow]) -> int | None:
    values = [row.start_time_ms for row in rows if row.start_time_ms is not None]
    if not values:
        return None
    return min(values)


def _parse_time_ms(value: Any) -> int | None:
    if not isinstance(value, str) or not value.strip():
        return None
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return int(parsed.timestamp() * 1000)


def _optional_locality_key(row: dict[str, Any]) -> str | None:
    for key in ("prefix_hash", "response_cache_key"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return f"{key}:{value.strip()}"
    return None


def _optional_worker_id(row: dict[str, Any]) -> str | None:
    for key in ("upstream_id", "observed_worker_id", "preferred_worker_id", "worker_id"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _computed_locality_reason(
    *,
    cacheable_prefix_tokens: int,
    compaction_saved_tokens: int,
    tool_wait_expected_ms: int,
) -> str:
    reasons: list[str] = []
    if cacheable_prefix_tokens > 0:
        reasons.append("stable_prefix")
    if compaction_saved_tokens > 0:
        reasons.append("compaction_savings")
    if tool_wait_expected_ms > 0:
        reasons.append("tool_wait_expected")
    if not reasons:
        return "no_positive_locality_signal"
    return "+".join(reasons)


def _policy_result_to_dict(result: PolicyReplayResult) -> dict[str, Any]:
    return {
        "policy": result.policy,
        "request_count": result.request_count,
        "routed_request_count": result.routed_request_count,
        "session_count": result.session_count,
        "worker_count": result.worker_count,
        "worker_counts": result.worker_counts,
        "worker_distribution_imbalance": result.worker_distribution_imbalance,
        "worker_distribution_imbalance_ratio": result.worker_distribution_imbalance_ratio,
        "session_worker_switch_count": result.session_worker_switch_count,
        "session_worker_switches_by_session": result.session_worker_switches_by_session,
        "locality_reuse_count": result.locality_reuse_count,
        "missed_locality_reuse_count": result.missed_locality_reuse_count,
        "locality_lease_active_count": result.locality_lease_active_count,
        "locality_lease_new_count": result.locality_lease_new_count,
        "locality_lease_reuse_count": result.locality_lease_reuse_count,
        "locality_lease_expired_count": result.locality_lease_expired_count,
        "locality_no_lease_count": result.locality_no_lease_count,
        "estimated_locality_cache_value_tokens": (
            result.estimated_locality_cache_value_tokens
        ),
        "estimated_missed_locality_cache_value_tokens": (
            result.estimated_missed_locality_cache_value_tokens
        ),
        "estimated_response_cache_saved_tokens": result.estimated_response_cache_saved_tokens,
        "estimated_compaction_saved_tokens": result.estimated_compaction_saved_tokens,
        "estimated_compaction_opportunity_tokens": (
            result.estimated_compaction_opportunity_tokens
        ),
        "estimated_total_token_value": result.estimated_total_token_value,
        "locality_reason_counts": result.locality_reason_counts,
    }


def _first_string(
    row: dict[str, Any],
    keys: Iterable[str],
    *,
    default: str,
) -> str:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return default


def _string_or_default(value: Any, default: str) -> str:
    return _optional_string(value) or default


def _optional_string(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _first_nonnegative_int(
    row: dict[str, Any],
    keys: Iterable[str],
    *,
    default: int,
) -> int:
    for key in keys:
        value = _optional_int(row.get(key))
        if value is not None and value >= 0:
            return value
    return default


def _optional_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            try:
                return int(stripped)
            except ValueError:
                return None
    return None


def _optional_positive_int(value: Any) -> int | None:
    optional = _optional_int(value)
    if optional is None or optional <= 0:
        return None
    return optional


def _optional_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
    return None


def _response_cache_saved_tokens(request: ReplayRequest) -> int:
    if not request.response_cache_hit:
        return 0
    return request.prompt_tokens + request.output_tokens


def _count_switches(values: list[str]) -> int:
    return sum(1 for previous, current in zip(values, values[1:]) if previous != current)


def _count_values(values: Iterable[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def _worker_distribution_imbalance(worker_counts: dict[str, int]) -> int:
    if not worker_counts:
        return 0
    values = list(worker_counts.values())
    return max(values) - min(values)


def _worker_distribution_imbalance_ratio(worker_counts: dict[str, int]) -> float | None:
    if not worker_counts:
        return None
    values = list(worker_counts.values())
    mean = sum(values) / len(values)
    if mean <= 0:
        return None
    return round((max(values) - min(values)) / mean, 6)


def _ratio_float(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round(numerator / denominator, 6)
