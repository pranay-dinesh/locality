from __future__ import annotations

import csv
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Literal

from locality.agent_gateway import DEFAULT_AGENT_LOCALITY_LEASE_MS
from locality.policy_replay import (
    ReplayRequest,
    infer_replay_workers,
    load_replay_requests,
    resolve_agent_trace_path,
    _shareable_path_label,
)

PAUSE_RESUME_LAB_SCHEMA = "locality-pause-resume-lab-v1"
PAUSE_RESUME_REPORT_JSON = "pause_resume_lab.json"
PAUSE_RESUME_REPORT_MD = "pause_resume_lab.md"
PAUSE_RESUME_RESULTS_TSV = "pause_resume_results.tsv"
DEFAULT_PAUSE_THRESHOLD_MS = 30_000
DEFAULT_COMPRESSED_GAP_MS = 1
DEFAULT_RESUME_MAX_PROJECTED_IMBALANCE = 2

PauseResumePolicy = Literal[
    "round-robin",
    "session-affinity",
    "agent-locality-lease",
    "resume-aware-locality-lease",
]
TimelineVariant = Literal["real-pauses", "compressed-pauses"]

PAUSE_RESUME_POLICIES: tuple[PauseResumePolicy, ...] = (
    "round-robin",
    "session-affinity",
    "agent-locality-lease",
    "resume-aware-locality-lease",
)
TIMELINE_VARIANTS: tuple[TimelineVariant, ...] = ("real-pauses", "compressed-pauses")


@dataclass(frozen=True)
class PauseResumeEvent:
    row_index: int
    request_id: str
    session_key: str
    gap_ms: int
    locality_key: str | None
    cacheable_prefix_tokens: int


@dataclass(frozen=True)
class PauseResumePolicyResult:
    timeline_variant: TimelineVariant
    policy: PauseResumePolicy
    request_count: int
    routed_request_count: int
    resume_request_count: int
    worker_counts: dict[str, int]
    worker_distribution_imbalance: int
    session_worker_switch_count: int
    session_worker_switches_by_session: dict[str, int]
    locality_reuse_count: int
    missed_locality_reuse_count: int
    estimated_warm_prefix_tokens: int
    estimated_cold_prefix_recompute_tokens: int
    resume_warm_prefix_hit_count: int
    resume_cold_prefix_recompute_count: int
    estimated_resume_warm_prefix_tokens: int
    estimated_resume_cold_prefix_recompute_tokens: int
    locality_lease_new_count: int
    locality_lease_reuse_count: int
    locality_lease_expired_count: int
    resume_aware_route_count: int


@dataclass(frozen=True)
class PauseResumeLabReport:
    trace_path: Path
    out_dir: Path
    worker_ids: tuple[str, ...]
    pause_threshold_ms: int
    compressed_gap_ms: int
    resume_max_projected_imbalance: int
    request_count: int
    routed_request_count: int
    skipped_non_llm_count: int
    worker_inference_warnings: tuple[str, ...]
    resume_events: tuple[PauseResumeEvent, ...]
    results: dict[TimelineVariant, dict[PauseResumePolicy, PauseResumePolicyResult]]
    rankings: dict[TimelineVariant, tuple[PauseResumePolicy, ...]]
    recommendation: dict[str, Any]


@dataclass(frozen=True)
class _LeaseState:
    worker_id: str
    expires_at_ms: int


def run_pause_resume_lab(
    *,
    trace_path: Path,
    out_dir: Path,
    workers: Iterable[str] = (),
    pause_threshold_ms: int = DEFAULT_PAUSE_THRESHOLD_MS,
    compressed_gap_ms: int = DEFAULT_COMPRESSED_GAP_MS,
    resume_max_projected_imbalance: int = DEFAULT_RESUME_MAX_PROJECTED_IMBALANCE,
    default_lease_ms: int = DEFAULT_AGENT_LOCALITY_LEASE_MS,
) -> PauseResumeLabReport:
    if pause_threshold_ms < 0:
        raise ValueError("pause_threshold_ms must be >= 0")
    if compressed_gap_ms < 0:
        raise ValueError("compressed_gap_ms must be >= 0")
    if resume_max_projected_imbalance < 0:
        raise ValueError("resume_max_projected_imbalance must be >= 0")

    resolved_trace_path = resolve_agent_trace_path(trace_path)
    requests, skipped_non_llm_count = load_replay_requests(
        resolved_trace_path,
        default_lease_ms=default_lease_ms,
    )
    if not requests:
        raise ValueError("agent trace does not contain any LLM rows for pause/resume lab")

    worker_ids, warnings, _ = infer_replay_workers(requests, workers)
    resume_events = _detect_resume_events(
        requests,
        pause_threshold_ms=pause_threshold_ms,
    )
    resume_row_indices = {event.row_index for event in resume_events}
    request_variants: dict[TimelineVariant, list[ReplayRequest]] = {
        "real-pauses": requests,
        "compressed-pauses": _compressed_pause_requests(
            requests,
            pause_threshold_ms=pause_threshold_ms,
            compressed_gap_ms=compressed_gap_ms,
        ),
    }
    results: dict[TimelineVariant, dict[PauseResumePolicy, PauseResumePolicyResult]] = {
        variant: {
            policy: _simulate_pause_resume_policy(
                timeline_variant=variant,
                policy=policy,
                requests=variant_requests,
                worker_ids=worker_ids,
                resume_row_indices=resume_row_indices,
                resume_max_projected_imbalance=resume_max_projected_imbalance,
            )
            for policy in PAUSE_RESUME_POLICIES
        }
        for variant, variant_requests in request_variants.items()
    }
    rankings = {
        variant: tuple(
            result.policy
            for result in sorted(policy_results.values(), key=_pause_resume_result_rank)
        )
        for variant, policy_results in results.items()
    }
    report = PauseResumeLabReport(
        trace_path=resolved_trace_path,
        out_dir=out_dir,
        worker_ids=worker_ids,
        pause_threshold_ms=pause_threshold_ms,
        compressed_gap_ms=compressed_gap_ms,
        resume_max_projected_imbalance=resume_max_projected_imbalance,
        request_count=len(requests),
        routed_request_count=sum(1 for request in requests if request.gpu_call_required),
        skipped_non_llm_count=skipped_non_llm_count,
        worker_inference_warnings=tuple(warnings),
        resume_events=resume_events,
        results=results,
        rankings=rankings,
        recommendation=_build_recommendation(results=results, rankings=rankings),
    )
    write_pause_resume_lab_report(report)
    return report


def write_pause_resume_lab_report(report: PauseResumeLabReport) -> None:
    report.out_dir.mkdir(parents=True, exist_ok=True)
    (report.out_dir / PAUSE_RESUME_REPORT_JSON).write_text(
        json.dumps(pause_resume_lab_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (report.out_dir / PAUSE_RESUME_REPORT_MD).write_text(
        render_pause_resume_lab_markdown(report),
        encoding="utf-8",
    )
    with (report.out_dir / PAUSE_RESUME_RESULTS_TSV).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=_tsv_fields(), delimiter="\t")
        writer.writeheader()
        writer.writerows(_tsv_rows(report))


def pause_resume_lab_report_to_dict(report: PauseResumeLabReport) -> dict[str, Any]:
    return {
        "schema": PAUSE_RESUME_LAB_SCHEMA,
        "trace_path": _shareable_path_label(report.trace_path),
        "worker_ids": list(report.worker_ids),
        "pause_threshold_ms": report.pause_threshold_ms,
        "compressed_gap_ms": report.compressed_gap_ms,
        "resume_max_projected_imbalance": report.resume_max_projected_imbalance,
        "request_count": report.request_count,
        "routed_request_count": report.routed_request_count,
        "skipped_non_llm_count": report.skipped_non_llm_count,
        "worker_inference_warnings": list(report.worker_inference_warnings),
        "resume_events": [_resume_event_to_dict(event) for event in report.resume_events],
        "rankings": {
            variant: list(policies) for variant, policies in report.rankings.items()
        },
        "recommendation": report.recommendation,
        "results": {
            variant: {
                policy: _policy_result_to_dict(result)
                for policy, result in policy_results.items()
            }
            for variant, policy_results in report.results.items()
        },
        "artifacts": {
            "json": PAUSE_RESUME_REPORT_JSON,
            "markdown": PAUSE_RESUME_REPORT_MD,
            "results_tsv": PAUSE_RESUME_RESULTS_TSV,
        },
        "privacy": {
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
            "report_fields": (
                "sanitized session/request ids, prefix hashes, routing counters, "
                "pause gaps, and token-count estimates only"
            ),
        },
    }


def render_pause_resume_lab_markdown(report: PauseResumeLabReport) -> str:
    trace_label = _shareable_path_label(report.trace_path)
    lines = [
        "# Locality Pause/Resume Evidence Lab",
        "",
        f"Trace: `{trace_label}`",
        f"LLM requests: `{report.request_count}`",
        f"Routed GPU calls: `{report.routed_request_count}`",
        f"Workers: `{', '.join(report.worker_ids)}`",
        f"Pause threshold: `{report.pause_threshold_ms}` ms",
        f"Compressed gap: `{report.compressed_gap_ms}` ms",
        "",
        "## Recommendation",
        "",
        f"Status: `{report.recommendation['status']}`",
        "",
        str(report.recommendation["why"]),
        "",
        (
            "This is an offline falsification harness. It preserves sanitized "
            "session and prefix structure, compares real pause timing with a "
            "compressed-pause counterfactual, and requires live validation before "
            "production routing changes."
        ),
        "",
        "## Resume Events",
        "",
        "| Request | Session | Gap | Prefix tokens |",
        "|---|---|---:|---:|",
    ]
    if report.resume_events:
        for event in report.resume_events:
            lines.append(
                f"| `{event.request_id}` | `{event.session_key}` | "
                f"{event.gap_ms} ms | {event.cacheable_prefix_tokens} |"
            )
    else:
        lines.append("| n/a | n/a | 0 ms | 0 |")

    lines.extend(["", "## Policy Results", ""])
    for variant in TIMELINE_VARIANTS:
        lines.extend(
            [
                f"### {variant}",
                "",
                (
                    "| Policy | Resume warm tokens | Resume cold recompute | "
                    "Warm hits | Cold resumes | Imbal | Switches | Rank |"
                ),
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        ranking = report.rankings[variant]
        for policy in PAUSE_RESUME_POLICIES:
            result = report.results[variant][policy]
            lines.append(
                f"| `{policy}` | "
                f"{result.estimated_resume_warm_prefix_tokens} | "
                f"{result.estimated_resume_cold_prefix_recompute_tokens} | "
                f"{result.resume_warm_prefix_hit_count} | "
                f"{result.resume_cold_prefix_recompute_count} | "
                f"{result.worker_distribution_imbalance} | "
                f"{result.session_worker_switch_count} | "
                f"{ranking.index(policy) + 1} |"
            )
        lines.append("")

    if report.worker_inference_warnings:
        lines.extend(["## Warnings", ""])
        lines.extend(f"- {warning}" for warning in report.worker_inference_warnings)
        lines.append("")

    lines.extend(
        [
            "## Artifacts",
            "",
            f"- `{PAUSE_RESUME_REPORT_JSON}`",
            f"- `{PAUSE_RESUME_REPORT_MD}`",
            f"- `{PAUSE_RESUME_RESULTS_TSV}`",
            "",
            "## Privacy",
            "",
            (
                "This report uses sanitized ids, prefix hashes, pause gaps, counters, "
                "and token estimates. It does not store prompts, completions, tool "
                "outputs, logs, secrets, code, or customer text."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _detect_resume_events(
    requests: list[ReplayRequest],
    *,
    pause_threshold_ms: int,
) -> tuple[PauseResumeEvent, ...]:
    previous_by_session: dict[str, ReplayRequest] = {}
    events: list[PauseResumeEvent] = []
    for request in sorted(requests, key=lambda item: (item.routing_time_ms, item.row_index)):
        if not request.gpu_call_required:
            continue
        previous = previous_by_session.get(request.session_key)
        if previous is not None:
            gap_ms = request.routing_time_ms - previous.routing_time_ms
            if gap_ms >= pause_threshold_ms:
                events.append(
                    PauseResumeEvent(
                        row_index=request.row_index,
                        request_id=request.request_id,
                        session_key=request.session_key,
                        gap_ms=gap_ms,
                        locality_key=request.locality_key,
                        cacheable_prefix_tokens=request.cacheable_prefix_tokens,
                    )
                )
        previous_by_session[request.session_key] = request
    return tuple(events)


def _compressed_pause_requests(
    requests: list[ReplayRequest],
    *,
    pause_threshold_ms: int,
    compressed_gap_ms: int,
) -> list[ReplayRequest]:
    by_session: dict[str, list[ReplayRequest]] = {}
    for request in requests:
        by_session.setdefault(request.session_key, []).append(request)

    compressed_times: dict[int, int] = {}
    for session_requests in by_session.values():
        ordered = sorted(session_requests, key=lambda item: (item.routing_time_ms, item.row_index))
        if not ordered:
            continue
        compressed_times[ordered[0].row_index] = ordered[0].routing_time_ms
        previous_original = ordered[0].routing_time_ms
        previous_compressed = ordered[0].routing_time_ms
        for request in ordered[1:]:
            gap_ms = request.routing_time_ms - previous_original
            adjusted_gap = compressed_gap_ms if gap_ms >= pause_threshold_ms else gap_ms
            compressed_time = previous_compressed + max(0, adjusted_gap)
            compressed_times[request.row_index] = compressed_time
            previous_original = request.routing_time_ms
            previous_compressed = compressed_time

    return sorted(
        (
            replace(request, routing_time_ms=compressed_times[request.row_index])
            for request in requests
        ),
        key=lambda item: (item.routing_time_ms, item.row_index),
    )


def _simulate_pause_resume_policy(
    *,
    timeline_variant: TimelineVariant,
    policy: PauseResumePolicy,
    requests: list[ReplayRequest],
    worker_ids: tuple[str, ...],
    resume_row_indices: set[int],
    resume_max_projected_imbalance: int,
) -> PauseResumePolicyResult:
    if not worker_ids:
        raise ValueError("at least one worker id is required")

    round_robin_index = 0
    session_workers: dict[str, str] = {}
    leases: dict[str, _LeaseState] = {}
    worker_seen_keys: dict[str, set[str]] = {worker_id: set() for worker_id in worker_ids}
    worker_seen_session_keys: dict[str, set[tuple[str, str]]] = {
        worker_id: set() for worker_id in worker_ids
    }
    globally_seen_keys: set[str] = set()
    session_sequences: dict[str, list[str]] = {}
    worker_counts: dict[str, int] = {worker_id: 0 for worker_id in worker_ids}

    routed_request_count = 0
    locality_reuse_count = 0
    missed_locality_reuse_count = 0
    warm_prefix_tokens = 0
    cold_prefix_recompute_tokens = 0
    resume_warm_hits = 0
    resume_cold_recomputes = 0
    resume_warm_tokens = 0
    resume_cold_tokens = 0
    lease_new_count = 0
    lease_reuse_count = 0
    lease_expired_count = 0
    resume_aware_route_count = 0

    for request in requests:
        if not request.gpu_call_required:
            continue

        routed_request_count += 1
        is_resume = request.row_index in resume_row_indices
        worker_id: str
        lease_new = False
        lease_reuse = False
        lease_expired = False
        resume_aware_route = False

        if policy == "round-robin":
            worker_id = worker_ids[round_robin_index % len(worker_ids)]
            round_robin_index += 1
        elif policy == "session-affinity":
            worker_id = session_workers.get(request.session_key, "")
            if not worker_id:
                worker_id = worker_ids[round_robin_index % len(worker_ids)]
                round_robin_index += 1
                session_workers[request.session_key] = worker_id
        elif policy == "resume-aware-locality-lease":
            selected = _select_resume_aware_worker(
                request=request,
                worker_ids=worker_ids,
                worker_counts=worker_counts,
                worker_seen_session_keys=worker_seen_session_keys,
                is_resume=is_resume,
                resume_max_projected_imbalance=resume_max_projected_imbalance,
            )
            if selected is not None:
                worker_id = selected
                resume_aware_route = True
                if request.locality_score > 0 and request.lease_ms > 0:
                    leases[request.session_key] = _LeaseState(
                        worker_id=worker_id,
                        expires_at_ms=request.routing_time_ms + request.lease_ms,
                    )
            else:
                worker_id, lease_new, lease_reuse, lease_expired = _select_lease_worker(
                    request=request,
                    worker_ids=worker_ids,
                    round_robin_index=round_robin_index,
                    leases=leases,
                )
                if not lease_reuse:
                    round_robin_index += 1
        else:
            worker_id, lease_new, lease_reuse, lease_expired = _select_lease_worker(
                request=request,
                worker_ids=worker_ids,
                round_robin_index=round_robin_index,
                leases=leases,
            )
            if not lease_reuse:
                round_robin_index += 1

        worker_counts[worker_id] = worker_counts.get(worker_id, 0) + 1
        session_sequences.setdefault(request.session_key, []).append(worker_id)
        if lease_new:
            lease_new_count += 1
        if lease_reuse:
            lease_reuse_count += 1
        if lease_expired:
            lease_expired_count += 1
        if resume_aware_route:
            resume_aware_route_count += 1

        if request.locality_key is None:
            continue

        seen_on_worker = request.locality_key in worker_seen_keys.setdefault(worker_id, set())
        seen_globally = request.locality_key in globally_seen_keys
        if seen_on_worker:
            locality_reuse_count += 1
            warm_prefix_tokens += request.cacheable_prefix_tokens
            if is_resume:
                resume_warm_hits += 1
                resume_warm_tokens += request.cacheable_prefix_tokens
        elif seen_globally:
            missed_locality_reuse_count += 1
            cold_prefix_recompute_tokens += request.cacheable_prefix_tokens
            if is_resume:
                resume_cold_recomputes += 1
                resume_cold_tokens += request.cacheable_prefix_tokens

        worker_seen_keys[worker_id].add(request.locality_key)
        worker_seen_session_keys.setdefault(worker_id, set()).add(
            (request.session_key, request.locality_key)
        )
        globally_seen_keys.add(request.locality_key)

    switches_by_session = {
        session_key: _count_switches(sequence)
        for session_key, sequence in sorted(session_sequences.items())
    }
    return PauseResumePolicyResult(
        timeline_variant=timeline_variant,
        policy=policy,
        request_count=len(requests),
        routed_request_count=routed_request_count,
        resume_request_count=len(resume_row_indices),
        worker_counts={worker_id: worker_counts.get(worker_id, 0) for worker_id in worker_ids},
        worker_distribution_imbalance=_worker_distribution_imbalance(worker_counts),
        session_worker_switch_count=sum(switches_by_session.values()),
        session_worker_switches_by_session=switches_by_session,
        locality_reuse_count=locality_reuse_count,
        missed_locality_reuse_count=missed_locality_reuse_count,
        estimated_warm_prefix_tokens=warm_prefix_tokens,
        estimated_cold_prefix_recompute_tokens=cold_prefix_recompute_tokens,
        resume_warm_prefix_hit_count=resume_warm_hits,
        resume_cold_prefix_recompute_count=resume_cold_recomputes,
        estimated_resume_warm_prefix_tokens=resume_warm_tokens,
        estimated_resume_cold_prefix_recompute_tokens=resume_cold_tokens,
        locality_lease_new_count=lease_new_count,
        locality_lease_reuse_count=lease_reuse_count,
        locality_lease_expired_count=lease_expired_count,
        resume_aware_route_count=resume_aware_route_count,
    )


def _select_resume_aware_worker(
    *,
    request: ReplayRequest,
    worker_ids: tuple[str, ...],
    worker_counts: dict[str, int],
    worker_seen_session_keys: dict[str, set[tuple[str, str]]],
    is_resume: bool,
    resume_max_projected_imbalance: int,
) -> str | None:
    if not is_resume or request.locality_key is None:
        return None
    session_prefix = (request.session_key, request.locality_key)
    warm_workers = [
        worker_id
        for worker_id in worker_ids
        if session_prefix in worker_seen_session_keys.get(worker_id, set())
    ]
    if not warm_workers:
        return None
    selected = min(warm_workers, key=lambda worker_id: worker_counts.get(worker_id, 0))
    if (
        _projected_worker_imbalance(
            worker_id=selected,
            worker_ids=worker_ids,
            worker_counts=worker_counts,
        )
        <= resume_max_projected_imbalance
    ):
        return selected
    return None


def _select_lease_worker(
    *,
    request: ReplayRequest,
    worker_ids: tuple[str, ...],
    round_robin_index: int,
    leases: dict[str, _LeaseState],
) -> tuple[str, bool, bool, bool]:
    existing = leases.get(request.session_key)
    if existing is not None and existing.expires_at_ms > request.routing_time_ms:
        if request.locality_score > 0 and request.lease_ms > 0:
            leases[request.session_key] = _LeaseState(
                worker_id=existing.worker_id,
                expires_at_ms=request.routing_time_ms + request.lease_ms,
            )
        return existing.worker_id, False, True, False

    lease_expired = existing is not None
    worker_id = worker_ids[round_robin_index % len(worker_ids)]
    if request.locality_score > 0 and request.lease_ms > 0:
        leases[request.session_key] = _LeaseState(
            worker_id=worker_id,
            expires_at_ms=request.routing_time_ms + request.lease_ms,
        )
        return worker_id, True, False, lease_expired

    leases.pop(request.session_key, None)
    return worker_id, False, False, lease_expired


def _build_recommendation(
    *,
    results: dict[TimelineVariant, dict[PauseResumePolicy, PauseResumePolicyResult]],
    rankings: dict[TimelineVariant, tuple[PauseResumePolicy, ...]],
) -> dict[str, Any]:
    real = results["real-pauses"]
    compressed = results["compressed-pauses"]
    real_winner = rankings["real-pauses"][0]
    compressed_winner = rankings["compressed-pauses"][0]
    lease_real = real["agent-locality-lease"]
    lease_compressed = compressed["agent-locality-lease"]
    resume_real = real["resume-aware-locality-lease"]
    if lease_real.resume_request_count == 0:
        status = "insufficient-pause-evidence"
        why = (
            "The trace did not contain any repeated session request after the pause "
            "threshold, so Locality cannot falsify pause-residency assumptions."
        )
    elif real_winner != compressed_winner:
        status = "pause-sensitive-ranking"
        why = (
            "The preferred policy changed when real pause timing was preserved. "
            "Treat this as evidence that pause distributions can affect routing "
            "policy conclusions."
        )
    elif (
        resume_real.estimated_resume_warm_prefix_tokens
        > lease_real.estimated_resume_warm_prefix_tokens
    ):
        status = "resume-aware-candidate"
        why = (
            "Resume-aware locality recovered more warm-prefix tokens on post-pause "
            "requests than the ordinary locality lease under the real timeline."
        )
    elif (
        lease_compressed.estimated_resume_warm_prefix_tokens
        > lease_real.estimated_resume_warm_prefix_tokens
    ):
        status = "pause-degrades-lease"
        why = (
            "Compressing pauses made the ordinary locality lease look better than it "
            "does under real pause timing. Validate with a resume-aware candidate or "
            "a TTL-style baseline."
        )
    else:
        status = "no-pause-ranking-change"
        why = (
            "The real and compressed timelines produced the same top-ranked policy "
            "and no resume-aware improvement over the ordinary lease."
        )
    return {
        "status": status,
        "why": why,
        "real_pause_winner": real_winner,
        "compressed_pause_winner": compressed_winner,
        "ranking_flip": real_winner != compressed_winner,
        "observed": {
            "resume_request_count": lease_real.resume_request_count,
            "lease_real_resume_warm_prefix_tokens": (
                lease_real.estimated_resume_warm_prefix_tokens
            ),
            "lease_compressed_resume_warm_prefix_tokens": (
                lease_compressed.estimated_resume_warm_prefix_tokens
            ),
            "resume_aware_real_resume_warm_prefix_tokens": (
                resume_real.estimated_resume_warm_prefix_tokens
            ),
            "resume_aware_real_resume_cold_prefix_recompute_tokens": (
                resume_real.estimated_resume_cold_prefix_recompute_tokens
            ),
        },
    }


def _pause_resume_result_rank(
    result: PauseResumePolicyResult,
) -> tuple[int, int, int, int, int]:
    return (
        -result.estimated_resume_warm_prefix_tokens,
        result.estimated_resume_cold_prefix_recompute_tokens,
        result.worker_distribution_imbalance,
        result.session_worker_switch_count,
        _policy_complexity(result.policy),
    )


def _policy_complexity(policy: PauseResumePolicy) -> int:
    if policy == "round-robin":
        return 0
    if policy == "session-affinity":
        return 1
    if policy == "agent-locality-lease":
        return 2
    return 3


def _resume_event_to_dict(event: PauseResumeEvent) -> dict[str, Any]:
    return {
        "row_index": event.row_index,
        "request_id": event.request_id,
        "session_key": event.session_key,
        "gap_ms": event.gap_ms,
        "locality_key": event.locality_key,
        "cacheable_prefix_tokens": event.cacheable_prefix_tokens,
    }


def _policy_result_to_dict(result: PauseResumePolicyResult) -> dict[str, Any]:
    return {
        "timeline_variant": result.timeline_variant,
        "policy": result.policy,
        "request_count": result.request_count,
        "routed_request_count": result.routed_request_count,
        "resume_request_count": result.resume_request_count,
        "worker_counts": result.worker_counts,
        "worker_distribution_imbalance": result.worker_distribution_imbalance,
        "session_worker_switch_count": result.session_worker_switch_count,
        "session_worker_switches_by_session": result.session_worker_switches_by_session,
        "locality_reuse_count": result.locality_reuse_count,
        "missed_locality_reuse_count": result.missed_locality_reuse_count,
        "estimated_warm_prefix_tokens": result.estimated_warm_prefix_tokens,
        "estimated_cold_prefix_recompute_tokens": (
            result.estimated_cold_prefix_recompute_tokens
        ),
        "resume_warm_prefix_hit_count": result.resume_warm_prefix_hit_count,
        "resume_cold_prefix_recompute_count": (
            result.resume_cold_prefix_recompute_count
        ),
        "estimated_resume_warm_prefix_tokens": (
            result.estimated_resume_warm_prefix_tokens
        ),
        "estimated_resume_cold_prefix_recompute_tokens": (
            result.estimated_resume_cold_prefix_recompute_tokens
        ),
        "locality_lease_new_count": result.locality_lease_new_count,
        "locality_lease_reuse_count": result.locality_lease_reuse_count,
        "locality_lease_expired_count": result.locality_lease_expired_count,
        "resume_aware_route_count": result.resume_aware_route_count,
    }


def _tsv_fields() -> tuple[str, ...]:
    return (
        "timeline_variant",
        "policy",
        "resume_request_count",
        "estimated_resume_warm_prefix_tokens",
        "estimated_resume_cold_prefix_recompute_tokens",
        "resume_warm_prefix_hit_count",
        "resume_cold_prefix_recompute_count",
        "estimated_warm_prefix_tokens",
        "estimated_cold_prefix_recompute_tokens",
        "worker_distribution_imbalance",
        "session_worker_switch_count",
        "locality_lease_expired_count",
        "resume_aware_route_count",
        "worker_counts",
    )


def _tsv_rows(report: PauseResumeLabReport) -> Iterable[dict[str, Any]]:
    for variant in TIMELINE_VARIANTS:
        for policy in PAUSE_RESUME_POLICIES:
            result = report.results[variant][policy]
            yield {
                "timeline_variant": result.timeline_variant,
                "policy": result.policy,
                "resume_request_count": result.resume_request_count,
                "estimated_resume_warm_prefix_tokens": (
                    result.estimated_resume_warm_prefix_tokens
                ),
                "estimated_resume_cold_prefix_recompute_tokens": (
                    result.estimated_resume_cold_prefix_recompute_tokens
                ),
                "resume_warm_prefix_hit_count": result.resume_warm_prefix_hit_count,
                "resume_cold_prefix_recompute_count": (
                    result.resume_cold_prefix_recompute_count
                ),
                "estimated_warm_prefix_tokens": result.estimated_warm_prefix_tokens,
                "estimated_cold_prefix_recompute_tokens": (
                    result.estimated_cold_prefix_recompute_tokens
                ),
                "worker_distribution_imbalance": result.worker_distribution_imbalance,
                "session_worker_switch_count": result.session_worker_switch_count,
                "locality_lease_expired_count": result.locality_lease_expired_count,
                "resume_aware_route_count": result.resume_aware_route_count,
                "worker_counts": _format_worker_counts(result.worker_counts),
            }


def _format_worker_counts(worker_counts: dict[str, int]) -> str:
    return "|".join(f"{worker}:{count}" for worker, count in sorted(worker_counts.items()))


def _count_switches(values: list[str]) -> int:
    return sum(1 for previous, current in zip(values, values[1:]) if previous != current)


def _worker_distribution_imbalance(worker_counts: dict[str, int]) -> int:
    if not worker_counts:
        return 0
    values = list(worker_counts.values())
    return max(values) - min(values)


def _projected_worker_imbalance(
    *,
    worker_id: str,
    worker_ids: tuple[str, ...],
    worker_counts: dict[str, int],
) -> int:
    projected = {candidate: worker_counts.get(candidate, 0) for candidate in worker_ids}
    projected[worker_id] = projected.get(worker_id, 0) + 1
    return _worker_distribution_imbalance(projected)
