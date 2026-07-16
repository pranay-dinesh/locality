from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Literal

from locality.context_phase import context_phase_signals_for_replay_requests
from locality.policy_replay import (
    ReplayRequest,
    _shareable_path_label,
    load_replay_requests,
    resolve_agent_trace_path,
)
from locality.trace_check import TraceValidationReport, validate_agent_trace

CONTEXT_WASTE_SCHEMA = "locality-context-waste-report-v1"

ContextWasteStatus = Literal["pass", "warn", "fail"]
EvidenceBasis = Literal["direct", "inferred", "mixed", "unavailable"]
RecommendationAction = Literal[
    "cache",
    "compact",
    "clear",
    "keep sticky",
    "prewarm",
    "investigate",
]
RecommendationPriority = Literal["high", "medium", "low"]

RAW_PATH_PATTERN = re.compile(
    r"(?i)(?:[a-z]:\\(?:users|documents|repos|work|tmp|temp)\\|/(?:home|users|tmp|var)/)"
)


@dataclass(frozen=True)
class RawTraceEvent:
    row_index: int
    event: dict[str, Any]


@dataclass(frozen=True)
class ContextWasteMetric:
    name: str
    label: str
    value: float
    unit: str
    event_count: int
    basis: EvidenceBasis
    explanation: str


@dataclass(frozen=True)
class ContextWasteRecommendation:
    action: RecommendationAction
    priority: RecommendationPriority
    title: str
    evidence: str
    rationale: str


@dataclass(frozen=True)
class ContextWasteReport:
    generated_at_utc: str
    status: ContextWasteStatus
    trace_path: Path
    resolved_trace_path: Path
    trace_check_status: ContextWasteStatus
    skipped_non_llm_count: int
    metrics: tuple[ContextWasteMetric, ...]
    recommendations: tuple[ContextWasteRecommendation, ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


@dataclass(frozen=True)
class _ContextWasteStats:
    request_count: int
    routed_request_count: int
    session_count: int
    total_prompt_tokens: int
    total_output_tokens: int
    repeated_context_tokens: int
    repeated_context_events: int
    repeated_context_basis: EvidenceBasis
    stale_context_tokens: int
    stale_context_events: int
    stale_context_basis: EvidenceBasis
    duplicate_request_tokens: int
    duplicate_request_events: int
    response_cache_saved_tokens: int
    response_cache_hit_events: int
    cacheable_prefix_tokens: int
    cache_hostile_prefix_tokens: int
    cache_hostile_events: int
    missed_cache_reuse_tokens: int
    missed_cache_reuse_events: int
    missed_cache_reuse_basis: EvidenceBasis
    tool_gap_prewarm_tokens: int
    tool_gap_prewarm_events: int
    tool_gap_prewarm_basis: EvidenceBasis
    compaction_opportunity_tokens: int
    compaction_events: int
    estimated_wasted_prefill_ms: float
    estimated_wasted_latency_events: int
    estimated_wasted_prefill_basis: EvidenceBasis
    top_repeated_prefixes: tuple[dict[str, Any], ...]
    phase_evidence: dict[str, Any]


def run_context_waste_scan(
    *,
    trace_path: Path,
    out_dir: Path,
) -> ContextWasteReport:
    """Validate a sanitized trace, then write a context-waste profile."""

    trace_check = validate_agent_trace(trace_path=trace_path, out_dir=out_dir)
    if trace_check.status == "fail":
        raise ValueError("trace failed privacy/replayability checks; context report not written")
    report = profile_context_waste(
        trace_path=trace_path,
        out_dir=out_dir,
        trace_check=trace_check,
    )
    write_context_waste_report(report)
    _assert_context_waste_artifacts_safe(report)
    return report


def profile_context_waste(
    *,
    trace_path: Path,
    out_dir: Path,
    trace_check: TraceValidationReport | None = None,
) -> ContextWasteReport:
    """Profile repeated, stale, duplicate, and cache-hostile context in a trace."""

    resolved_trace_path = resolve_agent_trace_path(trace_path)
    requests, skipped_non_llm_count = load_replay_requests(resolved_trace_path)
    if not requests:
        raise ValueError("trace does not contain LLM rows to profile")
    raw_events = _read_trace_events(resolved_trace_path)
    stats = _analyze_context_waste(requests=requests, raw_events=raw_events)
    metrics = _metrics_from_stats(stats)
    recommendations = _recommendations_from_stats(stats)
    status = _report_status(recommendations)
    output_dir = out_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    return ContextWasteReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=status,
        trace_path=trace_path,
        resolved_trace_path=resolved_trace_path,
        trace_check_status=trace_check.status if trace_check is not None else "warn",
        skipped_non_llm_count=skipped_non_llm_count,
        metrics=metrics,
        recommendations=recommendations,
        evidence={
            "request_count": stats.request_count,
            "routed_request_count": stats.routed_request_count,
            "session_count": stats.session_count,
            "skipped_non_llm_count": skipped_non_llm_count,
            "phase_evidence": stats.phase_evidence,
            "top_repeated_prefixes": list(stats.top_repeated_prefixes),
            "evidence_boundary": (
                "Direct evidence comes from explicit trace counters such as cache hits, "
                "duplicate flags, stale-context flags, and timing fields. Inferred evidence "
                "comes from sanitized prefix/session/tool timing metadata. The report does "
                "not claim exact engine KV-cache attribution without engine instrumentation."
            ),
        },
        outputs={
            "json": output_dir / "context_waste_report.json",
            "markdown": output_dir / "context_waste_report.md",
        },
    )


def write_context_waste_report(report: ContextWasteReport) -> None:
    report.outputs["json"].write_text(
        json.dumps(context_waste_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_context_waste_markdown(report),
        encoding="utf-8",
    )


def context_waste_report_to_dict(report: ContextWasteReport) -> dict[str, Any]:
    return {
        "schema": CONTEXT_WASTE_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "trace_check_status": report.trace_check_status,
        "source": {
            "trace": _shareable_path_label(report.trace_path),
            "resolved_trace": _shareable_path_label(report.resolved_trace_path),
        },
        "metrics": [
            {
                "name": metric.name,
                "label": metric.label,
                "value": metric.value,
                "unit": metric.unit,
                "event_count": metric.event_count,
                "basis": metric.basis,
                "explanation": metric.explanation,
            }
            for metric in report.metrics
        ],
        "recommendations": [
            {
                "action": recommendation.action,
                "priority": recommendation.priority,
                "title": recommendation.title,
                "evidence": recommendation.evidence,
                "rationale": recommendation.rationale,
            }
            for recommendation in report.recommendations
        ],
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_output_path_label(path)
            for key, path in report.outputs.items()
        },
    }


def render_context_waste_markdown(report: ContextWasteReport) -> str:
    metric_by_name = {metric.name: metric for metric in report.metrics}
    repeated = metric_by_name["repeated_context_traffic_percent"]
    duplicate = metric_by_name["duplicate_request_tokens"]
    stale = metric_by_name["stale_context_tokens"]
    missed = metric_by_name["missed_cache_reuse_tokens"]
    cacheable = metric_by_name["cacheable_prefix_tokens"]
    prewarm = metric_by_name["tool_gap_prewarm_tokens"]
    wasted_prefill = metric_by_name["estimated_wasted_prefill_ms"]
    lines = [
        "# Locality Context Waste Report",
        "",
        f"Status: `{report.status}`",
        f"Trace: `{_shareable_path_label(report.resolved_trace_path)}`",
        f"Trace check: `{report.trace_check_status}`",
        "",
        "## Summary",
        "",
        f"- LLM requests: {report.evidence['request_count']}",
        f"- Repeated context traffic: {repeated.value:.1f}% ({repeated.basis})",
        f"- Cacheable repo/static prefix tokens: {cacheable.value:.0f}",
        f"- Duplicate request tokens still routed to GPU: {duplicate.value:.0f}",
        f"- Stale context tokens: {stale.value:.0f}",
        f"- Missed cache/KV reuse tokens: {missed.value:.0f}",
        f"- Tool-gap prewarm opportunity tokens: {prewarm.value:.0f}",
        f"- Estimated wasted prefill/TTFT: {wasted_prefill.value:.1f} ms",
        "",
        "## Recommendations",
        "",
        "| Action | Priority | Evidence | Rationale |",
        "|---|---:|---|---|",
    ]
    for recommendation in report.recommendations:
        lines.append(
            "| {action} | {priority} | {evidence} | {rationale} |".format(
                action=recommendation.action,
                priority=recommendation.priority,
                evidence=_escape_table(recommendation.evidence),
                rationale=_escape_table(recommendation.rationale),
            )
        )
    lines.extend(
        [
            "",
            "## Evidence Boundary",
            "",
            str(report.evidence["evidence_boundary"]),
            "",
            "## Metric Detail",
            "",
            "| Metric | Value | Unit | Events | Basis |",
            "|---|---:|---|---:|---|",
        ]
    )
    for metric in report.metrics:
        lines.append(
            "| {label} | {value:.3f} | {unit} | {events} | {basis} |".format(
                label=metric.label,
                value=metric.value,
                unit=metric.unit,
                events=metric.event_count,
                basis=metric.basis,
            )
        )
    return "\n".join(lines) + "\n"


def parse_duration_seconds(value: str) -> int:
    match = re.fullmatch(r"\s*(\d+)\s*([smhd]?)\s*", value.lower())
    if match is None:
        raise ValueError("duration must look like 30m, 1h, 2d, or seconds")
    amount = int(match.group(1))
    unit = match.group(2) or "s"
    multiplier = {"s": 1, "m": 60, "h": 3600, "d": 86_400}[unit]
    return amount * multiplier


def find_recent_agent_trace(
    *,
    search_roots: Iterable[Path],
    last_seconds: int,
    now: datetime | None = None,
) -> Path | None:
    current = now or datetime.now(UTC)
    cutoff = current - timedelta(seconds=last_seconds)
    candidates: list[tuple[float, Path]] = []
    for root in search_roots:
        if not root.exists():
            continue
        for path in root.rglob("agent_trace.jsonl"):
            try:
                modified = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
            except OSError:
                continue
            if modified >= cutoff:
                candidates.append((path.stat().st_mtime, path))
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def _analyze_context_waste(
    *,
    requests: list[ReplayRequest],
    raw_events: list[RawTraceEvent],
) -> _ContextWasteStats:
    requests_by_row_index = {request.row_index: request for request in requests}
    seen_prefixes: set[str] = set()
    repeated_basis_values: list[EvidenceBasis] = []
    missed_basis_values: list[EvidenceBasis] = []
    stale_basis_values: list[EvidenceBasis] = []
    prewarm_basis_values: list[EvidenceBasis] = []
    prefix_stats: dict[str, dict[str, int]] = {}
    last_prefix_by_session: dict[str, str | None] = {}
    last_worker_by_session: dict[str, str | None] = {}
    pending_mutation_by_session: set[str] = set()
    pending_mutation_global = False
    last_tool_duration_ms_by_session: dict[str, int] = {}
    last_tool_duration_ms_global: int | None = None

    repeated_context_tokens = 0
    repeated_context_events = 0
    stale_context_tokens = 0
    stale_context_events = 0
    duplicate_request_tokens = 0
    duplicate_request_events = 0
    response_cache_saved_tokens = 0
    response_cache_hit_events = 0
    cache_hostile_prefix_tokens = 0
    cache_hostile_events = 0
    missed_cache_reuse_tokens = 0
    missed_cache_reuse_events = 0
    tool_gap_prewarm_tokens = 0
    tool_gap_prewarm_events = 0
    compaction_opportunity_tokens = 0
    compaction_events = 0
    estimated_wasted_prefill_ms = 0.0
    estimated_wasted_latency_events = 0
    wasted_latency_row_indices: set[int] = set()

    def add_wasted_prefill_once(row_index: int, row: dict[str, Any]) -> None:
        nonlocal estimated_wasted_prefill_ms
        nonlocal estimated_wasted_latency_events
        if row_index in wasted_latency_row_indices:
            return
        wasted_ms = _prefill_or_ttft_ms(row)
        if wasted_ms is None:
            return
        wasted_latency_row_indices.add(row_index)
        estimated_wasted_prefill_ms += wasted_ms
        estimated_wasted_latency_events += 1

    for raw in raw_events:
        request = requests_by_row_index.get(raw.row_index)
        normalized = _normalized_event(raw.event)
        if request is None:
            event_session_key = _session_key_from_event(normalized)
            if _is_mutation_or_rerun_event(normalized):
                if event_session_key is None:
                    pending_mutation_global = True
                else:
                    pending_mutation_by_session.add(event_session_key)
            tool_duration_ms = _tool_duration_ms(normalized)
            if tool_duration_ms > 0:
                if event_session_key is None:
                    last_tool_duration_ms_global = tool_duration_ms
                else:
                    last_tool_duration_ms_by_session[event_session_key] = tool_duration_ms
            continue

        context_tokens = _context_tokens(request)
        prefix_key = request.locality_key
        repeated_direct = _optional_bool(normalized.get("repeated_prefix_observed"))
        repeated = (
            repeated_direct
            if repeated_direct is not None
            else prefix_key is not None and prefix_key in seen_prefixes
        )
        if prefix_key is not None:
            seen_prefixes.add(prefix_key)
        if repeated:
            repeated_context_events += 1
            repeated_context_tokens += context_tokens
            repeated_basis_values.append("direct" if repeated_direct is not None else "inferred")
            if prefix_key is not None:
                prefix_stat = prefix_stats.setdefault(
                    prefix_key,
                    {"event_count": 0, "tokens": 0},
                )
                prefix_stat["event_count"] += 1
                prefix_stat["tokens"] += context_tokens

        if request.response_cache_hit:
            response_cache_hit_events += 1
            response_cache_saved_tokens += request.prompt_tokens + request.output_tokens
        if request.duplicate_request_observed and request.gpu_call_required:
            duplicate_request_events += 1
            duplicate_request_tokens += request.prompt_tokens + request.output_tokens
            add_wasted_prefill_once(raw.row_index, normalized)

        static_position = _optional_str(normalized.get("static_context_position"))
        if (
            static_position is not None
            and static_position not in {"stable-prefix", "prefix", "front"}
            and request.cacheable_prefix_tokens > 0
        ):
            cache_hostile_events += 1
            cache_hostile_prefix_tokens += request.cacheable_prefix_tokens

        prefix_cache_hit = _prefix_cache_hit(normalized)
        prefix_cache_miss = _prefix_cache_miss(normalized)
        worker_switched = (
            last_worker_by_session.get(request.session_key) is not None
            and request.source_worker_id is not None
            and last_worker_by_session[request.session_key] != request.source_worker_id
        )
        missed_reuse = (
            repeated
            and request.gpu_call_required
            and not request.response_cache_hit
            and (prefix_cache_miss or prefix_cache_hit is False or worker_switched)
        )
        if missed_reuse:
            missed_cache_reuse_events += 1
            missed_cache_reuse_tokens += context_tokens
            missed_basis_values.append("direct" if prefix_cache_miss else "inferred")
            add_wasted_prefill_once(raw.row_index, normalized)

        direct_stale_tokens = _direct_stale_context_tokens(normalized, fallback=context_tokens)
        inferred_stale = (
            direct_stale_tokens <= 0
            and (
                request.session_key in pending_mutation_by_session
                or pending_mutation_global
            )
            and prefix_key is not None
            and last_prefix_by_session.get(request.session_key) == prefix_key
        )
        if direct_stale_tokens > 0 or inferred_stale:
            stale_context_events += 1
            stale_tokens = direct_stale_tokens if direct_stale_tokens > 0 else context_tokens
            stale_context_tokens += stale_tokens
            stale_basis_values.append("direct" if direct_stale_tokens > 0 else "inferred")
            add_wasted_prefill_once(raw.row_index, normalized)
        pending_mutation_by_session.discard(request.session_key)
        if pending_mutation_global:
            pending_mutation_global = False

        direct_tool_wait_ms = _optional_nonnegative_int(
            normalized.get("agent_locality_tool_wait_expected_ms")
        )
        tool_wait_ms = direct_tool_wait_ms
        if tool_wait_ms is None:
            tool_wait_ms = last_tool_duration_ms_by_session.pop(
                request.session_key,
                last_tool_duration_ms_global,
            )
            last_tool_duration_ms_global = None
        if tool_wait_ms is not None and tool_wait_ms >= 250 and request.cacheable_prefix_tokens > 0:
            tool_gap_prewarm_events += 1
            tool_gap_prewarm_tokens += request.cacheable_prefix_tokens
            prewarm_basis_values.append("direct" if direct_tool_wait_ms is not None else "inferred")

        if request.compaction_opportunity_tokens > 0:
            compaction_events += 1
            compaction_opportunity_tokens += request.compaction_opportunity_tokens

        last_prefix_by_session[request.session_key] = prefix_key
        if request.source_worker_id is not None:
            last_worker_by_session[request.session_key] = request.source_worker_id

    phase_signals = context_phase_signals_for_replay_requests(requests)
    return _ContextWasteStats(
        request_count=len(requests),
        routed_request_count=sum(1 for request in requests if request.gpu_call_required),
        session_count=len({request.session_key for request in requests}),
        total_prompt_tokens=sum(request.prompt_tokens for request in requests),
        total_output_tokens=sum(request.output_tokens for request in requests),
        repeated_context_tokens=repeated_context_tokens,
        repeated_context_events=repeated_context_events,
        repeated_context_basis=_basis_from_values(repeated_basis_values),
        stale_context_tokens=stale_context_tokens,
        stale_context_events=stale_context_events,
        stale_context_basis=_basis_from_values(stale_basis_values),
        duplicate_request_tokens=duplicate_request_tokens,
        duplicate_request_events=duplicate_request_events,
        response_cache_saved_tokens=response_cache_saved_tokens,
        response_cache_hit_events=response_cache_hit_events,
        cacheable_prefix_tokens=sum(request.cacheable_prefix_tokens for request in requests),
        cache_hostile_prefix_tokens=cache_hostile_prefix_tokens,
        cache_hostile_events=cache_hostile_events,
        missed_cache_reuse_tokens=missed_cache_reuse_tokens,
        missed_cache_reuse_events=missed_cache_reuse_events,
        missed_cache_reuse_basis=_basis_from_values(missed_basis_values),
        tool_gap_prewarm_tokens=tool_gap_prewarm_tokens,
        tool_gap_prewarm_events=tool_gap_prewarm_events,
        tool_gap_prewarm_basis=_basis_from_values(prewarm_basis_values),
        compaction_opportunity_tokens=compaction_opportunity_tokens,
        compaction_events=compaction_events,
        estimated_wasted_prefill_ms=round(estimated_wasted_prefill_ms, 3),
        estimated_wasted_latency_events=estimated_wasted_latency_events,
        estimated_wasted_prefill_basis="direct"
        if estimated_wasted_latency_events > 0
        else "unavailable",
        top_repeated_prefixes=_top_repeated_prefixes(prefix_stats),
        phase_evidence=_safe_phase_evidence(phase_signals),
    )


def _metrics_from_stats(stats: _ContextWasteStats) -> tuple[ContextWasteMetric, ...]:
    repeated_percent = _ratio_percent(stats.repeated_context_tokens, stats.total_prompt_tokens)
    return (
        ContextWasteMetric(
            name="repeated_context_traffic_percent",
            label="Repeated Context Traffic",
            value=repeated_percent,
            unit="percent_of_prompt_tokens",
            event_count=stats.repeated_context_events,
            basis=stats.repeated_context_basis,
            explanation="Prompt-context tokens tied to a repeated sanitized prefix.",
        ),
        ContextWasteMetric(
            name="stale_context_tokens",
            label="Stale Context Tokens",
            value=float(stats.stale_context_tokens),
            unit="tokens",
            event_count=stats.stale_context_events,
            basis=stats.stale_context_basis,
            explanation="Context reused after edit/rerun freshness metadata or inferred edit events.",
        ),
        ContextWasteMetric(
            name="duplicate_request_tokens",
            label="Duplicate Request Tokens",
            value=float(stats.duplicate_request_tokens),
            unit="tokens",
            event_count=stats.duplicate_request_events,
            basis="direct" if stats.duplicate_request_events > 0 else "unavailable",
            explanation="Duplicate deterministic requests still requiring a GPU call.",
        ),
        ContextWasteMetric(
            name="response_cache_saved_tokens",
            label="Response Cache Saved Tokens",
            value=float(stats.response_cache_saved_tokens),
            unit="tokens",
            event_count=stats.response_cache_hit_events,
            basis="direct" if stats.response_cache_hit_events > 0 else "unavailable",
            explanation="Prompt and output tokens avoided by response-cache hits.",
        ),
        ContextWasteMetric(
            name="cacheable_prefix_tokens",
            label="Cacheable Repo/Static Prefix Tokens",
            value=float(stats.cacheable_prefix_tokens),
            unit="tokens",
            event_count=stats.request_count,
            basis="direct" if stats.cacheable_prefix_tokens > 0 else "unavailable",
            explanation="Sanitized stable prefix tokens that may be reusable.",
        ),
        ContextWasteMetric(
            name="cache_hostile_prefix_tokens",
            label="Cache-Hostile Prefix Tokens",
            value=float(stats.cache_hostile_prefix_tokens),
            unit="tokens",
            event_count=stats.cache_hostile_events,
            basis="direct" if stats.cache_hostile_events > 0 else "unavailable",
            explanation="Stable context placed after dynamic context or otherwise outside a stable prefix.",
        ),
        ContextWasteMetric(
            name="missed_cache_reuse_tokens",
            label="Probable Missed Cache/KV Reuse Tokens",
            value=float(stats.missed_cache_reuse_tokens),
            unit="tokens",
            event_count=stats.missed_cache_reuse_events,
            basis=stats.missed_cache_reuse_basis,
            explanation="Repeated prefix tokens that still appear to require prefill work.",
        ),
        ContextWasteMetric(
            name="tool_gap_prewarm_tokens",
            label="Tool-Gap Prewarm Opportunity Tokens",
            value=float(stats.tool_gap_prewarm_tokens),
            unit="tokens",
            event_count=stats.tool_gap_prewarm_events,
            basis=stats.tool_gap_prewarm_basis,
            explanation="Reusable prefix tokens following a tool wait where a backend could prewarm.",
        ),
        ContextWasteMetric(
            name="compaction_opportunity_tokens",
            label="Context Compaction Opportunity Tokens",
            value=float(stats.compaction_opportunity_tokens),
            unit="tokens",
            event_count=stats.compaction_events,
            basis="direct" if stats.compaction_events > 0 else "unavailable",
            explanation="History/context tokens marked as safe compaction opportunities.",
        ),
        ContextWasteMetric(
            name="estimated_wasted_prefill_ms",
            label="Estimated Wasted Prefill/TTFT",
            value=stats.estimated_wasted_prefill_ms,
            unit="milliseconds",
            event_count=stats.estimated_wasted_latency_events,
            basis=stats.estimated_wasted_prefill_basis,
            explanation="Prefill or TTFT time attached to duplicate, stale, or missed-reuse rows.",
        ),
    )


def _recommendations_from_stats(
    stats: _ContextWasteStats,
) -> tuple[ContextWasteRecommendation, ...]:
    recommendations: list[ContextWasteRecommendation] = []
    if stats.duplicate_request_tokens > 0:
        recommendations.append(
            ContextWasteRecommendation(
                action="cache",
                priority="high",
                title="Cache deterministic duplicate requests",
                evidence=(
                    f"{stats.duplicate_request_tokens} duplicate request tokens still hit GPU "
                    f"across {stats.duplicate_request_events} events"
                ),
                rationale="Enable or tighten response-cache dedupe for identical sanitized requests.",
            )
        )
    if stats.cache_hostile_prefix_tokens > 0:
        recommendations.append(
            ContextWasteRecommendation(
                action="cache",
                priority="medium",
                title="Move stable repo/tool context into the prefix",
                evidence=(
                    f"{stats.cache_hostile_prefix_tokens} stable-prefix tokens appear "
                    "cache-hostile"
                ),
                rationale="Put static instructions, repo summaries, and tool schemas before dynamic turns.",
            )
        )
    if stats.compaction_opportunity_tokens > 0:
        recommendations.append(
            ContextWasteRecommendation(
                action="compact",
                priority="high",
                title="Compact repeated history before the next GPU call",
                evidence=f"{stats.compaction_opportunity_tokens} compaction opportunity tokens",
                rationale="Carry forward a sanitized state summary instead of replaying old turns.",
            )
        )
    if stats.stale_context_tokens > 0:
        recommendations.append(
            ContextWasteRecommendation(
                action="clear",
                priority="high",
                title="Clear stale repo context after edits or reruns",
                evidence=(
                    f"{stats.stale_context_tokens} stale tokens across "
                    f"{stats.stale_context_events} events ({stats.stale_context_basis})"
                ),
                rationale="Invalidate workspace summaries and tool-derived context when freshness changes.",
            )
        )
    if stats.missed_cache_reuse_tokens > 0:
        recommendations.append(
            ContextWasteRecommendation(
                action="keep sticky",
                priority="medium",
                title="Keep hot coding-agent phases sticky",
                evidence=(
                    f"{stats.missed_cache_reuse_tokens} repeated-prefix tokens probably missed reuse"
                ),
                rationale="Use bounded locality leases or session stickiness only while the prefix is hot.",
            )
        )
    if stats.tool_gap_prewarm_tokens > 0:
        recommendations.append(
            ContextWasteRecommendation(
                action="prewarm",
                priority="medium",
                title="Prewarm during tool gaps",
                evidence=(
                    f"{stats.tool_gap_prewarm_tokens} reusable tokens after "
                    f"{stats.tool_gap_prewarm_events} tool gaps"
                ),
                rationale="Prepare stable repo/tool prefixes while the agent waits on external tools.",
            )
        )
    if stats.estimated_wasted_prefill_ms > 0:
        recommendations.append(
            ContextWasteRecommendation(
                action="investigate",
                priority="low",
                title="Check timing attribution before claiming savings",
                evidence=f"{stats.estimated_wasted_prefill_ms:.1f} ms attached to waste rows",
                rationale="Use server-side timing or engine counters before converting hints into cost claims.",
            )
        )
    if not recommendations:
        recommendations.append(
            ContextWasteRecommendation(
                action="investigate",
                priority="low",
                title="Add stronger context metadata",
                evidence=f"{stats.request_count} LLM rows, no strong waste signal",
                rationale=(
                    "Export prefix hashes, duplicate flags, freshness counters, cache hits, "
                    "and prefill timing to make the profile actionable."
                ),
            )
        )
    return tuple(recommendations)


def _read_trace_events(trace_path: Path) -> list[RawTraceEvent]:
    if trace_path.suffix.lower() == ".json":
        payload = json.loads(trace_path.read_text(encoding="utf-8-sig"))
        events = _events_from_payload(payload)
        return [
            RawTraceEvent(row_index=index, event=dict(event))
            for index, event in enumerate(events)
            if isinstance(event, dict)
        ]
    rows: list[RawTraceEvent] = []
    for row_index, line in enumerate(trace_path.read_text(encoding="utf-8-sig").splitlines()):
        if not line.strip():
            continue
        event = json.loads(line)
        if isinstance(event, dict):
            rows.append(RawTraceEvent(row_index=row_index, event=event))
    return rows


def _events_from_payload(payload: Any) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("agent_trace", "agent_spans", "spans", "events", "traces", "records"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
        return [payload]
    return []


def _normalized_event(event: dict[str, Any]) -> dict[str, Any]:
    flat = _flatten_event(event)
    normalized = dict(event)
    aliases: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("session_id", ("session_id", "attributes.session.id")),
        (
            "session_affinity_key",
            ("session_affinity_key", "attributes.session_affinity_key", "attributes.session.id"),
        ),
        ("workflow_id", ("workflow_id", "context.trace_id", "attributes.workflow.id")),
        ("span_kind", ("span_kind", "attributes.openinference.span.kind")),
        ("tool_name", ("tool_name", "attributes.tool.name", "name")),
        ("event_type", ("event_type", "attributes.event.type")),
        ("start_time", ("start_time", "startTime")),
        ("end_time", ("end_time", "endTime")),
        ("prefill_ms", ("prefill_ms", "ttft_ms", "attributes.prefill_ms")),
        ("ttft_ms", ("ttft_ms", "attributes.ttft_ms")),
        ("prefix_cache_hit", ("prefix_cache_hit", "attributes.prefix_cache.hit")),
        ("prefix_cache_miss", ("prefix_cache_miss", "attributes.prefix_cache.miss")),
        ("prefix_cache_hits", ("prefix_cache_hits", "attributes.prefix_cache.hits")),
        ("prefix_cache_misses", ("prefix_cache_misses", "attributes.prefix_cache.misses")),
        (
            "stale_context_tokens_estimated",
            (
                "stale_context_tokens_estimated",
                "attributes.context.stale_tokens_estimated",
            ),
        ),
        (
            "stale_context_observed",
            ("stale_context_observed", "attributes.context.stale"),
        ),
        ("repo_context_fresh", ("repo_context_fresh", "attributes.repo_context.fresh")),
        (
            "agent_locality_tool_wait_expected_ms",
            (
                "agent_locality_tool_wait_expected_ms",
                "attributes.locality.tool_wait_expected_ms",
            ),
        ),
    )
    for target, source_aliases in aliases:
        if normalized.get(target) not in (None, ""):
            continue
        for alias in source_aliases:
            value = flat.get(alias)
            if value not in (None, ""):
                normalized[target] = value
                break
    return normalized


def _flatten_event(event: dict[str, Any]) -> dict[str, Any]:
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

    visit("", event)
    return flat


def _context_tokens(request: ReplayRequest) -> int:
    if request.cacheable_prefix_tokens > 0:
        return request.cacheable_prefix_tokens
    return request.prompt_tokens


def _prefix_cache_hit(row: dict[str, Any]) -> bool | None:
    explicit_hit = _optional_bool(row.get("prefix_cache_hit"))
    if explicit_hit is not None:
        return explicit_hit
    hits = _optional_nonnegative_int(row.get("prefix_cache_hits"))
    if hits is not None:
        return hits > 0
    return None


def _prefix_cache_miss(row: dict[str, Any]) -> bool:
    explicit_miss = _optional_bool(row.get("prefix_cache_miss"))
    if explicit_miss is not None:
        return explicit_miss
    misses = _optional_nonnegative_int(row.get("prefix_cache_misses"))
    return bool(misses is not None and misses > 0)


def _direct_stale_context_tokens(row: dict[str, Any], *, fallback: int) -> int:
    tokens = _optional_nonnegative_int(row.get("stale_context_tokens_estimated"))
    if tokens is not None and tokens > 0:
        return tokens
    stale_flag = _optional_bool(row.get("stale_context_observed"))
    fresh_flag = _optional_bool(row.get("repo_context_fresh"))
    freshness_status = _optional_str(row.get("context_freshness_status"))
    if stale_flag is True or fresh_flag is False:
        return fallback
    if freshness_status is not None and freshness_status.lower() in {"stale", "dirty", "outdated"}:
        return fallback
    return 0


def _is_mutation_or_rerun_event(row: dict[str, Any]) -> bool:
    event_text = " ".join(
        _optional_str(row.get(key)) or ""
        for key in ("event_type", "span_kind", "tool_name", "operation")
    ).lower()
    compacted = re.sub(r"[^a-z0-9]+", "", event_text)
    indicators = (
        "fileedit",
        "filewrite",
        "workspaceedit",
        "applypatch",
        "rewrite",
        "toolrerun",
        "rerun",
    )
    return any(indicator in compacted for indicator in indicators)


def _tool_duration_ms(row: dict[str, Any]) -> int:
    span_kind = (_optional_str(row.get("span_kind")) or "").lower()
    if span_kind not in {"tool", "retrieval"} and not _optional_str(row.get("tool_name")):
        return 0
    start_ms = _parse_time_ms(row.get("start_time"))
    end_ms = _parse_time_ms(row.get("end_time"))
    if start_ms is None or end_ms is None:
        return 0
    return max(0, end_ms - start_ms)


def _session_key_from_event(row: dict[str, Any]) -> str | None:
    for key in ("session_affinity_key", "session_id", "workflow_id"):
        value = _optional_str(row.get(key))
        if value is not None:
            return value
    return None


def _prefill_or_ttft_ms(row: dict[str, Any]) -> float | None:
    for key in ("prefill_ms", "ttft_ms"):
        value = _optional_float(row.get(key))
        if value is not None and value >= 0:
            return value
    return None


def _safe_phase_evidence(signals: dict[str, Any]) -> dict[str, Any]:
    top_phases_raw = signals.get("top_phases")
    top_phases = top_phases_raw if isinstance(top_phases_raw, list) else []
    return {
        "phase_count": _safe_int(signals.get("phase_count")),
        "phase_shift_count": _safe_int(signals.get("phase_shift_count")),
        "cache_hot_followup_prefix_tokens": _safe_int(
            signals.get("cache_hot_followup_prefix_tokens")
        ),
        "response_cache_missed_duplicate_tokens_proxy": _safe_int(
            signals.get("response_cache_missed_duplicate_tokens_proxy")
        ),
        "compaction_opportunity_tokens": _safe_int(
            signals.get("compaction_opportunity_tokens")
        ),
        "top_phases": [
            {
                "phase_id": _hashed_label(str(item.get("phase_key", "")), prefix="phase"),
                "row_count": _safe_int(item.get("row_count")),
                "worker_count": _safe_int(item.get("worker_count")),
                "cacheable_prefix_tokens_total": _safe_int(
                    item.get("cacheable_prefix_tokens_total")
                ),
            }
            for item in top_phases
            if isinstance(item, dict)
        ],
    }


def _top_repeated_prefixes(prefix_stats: dict[str, dict[str, int]]) -> tuple[dict[str, Any], ...]:
    top_items = sorted(
        prefix_stats.items(),
        key=lambda item: (-item[1]["tokens"], -item[1]["event_count"], item[0]),
    )[:5]
    return tuple(
        {
            "prefix_id": _hashed_label(prefix_key, prefix="prefix"),
            "event_count": values["event_count"],
            "tokens": values["tokens"],
        }
        for prefix_key, values in top_items
    )


def _basis_from_values(values: list[EvidenceBasis]) -> EvidenceBasis:
    if not values:
        return "unavailable"
    unique = set(values)
    if unique == {"direct"}:
        return "direct"
    if unique == {"inferred"}:
        return "inferred"
    return "mixed"


def _report_status(
    recommendations: tuple[ContextWasteRecommendation, ...],
) -> ContextWasteStatus:
    if any(recommendation.action != "investigate" for recommendation in recommendations):
        return "pass"
    return "warn"


def _ratio_percent(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return round((numerator / denominator) * 100.0, 3)


def _hashed_label(value: str, *, prefix: str) -> str:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}-{digest}"


def _shareable_output_path_label(path: Path) -> str:
    if path.is_absolute() or ".." in path.parts:
        return path.name
    return path.as_posix()


def _assert_context_waste_artifacts_safe(report: ContextWasteReport) -> None:
    for path in report.outputs.values():
        text = path.read_text(encoding="utf-8")
        lowered = text.lower()
        if RAW_PATH_PATTERN.search(text):
            raise ValueError(f"context-waste artifact leaked a local path: {path.name}")
        forbidden_fragments = ("apply_patch", "write_file", "raw prompt", "raw completion")
        if any(fragment in lowered for fragment in forbidden_fragments):
            raise ValueError(f"context-waste artifact leaked unsafe detail: {path.name}")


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


def _optional_str(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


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


def _optional_nonnegative_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float) and value.is_integer():
        parsed = int(value)
        return parsed if parsed >= 0 else None
    if isinstance(value, str):
        try:
            parsed = int(value.strip())
        except ValueError:
            return None
        return parsed if parsed >= 0 else None
    return None


def _optional_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _safe_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value
    return 0


def _escape_table(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")
