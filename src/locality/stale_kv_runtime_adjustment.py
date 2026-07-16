from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from locality.policy_replay import _shareable_path_label
from locality.stale_kv_adapter import AdapterRuntimeAction
from locality.stale_kv_bench import (
    RAW_PATH_PATTERN,
    SECRET_PATTERN,
    TEXT_PAYLOAD_KEYS,
    _event_type,
    _first_string,
    _first_value,
    _optional_bool,
    _read_json_events,
    _safe_int,
    _safe_label,
    discover_stale_kv_scenarios,
)
from locality.stale_kv_namespace import _escape_table
from locality.stale_kv_runtime_trace import (
    BLOCKING_ACTIONS,
    RuntimeTraceHookEvent,
    RuntimeTraceReuseEvent,
    RuntimeTraceStatus,
    _hook_event_from_row,
    _normalized_label,
    _ratio_percent,
    _reuse_events_from_row,
    _safe_event_type,
)

STALE_KV_RUNTIME_ADJUSTMENT_SCHEMA = "locality-stale-kv-runtime-adjustment-v1"

AdjustmentKind = Literal["recompute", "reject", "invalidate"]

RECOMPUTE_EVENT_TYPES = {
    "recompute",
    "recomputed",
    "prefill_recompute",
    "llm_recompute",
    "full_recompute",
}
REJECT_EVENT_TYPES = {
    "reject",
    "rejected",
    "request_rejected",
    "llm_rejected",
    "error",
    "llm_error",
}
INVALIDATE_EVENT_TYPES = {
    "invalidate",
    "invalidated",
    "cache_invalidate",
    "kv_invalidate",
    "cache_evict",
    "kv_evict",
    "evict",
    "removed",
}


@dataclass(frozen=True)
class RuntimeAdjustmentEvidence:
    scenario: str
    event_index: int
    request_id: str
    kv_block_id: str
    kind: AdjustmentKind
    event_type: str
    tokens: int
    reason: str


@dataclass(frozen=True)
class RuntimeAdjustmentVerification:
    scenario: str
    hook_event_index: int
    request_id: str
    kv_block_id: str
    runtime_action: AdapterRuntimeAction
    adjustment_required: bool
    adjustment_verified: bool
    evidence_event_index: int | None
    evidence_kind: str
    denied_reuse_violation: bool
    missing_adjustment: bool
    tokens: int
    reason: str


@dataclass(frozen=True)
class RuntimeAdjustmentStats:
    scenario_count: int
    event_count: int
    hook_decision_count: int
    adjustment_required_count: int
    adjustment_verified_count: int
    adjustment_missing_count: int
    denied_reuse_violation_count: int
    unsafe_adjustment_count: int
    recompute_required_count: int
    recompute_verified_count: int
    reject_required_count: int
    reject_verified_count: int
    invalidate_required_count: int
    invalidate_verified_count: int
    adjustment_verification_percent: float
    tokens_adjusted: int
    tokens_missing_adjustment: int
    tokens_violating_denial: int


@dataclass(frozen=True)
class StaleKvRuntimeAdjustmentReport:
    generated_at_utc: str
    status: RuntimeTraceStatus
    trace_path: Path
    resolved_trace_paths: tuple[Path, ...]
    stats: RuntimeAdjustmentStats
    verifications: tuple[RuntimeAdjustmentVerification, ...]
    evidence_events: tuple[RuntimeAdjustmentEvidence, ...]
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


def run_stale_kv_runtime_adjustment_check(
    *,
    trace_path: Path,
    out_dir: Path,
) -> StaleKvRuntimeAdjustmentReport:
    """Verify a runtime obeyed blocking stale-KV hook actions."""

    report = profile_stale_kv_runtime_adjustment(
        trace_path=trace_path,
        out_dir=out_dir,
    )
    write_stale_kv_runtime_adjustment_report(report)
    _assert_runtime_adjustment_artifacts_safe(report)
    return report


def profile_stale_kv_runtime_adjustment(
    *,
    trace_path: Path,
    out_dir: Path,
) -> StaleKvRuntimeAdjustmentReport:
    resolved_paths = discover_stale_kv_scenarios(trace_path)
    if not resolved_paths:
        raise ValueError("stale KV runtime adjustment path does not contain JSON/JSONL traces")
    hook_events: list[RuntimeTraceHookEvent] = []
    reuse_events: list[RuntimeTraceReuseEvent] = []
    evidence_events: list[RuntimeAdjustmentEvidence] = []
    event_count = 0
    for scenario_path in resolved_paths:
        events = _read_json_events(scenario_path)
        event_count += len(events)
        scenario_label = _safe_label("scenario", str(scenario_path))
        for index, event in enumerate(events):
            hook = _hook_event_from_row(event, scenario=scenario_label, event_index=index)
            if hook is not None:
                hook_events.append(hook)
            reuse_events.extend(
                _reuse_events_from_row(event, scenario=scenario_label, event_index=index)
            )
            evidence = _adjustment_evidence_from_row(
                event,
                scenario=scenario_label,
                event_index=index,
            )
            if evidence is not None:
                evidence_events.append(evidence)
    verifications = _verify_adjustments(
        hook_events=tuple(hook_events),
        reuse_events=tuple(reuse_events),
        evidence_events=tuple(evidence_events),
    )
    stats = _adjustment_stats(
        scenario_count=len(resolved_paths),
        event_count=event_count,
        hook_decision_count=len(hook_events),
        verifications=verifications,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    return StaleKvRuntimeAdjustmentReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=_adjustment_status(stats),
        trace_path=trace_path,
        resolved_trace_paths=resolved_paths,
        stats=stats,
        verifications=verifications[:500],
        evidence_events=tuple(evidence_events[:500]),
        recommendations=_adjustment_recommendations(stats),
        evidence={
            "runtime_adjustment_boundary": (
                "This check verifies that blocking stale-KV hook actions were obeyed "
                "by the runtime: recompute must have recompute evidence, reject must "
                "have rejection/error evidence, and invalidate must have invalidate or "
                "evict evidence."
            ),
            "failure_rule": (
                "A trace fails when a blocking hook action has no matching later runtime "
                "adjustment evidence, or when the denied request/KV block is reused after "
                "the blocking action."
            ),
            "privacy_boundary": (
                "Reports include hashed request/KV labels, event indexes, safe outcome "
                "names, and token counts only. Raw prompts, tool outputs, source text, "
                "local paths, and credential-shaped values are not written."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_runtime_adjustment_report.json",
            "markdown": out_dir / "stale_kv_runtime_adjustment_report.md",
            "verifications_jsonl": out_dir / "stale_kv_runtime_adjustment_verifications.jsonl",
            "evidence_jsonl": out_dir / "stale_kv_runtime_adjustment_evidence.jsonl",
        },
    )


def write_stale_kv_runtime_adjustment_report(
    report: StaleKvRuntimeAdjustmentReport,
) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_runtime_adjustment_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_runtime_adjustment_markdown(report),
        encoding="utf-8",
    )
    report.outputs["verifications_jsonl"].write_text(
        "\n".join(
            json.dumps(_verification_to_dict(verification), sort_keys=True)
            for verification in report.verifications
        )
        + "\n",
        encoding="utf-8",
    )
    report.outputs["evidence_jsonl"].write_text(
        "\n".join(
            json.dumps(_evidence_to_dict(evidence), sort_keys=True)
            for evidence in report.evidence_events
        )
        + "\n",
        encoding="utf-8",
    )


def stale_kv_runtime_adjustment_report_to_dict(
    report: StaleKvRuntimeAdjustmentReport,
) -> dict[str, Any]:
    stats = report.stats
    return {
        "schema": STALE_KV_RUNTIME_ADJUSTMENT_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "source": {
            "trace": _shareable_path_label(report.trace_path),
            "resolved_traces": [
                _shareable_path_label(path, placeholder="<redacted-trace-source>")
                for path in report.resolved_trace_paths
            ],
        },
        "summary": {
            "scenario_count": stats.scenario_count,
            "event_count": stats.event_count,
            "hook_decision_count": stats.hook_decision_count,
            "adjustment_required_count": stats.adjustment_required_count,
            "adjustment_verified_count": stats.adjustment_verified_count,
            "adjustment_missing_count": stats.adjustment_missing_count,
            "denied_reuse_violation_count": stats.denied_reuse_violation_count,
            "unsafe_adjustment_count": stats.unsafe_adjustment_count,
            "recompute_required_count": stats.recompute_required_count,
            "recompute_verified_count": stats.recompute_verified_count,
            "reject_required_count": stats.reject_required_count,
            "reject_verified_count": stats.reject_verified_count,
            "invalidate_required_count": stats.invalidate_required_count,
            "invalidate_verified_count": stats.invalidate_verified_count,
            "adjustment_verification_percent": stats.adjustment_verification_percent,
            "tokens_adjusted": stats.tokens_adjusted,
            "tokens_missing_adjustment": stats.tokens_missing_adjustment,
            "tokens_violating_denial": stats.tokens_violating_denial,
        },
        "verifications": [
            _verification_to_dict(verification) for verification in report.verifications
        ],
        "evidence_events": [_evidence_to_dict(evidence) for evidence in report.evidence_events],
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_runtime_adjustment_markdown(
    report: StaleKvRuntimeAdjustmentReport,
) -> str:
    stats = report.stats
    lines = [
        "# Locality Stale KV Runtime Adjustment Check",
        "",
        f"Status: `{report.status}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Blocking actions requiring adjustment | {stats.adjustment_required_count} |",
        f"| Adjustments verified | {stats.adjustment_verified_count} |",
        f"| Adjustments missing | {stats.adjustment_missing_count} |",
        f"| Denied-reuse violations | {stats.denied_reuse_violation_count} |",
        f"| Adjustment verification | {stats.adjustment_verification_percent:.1f}% |",
        f"| Recompute verified | {stats.recompute_verified_count}/{stats.recompute_required_count} |",
        f"| Reject verified | {stats.reject_verified_count}/{stats.reject_required_count} |",
        f"| Invalidate verified | {stats.invalidate_verified_count}/{stats.invalidate_required_count} |",
        f"| Tokens adjusted | {stats.tokens_adjusted} |",
        f"| Tokens missing adjustment | {stats.tokens_missing_adjustment} |",
        f"| Tokens violating denial | {stats.tokens_violating_denial} |",
        "",
        "## Adjustment Verification",
        "",
        "| Scenario | Request | KV | Action | Verified | Violation | Evidence | Reason |",
        "|---|---|---|---|---:|---:|---|---|",
    ]
    for verification in report.verifications[:80]:
        violation = verification.missing_adjustment or verification.denied_reuse_violation
        lines.append(
            "| {scenario} | {request} | {kv} | `{action}` | {verified} | {violation} | {evidence} | {reason} |".format(
                scenario=_escape_table(verification.scenario),
                request=_escape_table(verification.request_id),
                kv=_escape_table(verification.kv_block_id),
                action=_escape_table(verification.runtime_action),
                verified="yes" if verification.adjustment_verified else "no",
                violation="yes" if violation else "no",
                evidence=_escape_table(verification.evidence_kind),
                reason=_escape_table(verification.reason),
            )
        )
    lines.extend(
        [
            "",
            "## Recommendations",
            "",
            "| Priority | Title | Rationale |",
            "|---|---|---|",
        ]
    )
    for recommendation in report.recommendations:
        lines.append(
            "| {priority} | {title} | {rationale} |".format(
                priority=_escape_table(recommendation["priority"]),
                title=_escape_table(recommendation["title"]),
                rationale=_escape_table(recommendation["rationale"]),
            )
        )
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            str(report.evidence["runtime_adjustment_boundary"]),
            "",
            str(report.evidence["failure_rule"]),
            "",
        ]
    )
    return "\n".join(lines)


def _adjustment_evidence_from_row(
    event: dict[str, Any],
    *,
    scenario: str,
    event_index: int,
) -> RuntimeAdjustmentEvidence | None:
    event_type = _safe_event_type(_event_type(event))
    kind = _evidence_kind(event, event_type=event_type)
    if kind is None:
        return None
    request_id = _normalized_label(
        "request",
        _first_string(event, ("request_id", "step_id", "span_id", "sequence_id")),
    )
    kv_block_id = _normalized_label(
        "kv",
        _first_string(event, ("kv_block_id", "block_id", "cache_key", "prefix_hash", "kv_cache_key")),
    )
    return RuntimeAdjustmentEvidence(
        scenario=scenario,
        event_index=event_index,
        request_id=request_id,
        kv_block_id=kv_block_id,
        kind=kind,
        event_type=event_type,
        tokens=_safe_int(
            _first_value(
                event,
                ("recompute_tokens", "tokens", "kv_tokens", "cacheable_prefix_tokens"),
            )
        ),
        reason=_evidence_reason(kind),
    )


def _verify_adjustments(
    *,
    hook_events: tuple[RuntimeTraceHookEvent, ...],
    reuse_events: tuple[RuntimeTraceReuseEvent, ...],
    evidence_events: tuple[RuntimeAdjustmentEvidence, ...],
) -> tuple[RuntimeAdjustmentVerification, ...]:
    verifications: list[RuntimeAdjustmentVerification] = []
    for hook in hook_events:
        if hook.runtime_action not in BLOCKING_ACTIONS:
            continue
        expected_kind = _expected_adjustment_kind(hook.runtime_action)
        evidence = _matching_evidence(hook, evidence_events, expected_kind=expected_kind)
        denied_reuse = _later_reuse_exists(hook, reuse_events)
        verified = evidence is not None and not denied_reuse
        missing = evidence is None
        verifications.append(
            RuntimeAdjustmentVerification(
                scenario=hook.scenario,
                hook_event_index=hook.event_index,
                request_id=hook.request_id,
                kv_block_id=hook.kv_block_id,
                runtime_action=hook.runtime_action,
                adjustment_required=True,
                adjustment_verified=verified,
                evidence_event_index=evidence.event_index if evidence is not None else None,
                evidence_kind=evidence.kind if evidence is not None else "missing",
                denied_reuse_violation=denied_reuse,
                missing_adjustment=missing,
                tokens=hook.tokens,
                reason=_verification_reason(
                    runtime_action=hook.runtime_action,
                    evidence=evidence,
                    denied_reuse_violation=denied_reuse,
                ),
            )
        )
    return tuple(verifications)


def _matching_evidence(
    hook: RuntimeTraceHookEvent,
    evidence_events: tuple[RuntimeAdjustmentEvidence, ...],
    *,
    expected_kind: AdjustmentKind,
) -> RuntimeAdjustmentEvidence | None:
    candidates = [
        evidence
        for evidence in evidence_events
        if evidence.scenario == hook.scenario
        and evidence.kind == expected_kind
        and evidence.event_index > hook.event_index
        and _evidence_matches_hook(hook, evidence)
    ]
    return min(candidates, key=lambda item: item.event_index) if candidates else None


def _evidence_matches_hook(
    hook: RuntimeTraceHookEvent,
    evidence: RuntimeAdjustmentEvidence,
) -> bool:
    if evidence.kind == "invalidate":
        return evidence.kv_block_id == hook.kv_block_id
    return evidence.request_id == hook.request_id


def _later_reuse_exists(
    hook: RuntimeTraceHookEvent,
    reuse_events: tuple[RuntimeTraceReuseEvent, ...],
) -> bool:
    return any(
        reuse.scenario == hook.scenario
        and reuse.request_id == hook.request_id
        and reuse.kv_block_id == hook.kv_block_id
        and reuse.event_index > hook.event_index
        for reuse in reuse_events
    )


def _adjustment_stats(
    *,
    scenario_count: int,
    event_count: int,
    hook_decision_count: int,
    verifications: tuple[RuntimeAdjustmentVerification, ...],
) -> RuntimeAdjustmentStats:
    missing_count = sum(1 for item in verifications if item.missing_adjustment)
    denied_count = sum(1 for item in verifications if item.denied_reuse_violation)
    return RuntimeAdjustmentStats(
        scenario_count=scenario_count,
        event_count=event_count,
        hook_decision_count=hook_decision_count,
        adjustment_required_count=len(verifications),
        adjustment_verified_count=sum(1 for item in verifications if item.adjustment_verified),
        adjustment_missing_count=missing_count,
        denied_reuse_violation_count=denied_count,
        unsafe_adjustment_count=missing_count + denied_count,
        recompute_required_count=sum(1 for item in verifications if item.runtime_action == "recompute"),
        recompute_verified_count=sum(
            1
            for item in verifications
            if item.runtime_action == "recompute" and item.adjustment_verified
        ),
        reject_required_count=sum(1 for item in verifications if item.runtime_action == "reject"),
        reject_verified_count=sum(
            1
            for item in verifications
            if item.runtime_action == "reject" and item.adjustment_verified
        ),
        invalidate_required_count=sum(
            1 for item in verifications if item.runtime_action == "invalidate"
        ),
        invalidate_verified_count=sum(
            1
            for item in verifications
            if item.runtime_action == "invalidate" and item.adjustment_verified
        ),
        adjustment_verification_percent=_ratio_percent(
            sum(1 for item in verifications if item.adjustment_verified),
            len(verifications),
        ),
        tokens_adjusted=sum(item.tokens for item in verifications if item.adjustment_verified),
        tokens_missing_adjustment=sum(item.tokens for item in verifications if item.missing_adjustment),
        tokens_violating_denial=sum(
            item.tokens for item in verifications if item.denied_reuse_violation
        ),
    )


def _adjustment_status(stats: RuntimeAdjustmentStats) -> RuntimeTraceStatus:
    if stats.unsafe_adjustment_count > 0:
        return "fail"
    if stats.adjustment_required_count == 0:
        return "warn"
    return "pass"


def _adjustment_recommendations(
    stats: RuntimeAdjustmentStats,
) -> tuple[dict[str, str], ...]:
    if stats.denied_reuse_violation_count > 0:
        return (
            {
                "priority": "high",
                "title": "Stop reuse after blocking hook actions",
                "rationale": (
                    f"{stats.denied_reuse_violation_count} denied request/KV pairs were "
                    "still reused after a blocking runtime action."
                ),
            },
        )
    if stats.adjustment_missing_count > 0:
        return (
            {
                "priority": "high",
                "title": "Emit concrete runtime adjustment evidence",
                "rationale": (
                    f"{stats.adjustment_missing_count} blocking hook actions lacked "
                    "matching recompute, reject, or invalidate evidence."
                ),
            },
        )
    if stats.adjustment_required_count == 0:
        return (
            {
                "priority": "medium",
                "title": "Add stale or ambiguous hook cases to the runtime trace",
                "rationale": "No blocking hook action appeared, so runtime adjustment obedience cannot be proven.",
            },
        )
    return (
        {
            "priority": "medium",
            "title": "Use this trace as runtime obedience evidence",
            "rationale": (
                f"{stats.adjustment_verified_count} blocking hook actions had matching "
                "runtime adjustment evidence and no later denied reuse."
            ),
        },
    )


def _evidence_kind(event: dict[str, Any], *, event_type: str) -> AdjustmentKind | None:
    outcome = (_first_string(event, ("runtime_outcome", "outcome", "finish_reason")) or "").lower()
    if (
        event_type in RECOMPUTE_EVENT_TYPES
        or outcome in {"recomputed", "recompute", "full_recompute"}
        or _safe_int(_first_value(event, ("recompute_tokens",))) > 0
    ):
        return "recompute"
    if event_type in REJECT_EVENT_TYPES or outcome in {"rejected", "reject"}:
        return "reject"
    if _status_code(event) >= 400 or _optional_bool(_first_value(event, ("rejected",))) is True:
        return "reject"
    if event_type in INVALIDATE_EVENT_TYPES or outcome in {"invalidated", "invalidate", "evicted"}:
        return "invalidate"
    if _optional_bool(_first_value(event, ("invalidated", "evicted"))) is True:
        return "invalidate"
    return None


def _expected_adjustment_kind(action: AdapterRuntimeAction) -> AdjustmentKind:
    if action == "reject":
        return "reject"
    if action == "invalidate":
        return "invalidate"
    return "recompute"


def _status_code(event: dict[str, Any]) -> int:
    return _safe_int(_first_value(event, ("status_code", "http_status", "response_status")))


def _evidence_reason(kind: AdjustmentKind) -> str:
    if kind == "recompute":
        return "Runtime emitted recompute evidence after a blocking hook action."
    if kind == "reject":
        return "Runtime emitted reject/error evidence after a blocking hook action."
    return "Runtime emitted invalidate/evict evidence after a blocking hook action."


def _verification_reason(
    *,
    runtime_action: AdapterRuntimeAction,
    evidence: RuntimeAdjustmentEvidence | None,
    denied_reuse_violation: bool,
) -> str:
    if denied_reuse_violation:
        return "The denied request/KV block reused cached KV after the blocking action."
    if evidence is None:
        return f"The `{runtime_action}` hook action has no matching runtime adjustment evidence."
    return f"The `{runtime_action}` hook action has matching `{evidence.kind}` runtime evidence."


def _verification_to_dict(
    verification: RuntimeAdjustmentVerification,
) -> dict[str, Any]:
    return {
        "scenario": verification.scenario,
        "hook_event_index": verification.hook_event_index,
        "request_id": verification.request_id,
        "kv_block_id": verification.kv_block_id,
        "runtime_action": verification.runtime_action,
        "adjustment_required": verification.adjustment_required,
        "adjustment_verified": verification.adjustment_verified,
        "evidence_event_index": verification.evidence_event_index,
        "evidence_kind": verification.evidence_kind,
        "denied_reuse_violation": verification.denied_reuse_violation,
        "missing_adjustment": verification.missing_adjustment,
        "tokens": verification.tokens,
        "reason": verification.reason,
    }


def _evidence_to_dict(evidence: RuntimeAdjustmentEvidence) -> dict[str, Any]:
    return {
        "scenario": evidence.scenario,
        "event_index": evidence.event_index,
        "request_id": evidence.request_id,
        "kv_block_id": evidence.kv_block_id,
        "kind": evidence.kind,
        "event_type": evidence.event_type,
        "tokens": evidence.tokens,
        "reason": evidence.reason,
    }


def _assert_runtime_adjustment_artifacts_safe(
    report: StaleKvRuntimeAdjustmentReport,
) -> None:
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in report.outputs.values()
        if path.is_file()
    )
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV runtime adjustment artifact contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV runtime adjustment artifact contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV runtime adjustment artifact leaked raw text field name: {forbidden}"
            )
