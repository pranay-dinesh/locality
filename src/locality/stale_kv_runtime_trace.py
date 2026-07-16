from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from locality.policy_replay import _shareable_path_label
from locality.stale_kv_adapter import AdapterRuntimeAction, STALE_KV_ADAPTER_EVENT_SCHEMA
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
    _string_list,
    discover_stale_kv_scenarios,
)
from locality.stale_kv_namespace import _escape_table

STALE_KV_RUNTIME_TRACE_SCHEMA = "locality-stale-kv-runtime-trace-v1"

RuntimeTraceStatus = Literal["pass", "warn", "fail"]

HOOK_EVENT_TYPES = {
    "stale_kv_hook_decision",
    "stale_kv_adapter_event",
    "adapter_action",
    "runtime_hook_decision",
    "kv_reuse_guard",
    "capability_check",
    "kv_capability_check",
    "stale_kv_capability_event",
}
HIT_EVENT_TYPES = {
    "cache_hit",
    "kv_hit",
    "hit",
    "cache_load",
    "kv_load",
    "load",
    "materialized",
}
ANSWER_EVENT_TYPES = {"answer", "llm_answer", "response", "llm_response"}
BLOCKING_ACTIONS = {"recompute", "reject", "invalidate"}
ALLOWING_ACTIONS = {"reuse", "observe_reuse"}
_SANITIZED_LABEL_PATTERN = re.compile(r"^(?:request|kv)-[0-9a-f]{12}$")
_SAFE_ENUM_PATTERN = re.compile(r"^[A-Za-z0-9_.:-]{1,96}$")


@dataclass(frozen=True)
class RuntimeTraceHookEvent:
    scenario: str
    event_index: int
    request_id: str
    kv_block_id: str
    runtime_action: AdapterRuntimeAction
    fail_closed: bool
    tokens: int


@dataclass(frozen=True)
class RuntimeTraceReuseEvent:
    scenario: str
    event_index: int
    request_id: str
    kv_block_id: str
    event_type: str
    tokens: int


@dataclass(frozen=True)
class RuntimeTraceVerification:
    scenario: str
    event_index: int
    request_id: str
    kv_block_id: str
    event_type: str
    hook_event_index: int | None
    hook_runtime_action: str
    protected_by_hook: bool
    missing_hook: bool
    late_hook: bool
    denied_reuse_violation: bool
    allowed_reuse: bool
    tokens: int
    reason: str


@dataclass(frozen=True)
class RuntimeTraceStats:
    scenario_count: int
    event_count: int
    hook_decision_count: int
    cache_reuse_event_count: int
    protected_reuse_count: int
    allowed_reuse_count: int
    missing_hook_decision_count: int
    late_hook_decision_count: int
    denied_reuse_violation_count: int
    blocking_hook_count: int
    blocking_hook_without_reuse_count: int
    stale_reuse_prevented_count: int
    unsafe_reuse_count: int
    hook_coverage_percent: float
    tokens_protected: int
    tokens_unprotected: int
    tokens_violating_denial: int


@dataclass(frozen=True)
class StaleKvRuntimeTraceReport:
    generated_at_utc: str
    status: RuntimeTraceStatus
    trace_path: Path
    resolved_trace_paths: tuple[Path, ...]
    stats: RuntimeTraceStats
    verifications: tuple[RuntimeTraceVerification, ...]
    hook_events: tuple[RuntimeTraceHookEvent, ...]
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


def run_stale_kv_runtime_trace_check(
    *,
    trace_path: Path,
    out_dir: Path,
) -> StaleKvRuntimeTraceReport:
    """Verify runtime traces show a stale-KV hook decision before every KV reuse."""

    report = profile_stale_kv_runtime_trace(
        trace_path=trace_path,
        out_dir=out_dir,
    )
    write_stale_kv_runtime_trace_report(report)
    _assert_runtime_trace_artifacts_safe(report)
    return report


def profile_stale_kv_runtime_trace(
    *,
    trace_path: Path,
    out_dir: Path,
) -> StaleKvRuntimeTraceReport:
    resolved_paths = discover_stale_kv_scenarios(trace_path)
    if not resolved_paths:
        raise ValueError("stale KV runtime trace path does not contain JSON/JSONL traces")
    hook_events: list[RuntimeTraceHookEvent] = []
    reuse_events: list[RuntimeTraceReuseEvent] = []
    event_count = 0
    for scenario_path in resolved_paths:
        events = _read_json_events(scenario_path)
        event_count += len(events)
        scenario_label = _safe_label("scenario", str(scenario_path))
        for index, event in enumerate(events):
            hook = _hook_event_from_row(
                event,
                scenario=scenario_label,
                event_index=index,
            )
            if hook is not None:
                hook_events.append(hook)
            reuse_events.extend(
                _reuse_events_from_row(
                    event,
                    scenario=scenario_label,
                    event_index=index,
                )
            )
    verifications = _verify_reuse_events(
        hook_events=tuple(hook_events),
        reuse_events=tuple(reuse_events),
    )
    stats = _runtime_trace_stats(
        scenario_count=len(resolved_paths),
        event_count=event_count,
        hook_events=tuple(hook_events),
        reuse_events=tuple(reuse_events),
        verifications=verifications,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    return StaleKvRuntimeTraceReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=_runtime_trace_status(stats),
        trace_path=trace_path,
        resolved_trace_paths=resolved_paths,
        stats=stats,
        verifications=verifications[:500],
        hook_events=tuple(hook_events[:500]),
        recommendations=_runtime_trace_recommendations(stats),
        evidence={
            "runtime_invocation_boundary": (
                "This check verifies trace evidence that a stale-KV adapter or hook "
                "decision happened before each observed KV/cache reuse. It turns the "
                "hook from a standalone contract into an invocation-coverage claim."
            ),
            "failure_rule": (
                "A trace fails when a cache reuse has no earlier hook decision, the "
                "hook appears only after reuse, or a hook returned recompute, reject, "
                "or invalidate but the same request/KV block still reused cached KV."
            ),
            "privacy_boundary": (
                "Reports include hashed request/KV labels, event indexes, safe action "
                "names, and token counts only. Raw prompts, tool outputs, source text, "
                "local paths, and credential-shaped values are not written."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_runtime_trace_report.json",
            "markdown": out_dir / "stale_kv_runtime_trace_report.md",
            "verifications_jsonl": out_dir / "stale_kv_runtime_trace_verifications.jsonl",
            "hook_events_jsonl": out_dir / "stale_kv_runtime_trace_hook_events.jsonl",
        },
    )


def write_stale_kv_runtime_trace_report(report: StaleKvRuntimeTraceReport) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_runtime_trace_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_runtime_trace_markdown(report),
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
    report.outputs["hook_events_jsonl"].write_text(
        "\n".join(json.dumps(_hook_event_to_dict(event), sort_keys=True) for event in report.hook_events)
        + "\n",
        encoding="utf-8",
    )


def stale_kv_runtime_trace_report_to_dict(
    report: StaleKvRuntimeTraceReport,
) -> dict[str, Any]:
    stats = report.stats
    return {
        "schema": STALE_KV_RUNTIME_TRACE_SCHEMA,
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
            "cache_reuse_event_count": stats.cache_reuse_event_count,
            "protected_reuse_count": stats.protected_reuse_count,
            "allowed_reuse_count": stats.allowed_reuse_count,
            "missing_hook_decision_count": stats.missing_hook_decision_count,
            "late_hook_decision_count": stats.late_hook_decision_count,
            "denied_reuse_violation_count": stats.denied_reuse_violation_count,
            "blocking_hook_count": stats.blocking_hook_count,
            "blocking_hook_without_reuse_count": stats.blocking_hook_without_reuse_count,
            "stale_reuse_prevented_count": stats.stale_reuse_prevented_count,
            "unsafe_reuse_count": stats.unsafe_reuse_count,
            "hook_coverage_percent": stats.hook_coverage_percent,
            "tokens_protected": stats.tokens_protected,
            "tokens_unprotected": stats.tokens_unprotected,
            "tokens_violating_denial": stats.tokens_violating_denial,
        },
        "verifications": [
            _verification_to_dict(verification) for verification in report.verifications
        ],
        "hook_events": [_hook_event_to_dict(event) for event in report.hook_events],
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_runtime_trace_markdown(report: StaleKvRuntimeTraceReport) -> str:
    stats = report.stats
    lines = [
        "# Locality Stale KV Runtime Trace Check",
        "",
        f"Status: `{report.status}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Hook decisions | {stats.hook_decision_count} |",
        f"| Cache reuse events | {stats.cache_reuse_event_count} |",
        f"| Protected reuse events | {stats.protected_reuse_count} |",
        f"| Hook coverage | {stats.hook_coverage_percent:.1f}% |",
        f"| Missing hook decisions | {stats.missing_hook_decision_count} |",
        f"| Late hook decisions | {stats.late_hook_decision_count} |",
        f"| Denied-reuse violations | {stats.denied_reuse_violation_count} |",
        f"| Blocking hooks without later reuse | {stats.blocking_hook_without_reuse_count} |",
        f"| Stale/ambiguous reuse prevented | {stats.stale_reuse_prevented_count} |",
        f"| Unsafe reuse | {stats.unsafe_reuse_count} |",
        f"| Tokens protected | {stats.tokens_protected} |",
        f"| Tokens unprotected | {stats.tokens_unprotected} |",
        "",
        "## Reuse Verification",
        "",
        "| Scenario | Request | KV | Hook Action | Protected | Violation | Reason |",
        "|---|---|---|---|---:|---:|---|",
    ]
    for verification in report.verifications[:80]:
        violation = (
            verification.missing_hook
            or verification.late_hook
            or verification.denied_reuse_violation
        )
        lines.append(
            "| {scenario} | {request} | {kv} | `{action}` | {protected} | {violation} | {reason} |".format(
                scenario=_escape_table(verification.scenario),
                request=_escape_table(verification.request_id),
                kv=_escape_table(verification.kv_block_id),
                action=_escape_table(verification.hook_runtime_action),
                protected="yes" if verification.protected_by_hook else "no",
                violation="yes" if violation else "no",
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
            str(report.evidence["runtime_invocation_boundary"]),
            "",
            str(report.evidence["failure_rule"]),
            "",
        ]
    )
    return "\n".join(lines)


def _hook_event_from_row(
    event: dict[str, Any],
    *,
    scenario: str,
    event_index: int,
) -> RuntimeTraceHookEvent | None:
    if not _is_hook_event(event):
        return None
    runtime_action = _runtime_action(event)
    if runtime_action is None:
        return None
    request_id = _normalized_label(
        "request",
        _first_string(event, ("request_id", "step_id", "span_id")),
    )
    kv_block_id = _normalized_label(
        "kv",
        _first_string(event, ("kv_block_id", "block_id", "cache_key", "prefix_hash")),
    )
    return RuntimeTraceHookEvent(
        scenario=scenario,
        event_index=event_index,
        request_id=request_id,
        kv_block_id=kv_block_id,
        runtime_action=runtime_action,
        fail_closed=_optional_bool(_first_value(event, ("fail_closed",))) is True,
        tokens=_safe_int(_first_value(event, ("tokens", "kv_tokens", "cacheable_prefix_tokens"))),
    )


def _reuse_events_from_row(
    event: dict[str, Any],
    *,
    scenario: str,
    event_index: int,
) -> tuple[RuntimeTraceReuseEvent, ...]:
    event_type = _safe_event_type(_event_type(event))
    request_id = _normalized_label(
        "request",
        _first_string(event, ("request_id", "step_id", "span_id", "sequence_id")),
    )
    tokens = _safe_int(
        _first_value(
            event,
            ("tokens", "kv_tokens", "cacheable_prefix_tokens", "matched_tokens", "prompt_tokens"),
        )
    )
    blocks: list[str] = []
    if event_type in ANSWER_EVENT_TYPES:
        blocks.extend(_string_list(_first_value(event, ("used_kv_blocks", "cache_hits"))))
    if event_type in HIT_EVENT_TYPES or _cache_hit_bool(event) is True:
        block_id = _first_string(
            event,
            ("kv_block_id", "block_id", "cache_key", "prefix_hash", "kv_cache_key", "chunk_id"),
        )
        if block_id is not None:
            blocks.append(block_id)
    return tuple(
        RuntimeTraceReuseEvent(
            scenario=scenario,
            event_index=event_index,
            request_id=request_id,
            kv_block_id=_normalized_label("kv", block_id),
            event_type=event_type,
            tokens=tokens,
        )
        for block_id in blocks
    )


def _verify_reuse_events(
    *,
    hook_events: tuple[RuntimeTraceHookEvent, ...],
    reuse_events: tuple[RuntimeTraceReuseEvent, ...],
) -> tuple[RuntimeTraceVerification, ...]:
    hooks_by_key: dict[tuple[str, str, str], list[RuntimeTraceHookEvent]] = {}
    for hook_event in hook_events:
        hooks_by_key.setdefault(
            (hook_event.scenario, hook_event.request_id, hook_event.kv_block_id),
            [],
        ).append(hook_event)
    verifications: list[RuntimeTraceVerification] = []
    for reuse in reuse_events:
        key = (reuse.scenario, reuse.request_id, reuse.kv_block_id)
        hooks = sorted(hooks_by_key.get(key, ()), key=lambda item: item.event_index)
        prior_hooks = [hook for hook in hooks if hook.event_index < reuse.event_index]
        matched_hook: RuntimeTraceHookEvent | None = prior_hooks[-1] if prior_hooks else None
        has_late_hook = matched_hook is None and any(
            hook.event_index >= reuse.event_index for hook in hooks
        )
        missing_hook = matched_hook is None and not has_late_hook
        denied_violation = (
            matched_hook is not None and matched_hook.runtime_action in BLOCKING_ACTIONS
        )
        protected = matched_hook is not None and not denied_violation
        allowed_reuse = matched_hook is not None and matched_hook.runtime_action in ALLOWING_ACTIONS
        reason = _verification_reason(
            hook=matched_hook,
            missing_hook=missing_hook,
            late_hook=has_late_hook,
            denied_reuse_violation=denied_violation,
        )
        verifications.append(
            RuntimeTraceVerification(
                scenario=reuse.scenario,
                event_index=reuse.event_index,
                request_id=reuse.request_id,
                kv_block_id=reuse.kv_block_id,
                event_type=reuse.event_type,
                hook_event_index=matched_hook.event_index if matched_hook is not None else None,
                hook_runtime_action=matched_hook.runtime_action if matched_hook is not None else "missing",
                protected_by_hook=protected,
                missing_hook=missing_hook,
                late_hook=has_late_hook,
                denied_reuse_violation=denied_violation,
                allowed_reuse=allowed_reuse,
                tokens=reuse.tokens,
                reason=reason,
            )
        )
    return tuple(verifications)


def _runtime_trace_stats(
    *,
    scenario_count: int,
    event_count: int,
    hook_events: tuple[RuntimeTraceHookEvent, ...],
    reuse_events: tuple[RuntimeTraceReuseEvent, ...],
    verifications: tuple[RuntimeTraceVerification, ...],
) -> RuntimeTraceStats:
    blocking_hooks = tuple(hook for hook in hook_events if hook.runtime_action in BLOCKING_ACTIONS)
    blocking_without_reuse = sum(
        1
        for hook in blocking_hooks
        if not any(
            reuse.scenario == hook.scenario
            and reuse.request_id == hook.request_id
            and reuse.kv_block_id == hook.kv_block_id
            and reuse.event_index > hook.event_index
            for reuse in reuse_events
        )
    )
    protected_count = sum(1 for item in verifications if item.protected_by_hook)
    reuse_count = len(reuse_events)
    missing_count = sum(1 for item in verifications if item.missing_hook)
    late_count = sum(1 for item in verifications if item.late_hook)
    denied_count = sum(1 for item in verifications if item.denied_reuse_violation)
    unsafe_count = missing_count + late_count + denied_count
    return RuntimeTraceStats(
        scenario_count=scenario_count,
        event_count=event_count,
        hook_decision_count=len(hook_events),
        cache_reuse_event_count=reuse_count,
        protected_reuse_count=protected_count,
        allowed_reuse_count=sum(1 for item in verifications if item.allowed_reuse),
        missing_hook_decision_count=missing_count,
        late_hook_decision_count=late_count,
        denied_reuse_violation_count=denied_count,
        blocking_hook_count=len(blocking_hooks),
        blocking_hook_without_reuse_count=blocking_without_reuse,
        stale_reuse_prevented_count=blocking_without_reuse,
        unsafe_reuse_count=unsafe_count,
        hook_coverage_percent=_ratio_percent(protected_count, reuse_count),
        tokens_protected=sum(item.tokens for item in verifications if item.protected_by_hook),
        tokens_unprotected=sum(
            item.tokens for item in verifications if item.missing_hook or item.late_hook
        ),
        tokens_violating_denial=sum(
            item.tokens for item in verifications if item.denied_reuse_violation
        ),
    )


def _runtime_trace_status(stats: RuntimeTraceStats) -> RuntimeTraceStatus:
    if stats.unsafe_reuse_count > 0:
        return "fail"
    if stats.cache_reuse_event_count == 0 or stats.hook_decision_count == 0:
        return "warn"
    return "pass"


def _runtime_trace_recommendations(
    stats: RuntimeTraceStats,
) -> tuple[dict[str, str], ...]:
    if stats.denied_reuse_violation_count > 0:
        return (
            {
                "priority": "high",
                "title": "Fix runtime enforcement before making stale-KV claims",
                "rationale": (
                    f"{stats.denied_reuse_violation_count} cache reuses happened after "
                    "the hook had returned a blocking action."
                ),
            },
        )
    if stats.missing_hook_decision_count > 0 or stats.late_hook_decision_count > 0:
        return (
            {
                "priority": "high",
                "title": "Move the hook earlier in the cache-hit path",
                "rationale": (
                    f"{stats.missing_hook_decision_count} reuses had no hook decision and "
                    f"{stats.late_hook_decision_count} had only a late hook decision."
                ),
            },
        )
    if stats.cache_reuse_event_count == 0:
        return (
            {
                "priority": "medium",
                "title": "Collect traces with real KV/cache reuse",
                "rationale": "No cache reuse events were present, so hook coverage cannot be proven.",
            },
        )
    if stats.hook_decision_count == 0:
        return (
            {
                "priority": "high",
                "title": "Emit hook decisions from the runtime adapter",
                "rationale": "Cache reuse events were present but no hook decisions were logged.",
            },
        )
    if stats.blocking_hook_without_reuse_count > 0:
        return (
            {
                "priority": "medium",
                "title": "Promote this trace as runtime invocation evidence",
                "rationale": (
                    f"{stats.blocking_hook_without_reuse_count} blocking hook decisions had "
                    "no later reuse of the denied KV block."
                ),
            },
        )
    return (
        {
            "priority": "low",
            "title": "Add stale or ambiguous cases to the runtime trace",
            "rationale": "All observed reuses were protected and allowed; no blocking hook case appeared.",
        },
    )


def _verification_to_dict(verification: RuntimeTraceVerification) -> dict[str, Any]:
    return {
        "scenario": verification.scenario,
        "event_index": verification.event_index,
        "request_id": verification.request_id,
        "kv_block_id": verification.kv_block_id,
        "event_type": verification.event_type,
        "hook_event_index": verification.hook_event_index,
        "hook_runtime_action": verification.hook_runtime_action,
        "protected_by_hook": verification.protected_by_hook,
        "missing_hook": verification.missing_hook,
        "late_hook": verification.late_hook,
        "denied_reuse_violation": verification.denied_reuse_violation,
        "allowed_reuse": verification.allowed_reuse,
        "tokens": verification.tokens,
        "reason": verification.reason,
    }


def _hook_event_to_dict(event: RuntimeTraceHookEvent) -> dict[str, Any]:
    return {
        "scenario": event.scenario,
        "event_index": event.event_index,
        "request_id": event.request_id,
        "kv_block_id": event.kv_block_id,
        "runtime_action": event.runtime_action,
        "fail_closed": event.fail_closed,
        "tokens": event.tokens,
    }


def _is_hook_event(event: dict[str, Any]) -> bool:
    if event.get("schema") == STALE_KV_ADAPTER_EVENT_SCHEMA:
        return True
    if event.get("schema") == "locality-stale-kv-capability-event-v1":
        return True
    event_type = _safe_event_type(_event_type(event))
    if event_type in HOOK_EVENT_TYPES:
        return True
    return (
        "runtime_action" in event
        and "oracle_action" in event
        and "fail_closed" in event
    )


def _runtime_action(event: dict[str, Any]) -> AdapterRuntimeAction | None:
    value = _first_string(event, ("runtime_action", "hook_action", "adapter_action"))
    if value in {"observe_reuse", "reuse", "recompute", "reject", "invalidate"}:
        return cast(AdapterRuntimeAction, value)
    return None


def _cache_hit_bool(event: dict[str, Any]) -> bool | None:
    for key in ("cache_hit", "kv_cache_hit", "prefix_cache_hit"):
        value = _optional_bool(_first_value(event, (key,)))
        if value is not None:
            return value
    return None


def _verification_reason(
    *,
    hook: RuntimeTraceHookEvent | None,
    missing_hook: bool,
    late_hook: bool,
    denied_reuse_violation: bool,
) -> str:
    if missing_hook:
        return "No hook decision was logged before this KV reuse."
    if late_hook:
        return "A hook decision was logged only after this KV reuse."
    if denied_reuse_violation:
        return "The hook returned a blocking action, but the trace still reused KV."
    if hook is not None:
        return "A hook decision was logged before this KV reuse."
    return "No matching hook decision was found."


def _normalized_label(prefix: str, value: str | None) -> str:
    if value is not None and _SANITIZED_LABEL_PATTERN.fullmatch(value.strip()):
        return value.strip()
    return _safe_label(prefix, value)


def _safe_event_type(event_type: str) -> str:
    value = event_type.strip().lower()
    if _SAFE_ENUM_PATTERN.fullmatch(value):
        return value
    return "unknown"


def _ratio_percent(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return round((float(numerator) / float(denominator)) * 100.0, 3)


def _assert_runtime_trace_artifacts_safe(report: StaleKvRuntimeTraceReport) -> None:
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in report.outputs.values()
        if path.is_file()
    )
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV runtime trace artifact contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV runtime trace artifact contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(f"stale KV runtime trace artifact leaked raw text field name: {forbidden}")
