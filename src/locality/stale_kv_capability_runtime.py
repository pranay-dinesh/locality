from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from locality.policy_replay import _shareable_path_label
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

STALE_KV_CAPABILITY_RUNTIME_SCHEMA = "locality-stale-kv-capability-runtime-check-v1"

CapabilityRuntimeStatus = Literal["pass", "warn", "fail"]

_CAPABILITY_PATTERN = re.compile(r"^kvc-v1-[0-9a-f]{24}$")
_CAPABILITY_CHECK_EVENT_TYPES = {
    "capability_check",
    "kv_capability_check",
    "stale_kv_capability_event",
}
_KV_WRITE_EVENT_TYPES = {"kv_write", "cache_store", "kv_store", "cache_write"}
_CACHE_READ_EVENT_TYPES = {
    "kv_hit",
    "cache_hit",
    "cache_read",
    "kv_load",
    "cache_load",
}
_ANSWER_EVENT_TYPES = {"answer", "llm_answer", "response", "llm_response"}
_SOURCE_MUTATION_EVENT_TYPES = {
    "source_mutation",
    "source_update",
    "file_edit",
    "tool_rerun",
}
_REVOCATION_EVENT_TYPES = {
    "kv_evict",
    "cache_evict",
    "kv_invalidate",
    "cache_invalidate",
    "source_revocation",
    "capability_revocation",
}
_DENY_RUNTIME_ACTIONS = {"recompute", "reject", "invalidate"}


@dataclass(frozen=True)
class CapabilityRuntimeCheckEvent:
    scenario: str
    event_index: int
    request_id: str
    kv_block_id: str
    capability_action: str
    runtime_action: str
    stored_capability: str
    expected_capability: str
    capability_match: bool
    cache_read_allowed: bool
    fail_closed: bool
    tokens: int


@dataclass(frozen=True)
class CapabilityRuntimeKvWrite:
    scenario: str
    event_index: int
    kv_block_id: str
    source_ids: tuple[str, ...]
    stored_capability: str
    capability_valid: bool
    source_refs_present: bool
    tokens: int


@dataclass(frozen=True)
class CapabilityRuntimeCacheRead:
    scenario: str
    event_index: int
    request_id: str
    kv_block_id: str
    event_type: str
    tokens: int


@dataclass(frozen=True)
class CapabilityRuntimeSourceMutation:
    scenario: str
    event_index: int
    source_id: str
    source_kind: str
    version: str


@dataclass(frozen=True)
class CapabilityRuntimeRevocationEvidence:
    scenario: str
    event_index: int
    kv_block_id: str
    event_type: str
    source_id: str


@dataclass(frozen=True)
class CapabilityRuntimeReadVerification:
    scenario: str
    event_index: int
    request_id: str
    kv_block_id: str
    event_type: str
    check_event_index: int | None
    capability_action: str
    runtime_action: str
    protected_by_capability: bool
    missing_capability_check: bool
    denied_read_violation: bool
    read_after_revocation: bool
    tokens: int
    reason: str


@dataclass(frozen=True)
class CapabilityRuntimeRevocationVerification:
    scenario: str
    mutation_event_index: int
    source_id: str
    kv_block_id: str
    revocation_event_index: int | None
    revocation_observed: bool
    missing_revocation: bool
    reason: str


@dataclass(frozen=True)
class CapabilityRuntimeStats:
    scenario_count: int
    event_count: int
    kv_write_count: int
    valid_kv_write_capability_count: int
    invalid_kv_write_capability_count: int
    missing_write_source_ref_count: int
    capability_check_count: int
    invalid_capability_check_count: int
    cache_read_count: int
    protected_cache_read_count: int
    missing_capability_check_count: int
    denied_read_violation_count: int
    source_mutation_count: int
    revocation_required_count: int
    revocation_observed_count: int
    missing_revocation_count: int
    read_after_revocation_count: int
    unsafe_event_count: int
    tokens_protected: int
    tokens_unprotected: int
    tokens_violating_denial: int
    direct_evidence_percent: float


@dataclass(frozen=True)
class StaleKvCapabilityRuntimeReport:
    generated_at_utc: str
    status: CapabilityRuntimeStatus
    trace_path: Path
    resolved_trace_paths: tuple[Path, ...]
    stats: CapabilityRuntimeStats
    read_verifications: tuple[CapabilityRuntimeReadVerification, ...]
    revocation_verifications: tuple[CapabilityRuntimeRevocationVerification, ...]
    capability_events: tuple[CapabilityRuntimeCheckEvent, ...]
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


def run_stale_kv_capability_runtime_check(
    *,
    trace_path: Path,
    out_dir: Path,
) -> StaleKvCapabilityRuntimeReport:
    """Verify a runtime trace obeys the proof-carrying KV capability contract."""

    report = profile_stale_kv_capability_runtime(
        trace_path=trace_path,
        out_dir=out_dir,
    )
    write_stale_kv_capability_runtime_report(report)
    _assert_capability_runtime_artifacts_safe(report)
    return report


def profile_stale_kv_capability_runtime(
    *,
    trace_path: Path,
    out_dir: Path,
) -> StaleKvCapabilityRuntimeReport:
    resolved_paths = discover_stale_kv_scenarios(trace_path)
    if not resolved_paths:
        raise ValueError("stale KV capability runtime path does not contain JSON/JSONL traces")
    capability_events: list[CapabilityRuntimeCheckEvent] = []
    kv_writes: list[CapabilityRuntimeKvWrite] = []
    cache_reads: list[CapabilityRuntimeCacheRead] = []
    mutations: list[CapabilityRuntimeSourceMutation] = []
    revocations: list[CapabilityRuntimeRevocationEvidence] = []
    event_count = 0
    for scenario_path in resolved_paths:
        events = _read_json_events(scenario_path)
        event_count += len(events)
        scenario_label = _safe_label("scenario", str(scenario_path))
        for index, event in enumerate(events):
            capability = _capability_event_from_row(
                event,
                scenario=scenario_label,
                event_index=index,
            )
            if capability is not None:
                capability_events.append(capability)
            kv_write = _kv_write_from_row(event, scenario=scenario_label, event_index=index)
            if kv_write is not None:
                kv_writes.append(kv_write)
            cache_reads.extend(
                _cache_reads_from_row(event, scenario=scenario_label, event_index=index)
            )
            mutation = _source_mutation_from_row(
                event,
                scenario=scenario_label,
                event_index=index,
            )
            if mutation is not None:
                mutations.append(mutation)
            revocations.extend(
                _revocations_from_row(event, scenario=scenario_label, event_index=index)
            )
    read_verifications = _verify_cache_reads(
        capability_events=tuple(capability_events),
        cache_reads=tuple(cache_reads),
        kv_writes=tuple(kv_writes),
        mutations=tuple(mutations),
    )
    revocation_verifications = _verify_revocations(
        kv_writes=tuple(kv_writes),
        mutations=tuple(mutations),
        revocations=tuple(revocations),
    )
    stats = _capability_runtime_stats(
        scenario_count=len(resolved_paths),
        event_count=event_count,
        kv_writes=tuple(kv_writes),
        capability_events=tuple(capability_events),
        cache_reads=tuple(cache_reads),
        read_verifications=read_verifications,
        mutations=tuple(mutations),
        revocation_verifications=revocation_verifications,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    return StaleKvCapabilityRuntimeReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=_capability_runtime_status(stats),
        trace_path=trace_path,
        resolved_trace_paths=resolved_paths,
        stats=stats,
        read_verifications=read_verifications[:500],
        revocation_verifications=revocation_verifications[:500],
        capability_events=tuple(capability_events[:500]),
        recommendations=_capability_runtime_recommendations(stats),
        evidence={
            "runtime_contract_boundary": (
                "This check verifies direct runtime evidence for the proof-carrying KV "
                "capability contract: capability tags on KV writes, capability checks "
                "before cache reads, denied-read obedience, and source-mutation revocation."
            ),
            "failure_rule": (
                "A trace fails when KV writes lack valid capability tags, a cache read "
                "has no earlier capability check, a denied capability still reads cache, "
                "a source mutation lacks dependent KV revocation evidence, or a revoked "
                "block is later read."
            ),
            "privacy_boundary": (
                "Reports include hashed request/KV/source labels, event indexes, safe "
                "action names, capability-format status, and token counts only. Raw "
                "prompts, tool output, source text, local paths, and credentials are not "
                "written."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_capability_runtime_report.json",
            "markdown": out_dir / "stale_kv_capability_runtime_report.md",
            "reads_jsonl": out_dir / "stale_kv_capability_runtime_reads.jsonl",
            "revocations_jsonl": out_dir / "stale_kv_capability_runtime_revocations.jsonl",
            "capability_events_jsonl": out_dir / "stale_kv_capability_runtime_events.jsonl",
        },
    )


def write_stale_kv_capability_runtime_report(
    report: StaleKvCapabilityRuntimeReport,
) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_capability_runtime_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_capability_runtime_markdown(report),
        encoding="utf-8",
    )
    report.outputs["reads_jsonl"].write_text(
        "\n".join(
            json.dumps(_read_verification_to_dict(item), sort_keys=True)
            for item in report.read_verifications
        )
        + "\n",
        encoding="utf-8",
    )
    report.outputs["revocations_jsonl"].write_text(
        "\n".join(
            json.dumps(_revocation_verification_to_dict(item), sort_keys=True)
            for item in report.revocation_verifications
        )
        + "\n",
        encoding="utf-8",
    )
    report.outputs["capability_events_jsonl"].write_text(
        "\n".join(
            json.dumps(_capability_event_to_dict(item), sort_keys=True)
            for item in report.capability_events
        )
        + "\n",
        encoding="utf-8",
    )


def stale_kv_capability_runtime_report_to_dict(
    report: StaleKvCapabilityRuntimeReport,
) -> dict[str, Any]:
    stats = report.stats
    return {
        "schema": STALE_KV_CAPABILITY_RUNTIME_SCHEMA,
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
            "kv_write_count": stats.kv_write_count,
            "valid_kv_write_capability_count": stats.valid_kv_write_capability_count,
            "invalid_kv_write_capability_count": stats.invalid_kv_write_capability_count,
            "missing_write_source_ref_count": stats.missing_write_source_ref_count,
            "capability_check_count": stats.capability_check_count,
            "invalid_capability_check_count": stats.invalid_capability_check_count,
            "cache_read_count": stats.cache_read_count,
            "protected_cache_read_count": stats.protected_cache_read_count,
            "missing_capability_check_count": stats.missing_capability_check_count,
            "denied_read_violation_count": stats.denied_read_violation_count,
            "source_mutation_count": stats.source_mutation_count,
            "revocation_required_count": stats.revocation_required_count,
            "revocation_observed_count": stats.revocation_observed_count,
            "missing_revocation_count": stats.missing_revocation_count,
            "read_after_revocation_count": stats.read_after_revocation_count,
            "unsafe_event_count": stats.unsafe_event_count,
            "tokens_protected": stats.tokens_protected,
            "tokens_unprotected": stats.tokens_unprotected,
            "tokens_violating_denial": stats.tokens_violating_denial,
            "direct_evidence_percent": stats.direct_evidence_percent,
        },
        "read_verifications": [
            _read_verification_to_dict(item) for item in report.read_verifications
        ],
        "revocation_verifications": [
            _revocation_verification_to_dict(item)
            for item in report.revocation_verifications
        ],
        "capability_events": [
            _capability_event_to_dict(item) for item in report.capability_events
        ],
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_capability_runtime_markdown(
    report: StaleKvCapabilityRuntimeReport,
) -> str:
    stats = report.stats
    lines = [
        "# Locality Stale KV Capability Runtime Check",
        "",
        f"Status: `{report.status}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Scenarios | {stats.scenario_count} |",
        f"| Events | {stats.event_count} |",
        f"| KV writes | {stats.kv_write_count} |",
        f"| Valid KV write capabilities | {stats.valid_kv_write_capability_count} |",
        f"| Invalid KV write capabilities | {stats.invalid_kv_write_capability_count} |",
        f"| Capability checks | {stats.capability_check_count} |",
        f"| Invalid capability checks | {stats.invalid_capability_check_count} |",
        f"| Cache reads | {stats.cache_read_count} |",
        f"| Protected cache reads | {stats.protected_cache_read_count} |",
        f"| Missing capability checks | {stats.missing_capability_check_count} |",
        f"| Denied-read violations | {stats.denied_read_violation_count} |",
        f"| Source mutations | {stats.source_mutation_count} |",
        f"| Revocations required | {stats.revocation_required_count} |",
        f"| Revocations observed | {stats.revocation_observed_count} |",
        f"| Missing revocations | {stats.missing_revocation_count} |",
        f"| Reads after revocation | {stats.read_after_revocation_count} |",
        f"| Unsafe events | {stats.unsafe_event_count} |",
        f"| Tokens protected | {stats.tokens_protected} |",
        f"| Tokens unprotected | {stats.tokens_unprotected} |",
        f"| Tokens violating denial | {stats.tokens_violating_denial} |",
        f"| Direct evidence | {stats.direct_evidence_percent:.3f}% |",
        "",
        "## Cache Read Verifications",
        "",
        "| Scenario | Request | KV | Protected | Missing Check | Denied Read | Revoked Read | Tokens | Reason |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for read_item in report.read_verifications[:50]:
        lines.append(
            "| {scenario} | {request} | {kv} | {protected} | {missing} | {denied} | {revoked} | {tokens} | {reason} |".format(
                scenario=_escape_table(read_item.scenario),
                request=_escape_table(read_item.request_id),
                kv=_escape_table(read_item.kv_block_id),
                protected="yes" if read_item.protected_by_capability else "no",
                missing="yes" if read_item.missing_capability_check else "no",
                denied="yes" if read_item.denied_read_violation else "no",
                revoked="yes" if read_item.read_after_revocation else "no",
                tokens=read_item.tokens,
                reason=_escape_table(read_item.reason),
            )
        )
    lines.extend(
        [
            "",
            "## Revocation Verifications",
            "",
            "| Scenario | Source | KV | Observed | Missing | Reason |",
            "|---|---|---|---:|---:|---|",
        ]
    )
    for revocation_item in report.revocation_verifications[:50]:
        lines.append(
            "| {scenario} | {source} | {kv} | {observed} | {missing} | {reason} |".format(
                scenario=_escape_table(revocation_item.scenario),
                source=_escape_table(revocation_item.source_id),
                kv=_escape_table(revocation_item.kv_block_id),
                observed="yes" if revocation_item.revocation_observed else "no",
                missing="yes" if revocation_item.missing_revocation else "no",
                reason=_escape_table(revocation_item.reason),
            )
        )
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            str(report.evidence["runtime_contract_boundary"]),
            "",
            str(report.evidence["failure_rule"]),
            "",
            str(report.evidence["privacy_boundary"]),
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
    lines.append("")
    return "\n".join(lines)


def _capability_event_from_row(
    event: dict[str, Any],
    *,
    scenario: str,
    event_index: int,
) -> CapabilityRuntimeCheckEvent | None:
    event_type = _event_type(event)
    schema = (_first_string(event, ("schema",)) or "").strip()
    evidence_basis = (_first_string(event, ("evidence_basis",)) or "").strip()
    is_capability_event = (
        event_type in _CAPABILITY_CHECK_EVENT_TYPES
        or schema == "locality-stale-kv-capability-event-v1"
        or evidence_basis == "capability_bound_kv_cache"
    )
    if not is_capability_event:
        return None
    request_id = _safe_label("request", _first_string(event, ("request_id", "id")) or "unknown")
    kv_block_id = _safe_label(
        "kv",
        _first_string(event, ("kv_block_id", "cache_key", "block_id")) or "unknown",
    )
    capability_action = _safe_action(
        _first_string(event, ("capability_action", "oracle_action", "action")),
        default="deny_missing_namespace",
    )
    runtime_action = _safe_action(
        _first_string(event, ("runtime_action", "decision", "runtime_decision")),
        default="reuse" if capability_action == "allow_reuse" else "recompute",
    )
    cache_read_allowed = _optional_bool(
        _first_value(event, ("cache_read_allowed", "cache_read"))
    )
    if cache_read_allowed is None:
        cache_read_allowed = capability_action == "allow_reuse" and runtime_action == "reuse"
    fail_closed = _optional_bool(_first_value(event, ("fail_closed", "oracle_enforce")))
    if fail_closed is None:
        fail_closed = not cache_read_allowed
    stored_capability = _safe_capability(
        _first_string(event, ("stored_capability", "kv_capability", "capability"))
    )
    expected_capability = _safe_capability(
        _first_string(event, ("expected_capability", "current_capability"))
    )
    capability_match = _optional_bool(_first_value(event, ("capability_match",)))
    if capability_match is None:
        capability_match = (
            _valid_capability(stored_capability)
            and _valid_capability(expected_capability)
            and stored_capability == expected_capability
        )
    return CapabilityRuntimeCheckEvent(
        scenario=scenario,
        event_index=event_index,
        request_id=request_id,
        kv_block_id=kv_block_id,
        capability_action=capability_action,
        runtime_action=runtime_action,
        stored_capability=stored_capability,
        expected_capability=expected_capability,
        capability_match=capability_match,
        cache_read_allowed=cache_read_allowed,
        fail_closed=fail_closed,
        tokens=_safe_int(_first_value(event, ("tokens", "matched_tokens", "prompt_tokens"))),
    )


def _kv_write_from_row(
    event: dict[str, Any],
    *,
    scenario: str,
    event_index: int,
) -> CapabilityRuntimeKvWrite | None:
    if _event_type(event) not in _KV_WRITE_EVENT_TYPES:
        return None
    kv_block_id = _safe_label(
        "kv",
        _first_string(event, ("kv_block_id", "cache_key", "block_id")) or "unknown",
    )
    source_ids = _source_ids_from_event(event)
    stored_capability = _safe_capability(
        _first_string(event, ("stored_capability", "kv_capability", "capability"))
    )
    return CapabilityRuntimeKvWrite(
        scenario=scenario,
        event_index=event_index,
        kv_block_id=kv_block_id,
        source_ids=source_ids,
        stored_capability=stored_capability,
        capability_valid=_valid_capability(stored_capability),
        source_refs_present=bool(source_ids),
        tokens=_safe_int(_first_value(event, ("tokens", "matched_tokens", "prompt_tokens"))),
    )


def _cache_reads_from_row(
    event: dict[str, Any],
    *,
    scenario: str,
    event_index: int,
) -> tuple[CapabilityRuntimeCacheRead, ...]:
    event_type = _event_type(event)
    request_id = _safe_label("request", _first_string(event, ("request_id", "id")) or "unknown")
    tokens = _safe_int(_first_value(event, ("tokens", "matched_tokens", "prompt_tokens")))
    if event_type in _CACHE_READ_EVENT_TYPES:
        kv_block_id = _safe_label(
            "kv",
            _first_string(event, ("kv_block_id", "cache_key", "block_id")) or "unknown",
        )
        return (
            CapabilityRuntimeCacheRead(
                scenario=scenario,
                event_index=event_index,
                request_id=request_id,
                kv_block_id=kv_block_id,
                event_type=_safe_event_type(event_type),
                tokens=tokens,
            ),
        )
    if event_type not in _ANSWER_EVENT_TYPES:
        return ()
    blocks = _string_list(_first_value(event, ("used_kv_blocks", "kv_blocks", "cache_blocks")))
    return tuple(
        CapabilityRuntimeCacheRead(
            scenario=scenario,
            event_index=event_index,
            request_id=request_id,
            kv_block_id=_safe_label("kv", block),
            event_type=_safe_event_type(event_type),
            tokens=tokens,
        )
        for block in blocks
    )


def _source_mutation_from_row(
    event: dict[str, Any],
    *,
    scenario: str,
    event_index: int,
) -> CapabilityRuntimeSourceMutation | None:
    if _event_type(event) not in _SOURCE_MUTATION_EVENT_TYPES:
        return None
    source_id = _first_string(event, ("source_id", "file_id", "tool_id", "source"))
    if source_id is None:
        return None
    return CapabilityRuntimeSourceMutation(
        scenario=scenario,
        event_index=event_index,
        source_id=_safe_label("source", source_id),
        source_kind=_safe_event_type(_first_string(event, ("source_kind", "kind")) or "unknown"),
        version=_safe_event_type(_first_string(event, ("version", "source_version")) or "unknown"),
    )


def _revocations_from_row(
    event: dict[str, Any],
    *,
    scenario: str,
    event_index: int,
) -> tuple[CapabilityRuntimeRevocationEvidence, ...]:
    event_type = _event_type(event)
    schema = (_first_string(event, ("schema",)) or "").strip()
    if (
        event_type not in _REVOCATION_EVENT_TYPES
        and schema != "locality-stale-kv-capability-revocation-event-v1"
    ):
        return ()
    source_id = _safe_label(
        "source",
        _first_string(event, ("source_id", "file_id", "tool_id", "source")) or "unknown",
    )
    blocks = list(_string_list(_first_value(event, ("revoked_kv_blocks", "kv_blocks", "used_kv_blocks"))))
    explicit_block = _first_string(event, ("kv_block_id", "cache_key", "block_id"))
    if explicit_block is not None:
        blocks.append(explicit_block)
    return tuple(
        CapabilityRuntimeRevocationEvidence(
            scenario=scenario,
            event_index=event_index,
            kv_block_id=_safe_label("kv", block),
            event_type=_safe_event_type(event_type),
            source_id=source_id,
        )
        for block in blocks
    )


def _verify_cache_reads(
    *,
    capability_events: tuple[CapabilityRuntimeCheckEvent, ...],
    cache_reads: tuple[CapabilityRuntimeCacheRead, ...],
    kv_writes: tuple[CapabilityRuntimeKvWrite, ...],
    mutations: tuple[CapabilityRuntimeSourceMutation, ...],
) -> tuple[CapabilityRuntimeReadVerification, ...]:
    verifications: list[CapabilityRuntimeReadVerification] = []
    for read in cache_reads:
        check = _latest_capability_check_before_read(capability_events, read)
        missing = check is None
        denied_violation = False
        protected = False
        capability_action = "missing"
        runtime_action = "missing"
        if check is not None:
            capability_action = check.capability_action
            runtime_action = check.runtime_action
            protected = (
                check.cache_read_allowed
                and check.capability_action == "allow_reuse"
                and check.runtime_action == "reuse"
            )
            denied_violation = not protected
        revoked_read = _read_after_revocation(
            read=read,
            kv_writes=kv_writes,
            mutations=mutations,
        )
        verifications.append(
            CapabilityRuntimeReadVerification(
                scenario=read.scenario,
                event_index=read.event_index,
                request_id=read.request_id,
                kv_block_id=read.kv_block_id,
                event_type=read.event_type,
                check_event_index=check.event_index if check is not None else None,
                capability_action=capability_action,
                runtime_action=runtime_action,
                protected_by_capability=protected and not revoked_read,
                missing_capability_check=missing,
                denied_read_violation=denied_violation,
                read_after_revocation=revoked_read,
                tokens=read.tokens,
                reason=_read_reason(
                    missing=missing,
                    denied_violation=denied_violation,
                    revoked_read=revoked_read,
                ),
            )
        )
    return tuple(verifications)


def _verify_revocations(
    *,
    kv_writes: tuple[CapabilityRuntimeKvWrite, ...],
    mutations: tuple[CapabilityRuntimeSourceMutation, ...],
    revocations: tuple[CapabilityRuntimeRevocationEvidence, ...],
) -> tuple[CapabilityRuntimeRevocationVerification, ...]:
    verifications: list[CapabilityRuntimeRevocationVerification] = []
    for mutation in mutations:
        dependent_writes = [
            write
            for write in kv_writes
            if write.scenario == mutation.scenario
            and mutation.source_id in write.source_ids
            and write.event_index < mutation.event_index
        ]
        for write in dependent_writes:
            revocation = _first_revocation_after_mutation(
                revocations=revocations,
                mutation=mutation,
                kv_block_id=write.kv_block_id,
            )
            missing = revocation is None
            verifications.append(
                CapabilityRuntimeRevocationVerification(
                    scenario=mutation.scenario,
                    mutation_event_index=mutation.event_index,
                    source_id=mutation.source_id,
                    kv_block_id=write.kv_block_id,
                    revocation_event_index=(
                        revocation.event_index if revocation is not None else None
                    ),
                    revocation_observed=revocation is not None,
                    missing_revocation=missing,
                    reason=(
                        "Dependent KV block was revoked after source mutation."
                        if not missing
                        else "Source mutation had no later revocation evidence for this KV block."
                    ),
                )
            )
    return tuple(verifications)


def _latest_capability_check_before_read(
    capability_events: tuple[CapabilityRuntimeCheckEvent, ...],
    read: CapabilityRuntimeCacheRead,
) -> CapabilityRuntimeCheckEvent | None:
    matches = [
        event
        for event in capability_events
        if event.scenario == read.scenario
        and event.request_id == read.request_id
        and event.kv_block_id == read.kv_block_id
        and event.event_index < read.event_index
    ]
    if not matches:
        return None
    return max(matches, key=lambda item: item.event_index)


def _first_revocation_after_mutation(
    *,
    revocations: tuple[CapabilityRuntimeRevocationEvidence, ...],
    mutation: CapabilityRuntimeSourceMutation,
    kv_block_id: str,
) -> CapabilityRuntimeRevocationEvidence | None:
    matches = [
        item
        for item in revocations
        if item.scenario == mutation.scenario
        and item.kv_block_id == kv_block_id
        and item.event_index > mutation.event_index
    ]
    if not matches:
        return None
    return min(matches, key=lambda item: item.event_index)


def _read_after_revocation(
    *,
    read: CapabilityRuntimeCacheRead,
    kv_writes: tuple[CapabilityRuntimeKvWrite, ...],
    mutations: tuple[CapabilityRuntimeSourceMutation, ...],
) -> bool:
    write = _latest_write_before_event(kv_writes=kv_writes, read=read)
    if write is None:
        return False
    latest_mutation = max(
        (
            mutation
            for mutation in mutations
            if mutation.scenario == read.scenario
            and mutation.source_id in write.source_ids
            and write.event_index < mutation.event_index < read.event_index
        ),
        key=lambda item: item.event_index,
        default=None,
    )
    if latest_mutation is None:
        return False
    rewritten_after_mutation = any(
        candidate.scenario == read.scenario
        and candidate.kv_block_id == read.kv_block_id
        and latest_mutation.event_index < candidate.event_index < read.event_index
        for candidate in kv_writes
    )
    return not rewritten_after_mutation


def _latest_write_before_event(
    *,
    kv_writes: tuple[CapabilityRuntimeKvWrite, ...],
    read: CapabilityRuntimeCacheRead,
) -> CapabilityRuntimeKvWrite | None:
    matches = [
        item
        for item in kv_writes
        if item.scenario == read.scenario
        and item.kv_block_id == read.kv_block_id
        and item.event_index < read.event_index
    ]
    if not matches:
        return None
    return max(matches, key=lambda item: item.event_index)


def _capability_runtime_stats(
    *,
    scenario_count: int,
    event_count: int,
    kv_writes: tuple[CapabilityRuntimeKvWrite, ...],
    capability_events: tuple[CapabilityRuntimeCheckEvent, ...],
    cache_reads: tuple[CapabilityRuntimeCacheRead, ...],
    read_verifications: tuple[CapabilityRuntimeReadVerification, ...],
    mutations: tuple[CapabilityRuntimeSourceMutation, ...],
    revocation_verifications: tuple[CapabilityRuntimeRevocationVerification, ...],
) -> CapabilityRuntimeStats:
    valid_writes = sum(1 for item in kv_writes if item.capability_valid)
    invalid_writes = sum(1 for item in kv_writes if not item.capability_valid)
    missing_write_sources = sum(1 for item in kv_writes if not item.source_refs_present)
    invalid_checks = sum(
        1
        for item in capability_events
        if not _valid_capability(item.stored_capability)
        or not _valid_capability(item.expected_capability)
        or (item.capability_action == "allow_reuse" and not item.capability_match)
        or (item.cache_read_allowed and item.runtime_action != "reuse")
        or (item.fail_closed and item.runtime_action not in _DENY_RUNTIME_ACTIONS)
    )
    protected_reads = sum(1 for item in read_verifications if item.protected_by_capability)
    missing_checks = sum(1 for item in read_verifications if item.missing_capability_check)
    denied_violations = sum(1 for item in read_verifications if item.denied_read_violation)
    revoked_reads = sum(1 for item in read_verifications if item.read_after_revocation)
    missing_revocations = sum(1 for item in revocation_verifications if item.missing_revocation)
    unsafe = (
        invalid_writes
        + missing_write_sources
        + invalid_checks
        + missing_checks
        + denied_violations
        + revoked_reads
        + missing_revocations
    )
    denominator = max(1, len(cache_reads) + len(revocation_verifications))
    direct_evidence_percent = round(
        ((protected_reads + _observed_revocations(revocation_verifications)) / denominator)
        * 100.0,
        3,
    )
    return CapabilityRuntimeStats(
        scenario_count=scenario_count,
        event_count=event_count,
        kv_write_count=len(kv_writes),
        valid_kv_write_capability_count=valid_writes,
        invalid_kv_write_capability_count=invalid_writes,
        missing_write_source_ref_count=missing_write_sources,
        capability_check_count=len(capability_events),
        invalid_capability_check_count=invalid_checks,
        cache_read_count=len(cache_reads),
        protected_cache_read_count=protected_reads,
        missing_capability_check_count=missing_checks,
        denied_read_violation_count=denied_violations,
        source_mutation_count=len(mutations),
        revocation_required_count=len(revocation_verifications),
        revocation_observed_count=_observed_revocations(revocation_verifications),
        missing_revocation_count=missing_revocations,
        read_after_revocation_count=revoked_reads,
        unsafe_event_count=unsafe,
        tokens_protected=sum(item.tokens for item in read_verifications if item.protected_by_capability),
        tokens_unprotected=sum(
            item.tokens
            for item in read_verifications
            if item.missing_capability_check or item.read_after_revocation
        ),
        tokens_violating_denial=sum(
            item.tokens for item in read_verifications if item.denied_read_violation
        ),
        direct_evidence_percent=direct_evidence_percent,
    )


def _observed_revocations(
    verifications: tuple[CapabilityRuntimeRevocationVerification, ...],
) -> int:
    return sum(1 for item in verifications if item.revocation_observed)


def _capability_runtime_status(stats: CapabilityRuntimeStats) -> CapabilityRuntimeStatus:
    if stats.unsafe_event_count > 0:
        return "fail"
    if (
        stats.kv_write_count == 0
        or stats.capability_check_count == 0
        or stats.cache_read_count == 0
        or stats.source_mutation_count == 0
        or stats.revocation_required_count == 0
    ):
        return "warn"
    return "pass"


def _capability_runtime_recommendations(
    stats: CapabilityRuntimeStats,
) -> tuple[dict[str, str], ...]:
    recommendations: list[dict[str, str]] = []
    if stats.invalid_kv_write_capability_count > 0 or stats.missing_write_source_ref_count > 0:
        recommendations.append(
            {
                "priority": "high",
                "title": "Fix KV write metadata before trusting cache reads",
                "rationale": (
                    f"{stats.invalid_kv_write_capability_count} KV writes lacked valid "
                    f"capability tags and {stats.missing_write_source_ref_count} lacked "
                    "source references."
                ),
            }
        )
    if stats.missing_capability_check_count > 0 or stats.denied_read_violation_count > 0:
        recommendations.append(
            {
                "priority": "high",
                "title": "Move capability checks before KV materialization",
                "rationale": (
                    f"{stats.missing_capability_check_count} reads had no earlier check "
                    f"and {stats.denied_read_violation_count} denied checks still read cache."
                ),
            }
        )
    if stats.missing_revocation_count > 0 or stats.read_after_revocation_count > 0:
        recommendations.append(
            {
                "priority": "high",
                "title": "Wire the source-to-KV revocation index",
                "rationale": (
                    f"{stats.missing_revocation_count} dependent blocks lacked revocation "
                    f"evidence and {stats.read_after_revocation_count} reads used revoked KV."
                ),
            }
        )
    if not recommendations and stats.direct_evidence_percent < 100.0:
        recommendations.append(
            {
                "priority": "medium",
                "title": "Collect fuller direct runtime evidence",
                "rationale": (
                    "No unsafe event was observed, but the trace did not exercise all "
                    "capability-read and source-mutation proof paths."
                ),
            }
        )
    if not recommendations:
        recommendations.append(
            {
                "priority": "low",
                "title": "Repeat on a live patched serving runtime",
                "rationale": (
                    "The trace satisfies the capability runtime contract; next evidence "
                    "should come from vLLM, SGLang, LMCache, or a hosted compatible endpoint."
                ),
            }
        )
    return tuple(recommendations)


def _read_verification_to_dict(
    item: CapabilityRuntimeReadVerification,
) -> dict[str, Any]:
    return {
        "scenario": item.scenario,
        "event_index": item.event_index,
        "request_id": item.request_id,
        "kv_block_id": item.kv_block_id,
        "event_type": item.event_type,
        "check_event_index": item.check_event_index,
        "capability_action": item.capability_action,
        "runtime_action": item.runtime_action,
        "protected_by_capability": item.protected_by_capability,
        "missing_capability_check": item.missing_capability_check,
        "denied_read_violation": item.denied_read_violation,
        "read_after_revocation": item.read_after_revocation,
        "tokens": item.tokens,
        "reason": item.reason,
    }


def _revocation_verification_to_dict(
    item: CapabilityRuntimeRevocationVerification,
) -> dict[str, Any]:
    return {
        "scenario": item.scenario,
        "mutation_event_index": item.mutation_event_index,
        "source_id": item.source_id,
        "kv_block_id": item.kv_block_id,
        "revocation_event_index": item.revocation_event_index,
        "revocation_observed": item.revocation_observed,
        "missing_revocation": item.missing_revocation,
        "reason": item.reason,
    }


def _capability_event_to_dict(item: CapabilityRuntimeCheckEvent) -> dict[str, Any]:
    return {
        "scenario": item.scenario,
        "event_index": item.event_index,
        "request_id": item.request_id,
        "kv_block_id": item.kv_block_id,
        "capability_action": item.capability_action,
        "runtime_action": item.runtime_action,
        "stored_capability": item.stored_capability,
        "expected_capability": item.expected_capability,
        "capability_match": item.capability_match,
        "cache_read_allowed": item.cache_read_allowed,
        "fail_closed": item.fail_closed,
        "tokens": item.tokens,
    }


def _source_ids_from_event(event: dict[str, Any]) -> tuple[str, ...]:
    refs = _first_value(event, ("source_refs", "stored_source_refs", "expected_source_refs"))
    source_ids: list[str] = []
    if isinstance(refs, list):
        for ref in refs:
            if not isinstance(ref, dict):
                continue
            source_id = _first_string(ref, ("source_id", "file_id", "tool_id", "source"))
            if source_id is not None:
                source_ids.append(_safe_label("source", source_id))
    direct = _first_string(event, ("source_id", "file_id", "tool_id", "source"))
    if direct is not None:
        source_ids.append(_safe_label("source", direct))
    return tuple(sorted(set(source_ids)))


def _safe_capability(value: str | None) -> str:
    if value is None:
        return "kvc-v1-missing-evidence"
    stripped = value.strip()
    if _CAPABILITY_PATTERN.fullmatch(stripped):
        return stripped
    return "kvc-v1-invalid-redacted"


def _valid_capability(value: str) -> bool:
    return _CAPABILITY_PATTERN.fullmatch(value) is not None


def _safe_action(value: str | None, *, default: str) -> str:
    if value is None:
        return default
    action = value.strip().lower()
    if re.fullmatch(r"[a-z_]{1,48}", action):
        return action
    return default


def _safe_event_type(value: str) -> str:
    cleaned = value.strip().lower()
    if re.fullmatch(r"[a-z0-9_.:-]{1,96}", cleaned):
        return cleaned
    return "unknown"


def _read_reason(
    *,
    missing: bool,
    denied_violation: bool,
    revoked_read: bool,
) -> str:
    if missing:
        return "Cache read had no earlier proof-carrying capability check."
    if denied_violation:
        return "Capability check denied reuse, but runtime still read cache."
    if revoked_read:
        return "Cache read used a KV block after its source evidence was mutated."
    return "Cache read had an earlier allowing capability check."


def _assert_capability_runtime_artifacts_safe(
    report: StaleKvCapabilityRuntimeReport,
) -> None:
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in report.outputs.values()
        if path.is_file()
    )
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV capability runtime artifact contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV capability runtime artifact contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV capability runtime artifact leaked raw text field name: {forbidden}"
            )
