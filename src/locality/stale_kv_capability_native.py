from __future__ import annotations

import hashlib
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
    _string_list,
)
from locality.stale_kv_capability_proof import (
    StaleKvCapabilityProofReport,
    run_stale_kv_capability_proof_packet,
    stale_kv_capability_proof_report_to_dict,
)
from locality.stale_kv_namespace import _escape_table

STALE_KV_CAPABILITY_NATIVE_SCHEMA = "locality-stale-kv-capability-native-bridge-v1"

CapabilityNativeStatus = Literal["pass", "warn", "fail"]

_CAPABILITY_PATTERN = re.compile(r"^kvc-v1-[0-9a-f]{24}$")
_SAFE_ENUM_PATTERN = re.compile(r"^[A-Za-z0-9_.:-]{1,96}$")

_STORE_EVENT_TYPES = {
    "cache_store",
    "cache_write",
    "kv_store",
    "kv_write",
    "kv_block",
    "prefix_cache_store",
    "lmcache_store",
    "stored",
    "store",
}
_HIT_EVENT_TYPES = {
    "cache_hit",
    "kv_hit",
    "prefix_cache_hit",
    "lmcache_hit",
    "hit",
    "cache_load",
    "kv_load",
    "load",
    "materialized",
}
_EVICT_EVENT_TYPES = {
    "cache_evict",
    "cache_remove",
    "kv_evict",
    "kv_remove",
    "prefix_cache_evict",
    "lmcache_evict",
    "evict",
    "removed",
}
_SOURCE_MUTATION_EVENT_TYPES = {
    "source_mutation",
    "source_update",
    "file_edit",
    "tool_rerun",
}
_ANSWER_EVENT_TYPES = {"answer", "llm_answer", "response", "llm_response"}
_CAPABILITY_EVENT_TYPES = {
    "capability_check",
    "kv_capability_check",
    "stale_kv_capability_event",
}


@dataclass(frozen=True)
class CapabilityNativeStats:
    native_event_count: int
    capability_event_count: int
    normalized_event_count: int
    native_kv_write_count: int
    native_cache_read_count: int
    native_evict_count: int
    source_mutation_count: int
    capability_check_count: int
    invalid_capability_count: int
    normalized_trace_path: Path


@dataclass(frozen=True)
class StaleKvCapabilityNativeReport:
    generated_at_utc: str
    status: CapabilityNativeStatus
    native_events_path: Path
    capability_events_path: Path
    contract_path: Path
    stats: CapabilityNativeStats
    proof_report: StaleKvCapabilityProofReport
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


@dataclass(frozen=True)
class _RawEvent:
    row: dict[str, Any]
    source: Literal["native", "capability"]
    source_index: int
    order_index: int


class _IdMapper:
    def __init__(self) -> None:
        self._requests: dict[str, str] = {}
        self._blocks: dict[str, str] = {}
        self._sources: dict[str, str] = {}
        self._versions: dict[str, str] = {}

    def request(self, value: str | None) -> str:
        return self._map(self._requests, "request", value)

    def block(self, value: str | None) -> str:
        return self._map(self._blocks, "kv", value)

    def source(self, value: str | None) -> str:
        return self._map(self._sources, "source", value)

    def version(self, value: str | None) -> str:
        return self._map(self._versions, "version", value)

    @staticmethod
    def _map(mapping: dict[str, str], prefix: str, value: str | None) -> str:
        raw = value.strip() if isinstance(value, str) else ""
        if not raw:
            return f"{prefix}-unknown"
        existing = mapping.get(raw)
        if existing is not None:
            return existing
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
        safe = f"{prefix}-{digest}"
        mapping[raw] = safe
        return safe


def run_stale_kv_capability_native_bridge(
    *,
    native_events_path: Path,
    capability_events_path: Path,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvCapabilityNativeReport:
    """Normalize native runtime and capability hook logs into a capability proof trace."""

    report = profile_stale_kv_capability_native_bridge(
        native_events_path=native_events_path,
        capability_events_path=capability_events_path,
        contract_path=contract_path,
        out_dir=out_dir,
    )
    write_stale_kv_capability_native_report(report)
    _assert_capability_native_artifacts_safe(report)
    return report


def profile_stale_kv_capability_native_bridge(
    *,
    native_events_path: Path,
    capability_events_path: Path,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvCapabilityNativeReport:
    native_rows = _load_rows(native_events_path)
    capability_rows = _load_rows(capability_events_path)
    if not native_rows:
        raise ValueError("stale KV capability native bridge did not find native runtime events")
    if not capability_rows:
        raise ValueError("stale KV capability native bridge did not find capability hook events")

    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "stale_kv_capability_native_trace.jsonl"
    normalized_events = _normalize_rows(native_rows=native_rows, capability_rows=capability_rows)
    if not normalized_events:
        raise ValueError("stale KV capability native bridge produced no normalized events")
    trace_path.write_text(
        "\n".join(json.dumps(event, sort_keys=True) for event in normalized_events) + "\n",
        encoding="utf-8",
    )
    proof_report = run_stale_kv_capability_proof_packet(
        trace_path=trace_path,
        contract_path=contract_path,
        out_dir=out_dir / "proof",
    )
    stats = _stats(
        native_rows=native_rows,
        capability_rows=capability_rows,
        normalized_events=normalized_events,
        trace_path=trace_path,
    )
    generated_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    return StaleKvCapabilityNativeReport(
        generated_at_utc=generated_at,
        status=_bridge_status(stats=stats, proof_report=proof_report),
        native_events_path=native_events_path,
        capability_events_path=capability_events_path,
        contract_path=contract_path,
        stats=stats,
        proof_report=proof_report,
        recommendations=_recommendations(stats=stats, proof_report=proof_report),
        evidence={
            "bridge_boundary": (
                "This command normalizes runtime-native cache logs and Locality "
                "capability-hook logs into the proof-carrying KV trace contract. It "
                "does not synthesize missing capability tags or mutate a runtime."
            ),
            "ordering_boundary": (
                "When timestamp-like fields are present, events are sorted by that "
                "time. Otherwise file order is used, so direct runtime claims should "
                "prefer logs with monotonic timestamps."
            ),
            "claim_boundary": (
                "A passing bridge proves only that the supplied logs can support the "
                "nested capability proof packet. It is not a claim about unseen runtime "
                "paths or future deployments."
            ),
            "privacy_boundary": (
                "Normalized traces contain hashed request/KV/source labels, safe enum "
                "fields, token counts, and capability tags only. Raw prompts, tool "
                "output, source text, local paths, and secrets are not written."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_capability_native_report.json",
            "markdown": out_dir / "stale_kv_capability_native_report.md",
            "normalized_trace_jsonl": trace_path,
            "proof_json": proof_report.outputs["json"],
            "proof_claim_json": proof_report.outputs["claim_json"],
            "proof_manifest_json": proof_report.outputs["manifest_json"],
        },
    )


def write_stale_kv_capability_native_report(
    report: StaleKvCapabilityNativeReport,
) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_capability_native_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_capability_native_markdown(report),
        encoding="utf-8",
    )


def stale_kv_capability_native_report_to_dict(
    report: StaleKvCapabilityNativeReport,
) -> dict[str, Any]:
    proof_payload = stale_kv_capability_proof_report_to_dict(report.proof_report)
    stats = report.stats
    return {
        "schema": STALE_KV_CAPABILITY_NATIVE_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "source": {
            "native_events": _shareable_path_label(report.native_events_path),
            "capability_events": _shareable_path_label(report.capability_events_path),
            "contract": _shareable_path_label(report.contract_path),
        },
        "summary": {
            "native_event_count": stats.native_event_count,
            "capability_event_count": stats.capability_event_count,
            "normalized_event_count": stats.normalized_event_count,
            "native_kv_write_count": stats.native_kv_write_count,
            "native_cache_read_count": stats.native_cache_read_count,
            "native_evict_count": stats.native_evict_count,
            "source_mutation_count": stats.source_mutation_count,
            "capability_check_count": stats.capability_check_count,
            "invalid_capability_count": stats.invalid_capability_count,
            "proof_status": report.proof_report.status,
            "proof_runtime_safety_claim": report.proof_report.claim["claim"][
                "runtime_safety_claim"
            ],
        },
        "component_reports": {
            "proof_status": proof_payload["status"],
            "proof_claim": proof_payload["claim"],
        },
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_capability_native_markdown(
    report: StaleKvCapabilityNativeReport,
) -> str:
    stats = report.stats
    lines = [
        "# Locality Stale KV Capability Native Bridge",
        "",
        f"Status: `{report.status}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Native events | {stats.native_event_count} |",
        f"| Capability events | {stats.capability_event_count} |",
        f"| Normalized events | {stats.normalized_event_count} |",
        f"| Native KV writes | {stats.native_kv_write_count} |",
        f"| Native cache reads | {stats.native_cache_read_count} |",
        f"| Native evicts | {stats.native_evict_count} |",
        f"| Source mutations | {stats.source_mutation_count} |",
        f"| Capability checks | {stats.capability_check_count} |",
        f"| Invalid capabilities | {stats.invalid_capability_count} |",
        f"| Nested proof status | `{report.proof_report.status}` |",
        "",
        "## Generated Artifacts",
        "",
        "| Artifact | Purpose |",
        "|---|---|",
        "| `stale_kv_capability_native_trace.jsonl` | Sanitized proof trace from native and capability logs. |",
        "| `proof/` | Nested capability proof packet over the normalized trace. |",
        "| `stale_kv_capability_native_report.json` | Bridge summary and proof status. |",
        "",
        "## Recommendations",
        "",
        "| Priority | Title | Rationale |",
        "|---|---|---|",
    ]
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
            str(report.evidence["bridge_boundary"]),
            "",
            str(report.evidence["ordering_boundary"]),
            "",
            str(report.evidence["claim_boundary"]),
            "",
            str(report.evidence["privacy_boundary"]),
            "",
        ]
    )
    return "\n".join(lines)


def _normalize_rows(
    *,
    native_rows: tuple[dict[str, Any], ...],
    capability_rows: tuple[dict[str, Any], ...],
) -> list[dict[str, Any]]:
    mapper = _IdMapper()
    raw_events = [
        *(
            _RawEvent(row=row, source="native", source_index=0, order_index=index)
            for index, row in enumerate(native_rows)
        ),
        *(
            _RawEvent(row=row, source="capability", source_index=1, order_index=index)
            for index, row in enumerate(capability_rows)
        ),
    ]
    normalized: list[dict[str, Any]] = []
    for raw in sorted(raw_events, key=_raw_sort_key):
        row_events = (
            _normalize_capability_event(raw.row, mapper=mapper)
            if raw.source == "capability"
            else _normalize_native_event(raw.row, mapper=mapper)
        )
        normalized.extend(row_events)
    return normalized


def _normalize_native_event(event: dict[str, Any], *, mapper: _IdMapper) -> tuple[dict[str, Any], ...]:
    event_type = _safe_event_type(_event_type(event))
    if event_type in _STORE_EVENT_TYPES:
        normalized = _native_store_event(event, mapper=mapper)
        return (normalized,) if normalized is not None else ()
    if event_type in _HIT_EVENT_TYPES:
        normalized = _native_hit_event(event, mapper=mapper, event_type=event_type)
        return (normalized,) if normalized is not None else ()
    if event_type in _EVICT_EVENT_TYPES:
        normalized = _native_evict_event(event, mapper=mapper)
        return (normalized,) if normalized is not None else ()
    if event_type in _SOURCE_MUTATION_EVENT_TYPES:
        normalized = _source_mutation_event(event, mapper=mapper, event_type=event_type)
        return (normalized,) if normalized is not None else ()
    if event_type in _ANSWER_EVENT_TYPES:
        normalized = _runtime_outcome_event(event, mapper=mapper, event_type=event_type)
        return (normalized,) if normalized is not None else ()
    return ()


def _native_store_event(event: dict[str, Any], *, mapper: _IdMapper) -> dict[str, Any] | None:
    block_id = _first_string(event, ("kv_block_id", "block_id", "cache_key", "prefix_hash", "kv_cache_key"))
    if block_id is None:
        return None
    result: dict[str, Any] = {
        "event_type": "kv_write",
        "kv_block_id": mapper.block(block_id),
        "tokens": _tokens(event),
        "stored_capability": _safe_capability(
            _first_string(event, ("stored_capability", "kv_capability", "capability"))
        ),
        "source_refs": _source_refs(event, mapper=mapper),
        "evidence_basis": "direct_runtime_cache_store_event",
    }
    runtime = _safe_enum(_first_string(event, ("runtime", "engine", "backend", "server")))
    if runtime is not None:
        result["runtime"] = runtime
    return result


def _native_hit_event(
    event: dict[str, Any],
    *,
    mapper: _IdMapper,
    event_type: str,
) -> dict[str, Any] | None:
    request_id = _first_string(event, ("request_id", "step_id", "span_id", "sequence_id"))
    block_id = _first_string(event, ("kv_block_id", "block_id", "cache_key", "prefix_hash", "kv_cache_key"))
    if request_id is None or block_id is None:
        return None
    return {
        "event_type": "kv_hit",
        "request_id": mapper.request(request_id),
        "kv_block_id": mapper.block(block_id),
        "matched_tokens": _tokens(event),
        "native_event_type": event_type,
        "evidence_basis": "direct_runtime_cache_hit_event",
    }


def _native_evict_event(event: dict[str, Any], *, mapper: _IdMapper) -> dict[str, Any] | None:
    block_id = _first_string(event, ("kv_block_id", "block_id", "cache_key", "prefix_hash", "kv_cache_key"))
    if block_id is None:
        return None
    result: dict[str, Any] = {
        "event_type": "kv_evict",
        "kv_block_id": mapper.block(block_id),
        "runtime_outcome": "invalidated",
        "evidence_basis": "direct_runtime_cache_evict_event",
    }
    source_id = _first_string(event, ("source_id", "doc_id", "tool_result_id", "memory_id"))
    if source_id is not None:
        result["source_id"] = mapper.source(source_id)
    return result


def _source_mutation_event(
    event: dict[str, Any],
    *,
    mapper: _IdMapper,
    event_type: str,
) -> dict[str, Any] | None:
    source_id = _first_string(event, ("source_id", "doc_id", "tool_result_id", "memory_id", "file_id"))
    if source_id is None:
        return None
    return {
        "event_type": "source_mutation",
        "source_id": mapper.source(source_id),
        "source_kind": _safe_enum(_first_string(event, ("source_kind", "source_type", "kind"))) or "unknown",
        "version": mapper.version(_first_string(event, ("version", "source_version", "new_version"))),
        "native_event_type": event_type,
        "evidence_basis": "direct_source_mutation_event",
    }


def _runtime_outcome_event(
    event: dict[str, Any],
    *,
    mapper: _IdMapper,
    event_type: str,
) -> dict[str, Any] | None:
    request_id = _first_string(event, ("request_id", "step_id", "span_id", "sequence_id"))
    if request_id is None:
        return None
    result: dict[str, Any] = {
        "event_type": "llm_answer",
        "request_id": mapper.request(request_id),
        "runtime_outcome": _safe_enum(_first_string(event, ("runtime_outcome", "outcome"))) or "unknown",
        "native_event_type": event_type,
        "evidence_basis": "direct_runtime_outcome_event",
    }
    block_id = _first_string(event, ("kv_block_id", "block_id", "cache_key", "prefix_hash", "kv_cache_key"))
    if block_id is not None:
        result["kv_block_id"] = mapper.block(block_id)
    recompute_tokens = _safe_int(_first_value(event, ("recompute_tokens", "tokens", "prompt_tokens")))
    if recompute_tokens > 0:
        result["recompute_tokens"] = recompute_tokens
    used_blocks = _string_list(_first_value(event, ("used_kv_blocks", "cache_hits", "kv_blocks")))
    if used_blocks:
        result["used_kv_blocks"] = [mapper.block(block_id) for block_id in used_blocks]
    return result


def _normalize_capability_event(
    event: dict[str, Any],
    *,
    mapper: _IdMapper,
) -> tuple[dict[str, Any], ...]:
    event_type = _safe_event_type(_event_type(event))
    schema = _first_string(event, ("schema",))
    if event_type not in _CAPABILITY_EVENT_TYPES and schema != "locality-stale-kv-capability-event-v1":
        return ()
    request_id = _first_string(event, ("request_id", "step_id", "span_id", "sequence_id"))
    block_id = _first_string(event, ("kv_block_id", "block_id", "cache_key", "prefix_hash", "kv_cache_key"))
    if request_id is None or block_id is None:
        return ()
    capability_action = _safe_action(
        _first_string(event, ("capability_action", "oracle_action", "action")),
        default="deny_missing_namespace",
    )
    runtime_action = _safe_action(
        _first_string(event, ("runtime_action", "hook_action", "adapter_action")),
        default="reuse" if capability_action == "allow_reuse" else "recompute",
    )
    cache_read_allowed = _optional_bool(_first_value(event, ("cache_read_allowed", "cache_read")))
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
    return (
        {
            "event_type": "capability_check",
            "schema": "locality-stale-kv-capability-event-v1",
            "request_id": mapper.request(request_id),
            "kv_block_id": mapper.block(block_id),
            "tokens": _tokens(event),
            "capability_action": capability_action,
            "runtime_action": runtime_action,
            "stored_capability": stored_capability,
            "expected_capability": expected_capability,
            "capability_match": capability_match,
            "cache_read_allowed": cache_read_allowed,
            "fail_closed": fail_closed,
            "missing_fields": _safe_string_list(_first_value(event, ("missing_fields",))),
            "mismatch_fields": _safe_string_list(_first_value(event, ("mismatch_fields",))),
            "evidence_basis": "direct_capability_hook_event",
        },
    )


def _source_refs(event: dict[str, Any], *, mapper: _IdMapper) -> list[dict[str, str]]:
    refs = _first_value(event, ("source_refs", "stored_source_refs", "depends_on", "provenance"))
    result: list[dict[str, str]] = []
    if isinstance(refs, list):
        for ref in refs:
            if not isinstance(ref, dict):
                continue
            source_id = _first_string(ref, ("source_id", "doc_id", "tool_result_id", "memory_id", "file_id"))
            if source_id is None:
                continue
            result.append(
                {
                    "source_id": mapper.source(source_id),
                    "source_kind": _safe_enum(_first_string(ref, ("source_kind", "source_type", "kind")))
                    or "unknown",
                    "version": mapper.version(_first_string(ref, ("version", "source_version"))),
                }
            )
    source_id = _first_string(event, ("source_id", "doc_id", "tool_result_id", "memory_id", "file_id"))
    version = _first_string(event, ("version", "source_version", "doc_version"))
    if source_id is not None and version is not None:
        result.append(
            {
                "source_id": mapper.source(source_id),
                "source_kind": _safe_enum(_first_string(event, ("source_kind", "source_type", "kind")))
                or "unknown",
                "version": mapper.version(version),
            }
        )
    deduped: dict[tuple[str, str, str], dict[str, str]] = {}
    for item in result:
        deduped[(item["source_id"], item["source_kind"], item["version"])] = item
    return list(deduped.values())


def _stats(
    *,
    native_rows: tuple[dict[str, Any], ...],
    capability_rows: tuple[dict[str, Any], ...],
    normalized_events: list[dict[str, Any]],
    trace_path: Path,
) -> CapabilityNativeStats:
    native_types = [_safe_event_type(_event_type(row)) for row in native_rows]
    capability_checks = [
        event for event in normalized_events if event.get("event_type") == "capability_check"
    ]
    invalid_capabilities = sum(
        1
        for event in capability_checks
        if not _valid_capability(str(event.get("stored_capability", "")))
        or not _valid_capability(str(event.get("expected_capability", "")))
    )
    invalid_capabilities += sum(
        1
        for event in normalized_events
        if event.get("event_type") == "kv_write"
        and not _valid_capability(str(event.get("stored_capability", "")))
    )
    return CapabilityNativeStats(
        native_event_count=len(native_rows),
        capability_event_count=len(capability_rows),
        normalized_event_count=len(normalized_events),
        native_kv_write_count=sum(1 for event_type in native_types if event_type in _STORE_EVENT_TYPES),
        native_cache_read_count=sum(1 for event_type in native_types if event_type in _HIT_EVENT_TYPES),
        native_evict_count=sum(1 for event_type in native_types if event_type in _EVICT_EVENT_TYPES),
        source_mutation_count=sum(
            1 for event in normalized_events if event.get("event_type") == "source_mutation"
        ),
        capability_check_count=len(capability_checks),
        invalid_capability_count=invalid_capabilities,
        normalized_trace_path=trace_path,
    )


def _bridge_status(
    *,
    stats: CapabilityNativeStats,
    proof_report: StaleKvCapabilityProofReport,
) -> CapabilityNativeStatus:
    if proof_report.status == "fail" or stats.invalid_capability_count > 0:
        return "fail"
    if (
        proof_report.status == "warn"
        or stats.native_kv_write_count == 0
        or stats.native_cache_read_count == 0
        or stats.capability_check_count == 0
    ):
        return "warn"
    return "pass"


def _recommendations(
    *,
    stats: CapabilityNativeStats,
    proof_report: StaleKvCapabilityProofReport,
) -> tuple[dict[str, str], ...]:
    if proof_report.status == "fail":
        return (
            {
                "priority": "high",
                "title": "Fix native capability evidence before claiming runtime proof",
                "rationale": (
                    "The normalized native/capability trace failed the nested proof packet. "
                    "Inspect missing checks, denied reads, missing revocations, and invalid tags."
                ),
            },
        )
    if stats.invalid_capability_count > 0:
        return (
            {
                "priority": "high",
                "title": "Stop emitting malformed capability tags",
                "rationale": f"{stats.invalid_capability_count} normalized events had invalid capability tags.",
            },
        )
    if proof_report.status == "warn":
        return (
            {
                "priority": "medium",
                "title": "Collect a fuller native capability trace",
                "rationale": (
                    "The bridge normalized the logs, but the nested proof did not see enough "
                    "direct cache, hook, or revocation evidence for a full claim."
                ),
            },
        )
    return (
        {
            "priority": "medium",
            "title": "Use this normalized trace as live capability evidence",
            "rationale": (
                "The native runtime cache events and capability hook events normalized into "
                "a passing proof-carrying KV claim packet."
            ),
        },
    )


def _load_rows(path: Path) -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    for item in _discover_json_inputs(path):
        rows.extend(_read_json_events(item))
    return tuple(rows)


def _discover_json_inputs(path: Path) -> tuple[Path, ...]:
    if path.is_file():
        return (path,) if path.suffix.lower() in {".json", ".jsonl"} else ()
    if path.is_dir():
        return tuple(
            sorted(
                item
                for item in path.rglob("*")
                if item.is_file() and item.suffix.lower() in {".json", ".jsonl"}
            )
        )
    raise ValueError(f"capability native bridge path does not exist: {path}")


def _raw_sort_key(event: _RawEvent) -> tuple[float, int, int]:
    timestamp = _timestamp(event.row)
    if timestamp is not None:
        return (timestamp, event.source_index, event.order_index)
    return (float(event.source_index * 1_000_000 + event.order_index), event.source_index, event.order_index)


def _timestamp(event: dict[str, Any]) -> float | None:
    for key in ("timestamp_ms", "ts_ms", "time_ms", "timestamp", "ts"):
        value = _first_value(event, (key,))
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value.strip())
            except ValueError:
                continue
    return None


def _tokens(event: dict[str, Any]) -> int:
    return _safe_int(
        _first_value(
            event,
            ("tokens", "kv_tokens", "cacheable_prefix_tokens", "prompt_tokens", "matched_tokens"),
        )
    )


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
    stripped = value.strip().lower()
    if re.fullmatch(r"[a-z_]{1,48}", stripped):
        return stripped
    return default


def _safe_enum(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if _SAFE_ENUM_PATTERN.fullmatch(stripped):
        return stripped
    return None


def _safe_event_type(value: str) -> str:
    cleaned = value.strip().lower()
    if re.fullmatch(r"[a-z0-9_.:-]{1,96}", cleaned):
        return cleaned
    return "unknown"


def _safe_string_list(value: Any) -> list[str]:
    return [
        item
        for item in (_safe_enum(raw) for raw in _string_list(value))
        if item is not None
    ]


def _assert_capability_native_artifacts_safe(
    report: StaleKvCapabilityNativeReport,
) -> None:
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in _artifact_paths(report)
        if path.is_file()
    )
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV capability native bridge artifact contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV capability native bridge artifact contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV capability native bridge artifact leaked raw text field name: {forbidden}"
            )


def _artifact_paths(report: StaleKvCapabilityNativeReport) -> tuple[Path, ...]:
    return (
        *report.outputs.values(),
        *report.proof_report.outputs.values(),
        *report.proof_report.capability_runtime_report.outputs.values(),
        *report.proof_report.runtime_proof_report.outputs.values(),
    )
