from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, Literal

from locality.policy_replay import _shareable_path_label
from locality.stale_kv_bench import (
    RAW_PATH_PATTERN,
    SECRET_PATTERN,
    TEXT_PAYLOAD_KEYS,
    SourceRef,
    _first_string,
    _first_value,
    _read_json_events,
    _safe_int,
    _source_refs_from_value,
    discover_stale_kv_scenarios,
)
from locality.stale_kv_workflow import (
    StaleKvWorkflowReport,
    run_stale_kv_workflow,
    stale_kv_workflow_report_to_dict,
)

STALE_KV_NATIVE_MERGE_SCHEMA = "locality-stale-kv-native-merge-v1"

NativeMergeStatus = Literal["pass", "warn", "fail"]
NativeCacheEventKind = Literal["store", "hit", "miss", "evict", "unknown"]

STORE_EVENT_TYPES = {
    "cache_store",
    "cache_write",
    "kv_store",
    "kv_write",
    "kv_block",
    "stored",
    "store",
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
MISS_EVENT_TYPES = {"cache_miss", "kv_miss", "miss"}
EVICT_EVENT_TYPES = {
    "cache_evict",
    "cache_remove",
    "kv_evict",
    "kv_remove",
    "evict",
    "removed",
}
ANSWER_EVENT_TYPES = {"answer", "llm_answer", "response", "llm_response"}
KV_WRITE_EVENT_TYPES = {"kv_write", "cache_write", "kv_block"}
SOURCE_EVENT_TYPES = {"source", "source_update", "source_version", "source_mutation"}
SAFE_ENUM_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{1,96}$")


@dataclass(frozen=True)
class NativeCacheEvent:
    kind: NativeCacheEventKind
    event_type: str
    request_id: str | None
    block_id: str | None
    source_refs: tuple[SourceRef, ...]
    tokens: int
    runtime: str | None
    timing_ms: dict[str, float]


@dataclass(frozen=True)
class NativeMergeStats:
    scenario_count: int
    scenario_event_count: int
    merged_event_count: int
    native_event_count: int
    native_store_count: int
    native_hit_count: int
    native_miss_count: int
    native_evict_count: int
    native_unknown_count: int
    normalized_kv_write_count: int
    upgraded_answer_count: int
    direct_cache_hit_count: int
    direct_cache_miss_count: int
    merged_scenario_paths: tuple[Path, ...]


@dataclass(frozen=True)
class StaleKvNativeMergeReport:
    generated_at_utc: str
    status: NativeMergeStatus
    scenarios_path: Path
    native_events_path: Path
    contract_path: Path
    workflow_report: StaleKvWorkflowReport
    stats: NativeMergeStats
    findings: tuple[dict[str, str], ...]
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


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


def run_stale_kv_native_merge(
    *,
    scenarios_path: Path,
    native_events_path: Path,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvNativeMergeReport:
    """Merge native cache events into sanitized stale-KV scenarios and run the workflow."""

    report = profile_stale_kv_native_merge(
        scenarios_path=scenarios_path,
        native_events_path=native_events_path,
        contract_path=contract_path,
        out_dir=out_dir,
    )
    write_stale_kv_native_merge_report(report)
    _assert_native_merge_artifacts_safe(report)
    return report


def profile_stale_kv_native_merge(
    *,
    scenarios_path: Path,
    native_events_path: Path,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvNativeMergeReport:
    scenario_paths = discover_stale_kv_scenarios(scenarios_path)
    if not scenario_paths:
        raise ValueError("stale KV native merge did not find scenario JSON/JSONL files")
    native_paths = _discover_json_inputs(native_events_path)
    if not native_paths:
        raise ValueError("stale KV native merge did not find native cache event JSON/JSONL files")
    native_events = _load_native_cache_events(native_paths)
    if not native_events:
        raise ValueError("stale KV native merge did not find native cache events")

    out_dir.mkdir(parents=True, exist_ok=True)
    merged_root = out_dir / "scenarios" / _merge_run_label(scenario_paths, native_paths)
    merged_paths: list[Path] = []
    scenario_event_count = 0
    merged_event_count = 0
    normalized_kv_write_count = 0
    upgraded_answer_count = 0
    direct_cache_hit_count = 0
    direct_cache_miss_count = 0

    for index, scenario_path in enumerate(scenario_paths, start=1):
        scenario_events = _read_json_events(scenario_path)
        scenario_event_count += len(scenario_events)
        merged_events, merge_stats = _merge_scenario_with_native_events(
            scenario_events=scenario_events,
            native_events=native_events,
        )
        normalized_kv_write_count += merge_stats["normalized_kv_write_count"]
        upgraded_answer_count += merge_stats["upgraded_answer_count"]
        direct_cache_hit_count += merge_stats["direct_cache_hit_count"]
        direct_cache_miss_count += merge_stats["direct_cache_miss_count"]
        merged_event_count += len(merged_events)

        scenario_out_dir = merged_root / _scenario_output_name(index, scenario_path)
        scenario_out_dir.mkdir(parents=True, exist_ok=True)
        merged_path = scenario_out_dir / "scenario.jsonl"
        merged_path.write_text(
            "\n".join(json.dumps(event, sort_keys=True) for event in merged_events) + "\n",
            encoding="utf-8",
        )
        merged_paths.append(merged_path)

    workflow = run_stale_kv_workflow(
        scenarios_path=merged_root,
        contract_path=contract_path,
        out_dir=out_dir / "workflow",
    )
    native_stats = NativeMergeStats(
        scenario_count=len(scenario_paths),
        scenario_event_count=scenario_event_count,
        merged_event_count=merged_event_count,
        native_event_count=len(native_events),
        native_store_count=sum(1 for event in native_events if event.kind == "store"),
        native_hit_count=sum(1 for event in native_events if event.kind == "hit"),
        native_miss_count=sum(1 for event in native_events if event.kind == "miss"),
        native_evict_count=sum(1 for event in native_events if event.kind == "evict"),
        native_unknown_count=sum(1 for event in native_events if event.kind == "unknown"),
        normalized_kv_write_count=normalized_kv_write_count,
        upgraded_answer_count=upgraded_answer_count,
        direct_cache_hit_count=direct_cache_hit_count,
        direct_cache_miss_count=direct_cache_miss_count,
        merged_scenario_paths=tuple(merged_paths),
    )
    return StaleKvNativeMergeReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=_native_merge_status(stats=native_stats, workflow=workflow),
        scenarios_path=scenarios_path,
        native_events_path=native_events_path,
        contract_path=contract_path,
        workflow_report=workflow,
        stats=native_stats,
        findings=_native_merge_findings(native_stats),
        recommendations=_native_merge_recommendations(stats=native_stats, workflow=workflow),
        evidence={
            "direct_cache_event_boundary": (
                "Native cache events upgrade black-box or inferred cache-hit evidence into "
                "runtime-observed evidence only as far as the adapter emits correct block, "
                "request, source-version, and token metadata. This does not prove tensor "
                "contents without a runtime-side verifier."
            ),
            "privacy_boundary": (
                "Merged scenarios hash request ids, KV block ids, source ids, and versions; "
                "prompt, completion, source, tool-output, path, and secret-looking payload "
                "fields are not copied into artifacts."
            ),
            "workflow_status": workflow.status,
            "workflow_decision": workflow.decision["action"],
        },
        outputs={
            "json": out_dir / "stale_kv_native_merge_report.json",
            "markdown": out_dir / "stale_kv_native_merge_report.md",
            "merged_scenarios": merged_root,
            "workflow_json": workflow.outputs["json"],
            "workflow_markdown": workflow.outputs["markdown"],
        },
    )


def write_stale_kv_native_merge_report(report: StaleKvNativeMergeReport) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_native_merge_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_native_merge_markdown(report),
        encoding="utf-8",
    )


def stale_kv_native_merge_report_to_dict(report: StaleKvNativeMergeReport) -> dict[str, Any]:
    return {
        "schema": STALE_KV_NATIVE_MERGE_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "source": {
            "scenarios": _shareable_path_label(report.scenarios_path),
            "native_events": _shareable_path_label(report.native_events_path),
            "contract": _shareable_path_label(report.contract_path),
        },
        "summary": {
            "scenario_count": report.stats.scenario_count,
            "scenario_event_count": report.stats.scenario_event_count,
            "merged_event_count": report.stats.merged_event_count,
            "native_event_count": report.stats.native_event_count,
            "native_store_count": report.stats.native_store_count,
            "native_hit_count": report.stats.native_hit_count,
            "native_miss_count": report.stats.native_miss_count,
            "native_evict_count": report.stats.native_evict_count,
            "native_unknown_count": report.stats.native_unknown_count,
            "normalized_kv_write_count": report.stats.normalized_kv_write_count,
            "upgraded_answer_count": report.stats.upgraded_answer_count,
            "direct_cache_hit_count": report.stats.direct_cache_hit_count,
            "direct_cache_miss_count": report.stats.direct_cache_miss_count,
        },
        "findings": list(report.findings),
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "workflow": {
            "status": report.workflow_report.status,
            "decision": report.workflow_report.decision,
            "suite_metrics": stale_kv_workflow_report_to_dict(report.workflow_report).get(
                "suite_metrics",
                {},
            ),
        },
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
        "merged_scenarios": [
            _shareable_path_label(path, placeholder="<redacted-merged-scenario>")
            for path in report.stats.merged_scenario_paths
        ],
    }


def render_stale_kv_native_merge_markdown(report: StaleKvNativeMergeReport) -> str:
    payload = stale_kv_native_merge_report_to_dict(report)
    summary = payload["summary"]
    lines = [
        "# Locality Stale KV Native Cache Merge",
        "",
        f"Status: `{report.status}`",
        f"Workflow decision: `{report.workflow_report.decision['action']}`",
        "",
        "## Native Evidence",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for key in (
        "native_event_count",
        "native_store_count",
        "native_hit_count",
        "native_miss_count",
        "native_evict_count",
        "native_unknown_count",
        "normalized_kv_write_count",
        "upgraded_answer_count",
        "direct_cache_hit_count",
        "direct_cache_miss_count",
    ):
        lines.append(f"| `{key}` | {summary[key]} |")
    lines.extend(
        [
            "",
            "## Findings",
            "",
            "| Type | Evidence |",
            "|---|---|",
        ]
    )
    for finding in report.findings:
        lines.append(
            "| {type} | {evidence} |".format(
                type=_escape_table(finding["type"]),
                evidence=_escape_table(finding["evidence"]),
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
            str(report.evidence["direct_cache_event_boundary"]),
            "",
            str(report.evidence["privacy_boundary"]),
            "",
        ]
    )
    return "\n".join(lines)


def _discover_json_inputs(path: Path) -> tuple[Path, ...]:
    if path.is_file():
        return (path,)
    if path.is_dir():
        return tuple(
            sorted(
                candidate
                for candidate in path.rglob("*")
                if candidate.is_file() and candidate.suffix.lower() in {".json", ".jsonl"}
            )
        )
    raise ValueError(f"native cache event path does not exist: {path}")


def _load_native_cache_events(paths: Iterable[Path]) -> tuple[NativeCacheEvent, ...]:
    events: list[NativeCacheEvent] = []
    for path in paths:
        for row in _read_json_events(path):
            events.append(_normalize_native_cache_event(row))
    return tuple(events)


def _normalize_native_cache_event(event: dict[str, Any]) -> NativeCacheEvent:
    event_type = _event_type(event)
    return NativeCacheEvent(
        kind=_native_event_kind(event_type),
        event_type=event_type,
        request_id=_first_string(event, ("request_id", "step_id", "span_id", "sequence_id")),
        block_id=_first_string(
            event,
            (
                "kv_block_id",
                "block_id",
                "cache_key",
                "prefix_hash",
                "kv_cache_key",
                "chunk_id",
            ),
        ),
        source_refs=tuple(_source_refs_from_native_event(event)),
        tokens=_safe_int(
            _first_value(
                event,
                (
                    "tokens",
                    "kv_tokens",
                    "cacheable_prefix_tokens",
                    "prompt_tokens",
                    "matched_tokens",
                ),
            )
        ),
        runtime=_safe_enumish(_first_string(event, ("runtime", "engine", "backend", "server"))),
        timing_ms=_timing_from_event(event),
    )


def _native_event_kind(event_type: str) -> NativeCacheEventKind:
    if event_type in STORE_EVENT_TYPES:
        return "store"
    if event_type in HIT_EVENT_TYPES:
        return "hit"
    if event_type in MISS_EVENT_TYPES:
        return "miss"
    if event_type in EVICT_EVENT_TYPES:
        return "evict"
    return "unknown"


def _source_refs_from_native_event(event: dict[str, Any]) -> list[SourceRef]:
    refs = _source_refs_from_value(_first_value(event, ("source_refs", "depends_on", "provenance")))
    if refs:
        return refs
    source_id = _first_string(event, ("source_id", "doc_id", "tool_result_id", "memory_id"))
    version = _first_string(event, ("version", "source_version", "doc_version"))
    if source_id is None or version is None:
        return []
    kind = (
        _safe_enumish(_first_string(event, ("source_kind", "source_type", "domain")))
        or "unknown"
    )
    return [SourceRef(source_id=source_id, version=version, kind=kind)]


def _merge_scenario_with_native_events(
    *,
    scenario_events: list[dict[str, Any]],
    native_events: tuple[NativeCacheEvent, ...],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    mapper = _IdMapper()
    native_stores = {
        event.block_id: event
        for event in native_events
        if event.kind == "store" and event.block_id is not None
    }
    native_hits_by_request: dict[str, list[NativeCacheEvent]] = {}
    native_misses_by_request: dict[str, list[NativeCacheEvent]] = {}
    for native_event in native_events:
        if native_event.request_id is None:
            continue
        if native_event.kind == "hit":
            native_hits_by_request.setdefault(native_event.request_id, []).append(native_event)
        elif native_event.kind == "miss":
            native_misses_by_request.setdefault(native_event.request_id, []).append(native_event)

    merged: list[dict[str, Any]] = []
    scenario_store_blocks: set[str] = set()
    normalized_kv_write_count = 0
    upgraded_answer_count = 0
    direct_cache_hit_count = 0
    direct_cache_miss_count = 0

    for row in scenario_events:
        event_type = _event_type(row)
        if event_type in SOURCE_EVENT_TYPES:
            sanitized_source = _sanitize_source_event(row, mapper=mapper, event_type=event_type)
            if sanitized_source is not None:
                merged.append(sanitized_source)
            continue
        if event_type in KV_WRITE_EVENT_TYPES:
            block_id = _first_string(row, ("kv_block_id", "block_id", "cache_key", "prefix_hash"))
            if block_id is not None:
                scenario_store_blocks.add(block_id)
            native_store = native_stores.get(block_id) if block_id is not None else None
            sanitized_write = _sanitize_kv_write_event(
                row,
                mapper=mapper,
                native_store=native_store,
            )
            if sanitized_write is not None:
                merged.append(sanitized_write)
                if native_store is not None:
                    normalized_kv_write_count += 1
            continue
        if event_type in ANSWER_EVENT_TYPES:
            request_id = _first_string(row, ("request_id", "step_id", "span_id"))
            native_hits = native_hits_by_request.get(request_id or "", [])
            native_misses = native_misses_by_request.get(request_id or "", [])
            sanitized_answer = _sanitize_answer_event(
                row,
                mapper=mapper,
                native_hits=native_hits,
                native_misses=native_misses,
            )
            if sanitized_answer is not None:
                merged.append(sanitized_answer)
                if native_hits or native_misses:
                    upgraded_answer_count += 1
                direct_cache_hit_count += sum(1 for native_hit in native_hits if native_hit.block_id)
                direct_cache_miss_count += len(native_misses)

    for native_event in native_events:
        if (
            native_event.kind != "store"
            or native_event.block_id is None
            or native_event.block_id in scenario_store_blocks
        ):
            continue
        normalized = _native_store_to_kv_write(native_event, mapper=mapper)
        if normalized is not None:
            merged.append(normalized)
            normalized_kv_write_count += 1

    return merged, {
        "normalized_kv_write_count": normalized_kv_write_count,
        "upgraded_answer_count": upgraded_answer_count,
        "direct_cache_hit_count": direct_cache_hit_count,
        "direct_cache_miss_count": direct_cache_miss_count,
    }


def _sanitize_source_event(
    event: dict[str, Any],
    *,
    mapper: _IdMapper,
    event_type: str,
) -> dict[str, Any] | None:
    source_id = _first_string(event, ("source_id", "doc_id", "tool_result_id", "memory_id"))
    version = _first_string(event, ("version", "source_version", "new_version", "doc_version"))
    if source_id is None or version is None:
        return None
    result = {
        "event_type": event_type if event_type in {"source_version", "source_mutation"} else "source_version",
        "source_id": mapper.source(source_id),
        "source_kind": _safe_source_kind(event),
        "version": mapper.version(version),
        "evidence_basis": "sanitized_source_version",
    }
    return result


def _sanitize_kv_write_event(
    event: dict[str, Any],
    *,
    mapper: _IdMapper,
    native_store: NativeCacheEvent | None,
) -> dict[str, Any] | None:
    block_id = _first_string(event, ("kv_block_id", "block_id", "cache_key", "prefix_hash"))
    if block_id is None:
        return None
    source_refs = list(native_store.source_refs) if native_store is not None else _source_refs(event)
    tokens = native_store.tokens if native_store is not None and native_store.tokens > 0 else _event_tokens(event)
    result: dict[str, Any] = {
        "event_type": "kv_write",
        "kv_block_id": mapper.block(block_id),
        "tokens": tokens,
        "source_refs": [_sanitize_source_ref(ref, mapper=mapper) for ref in source_refs],
        "evidence_basis": (
            "direct_runtime_cache_store_event"
            if native_store is not None
            else "sanitized_scenario_cache_store"
        ),
    }
    if native_store is not None and native_store.runtime is not None:
        result["runtime"] = native_store.runtime
    return result


def _sanitize_answer_event(
    event: dict[str, Any],
    *,
    mapper: _IdMapper,
    native_hits: list[NativeCacheEvent],
    native_misses: list[NativeCacheEvent],
) -> dict[str, Any] | None:
    request_id = _first_string(event, ("request_id", "step_id", "span_id"))
    expected_refs = _source_refs_from_value(_first_value(event, ("expected_source_refs", "fresh_source_refs")))
    answer_refs = _source_refs_from_value(_first_value(event, ("answer_source_refs", "observed_source_refs")))
    original_hit_ids = _string_list(_first_value(event, ("used_kv_blocks", "cache_hits")))
    native_hit_ids = [native_hit.block_id for native_hit in native_hits if native_hit.block_id is not None]
    merged_hit_ids = _unique_strings([*original_hit_ids, *native_hit_ids])

    result: dict[str, Any] = {
        "event_type": "llm_answer",
        "request_id": mapper.request(request_id),
        "expected_source_refs": [_sanitize_source_ref(ref, mapper=mapper) for ref in expected_refs],
        "answer_source_refs": [_sanitize_source_ref(ref, mapper=mapper) for ref in answer_refs],
        "evidence_basis": (
            "direct_runtime_cache_event"
            if native_hits or native_misses
            else "sanitized_scenario_answer"
        ),
    }
    if merged_hit_ids:
        sanitized_hits = [mapper.block(block_id) for block_id in merged_hit_ids]
        result["used_kv_blocks"] = sanitized_hits
        result["cache_hits"] = sanitized_hits
    if native_hits:
        result["cache_outcome"] = "native_cache_hit"
    elif native_misses:
        result["cache_outcome"] = "native_cache_miss"
    else:
        outcome = _safe_enumish(_first_string(event, ("cache_outcome", "runtime_outcome")))
        if outcome is not None:
            result["cache_outcome"] = outcome
    runtime_outcome = _safe_enumish(_first_string(event, ("runtime_outcome",)))
    if runtime_outcome is not None:
        result["runtime_outcome"] = runtime_outcome
    for key in ("recompute_tokens", "full_recompute_tokens", "prompt_tokens"):
        value = _safe_int(_first_value(event, (key,)))
        if value > 0:
            result[key] = value
    for key, timing_value in _timing_from_event(event).items():
        result[key] = timing_value
    stale_observed = _optional_bool(event.get("stale_answer_observed"))
    if stale_observed is not None:
        result["stale_answer_observed"] = stale_observed
    fail_closed = _optional_bool(event.get("fail_closed"))
    if fail_closed is not None:
        result["fail_closed"] = fail_closed
    return result


def _native_store_to_kv_write(
    event: NativeCacheEvent,
    *,
    mapper: _IdMapper,
) -> dict[str, Any] | None:
    if event.block_id is None:
        return None
    result: dict[str, Any] = {
        "event_type": "kv_write",
        "kv_block_id": mapper.block(event.block_id),
        "tokens": event.tokens,
        "source_refs": [_sanitize_source_ref(ref, mapper=mapper) for ref in event.source_refs],
        "evidence_basis": "direct_runtime_cache_store_event",
    }
    if event.runtime is not None:
        result["runtime"] = event.runtime
    return result


def _source_refs(event: dict[str, Any]) -> list[SourceRef]:
    return _source_refs_from_value(_first_value(event, ("source_refs", "depends_on", "provenance")))


def _sanitize_source_ref(ref: SourceRef, *, mapper: _IdMapper) -> dict[str, str]:
    return {
        "source_id": mapper.source(ref.source_id),
        "source_kind": _safe_source_kind_value(ref.kind),
        "version": mapper.version(ref.version),
    }


def _event_tokens(event: dict[str, Any]) -> int:
    return _safe_int(
        _first_value(event, ("tokens", "kv_tokens", "cacheable_prefix_tokens", "prompt_tokens"))
    )


def _event_type(event: dict[str, Any]) -> str:
    value = _first_string(event, ("event_type", "type", "kind"))
    return (value or "").strip().lower().replace("-", "_")


def _timing_from_event(event: dict[str, Any]) -> dict[str, float]:
    timings: dict[str, float] = {}
    for key in (
        "ttft_ms",
        "prefill_ms",
        "latency_ms",
        "elapsed_ms",
        "request_duration_ms",
        "time_to_first_token_ms",
    ):
        value = _float_value(_first_value(event, (key,)))
        if value is not None:
            timings[key] = round(value, 3)
    return timings


def _safe_source_kind(event: dict[str, Any]) -> str:
    return _safe_source_kind_value(
        _first_string(event, ("source_kind", "source_type", "domain", "source_domain"))
    )


def _safe_source_kind_value(value: str | None) -> str:
    safe = _safe_enumish(value)
    return safe.lower() if safe is not None else "unknown"


def _safe_enumish(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped or RAW_PATH_PATTERN.search(stripped) or SECRET_PATTERN.search(stripped):
        return None
    if not SAFE_ENUM_PATTERN.fullmatch(stripped):
        return None
    return stripped


def _float_value(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    if isinstance(value, str):
        try:
            return max(0.0, float(value))
        except ValueError:
            return None
    return None


def _string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, list):
        return [item for item in (str(item) for item in value) if item]
    return []


def _unique_strings(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        unique.append(value)
    return unique


def _optional_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no"}:
            return False
    return None


def _scenario_output_name(index: int, path: Path) -> str:
    return f"{index:02d}_{_safe_label('scenario', str(path))}"


def _merge_run_label(scenario_paths: Iterable[Path], native_paths: Iterable[Path]) -> str:
    pieces = [str(path) for path in scenario_paths]
    pieces.extend(str(path) for path in native_paths)
    return _safe_label("merge", "\n".join(sorted(pieces)))


def _safe_label(prefix: str, value: str) -> str:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}-{digest}"


def _native_merge_status(
    *,
    stats: NativeMergeStats,
    workflow: StaleKvWorkflowReport,
) -> NativeMergeStatus:
    if stats.native_event_count <= 0:
        return "fail"
    if workflow.status == "fail":
        return "fail"
    if workflow.status == "warn" or stats.upgraded_answer_count <= 0:
        return "warn"
    return "pass"


def _native_merge_findings(stats: NativeMergeStats) -> tuple[dict[str, str], ...]:
    findings: list[dict[str, str]] = [
        {
            "type": "native_cache_events_loaded",
            "evidence": (
                f"{stats.native_event_count} native events loaded; "
                f"{stats.native_hit_count} hits and {stats.native_store_count} stores."
            ),
        }
    ]
    if stats.upgraded_answer_count > 0:
        findings.append(
            {
                "type": "answers_upgraded_with_direct_cache_events",
                "evidence": (
                    f"{stats.upgraded_answer_count} answer events were joined to native "
                    "cache hits or misses by request id."
                ),
            }
        )
    else:
        findings.append(
            {
                "type": "no_answer_cache_join",
                "evidence": "No answer request ids matched native hit or miss events.",
            }
        )
    return tuple(findings)


def _native_merge_recommendations(
    *,
    stats: NativeMergeStats,
    workflow: StaleKvWorkflowReport,
) -> tuple[dict[str, str], ...]:
    if stats.upgraded_answer_count <= 0:
        return (
            {
                "priority": "high",
                "title": "Emit request ids on native cache events",
                "rationale": (
                    "Locality could load the runtime logs, but could not join cache "
                    "hits or misses back to answer events."
                ),
            },
        )
    if workflow.decision["action"] == "prototype_fail_closed_runtime_contract":
        return (
            {
                "priority": "high",
                "title": "Prototype a fail-closed freshness check",
                "rationale": (
                    "The merged trace has direct runtime cache-hit evidence and crosses "
                    "the stale-answer or false-hit prototype threshold."
                ),
            },
        )
    return (
        {
            "priority": "medium",
            "title": "Repeat on more live traces",
            "rationale": (
                "Native cache events joined successfully; use more mutating-source "
                "agent traces before building runtime machinery."
            ),
        },
    )


def _assert_native_merge_artifacts_safe(report: StaleKvNativeMergeReport) -> None:
    paths = [
        report.outputs["json"],
        report.outputs["markdown"],
        *report.stats.merged_scenario_paths,
    ]
    serialized = "\n".join(path.read_text(encoding="utf-8") for path in paths if path.is_file())
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV native merge artifact contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV native merge artifact contains a secret-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV native merge artifact leaked raw text field name: {forbidden}"
            )


def _escape_table(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")
