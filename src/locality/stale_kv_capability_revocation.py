from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from locality.policy_replay import _shareable_path_label
from locality.stale_kv_bench import (
    RAW_PATH_PATTERN,
    SECRET_PATTERN,
    TEXT_PAYLOAD_KEYS,
    SourceRef,
    _event_type,
    _first_string,
    _first_value,
    _read_json_events,
    _safe_int,
    _safe_label,
    _source_refs_from_value,
    _string_list,
    discover_stale_kv_scenarios,
)
from locality.stale_kv_namespace import _escape_table

STALE_KV_CAPABILITY_REVOCATION_SCHEMA = "locality-stale-kv-capability-revocation-check-v1"

RevocationStatus = Literal["pass", "warn", "fail"]

KV_WRITE_EVENT_TYPES = {"kv_write", "kv_store", "cache_write", "cache_store"}
SOURCE_UPDATE_EVENT_TYPES = {"source_version", "source_mutation", "source_update", "file_edit", "tool_rerun"}
CACHE_READ_EVENT_TYPES = {"kv_hit", "cache_hit", "cache_load", "kv_load", "llm_answer", "answer"}


@dataclass(frozen=True)
class RevocationDecision:
    scenario: str
    event_index: int
    source_id: str
    source_version: str
    kv_block_id: str
    tokens: int
    reason: str


@dataclass(frozen=True)
class RevocationReadDecision:
    scenario: str
    event_index: int
    request_id: str
    kv_block_id: str
    allowed_read: bool
    revoked_before_read: bool
    unknown_block: bool
    tokens: int
    reason: str


@dataclass(frozen=True)
class RevocationStats:
    scenario_count: int
    event_count: int
    kv_write_count: int
    source_update_count: int
    source_mutation_count: int
    revocation_count: int
    cache_read_event_count: int
    allowed_read_count: int
    post_revocation_read_count: int
    unknown_block_read_count: int
    tokens_revoked: int
    tokens_read_allowed: int
    tokens_read_after_revocation: int


@dataclass(frozen=True)
class StaleKvCapabilityRevocationReport:
    generated_at_utc: str
    status: RevocationStatus
    trace_path: Path
    resolved_trace_paths: tuple[Path, ...]
    stats: RevocationStats
    revocations: tuple[RevocationDecision, ...]
    reads: tuple[RevocationReadDecision, ...]
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


@dataclass
class _TrackedKvBlock:
    block_id: str
    source_refs: tuple[SourceRef, ...]
    tokens: int
    revoked: bool = False


def run_stale_kv_capability_revocation_check(
    *,
    trace_path: Path,
    out_dir: Path,
) -> StaleKvCapabilityRevocationReport:
    """Build a source-to-KV revocation index and verify later cache reads obey it."""

    report = profile_stale_kv_capability_revocation(
        trace_path=trace_path,
        out_dir=out_dir,
    )
    write_stale_kv_capability_revocation_report(report)
    _assert_revocation_artifacts_safe(report)
    return report


def profile_stale_kv_capability_revocation(
    *,
    trace_path: Path,
    out_dir: Path,
) -> StaleKvCapabilityRevocationReport:
    resolved_paths = discover_stale_kv_scenarios(trace_path)
    if not resolved_paths:
        raise ValueError("stale KV capability revocation path does not contain JSON/JSONL traces")
    all_revocations: list[RevocationDecision] = []
    all_reads: list[RevocationReadDecision] = []
    event_count = 0
    kv_write_count = 0
    source_update_count = 0
    source_mutation_count = 0
    for scenario_path in resolved_paths:
        events = _read_json_events(scenario_path)
        event_count += len(events)
        scenario = _safe_label("scenario", str(scenario_path))
        result = _revocation_index_for_events(events=events, scenario=scenario)
        all_revocations.extend(result["revocations"])
        all_reads.extend(result["reads"])
        kv_write_count += int(result["kv_write_count"])
        source_update_count += int(result["source_update_count"])
        source_mutation_count += int(result["source_mutation_count"])
    stats = _revocation_stats(
        scenario_count=len(resolved_paths),
        event_count=event_count,
        kv_write_count=kv_write_count,
        source_update_count=source_update_count,
        source_mutation_count=source_mutation_count,
        revocations=tuple(all_revocations),
        reads=tuple(all_reads),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    return StaleKvCapabilityRevocationReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=_revocation_status(stats),
        trace_path=trace_path,
        resolved_trace_paths=resolved_paths,
        stats=stats,
        revocations=tuple(all_revocations[:1000]),
        reads=tuple(all_reads[:1000]),
        recommendations=_revocation_recommendations(stats),
        evidence={
            "revocation_boundary": (
                "This check builds a reverse index from sanitized source-version evidence "
                "to KV blocks. When a source version changes, all KV blocks that depend on "
                "the old source version are revoked before later cache reads."
            ),
            "enforcement_rule": (
                "A later cache read fails the check if it uses a revoked KV block or a "
                "KV block that was never written with source provenance."
            ),
            "privacy_boundary": (
                "Reports contain hashed source, version, request, scenario, and KV labels "
                "plus token counts. Raw prompt text, tool output, source text, local paths, "
                "and credentials are not written."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_capability_revocation_report.json",
            "markdown": out_dir / "stale_kv_capability_revocation_report.md",
            "revocations_jsonl": out_dir / "stale_kv_capability_revocations.jsonl",
            "reads_jsonl": out_dir / "stale_kv_capability_revocation_reads.jsonl",
        },
    )


def write_stale_kv_capability_revocation_report(
    report: StaleKvCapabilityRevocationReport,
) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_capability_revocation_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_capability_revocation_markdown(report),
        encoding="utf-8",
    )
    report.outputs["revocations_jsonl"].write_text(
        "\n".join(json.dumps(_revocation_to_dict(item), sort_keys=True) for item in report.revocations)
        + "\n",
        encoding="utf-8",
    )
    report.outputs["reads_jsonl"].write_text(
        "\n".join(json.dumps(_read_to_dict(item), sort_keys=True) for item in report.reads) + "\n",
        encoding="utf-8",
    )


def stale_kv_capability_revocation_report_to_dict(
    report: StaleKvCapabilityRevocationReport,
) -> dict[str, Any]:
    stats = report.stats
    return {
        "schema": STALE_KV_CAPABILITY_REVOCATION_SCHEMA,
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
            "source_update_count": stats.source_update_count,
            "source_mutation_count": stats.source_mutation_count,
            "revocation_count": stats.revocation_count,
            "cache_read_event_count": stats.cache_read_event_count,
            "allowed_read_count": stats.allowed_read_count,
            "post_revocation_read_count": stats.post_revocation_read_count,
            "unknown_block_read_count": stats.unknown_block_read_count,
            "tokens_revoked": stats.tokens_revoked,
            "tokens_read_allowed": stats.tokens_read_allowed,
            "tokens_read_after_revocation": stats.tokens_read_after_revocation,
        },
        "revocations": [_revocation_to_dict(item) for item in report.revocations],
        "reads": [_read_to_dict(item) for item in report.reads],
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_capability_revocation_markdown(
    report: StaleKvCapabilityRevocationReport,
) -> str:
    stats = report.stats
    lines = [
        "# Locality Stale KV Capability Revocation Check",
        "",
        f"Status: `{report.status}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| KV writes indexed | {stats.kv_write_count} |",
        f"| Source updates | {stats.source_update_count} |",
        f"| Source mutations | {stats.source_mutation_count} |",
        f"| Revocations | {stats.revocation_count} |",
        f"| Cache reads | {stats.cache_read_event_count} |",
        f"| Allowed reads | {stats.allowed_read_count} |",
        f"| Reads after revocation | {stats.post_revocation_read_count} |",
        f"| Unknown-block reads | {stats.unknown_block_read_count} |",
        f"| Tokens revoked | {stats.tokens_revoked} |",
        f"| Tokens read after revocation | {stats.tokens_read_after_revocation} |",
        "",
        "## Revocations",
        "",
        "| Scenario | Source | Version | KV | Tokens | Reason |",
        "|---|---|---|---|---:|---|",
    ]
    for revocation in report.revocations[:120]:
        lines.append(
            "| {scenario} | {source} | {version} | {kv} | {tokens} | {reason} |".format(
                scenario=_escape_table(revocation.scenario),
                source=_escape_table(revocation.source_id),
                version=_escape_table(revocation.source_version),
                kv=_escape_table(revocation.kv_block_id),
                tokens=revocation.tokens,
                reason=_escape_table(revocation.reason),
            )
        )
    lines.extend(
        [
            "",
            "## Cache Reads",
            "",
            "| Scenario | Request | KV | Allowed | Revoked | Unknown | Tokens | Reason |",
            "|---|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for read in report.reads[:120]:
        lines.append(
            "| {scenario} | {request} | {kv} | {allowed} | {revoked} | {unknown} | {tokens} | {reason} |".format(
                scenario=_escape_table(read.scenario),
                request=_escape_table(read.request_id),
                kv=_escape_table(read.kv_block_id),
                allowed="yes" if read.allowed_read else "no",
                revoked="yes" if read.revoked_before_read else "no",
                unknown="yes" if read.unknown_block else "no",
                tokens=read.tokens,
                reason=_escape_table(read.reason),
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
            str(report.evidence["revocation_boundary"]),
            "",
            str(report.evidence["enforcement_rule"]),
            "",
            str(report.evidence["privacy_boundary"]),
            "",
        ]
    )
    return "\n".join(lines)


def _revocation_index_for_events(
    *,
    events: list[dict[str, Any]],
    scenario: str,
) -> dict[str, Any]:
    blocks: dict[str, _TrackedKvBlock] = {}
    source_to_blocks: dict[str, set[str]] = {}
    current_versions: dict[str, str] = {}
    revocations: list[RevocationDecision] = []
    reads: list[RevocationReadDecision] = []
    kv_write_count = 0
    source_update_count = 0
    source_mutation_count = 0
    for index, event in enumerate(events):
        event_type = _event_type(event).strip().lower()
        if event_type in KV_WRITE_EVENT_TYPES:
            block = _block_from_event(event)
            if block is not None:
                kv_write_count += 1
                blocks[block.block_id] = block
                for ref in block.source_refs:
                    source_to_blocks.setdefault(ref.source_id, set()).add(block.block_id)
            continue
        if event_type in SOURCE_UPDATE_EVENT_TYPES:
            source_id = _first_string(event, ("source_id", "file_id", "document_id", "tool_id"))
            version = _first_string(event, ("version", "source_version", "new_version", "current_version"))
            if source_id is None or version is None:
                continue
            previous = current_versions.get(source_id)
            current_versions[source_id] = version
            source_update_count += 1
            if event_type != "source_version" or (previous is not None and previous != version):
                source_mutation_count += 1
                revocations.extend(
                    _revoke_source_blocks(
                        blocks=blocks,
                        source_to_blocks=source_to_blocks,
                        source_id=source_id,
                        version=version,
                        scenario=scenario,
                        event_index=index,
                    )
                )
            continue
        if event_type in CACHE_READ_EVENT_TYPES or _cache_hit_bool(event):
            reads.extend(
                _read_decisions_from_event(
                    event,
                    blocks=blocks,
                    scenario=scenario,
                    event_index=index,
                )
            )
    return {
        "revocations": revocations,
        "reads": reads,
        "kv_write_count": kv_write_count,
        "source_update_count": source_update_count,
        "source_mutation_count": source_mutation_count,
    }


def _block_from_event(event: dict[str, Any]) -> _TrackedKvBlock | None:
    block_id = _first_string(event, ("kv_block_id", "block_id", "cache_key", "prefix_hash"))
    if block_id is None:
        return None
    refs = tuple(_source_refs_from_value(_first_value(event, ("source_refs", "stored_source_refs"))))
    if not refs:
        return None
    tokens = _safe_int(_first_value(event, ("tokens", "kv_tokens", "cacheable_prefix_tokens")))
    return _TrackedKvBlock(block_id=block_id, source_refs=refs, tokens=tokens)


def _revoke_source_blocks(
    *,
    blocks: dict[str, _TrackedKvBlock],
    source_to_blocks: dict[str, set[str]],
    source_id: str,
    version: str,
    scenario: str,
    event_index: int,
) -> tuple[RevocationDecision, ...]:
    decisions: list[RevocationDecision] = []
    for block_id in sorted(source_to_blocks.get(source_id, set())):
        block = blocks.get(block_id)
        if block is None or block.revoked:
            continue
        matching_refs = [ref for ref in block.source_refs if ref.source_id == source_id]
        if not matching_refs:
            continue
        if all(ref.version == version for ref in matching_refs):
            continue
        block.revoked = True
        decisions.append(
            RevocationDecision(
                scenario=scenario,
                event_index=event_index,
                source_id=_safe_label("source", source_id),
                source_version=_safe_label("version", version),
                kv_block_id=_safe_label("kv", block_id),
                tokens=block.tokens,
                reason="Source version changed; dependent KV block revoked before reuse.",
            )
        )
    return tuple(decisions)


def _read_decisions_from_event(
    event: dict[str, Any],
    *,
    blocks: dict[str, _TrackedKvBlock],
    scenario: str,
    event_index: int,
) -> tuple[RevocationReadDecision, ...]:
    request_id = _safe_label(
        "request",
        _first_string(event, ("request_id", "step_id", "span_id", "sequence_id")),
    )
    tokens = _safe_int(
        _first_value(
            event,
            ("tokens", "matched_tokens", "prompt_tokens", "kv_tokens", "cacheable_prefix_tokens"),
        )
    )
    block_ids = _cache_read_blocks(event)
    decisions: list[RevocationReadDecision] = []
    for block_id in block_ids:
        block = blocks.get(block_id)
        unknown = block is None
        revoked = block.revoked if block is not None else False
        allowed = block is not None and not block.revoked
        decisions.append(
            RevocationReadDecision(
                scenario=scenario,
                event_index=event_index,
                request_id=request_id,
                kv_block_id=_safe_label("kv", block_id),
                allowed_read=allowed,
                revoked_before_read=revoked,
                unknown_block=unknown,
                tokens=block.tokens if block is not None and block.tokens > 0 else tokens,
                reason=_read_reason(unknown=unknown, revoked=revoked),
            )
        )
    return tuple(decisions)


def _cache_read_blocks(event: dict[str, Any]) -> tuple[str, ...]:
    blocks: list[str] = []
    event_type = _event_type(event).strip().lower()
    if event_type in {"llm_answer", "answer"}:
        blocks.extend(_string_list(_first_value(event, ("used_kv_blocks", "cache_hits"))))
    block_id = _first_string(
        event,
        ("kv_block_id", "block_id", "cache_key", "prefix_hash", "kv_cache_key", "chunk_id"),
    )
    if block_id is not None and (event_type in CACHE_READ_EVENT_TYPES or _cache_hit_bool(event)):
        blocks.append(block_id)
    return tuple(dict.fromkeys(blocks))


def _cache_hit_bool(event: dict[str, Any]) -> bool:
    value = _first_value(event, ("cache_hit", "kv_cache_hit", "prefix_cache_hit"))
    return value is True or (isinstance(value, str) and value.strip().lower() == "true")


def _read_reason(*, unknown: bool, revoked: bool) -> str:
    if unknown:
        return "Cache read referenced a KV block with no indexed source provenance."
    if revoked:
        return "Cache read referenced a KV block already revoked by source mutation."
    return "Cache read referenced an active KV block."


def _revocation_stats(
    *,
    scenario_count: int,
    event_count: int,
    kv_write_count: int,
    source_update_count: int,
    source_mutation_count: int,
    revocations: tuple[RevocationDecision, ...],
    reads: tuple[RevocationReadDecision, ...],
) -> RevocationStats:
    post_revocation_reads = tuple(item for item in reads if item.revoked_before_read)
    unknown_reads = tuple(item for item in reads if item.unknown_block)
    allowed_reads = tuple(item for item in reads if item.allowed_read)
    return RevocationStats(
        scenario_count=scenario_count,
        event_count=event_count,
        kv_write_count=kv_write_count,
        source_update_count=source_update_count,
        source_mutation_count=source_mutation_count,
        revocation_count=len(revocations),
        cache_read_event_count=len(reads),
        allowed_read_count=len(allowed_reads),
        post_revocation_read_count=len(post_revocation_reads),
        unknown_block_read_count=len(unknown_reads),
        tokens_revoked=sum(item.tokens for item in revocations),
        tokens_read_allowed=sum(item.tokens for item in allowed_reads),
        tokens_read_after_revocation=sum(item.tokens for item in post_revocation_reads),
    )


def _revocation_status(stats: RevocationStats) -> RevocationStatus:
    if stats.post_revocation_read_count > 0 or stats.unknown_block_read_count > 0:
        return "fail"
    if stats.revocation_count == 0 or stats.cache_read_event_count == 0:
        return "warn"
    return "pass"


def _revocation_recommendations(stats: RevocationStats) -> tuple[dict[str, str], ...]:
    if stats.post_revocation_read_count > 0:
        return (
            {
                "priority": "high",
                "title": "Deny cache reads after source-driven revocation",
                "rationale": (
                    f"{stats.post_revocation_read_count} cache reads used KV blocks that "
                    "the source-to-KV index had already revoked."
                ),
            },
        )
    if stats.unknown_block_read_count > 0:
        return (
            {
                "priority": "high",
                "title": "Attach source provenance to every KV block before reuse",
                "rationale": (
                    f"{stats.unknown_block_read_count} cache reads referenced blocks that "
                    "were never indexed from a KV write."
                ),
            },
        )
    if stats.revocation_count == 0:
        return (
            {
                "priority": "medium",
                "title": "Collect traces with source mutations after KV writes",
                "rationale": "No source-driven KV revocation was exercised.",
            },
        )
    if stats.cache_read_event_count == 0:
        return (
            {
                "priority": "medium",
                "title": "Collect post-revocation cache read attempts",
                "rationale": "The index revoked KV blocks, but no later cache reads tested enforcement.",
            },
        )
    return (
        {
            "priority": "medium",
            "title": "Port the reverse index into the runtime cache metadata path",
            "rationale": (
                f"{stats.revocation_count} KV blocks were revoked after source mutation "
                "and no later cache read used a revoked block."
            ),
        },
    )


def _revocation_to_dict(item: RevocationDecision) -> dict[str, Any]:
    return {
        "scenario": item.scenario,
        "event_index": item.event_index,
        "source_id": item.source_id,
        "source_version": item.source_version,
        "kv_block_id": item.kv_block_id,
        "tokens": item.tokens,
        "reason": item.reason,
    }


def _read_to_dict(item: RevocationReadDecision) -> dict[str, Any]:
    return {
        "scenario": item.scenario,
        "event_index": item.event_index,
        "request_id": item.request_id,
        "kv_block_id": item.kv_block_id,
        "allowed_read": item.allowed_read,
        "revoked_before_read": item.revoked_before_read,
        "unknown_block": item.unknown_block,
        "tokens": item.tokens,
        "reason": item.reason,
    }


def _assert_revocation_artifacts_safe(report: StaleKvCapabilityRevocationReport) -> None:
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in report.outputs.values()
        if path.is_file()
    )
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV capability revocation artifact contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV capability revocation artifact contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV capability revocation artifact leaked raw text field name: {forbidden}"
            )
