from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml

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

STALE_KV_NAMESPACE_AUDIT_SCHEMA = "locality-stale-kv-namespace-audit-v1"

NamespaceAuditStatus = Literal["pass", "warn", "fail"]
NamespaceDecisionAction = Literal[
    "allow_reuse",
    "deny_reuse",
    "deny_missing_namespace",
    "investigate_missing_block",
]

DEFAULT_NAMESPACE_FIELDS = (
    "model_id",
    "engine_version",
    "tokenizer_id",
    "chat_template_id",
    "adapter_id",
    "tenant_scope",
    "cache_generation",
    "source_id",
    "source_version",
    "prompt_role",
    "token_position",
    "attention_mask",
    "kv_layout",
)
SOURCE_NAMESPACE_FIELDS = {"source_id", "source_kind", "source_version"}


@dataclass(frozen=True)
class _NamespaceBlock:
    block_id: str
    source_refs: tuple[SourceRef, ...]
    tokens: int
    components: dict[str, str]
    missing_fields: tuple[str, ...]
    key: str


@dataclass(frozen=True)
class NamespaceDecision:
    scenario: str
    request_id: str
    kv_block_id: str
    action: NamespaceDecisionAction
    reason: str
    stored_namespace_key: str | None
    expected_namespace_key: str | None
    mismatch_fields: tuple[str, ...]
    missing_fields: tuple[str, ...]
    stale_source_count: int
    tokens: int
    preventable_stale_answer: bool


@dataclass(frozen=True)
class NamespaceAuditStats:
    scenario_count: int
    event_count: int
    kv_write_count: int
    answer_event_count: int
    cache_decision_count: int
    allow_reuse_count: int
    deny_reuse_count: int
    deny_missing_namespace_count: int
    investigate_missing_block_count: int
    namespace_rotation_count: int
    stale_hit_denied_count: int
    complete_namespace_count: int
    partial_namespace_count: int
    tokens_denied: int


@dataclass(frozen=True)
class StaleKvNamespaceAuditReport:
    generated_at_utc: str
    status: NamespaceAuditStatus
    trace_path: Path
    contract_path: Path
    resolved_trace_paths: tuple[Path, ...]
    required_namespace_fields: tuple[str, ...]
    stats: NamespaceAuditStats
    decisions: tuple[NamespaceDecision, ...]
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


def run_stale_kv_namespace_audit(
    *,
    trace_path: Path,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvNamespaceAuditReport:
    """Compile and audit executable stale-KV freshness namespace keys."""

    report = profile_stale_kv_namespace_audit(
        trace_path=trace_path,
        contract_path=contract_path,
        out_dir=out_dir,
    )
    write_stale_kv_namespace_audit_report(report)
    _assert_namespace_audit_artifacts_safe(report)
    return report


def profile_stale_kv_namespace_audit(
    *,
    trace_path: Path,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvNamespaceAuditReport:
    required_fields = _load_required_namespace_fields(contract_path)
    resolved_paths = discover_stale_kv_scenarios(trace_path)
    if not resolved_paths:
        raise ValueError("stale KV namespace audit path does not contain JSON/JSONL scenarios")

    decisions: list[NamespaceDecision] = []
    event_count = 0
    kv_write_count = 0
    answer_event_count = 0
    complete_namespace_count = 0
    partial_namespace_count = 0
    for path in resolved_paths:
        events = _read_json_events(path)
        event_count += len(events)
        scenario_result = _audit_namespace_events(
            events=events,
            scenario_label=_safe_label("scenario", str(path)),
            required_fields=required_fields,
        )
        decisions.extend(scenario_result["decisions"])
        kv_write_count += int(scenario_result["kv_write_count"])
        answer_event_count += int(scenario_result["answer_event_count"])
        complete_namespace_count += int(scenario_result["complete_namespace_count"])
        partial_namespace_count += int(scenario_result["partial_namespace_count"])

    stats = _namespace_stats_from_decisions(
        decisions=tuple(decisions),
        scenario_count=len(resolved_paths),
        event_count=event_count,
        kv_write_count=kv_write_count,
        answer_event_count=answer_event_count,
        complete_namespace_count=complete_namespace_count,
        partial_namespace_count=partial_namespace_count,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    return StaleKvNamespaceAuditReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=_namespace_status(stats),
        trace_path=trace_path,
        contract_path=contract_path,
        resolved_trace_paths=resolved_paths,
        required_namespace_fields=required_fields,
        stats=stats,
        decisions=tuple(decisions[:200]),
        recommendations=_namespace_recommendations(stats),
        evidence={
            "namespace_boundary": (
                "This audit compiles cache namespace keys from runtime identity fields, "
                "source provenance, token position, attention mask, and KV layout. Reports "
                "show key digests and field names only; they do not expose raw namespace values."
            ),
            "enforcement_rule": (
                "A cache hit is allowed only when the stored namespace key equals the expected "
                "current namespace key. Source-version changes must rotate the key; missing "
                "required fields fail closed."
            ),
            "non_mutating_boundary": (
                "This command is read-only. It proves adapter decisions that a runtime-side "
                "hook could enforce, but it does not patch vLLM, SGLang, LMCache, or providers."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_namespace_audit_report.json",
            "markdown": out_dir / "stale_kv_namespace_audit_report.md",
        },
    )


def write_stale_kv_namespace_audit_report(report: StaleKvNamespaceAuditReport) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_namespace_audit_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_namespace_audit_markdown(report),
        encoding="utf-8",
    )


def stale_kv_namespace_audit_report_to_dict(
    report: StaleKvNamespaceAuditReport,
) -> dict[str, Any]:
    return {
        "schema": STALE_KV_NAMESPACE_AUDIT_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "source": {
            "trace": _shareable_path_label(report.trace_path),
            "contract": _shareable_path_label(report.contract_path),
            "resolved_traces": [
                _shareable_path_label(path, placeholder="<redacted-trace-source>")
                for path in report.resolved_trace_paths
            ],
        },
        "required_namespace_fields": list(report.required_namespace_fields),
        "summary": {
            "scenario_count": report.stats.scenario_count,
            "event_count": report.stats.event_count,
            "kv_write_count": report.stats.kv_write_count,
            "answer_event_count": report.stats.answer_event_count,
            "cache_decision_count": report.stats.cache_decision_count,
            "allow_reuse_count": report.stats.allow_reuse_count,
            "deny_reuse_count": report.stats.deny_reuse_count,
            "deny_missing_namespace_count": report.stats.deny_missing_namespace_count,
            "investigate_missing_block_count": report.stats.investigate_missing_block_count,
            "namespace_rotation_count": report.stats.namespace_rotation_count,
            "stale_hit_denied_count": report.stats.stale_hit_denied_count,
            "complete_namespace_count": report.stats.complete_namespace_count,
            "partial_namespace_count": report.stats.partial_namespace_count,
            "tokens_denied": report.stats.tokens_denied,
        },
        "decisions": [
            {
                "scenario": decision.scenario,
                "request_id": decision.request_id,
                "kv_block_id": decision.kv_block_id,
                "action": decision.action,
                "reason": decision.reason,
                "stored_namespace_key": decision.stored_namespace_key,
                "expected_namespace_key": decision.expected_namespace_key,
                "mismatch_fields": list(decision.mismatch_fields),
                "missing_fields": list(decision.missing_fields),
                "stale_source_count": decision.stale_source_count,
                "tokens": decision.tokens,
                "preventable_stale_answer": decision.preventable_stale_answer,
            }
            for decision in report.decisions
        ],
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_namespace_audit_markdown(report: StaleKvNamespaceAuditReport) -> str:
    summary = stale_kv_namespace_audit_report_to_dict(report)["summary"]
    lines = [
        "# Locality Stale KV Namespace Audit",
        "",
        f"Status: `{report.status}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for key in (
        "cache_decision_count",
        "allow_reuse_count",
        "deny_reuse_count",
        "deny_missing_namespace_count",
        "investigate_missing_block_count",
        "namespace_rotation_count",
        "stale_hit_denied_count",
        "tokens_denied",
    ):
        lines.append(f"| `{key}` | {summary[key]} |")
    lines.extend(
        [
            "",
            "## Decisions",
            "",
            "| Scenario | Request | KV Block | Action | Mismatch Fields | Missing Fields |",
            "|---|---|---|---|---|---|",
        ]
    )
    for decision in report.decisions[:50]:
        lines.append(
            "| {scenario} | {request} | {block} | `{action}` | {mismatch} | {missing} |".format(
                scenario=_escape_table(decision.scenario),
                request=_escape_table(decision.request_id),
                block=_escape_table(decision.kv_block_id),
                action=decision.action,
                mismatch=_escape_table(", ".join(decision.mismatch_fields) or "-"),
                missing=_escape_table(", ".join(decision.missing_fields) or "-"),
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
            str(report.evidence["namespace_boundary"]),
            "",
            str(report.evidence["enforcement_rule"]),
            "",
            str(report.evidence["non_mutating_boundary"]),
            "",
        ]
    )
    return "\n".join(lines)


def _load_required_namespace_fields(contract_path: Path) -> tuple[str, ...]:
    if not contract_path.exists():
        return DEFAULT_NAMESPACE_FIELDS
    try:
        if contract_path.suffix.lower() == ".json":
            payload = json.loads(contract_path.read_text(encoding="utf-8"))
        else:
            payload = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, yaml.YAMLError):
        return DEFAULT_NAMESPACE_FIELDS
    if not isinstance(payload, dict):
        return DEFAULT_NAMESPACE_FIELDS
    namespace = payload.get("namespace")
    if not isinstance(namespace, dict):
        return DEFAULT_NAMESPACE_FIELDS
    fields = namespace.get("required_fields")
    if not isinstance(fields, list):
        return DEFAULT_NAMESPACE_FIELDS
    cleaned = tuple(str(field).strip() for field in fields if str(field).strip())
    return cleaned or DEFAULT_NAMESPACE_FIELDS


def _audit_namespace_events(
    *,
    events: list[dict[str, Any]],
    scenario_label: str,
    required_fields: tuple[str, ...],
) -> dict[str, Any]:
    current_versions: dict[str, SourceRef] = {}
    blocks: dict[str, _NamespaceBlock] = {}
    decisions: list[NamespaceDecision] = []
    kv_write_count = 0
    answer_event_count = 0
    complete_namespace_count = 0
    partial_namespace_count = 0

    for event in events:
        event_type = _event_type(event)
        if event_type in {"source", "source_update", "source_version", "source_mutation"}:
            ref = _source_ref_from_event(event)
            if ref is not None:
                current_versions[ref.source_id] = ref
            continue
        if event_type in {"kv_write", "cache_write", "kv_block"}:
            kv_write_count += 1
            block = _namespace_block_from_event(event, required_fields=required_fields)
            if block is not None:
                blocks[block.block_id] = block
                if block.missing_fields:
                    partial_namespace_count += 1
                else:
                    complete_namespace_count += 1
            continue
        if event_type not in {"answer", "llm_answer", "response", "llm_response"}:
            continue
        answer_event_count += 1
        decisions.extend(
            _decisions_for_answer(
                event=event,
                scenario_label=scenario_label,
                required_fields=required_fields,
                current_versions=current_versions,
                blocks=blocks,
            )
        )

    return {
        "decisions": decisions,
        "kv_write_count": kv_write_count,
        "answer_event_count": answer_event_count,
        "complete_namespace_count": complete_namespace_count,
        "partial_namespace_count": partial_namespace_count,
    }


def _namespace_block_from_event(
    event: dict[str, Any],
    *,
    required_fields: tuple[str, ...],
) -> _NamespaceBlock | None:
    block_id = _first_string(event, ("kv_block_id", "block_id", "cache_key", "prefix_hash"))
    if block_id is None:
        return None
    source_refs = tuple(_source_refs_from_event(event))
    components, missing_fields = _namespace_components(
        event=event,
        source_refs=source_refs,
        required_fields=required_fields,
        base_components=None,
    )
    return _NamespaceBlock(
        block_id=block_id,
        source_refs=source_refs,
        tokens=_safe_int(
            _first_value(event, ("tokens", "kv_tokens", "cacheable_prefix_tokens", "prompt_tokens"))
        ),
        components=components,
        missing_fields=missing_fields,
        key=_namespace_key(components),
    )


def _decisions_for_answer(
    *,
    event: dict[str, Any],
    scenario_label: str,
    required_fields: tuple[str, ...],
    current_versions: dict[str, SourceRef],
    blocks: dict[str, _NamespaceBlock],
) -> list[NamespaceDecision]:
    request_id = _safe_label("request", _first_string(event, ("request_id", "step_id", "span_id")))
    used_blocks = _string_list(_first_value(event, ("used_kv_blocks", "cache_hits")))
    expected_refs = _expected_refs_for_answer(
        event=event,
        current_versions=current_versions,
    )
    decisions: list[NamespaceDecision] = []
    for block_id in used_blocks:
        block = blocks.get(block_id)
        if block is None:
            decisions.append(
                NamespaceDecision(
                    scenario=scenario_label,
                    request_id=request_id,
                    kv_block_id=_safe_label("kv", block_id),
                    action="investigate_missing_block",
                    reason="Cache hit had no matching KV namespace record.",
                    stored_namespace_key=None,
                    expected_namespace_key=None,
                    mismatch_fields=(),
                    missing_fields=("kv_block_id",),
                    stale_source_count=0,
                    tokens=0,
                    preventable_stale_answer=False,
                )
            )
            continue
        expected_components, answer_missing_fields = _expected_components_for_block(
            event=event,
            block=block,
            expected_refs=expected_refs,
            required_fields=required_fields,
        )
        expected_key = _namespace_key(expected_components)
        mismatch_fields = _mismatch_fields(block.components, expected_components)
        missing_fields = _unique_sorted((*block.missing_fields, *answer_missing_fields))
        stale_source_count = _stale_source_count(block.source_refs, expected_refs)
        preventable = stale_source_count > 0 and _answer_is_stale(event)
        if mismatch_fields:
            action: NamespaceDecisionAction = "deny_reuse"
            reason = "Stored namespace key differs from expected current namespace key."
        elif missing_fields:
            action = "deny_missing_namespace"
            reason = "Required namespace fields are missing; fail closed instead of reusing."
        else:
            action = "allow_reuse"
            reason = "Stored namespace key matches expected current namespace key."
        decisions.append(
            NamespaceDecision(
                scenario=scenario_label,
                request_id=request_id,
                kv_block_id=_safe_label("kv", block_id),
                action=action,
                reason=reason,
                stored_namespace_key=block.key,
                expected_namespace_key=expected_key,
                mismatch_fields=mismatch_fields,
                missing_fields=missing_fields,
                stale_source_count=stale_source_count,
                tokens=block.tokens,
                preventable_stale_answer=preventable,
            )
        )
    return decisions


def _expected_components_for_block(
    *,
    event: dict[str, Any],
    block: _NamespaceBlock,
    expected_refs: tuple[SourceRef, ...],
    required_fields: tuple[str, ...],
) -> tuple[dict[str, str], tuple[str, ...]]:
    refs_by_source = {ref.source_id: ref for ref in expected_refs}
    expected_block_refs = tuple(
        refs_by_source.get(ref.source_id, ref)
        for ref in block.source_refs
    ) or expected_refs
    components, missing_fields = _namespace_components(
        event=event,
        source_refs=expected_block_refs,
        required_fields=required_fields,
        base_components=block.components,
    )
    return components, missing_fields


def _namespace_components(
    *,
    event: dict[str, Any],
    source_refs: tuple[SourceRef, ...],
    required_fields: tuple[str, ...],
    base_components: dict[str, str] | None,
) -> tuple[dict[str, str], tuple[str, ...]]:
    components = dict(base_components or {})
    missing_fields: list[str] = []
    for field in required_fields:
        value = _source_namespace_value(field, source_refs)
        if value is None:
            value = _namespace_field_value(event, field)
        if value is None:
            missing_fields.append(field)
            components.pop(field, None)
        else:
            components[field] = _canonical_component_value(value)
    return components, tuple(sorted(set(missing_fields)))


def _source_namespace_value(field: str, refs: tuple[SourceRef, ...]) -> Any:
    if field == "source_id":
        return [
            {"kind": ref.kind, "source": ref.source_id}
            for ref in sorted(refs, key=lambda item: (item.kind, item.source_id, item.version))
        ] or None
    if field == "source_version":
        return [
            {"source": ref.source_id, "version": ref.version}
            for ref in sorted(refs, key=lambda item: (item.source_id, item.version))
        ] or None
    if field == "source_kind":
        return sorted({ref.kind for ref in refs}) or None
    return None


def _namespace_field_value(event: dict[str, Any], field: str) -> Any:
    for container_key in ("namespace", "cache_namespace", "kv_namespace"):
        container = event.get(container_key)
        if isinstance(container, dict) and container.get(field) is not None:
            return container[field]
    value = _first_value(event, (field,))
    if value is not None:
        return value
    return None


def _canonical_component_value(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _namespace_key(components: dict[str, str]) -> str:
    payload = json.dumps(components, sort_keys=True, separators=(",", ":"))
    return "nsd-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _expected_refs_for_answer(
    *,
    event: dict[str, Any],
    current_versions: dict[str, SourceRef],
) -> tuple[SourceRef, ...]:
    explicit_refs = tuple(
        _source_refs_from_value(_first_value(event, ("expected_source_refs", "fresh_source_refs")))
    )
    if explicit_refs:
        return explicit_refs
    source_ids = _string_list(_first_value(event, ("source_ids",)))
    refs = [
        current_versions[source_id]
        for source_id in source_ids
        if source_id in current_versions
    ]
    return tuple(refs)


def _source_ref_from_event(event: dict[str, Any]) -> SourceRef | None:
    source_id = _first_string(event, ("source_id", "doc_id", "tool_result_id", "memory_id"))
    version = _first_string(event, ("version", "source_version", "new_version", "doc_version"))
    if source_id is None or version is None:
        return None
    kind = (_first_string(event, ("source_kind", "source_type", "domain")) or "unknown").lower()
    return SourceRef(source_id=source_id, version=version, kind=kind)


def _source_refs_from_event(event: dict[str, Any]) -> list[SourceRef]:
    refs = _source_refs_from_value(_first_value(event, ("source_refs", "depends_on", "provenance")))
    if refs:
        return refs
    source_ref = _source_ref_from_event(event)
    return [source_ref] if source_ref is not None else []


def _stale_source_count(
    stored_refs: tuple[SourceRef, ...],
    expected_refs: tuple[SourceRef, ...],
) -> int:
    expected = {ref.source_id: ref.version for ref in expected_refs}
    return sum(
        1
        for ref in stored_refs
        if expected.get(ref.source_id) is not None and expected[ref.source_id] != ref.version
    )


def _answer_is_stale(event: dict[str, Any]) -> bool:
    expected_refs = tuple(
        _source_refs_from_value(_first_value(event, ("expected_source_refs", "fresh_source_refs")))
    )
    observed_refs = tuple(
        _source_refs_from_value(_first_value(event, ("answer_source_refs", "observed_source_refs")))
    )
    if not expected_refs or not observed_refs:
        return _optional_bool(event.get("stale_answer_observed")) is True
    expected = {ref.source_id: ref.version for ref in expected_refs}
    return any(
        expected.get(ref.source_id) is not None and expected[ref.source_id] != ref.version
        for ref in observed_refs
    )


def _mismatch_fields(
    stored_components: dict[str, str],
    expected_components: dict[str, str],
) -> tuple[str, ...]:
    keys = set(stored_components) | set(expected_components)
    return tuple(
        sorted(key for key in keys if stored_components.get(key) != expected_components.get(key))
    )


def _namespace_stats_from_decisions(
    *,
    decisions: tuple[NamespaceDecision, ...],
    scenario_count: int,
    event_count: int,
    kv_write_count: int,
    answer_event_count: int,
    complete_namespace_count: int,
    partial_namespace_count: int,
) -> NamespaceAuditStats:
    deny_reuse_count = sum(1 for decision in decisions if decision.action == "deny_reuse")
    deny_missing_count = sum(
        1 for decision in decisions if decision.action == "deny_missing_namespace"
    )
    investigate_count = sum(
        1 for decision in decisions if decision.action == "investigate_missing_block"
    )
    allow_count = sum(1 for decision in decisions if decision.action == "allow_reuse")
    return NamespaceAuditStats(
        scenario_count=scenario_count,
        event_count=event_count,
        kv_write_count=kv_write_count,
        answer_event_count=answer_event_count,
        cache_decision_count=len(decisions),
        allow_reuse_count=allow_count,
        deny_reuse_count=deny_reuse_count,
        deny_missing_namespace_count=deny_missing_count,
        investigate_missing_block_count=investigate_count,
        namespace_rotation_count=sum(
            1 for decision in decisions if "source_version" in decision.mismatch_fields
        ),
        stale_hit_denied_count=sum(
            1
            for decision in decisions
            if decision.action == "deny_reuse" and decision.preventable_stale_answer
        ),
        complete_namespace_count=complete_namespace_count,
        partial_namespace_count=partial_namespace_count,
        tokens_denied=sum(
            decision.tokens
            for decision in decisions
            if decision.action in {"deny_reuse", "deny_missing_namespace"}
        ),
    )


def _namespace_status(stats: NamespaceAuditStats) -> NamespaceAuditStatus:
    if stats.stale_hit_denied_count > 0 or stats.deny_reuse_count > 0:
        return "fail"
    if stats.deny_missing_namespace_count > 0 or stats.investigate_missing_block_count > 0:
        return "warn"
    return "pass"


def _namespace_recommendations(stats: NamespaceAuditStats) -> tuple[dict[str, str], ...]:
    if stats.stale_hit_denied_count > 0:
        return (
            {
                "priority": "high",
                "title": "Enforce namespace equality before KV reuse",
                "rationale": (
                    f"{stats.stale_hit_denied_count} stale answer events would have been "
                    "blocked by a source-version namespace rotation."
                ),
            },
        )
    if stats.deny_missing_namespace_count > 0:
        return (
            {
                "priority": "high",
                "title": "Emit all required namespace fields",
                "rationale": (
                    f"{stats.deny_missing_namespace_count} cache decisions could not safely "
                    "reuse because the executable freshness namespace was incomplete."
                ),
            },
        )
    if stats.investigate_missing_block_count > 0:
        return (
            {
                "priority": "medium",
                "title": "Join cache hits to KV write records",
                "rationale": "Some cache hits had no stored namespace record to compare.",
            },
        )
    return (
        {
            "priority": "low",
            "title": "Keep namespace audit in observe mode",
            "rationale": "All cache hits matched their expected current namespace keys.",
        },
    )


def _event_type(event: dict[str, Any]) -> str:
    value = _first_string(event, ("event_type", "type", "kind"))
    return (value or "").strip().lower().replace("-", "_")


def _string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, list):
        return [item for item in (str(item) for item in value) if item]
    return []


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


def _unique_sorted(values: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(sorted(set(values)))


def _safe_label(prefix: str, value: str | None) -> str:
    raw = value.strip() if isinstance(value, str) else ""
    if not raw:
        return f"{prefix}-unknown"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}-{digest}"


def _assert_namespace_audit_artifacts_safe(report: StaleKvNamespaceAuditReport) -> None:
    serialized = "\n".join(path.read_text(encoding="utf-8") for path in report.outputs.values())
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV namespace audit report contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV namespace audit report contains a secret-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV namespace audit report leaked raw text field name: {forbidden}"
            )


def _escape_table(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")
