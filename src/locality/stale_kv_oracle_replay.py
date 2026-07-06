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
    _first_string,
    _first_value,
    _read_json_events,
    _safe_int,
    _source_refs_from_value,
    discover_stale_kv_scenarios,
)
from locality.stale_kv_namespace import (
    _escape_table,
    _load_required_namespace_fields,
    _safe_label,
)
from locality.stale_kv_oracle import (
    OracleRequestError,
    StaleKvOracleDecision,
    decide_stale_kv_reuse,
)

STALE_KV_ORACLE_REPLAY_SCHEMA = "locality-stale-kv-oracle-replay-v1"

OracleReplayStatus = Literal["pass", "warn", "fail"]


@dataclass(frozen=True)
class _ReplayBlock:
    block_id: str
    source_refs: tuple[SourceRef, ...]
    namespace: dict[str, Any]
    tokens: int


@dataclass(frozen=True)
class OracleReplayDecision:
    scenario: str
    request_id: str
    kv_block_id: str
    action: str
    enforce: bool
    stale_answer_prevented: bool
    tokens: int
    mismatch_fields: tuple[str, ...]
    missing_fields: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class OracleReplayStats:
    scenario_count: int
    event_count: int
    kv_write_count: int
    answer_event_count: int
    cached_answer_event_count: int
    oracle_decision_count: int
    allow_reuse_count: int
    deny_reuse_count: int
    deny_missing_namespace_count: int
    missing_block_count: int
    oracle_error_count: int
    stale_answer_event_count: int
    stale_answer_prevented_count: int
    tokens_denied: int


@dataclass(frozen=True)
class StaleKvOracleReplayReport:
    generated_at_utc: str
    status: OracleReplayStatus
    trace_path: Path
    contract_path: Path
    resolved_trace_paths: tuple[Path, ...]
    stats: OracleReplayStats
    decisions: tuple[OracleReplayDecision, ...]
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


def run_stale_kv_oracle_replay(
    *,
    trace_path: Path,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvOracleReplayReport:
    """Replay a stale-KV trace through the oracle without writing raw trace payloads."""

    report = profile_stale_kv_oracle_replay(
        trace_path=trace_path,
        contract_path=contract_path,
        out_dir=out_dir,
    )
    write_stale_kv_oracle_replay_report(report)
    _assert_oracle_replay_artifacts_safe(report)
    return report


def profile_stale_kv_oracle_replay(
    *,
    trace_path: Path,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvOracleReplayReport:
    resolved_paths = discover_stale_kv_scenarios(trace_path)
    if not resolved_paths:
        raise ValueError("stale KV oracle replay path does not contain JSON/JSONL scenarios")
    required_fields = _load_required_namespace_fields(contract_path)
    decisions: list[OracleReplayDecision] = []
    event_count = 0
    kv_write_count = 0
    answer_event_count = 0
    cached_answer_event_count = 0
    missing_block_count = 0
    oracle_error_count = 0
    stale_answer_event_count = 0

    for path in resolved_paths:
        events = _read_json_events(path)
        replay = _replay_events(
            events=events,
            required_fields=required_fields,
            scenario_label=_safe_label("scenario", str(path)),
        )
        event_count += len(events)
        kv_write_count += replay["kv_write_count"]
        answer_event_count += replay["answer_event_count"]
        cached_answer_event_count += replay["cached_answer_event_count"]
        missing_block_count += replay["missing_block_count"]
        oracle_error_count += replay["oracle_error_count"]
        stale_answer_event_count += replay["stale_answer_event_count"]
        decisions.extend(replay["decisions"])

    stats = _stats_from_replay(
        decisions=tuple(decisions),
        scenario_count=len(resolved_paths),
        event_count=event_count,
        kv_write_count=kv_write_count,
        answer_event_count=answer_event_count,
        cached_answer_event_count=cached_answer_event_count,
        missing_block_count=missing_block_count,
        oracle_error_count=oracle_error_count,
        stale_answer_event_count=stale_answer_event_count,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    return StaleKvOracleReplayReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=_replay_status(stats),
        trace_path=trace_path,
        contract_path=contract_path,
        resolved_trace_paths=resolved_paths,
        stats=stats,
        decisions=tuple(decisions[:500]),
        recommendations=_replay_recommendations(stats),
        evidence={
            "counterfactual_boundary": (
                "This replay asks what would happen if a runtime adapter called the "
                "stale-KV oracle before each observed cache hit. It does not rewrite the "
                "input trace or mutate any runtime."
            ),
            "privacy_boundary": (
                "Replay artifacts write sanitized oracle decisions only: hashed request/KV "
                "labels, namespace digests, field names, token counts, and aggregate metrics."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_oracle_replay_report.json",
            "markdown": out_dir / "stale_kv_oracle_replay_report.md",
            "decisions_jsonl": out_dir / "stale_kv_oracle_replay_decisions.jsonl",
        },
    )


def write_stale_kv_oracle_replay_report(report: StaleKvOracleReplayReport) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_oracle_replay_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_oracle_replay_markdown(report),
        encoding="utf-8",
    )
    report.outputs["decisions_jsonl"].write_text(
        "\n".join(
            json.dumps(_replay_decision_to_dict(decision), sort_keys=True)
            for decision in report.decisions
        )
        + "\n",
        encoding="utf-8",
    )


def stale_kv_oracle_replay_report_to_dict(
    report: StaleKvOracleReplayReport,
) -> dict[str, Any]:
    return {
        "schema": STALE_KV_ORACLE_REPLAY_SCHEMA,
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
        "summary": {
            "scenario_count": report.stats.scenario_count,
            "event_count": report.stats.event_count,
            "kv_write_count": report.stats.kv_write_count,
            "answer_event_count": report.stats.answer_event_count,
            "cached_answer_event_count": report.stats.cached_answer_event_count,
            "oracle_decision_count": report.stats.oracle_decision_count,
            "allow_reuse_count": report.stats.allow_reuse_count,
            "deny_reuse_count": report.stats.deny_reuse_count,
            "deny_missing_namespace_count": report.stats.deny_missing_namespace_count,
            "missing_block_count": report.stats.missing_block_count,
            "oracle_error_count": report.stats.oracle_error_count,
            "stale_answer_event_count": report.stats.stale_answer_event_count,
            "stale_answer_prevented_count": report.stats.stale_answer_prevented_count,
            "tokens_denied": report.stats.tokens_denied,
        },
        "decisions": [_replay_decision_to_dict(decision) for decision in report.decisions],
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_oracle_replay_markdown(report: StaleKvOracleReplayReport) -> str:
    summary = stale_kv_oracle_replay_report_to_dict(report)["summary"]
    lines = [
        "# Locality Stale KV Oracle Replay",
        "",
        f"Status: `{report.status}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for key in (
        "oracle_decision_count",
        "allow_reuse_count",
        "deny_reuse_count",
        "deny_missing_namespace_count",
        "stale_answer_event_count",
        "stale_answer_prevented_count",
        "tokens_denied",
    ):
        lines.append(f"| `{key}` | {summary[key]} |")
    lines.extend(
        [
            "",
            "## Decisions",
            "",
            "| Scenario | Request | KV Block | Action | Prevented Stale Answer | Tokens |",
            "|---|---|---|---|---|---:|",
        ]
    )
    for decision in report.decisions[:80]:
        lines.append(
            "| {scenario} | {request} | {block} | `{action}` | {prevented} | {tokens} |".format(
                scenario=_escape_table(decision.scenario),
                request=_escape_table(decision.request_id),
                block=_escape_table(decision.kv_block_id),
                action=decision.action,
                prevented="yes" if decision.stale_answer_prevented else "no",
                tokens=decision.tokens,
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
            str(report.evidence["counterfactual_boundary"]),
            "",
            str(report.evidence["privacy_boundary"]),
            "",
        ]
    )
    return "\n".join(lines)


def _replay_events(
    *,
    events: list[dict[str, Any]],
    required_fields: tuple[str, ...],
    scenario_label: str,
) -> dict[str, Any]:
    blocks: dict[str, _ReplayBlock] = {}
    current_versions: dict[str, SourceRef] = {}
    decisions: list[OracleReplayDecision] = []
    kv_write_count = 0
    answer_event_count = 0
    cached_answer_event_count = 0
    missing_block_count = 0
    oracle_error_count = 0
    stale_answer_event_count = 0

    for event in events:
        event_type = _event_type(event)
        if event_type in {"source", "source_update", "source_version", "source_mutation"}:
            ref = _source_ref_from_event(event)
            if ref is not None:
                current_versions[ref.source_id] = ref
            continue
        if event_type in {"kv_write", "cache_write", "kv_block"}:
            kv_write_count += 1
            block = _block_from_event(event)
            if block is not None:
                blocks[block.block_id] = block
            continue
        if event_type not in {"answer", "llm_answer", "response", "llm_response"}:
            continue

        answer_event_count += 1
        used_blocks = _string_list(_first_value(event, ("used_kv_blocks", "cache_hits")))
        if not used_blocks:
            continue
        cached_answer_event_count += 1
        answer_is_stale = _answer_is_stale(event)
        if answer_is_stale:
            stale_answer_event_count += 1
        expected_refs = _expected_refs(event=event, current_versions=current_versions)
        for block_id in used_blocks:
            block = blocks.get(block_id)
            if block is None:
                missing_block_count += 1
                decisions.append(
                    OracleReplayDecision(
                        scenario=scenario_label,
                        request_id=_safe_label(
                            "request",
                            _first_string(event, ("request_id", "step_id", "span_id")),
                        ),
                        kv_block_id=_safe_label("kv", block_id),
                        action="oracle_error_missing_block",
                        enforce=True,
                        stale_answer_prevented=False,
                        tokens=0,
                        mismatch_fields=(),
                        missing_fields=("kv_block_id",),
                        reason="Cache hit had no matching KV write record.",
                    )
                )
                continue
            try:
                oracle_decision = decide_stale_kv_reuse(
                    _oracle_payload_for_answer(
                        event=event,
                        block=block,
                        expected_refs=expected_refs,
                    ),
                    required_fields=required_fields,
                )
            except (OracleRequestError, ValueError):
                oracle_error_count += 1
                continue
            decisions.append(
                _replay_decision_from_oracle(
                    scenario_label=scenario_label,
                    oracle_decision=oracle_decision,
                    answer_is_stale=answer_is_stale,
                )
            )

    return {
        "decisions": decisions,
        "kv_write_count": kv_write_count,
        "answer_event_count": answer_event_count,
        "cached_answer_event_count": cached_answer_event_count,
        "missing_block_count": missing_block_count,
        "oracle_error_count": oracle_error_count,
        "stale_answer_event_count": stale_answer_event_count,
    }


def _oracle_payload_for_answer(
    *,
    event: dict[str, Any],
    block: _ReplayBlock,
    expected_refs: tuple[SourceRef, ...],
) -> dict[str, Any]:
    expected_block_refs = _expected_block_refs(block.source_refs, expected_refs)
    return {
        "request_id": _first_string(event, ("request_id", "step_id", "span_id")),
        "kv_block_id": block.block_id,
        "tokens": block.tokens,
        "stored_namespace": block.namespace,
        "expected_namespace": _namespace_from_event(event),
        "stored_source_refs": [_source_ref_to_dict(ref) for ref in block.source_refs],
        "expected_source_refs": [_source_ref_to_dict(ref) for ref in expected_block_refs],
    }


def _replay_decision_from_oracle(
    *,
    scenario_label: str,
    oracle_decision: StaleKvOracleDecision,
    answer_is_stale: bool,
) -> OracleReplayDecision:
    return OracleReplayDecision(
        scenario=scenario_label,
        request_id=oracle_decision.request_id,
        kv_block_id=oracle_decision.kv_block_id,
        action=oracle_decision.action,
        enforce=oracle_decision.enforce,
        stale_answer_prevented=answer_is_stale and oracle_decision.enforce,
        tokens=oracle_decision.tokens,
        mismatch_fields=oracle_decision.mismatch_fields,
        missing_fields=oracle_decision.missing_fields,
        reason=oracle_decision.reason,
    )


def _block_from_event(event: dict[str, Any]) -> _ReplayBlock | None:
    block_id = _first_string(event, ("kv_block_id", "block_id", "cache_key", "prefix_hash"))
    if block_id is None:
        return None
    return _ReplayBlock(
        block_id=block_id,
        source_refs=tuple(_source_refs_from_event(event)),
        namespace=_namespace_from_event(event),
        tokens=_safe_int(
            _first_value(event, ("tokens", "kv_tokens", "cacheable_prefix_tokens", "prompt_tokens"))
        ),
    )


def _namespace_from_event(event: dict[str, Any]) -> dict[str, Any]:
    for key in ("namespace", "cache_namespace", "kv_namespace"):
        value = event.get(key)
        if isinstance(value, dict):
            return value
    return {}


def _source_refs_from_event(event: dict[str, Any]) -> list[SourceRef]:
    refs = _source_refs_from_value(_first_value(event, ("source_refs", "depends_on", "provenance")))
    if refs:
        return refs
    ref = _source_ref_from_event(event)
    return [ref] if ref is not None else []


def _source_ref_from_event(event: dict[str, Any]) -> SourceRef | None:
    source_id = _first_string(event, ("source_id", "doc_id", "tool_result_id", "memory_id"))
    version = _first_string(event, ("version", "source_version", "new_version", "doc_version"))
    if source_id is None or version is None:
        return None
    kind = (_first_string(event, ("source_kind", "source_type", "domain")) or "unknown").lower()
    return SourceRef(source_id=source_id, version=version, kind=kind)


def _expected_refs(
    *,
    event: dict[str, Any],
    current_versions: dict[str, SourceRef],
) -> tuple[SourceRef, ...]:
    explicit = tuple(
        _source_refs_from_value(_first_value(event, ("expected_source_refs", "fresh_source_refs")))
    )
    if explicit:
        return explicit
    source_ids = _string_list(_first_value(event, ("source_ids",)))
    return tuple(current_versions[source_id] for source_id in source_ids if source_id in current_versions)


def _expected_block_refs(
    stored_refs: tuple[SourceRef, ...],
    expected_refs: tuple[SourceRef, ...],
) -> tuple[SourceRef, ...]:
    expected_by_source = {ref.source_id: ref for ref in expected_refs}
    return tuple(expected_by_source.get(ref.source_id, ref) for ref in stored_refs) or expected_refs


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


def _source_ref_to_dict(ref: SourceRef) -> dict[str, str]:
    return {
        "source_id": ref.source_id,
        "source_kind": ref.kind,
        "version": ref.version,
    }


def _stats_from_replay(
    *,
    decisions: tuple[OracleReplayDecision, ...],
    scenario_count: int,
    event_count: int,
    kv_write_count: int,
    answer_event_count: int,
    cached_answer_event_count: int,
    missing_block_count: int,
    oracle_error_count: int,
    stale_answer_event_count: int,
) -> OracleReplayStats:
    return OracleReplayStats(
        scenario_count=scenario_count,
        event_count=event_count,
        kv_write_count=kv_write_count,
        answer_event_count=answer_event_count,
        cached_answer_event_count=cached_answer_event_count,
        oracle_decision_count=len(decisions),
        allow_reuse_count=sum(1 for decision in decisions if decision.action == "allow_reuse"),
        deny_reuse_count=sum(1 for decision in decisions if decision.action == "deny_reuse"),
        deny_missing_namespace_count=sum(
            1 for decision in decisions if decision.action == "deny_missing_namespace"
        ),
        missing_block_count=missing_block_count,
        oracle_error_count=oracle_error_count,
        stale_answer_event_count=stale_answer_event_count,
        stale_answer_prevented_count=sum(
            1 for decision in decisions if decision.stale_answer_prevented
        ),
        tokens_denied=sum(decision.tokens for decision in decisions if decision.enforce),
    )


def _replay_status(stats: OracleReplayStats) -> OracleReplayStatus:
    if stats.stale_answer_prevented_count > 0 or stats.deny_reuse_count > 0:
        return "fail"
    if (
        stats.deny_missing_namespace_count > 0
        or stats.missing_block_count > 0
        or stats.oracle_error_count > 0
    ):
        return "warn"
    return "pass"


def _replay_recommendations(stats: OracleReplayStats) -> tuple[dict[str, str], ...]:
    if stats.stale_answer_prevented_count > 0:
        return (
            {
                "priority": "high",
                "title": "Prototype oracle enforcement in a runtime adapter",
                "rationale": (
                    f"{stats.stale_answer_prevented_count} stale answer events would have "
                    "been denied or recomputed by the oracle before KV reuse."
                ),
            },
        )
    if stats.deny_missing_namespace_count > 0:
        return (
            {
                "priority": "high",
                "title": "Emit complete namespace fields before enforcement",
                "rationale": (
                    f"{stats.deny_missing_namespace_count} cache hits failed closed because "
                    "namespace evidence was incomplete."
                ),
            },
        )
    return (
        {
            "priority": "low",
            "title": "Keep oracle replay in observe mode",
            "rationale": "No stale answers were preventable in this replay.",
        },
    )


def _replay_decision_to_dict(decision: OracleReplayDecision) -> dict[str, Any]:
    return {
        "scenario": decision.scenario,
        "request_id": decision.request_id,
        "kv_block_id": decision.kv_block_id,
        "action": decision.action,
        "enforce": decision.enforce,
        "stale_answer_prevented": decision.stale_answer_prevented,
        "tokens": decision.tokens,
        "mismatch_fields": list(decision.mismatch_fields),
        "missing_fields": list(decision.missing_fields),
        "reason": decision.reason,
    }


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


def _assert_oracle_replay_artifacts_safe(report: StaleKvOracleReplayReport) -> None:
    serialized = "\n".join(path.read_text(encoding="utf-8") for path in report.outputs.values())
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV oracle replay report contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV oracle replay report contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV oracle replay report leaked raw text field name: {forbidden}"
            )
