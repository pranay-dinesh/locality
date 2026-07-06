from __future__ import annotations

import hashlib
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

STALE_KV_GUARD_SIM_SCHEMA = "locality-stale-kv-guard-sim-v1"

GuardSimStatus = Literal["pass", "warn", "fail"]
GuardAction = Literal["reuse", "invalidate", "recompute", "investigate"]


@dataclass(frozen=True)
class _KvBlock:
    block_id: str
    source_refs: tuple[SourceRef, ...]
    tokens: int


@dataclass(frozen=True)
class GuardDecision:
    scenario: str
    request_id: str
    action: GuardAction
    reason: str
    stale_source_count: int
    unknown_block_count: int
    tokens_affected: int
    preventable_stale_answer: bool
    evidence_basis: str


@dataclass(frozen=True)
class GuardSimStats:
    scenario_count: int
    event_count: int
    answer_event_count: int
    cache_decision_count: int
    reuse_decision_count: int
    invalidate_decision_count: int
    recompute_decision_count: int
    investigate_decision_count: int
    stale_cache_decision_count: int
    preventable_stale_answer_count: int
    tokens_invalidated_or_recomputed: int


@dataclass(frozen=True)
class StaleKvGuardSimReport:
    generated_at_utc: str
    status: GuardSimStatus
    trace_path: Path
    resolved_trace_paths: tuple[Path, ...]
    stats: GuardSimStats
    decisions: tuple[GuardDecision, ...]
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


def run_stale_kv_guard_sim(*, trace_path: Path, out_dir: Path) -> StaleKvGuardSimReport:
    """Simulate fail-closed KV freshness decisions without mutating a runtime."""

    report = profile_stale_kv_guard_sim(trace_path=trace_path, out_dir=out_dir)
    write_stale_kv_guard_sim_report(report)
    _assert_guard_sim_artifacts_safe(report)
    return report


def profile_stale_kv_guard_sim(*, trace_path: Path, out_dir: Path) -> StaleKvGuardSimReport:
    resolved_paths = discover_stale_kv_scenarios(trace_path)
    if not resolved_paths:
        raise ValueError("stale KV guard sim path does not contain JSON/JSONL scenarios")
    all_decisions: list[GuardDecision] = []
    event_count = 0
    answer_event_count = 0
    for path in resolved_paths:
        events = _read_json_events(path)
        event_count += len(events)
        scenario_decisions, scenario_answer_count = _simulate_guard_for_events(
            events=events,
            scenario_label=_safe_label("scenario", str(path)),
        )
        answer_event_count += scenario_answer_count
        all_decisions.extend(scenario_decisions)

    stats = _stats_from_decisions(
        decisions=tuple(all_decisions),
        scenario_count=len(resolved_paths),
        event_count=event_count,
        answer_event_count=answer_event_count,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    return StaleKvGuardSimReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=_guard_sim_status(stats),
        trace_path=trace_path,
        resolved_trace_paths=resolved_paths,
        stats=stats,
        decisions=tuple(all_decisions[:200]),
        recommendations=_guard_sim_recommendations(stats),
        evidence={
            "guard_boundary": (
                "This is a read-only fail-closed simulator. It does not mutate provider "
                "state or change runtime cache behavior. A runtime adapter would need to "
                "enforce these invalidate/recompute decisions at cache-hit time."
            ),
            "decision_rule": (
                "Reuse is allowed only when every used KV block has source refs whose "
                "versions match the current source-version table. Stale refs invalidate "
                "or recompute; missing block provenance is investigate."
            ),
            "privacy_boundary": (
                "Reports contain hashed request, source, version, scenario, and KV labels; "
                "prompt, completion, tool-output, local-path, and secret-looking payloads "
                "are not copied into artifacts."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_guard_sim_report.json",
            "markdown": out_dir / "stale_kv_guard_sim_report.md",
        },
    )


def write_stale_kv_guard_sim_report(report: StaleKvGuardSimReport) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_guard_sim_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(render_stale_kv_guard_sim_markdown(report), encoding="utf-8")


def stale_kv_guard_sim_report_to_dict(report: StaleKvGuardSimReport) -> dict[str, Any]:
    return {
        "schema": STALE_KV_GUARD_SIM_SCHEMA,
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
            "scenario_count": report.stats.scenario_count,
            "event_count": report.stats.event_count,
            "answer_event_count": report.stats.answer_event_count,
            "cache_decision_count": report.stats.cache_decision_count,
            "reuse_decision_count": report.stats.reuse_decision_count,
            "invalidate_decision_count": report.stats.invalidate_decision_count,
            "recompute_decision_count": report.stats.recompute_decision_count,
            "investigate_decision_count": report.stats.investigate_decision_count,
            "stale_cache_decision_count": report.stats.stale_cache_decision_count,
            "preventable_stale_answer_count": report.stats.preventable_stale_answer_count,
            "tokens_invalidated_or_recomputed": report.stats.tokens_invalidated_or_recomputed,
        },
        "decisions": [
            {
                "scenario": decision.scenario,
                "request_id": decision.request_id,
                "action": decision.action,
                "reason": decision.reason,
                "stale_source_count": decision.stale_source_count,
                "unknown_block_count": decision.unknown_block_count,
                "tokens_affected": decision.tokens_affected,
                "preventable_stale_answer": decision.preventable_stale_answer,
                "evidence_basis": decision.evidence_basis,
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


def render_stale_kv_guard_sim_markdown(report: StaleKvGuardSimReport) -> str:
    summary = stale_kv_guard_sim_report_to_dict(report)["summary"]
    lines = [
        "# Locality Stale KV Guard Simulation",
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
        "reuse_decision_count",
        "invalidate_decision_count",
        "recompute_decision_count",
        "investigate_decision_count",
        "preventable_stale_answer_count",
        "tokens_invalidated_or_recomputed",
    ):
        lines.append(f"| `{key}` | {summary[key]} |")
    lines.extend(
        [
            "",
            "## Decisions",
            "",
            "| Scenario | Request | Action | Tokens | Reason |",
            "|---|---|---|---:|---|",
        ]
    )
    for decision in report.decisions[:50]:
        lines.append(
            "| {scenario} | {request} | `{action}` | {tokens} | {reason} |".format(
                scenario=_escape_table(decision.scenario),
                request=_escape_table(decision.request_id),
                action=decision.action,
                tokens=decision.tokens_affected,
                reason=_escape_table(decision.reason),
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
            str(report.evidence["guard_boundary"]),
            "",
            str(report.evidence["decision_rule"]),
            "",
            str(report.evidence["privacy_boundary"]),
            "",
        ]
    )
    return "\n".join(lines)


def _simulate_guard_for_events(
    *,
    events: list[dict[str, Any]],
    scenario_label: str,
) -> tuple[list[GuardDecision], int]:
    current_versions: dict[str, str] = {}
    kv_blocks: dict[str, _KvBlock] = {}
    decisions: list[GuardDecision] = []
    answer_event_count = 0

    for event in events:
        event_type = _event_type(event)
        if event_type in {"source", "source_update", "source_version", "source_mutation"}:
            ref = _source_ref_from_event(event)
            if ref is not None:
                current_versions[ref.source_id] = ref.version
            continue
        if event_type in {"kv_write", "cache_write", "kv_block"}:
            block = _kv_block_from_event(event)
            if block is not None:
                kv_blocks[block.block_id] = block
            continue
        if event_type not in {"answer", "llm_answer", "response", "llm_response"}:
            continue

        answer_event_count += 1
        decision = _guard_decision_for_answer(
            event=event,
            scenario_label=scenario_label,
            current_versions=current_versions,
            kv_blocks=kv_blocks,
        )
        if decision is not None:
            decisions.append(decision)

    return decisions, answer_event_count


def _guard_decision_for_answer(
    *,
    event: dict[str, Any],
    scenario_label: str,
    current_versions: dict[str, str],
    kv_blocks: dict[str, _KvBlock],
) -> GuardDecision | None:
    request_id = _first_string(event, ("request_id", "step_id", "span_id"))
    used_blocks = _string_list(_first_value(event, ("used_kv_blocks", "cache_hits")))
    if not used_blocks:
        return None

    stale_refs: list[tuple[str, str, str]] = []
    unknown_blocks = 0
    tokens_affected = 0
    for block_id in used_blocks:
        block = kv_blocks.get(block_id)
        if block is None:
            unknown_blocks += 1
            continue
        tokens_affected += block.tokens
        for ref in block.source_refs:
            current_version = current_versions.get(ref.source_id)
            if current_version is not None and current_version != ref.version:
                stale_refs.append((ref.source_id, current_version, ref.version))

    if stale_refs:
        action: GuardAction = "recompute" if _answer_already_fail_closed(event) else "invalidate"
        reason = (
            f"{len(stale_refs)} used KV source refs lag current source versions; "
            "fail closed before reuse."
        )
        return GuardDecision(
            scenario=scenario_label,
            request_id=_safe_label("request", request_id),
            action=action,
            reason=reason,
            stale_source_count=len(stale_refs),
            unknown_block_count=unknown_blocks,
            tokens_affected=tokens_affected,
            preventable_stale_answer=_answer_is_stale(event),
            evidence_basis="direct_source_version_and_cache_hit",
        )
    if unknown_blocks > 0:
        return GuardDecision(
            scenario=scenario_label,
            request_id=_safe_label("request", request_id),
            action="investigate",
            reason=f"{unknown_blocks} cache hits had no matching KV provenance.",
            stale_source_count=0,
            unknown_block_count=unknown_blocks,
            tokens_affected=tokens_affected,
            preventable_stale_answer=False,
            evidence_basis="missing_kv_block_provenance",
        )
    return GuardDecision(
        scenario=scenario_label,
        request_id=_safe_label("request", request_id),
        action="reuse",
        reason="All used KV source refs match current source versions.",
        stale_source_count=0,
        unknown_block_count=0,
        tokens_affected=tokens_affected,
        preventable_stale_answer=False,
        evidence_basis="direct_source_version_and_cache_hit",
    )


def _source_ref_from_event(event: dict[str, Any]) -> SourceRef | None:
    source_id = _first_string(event, ("source_id", "doc_id", "tool_result_id", "memory_id"))
    version = _first_string(event, ("version", "source_version", "new_version", "doc_version"))
    if source_id is None or version is None:
        return None
    kind = (_first_string(event, ("source_kind", "source_type", "domain")) or "unknown").lower()
    return SourceRef(source_id=source_id, version=version, kind=kind)


def _kv_block_from_event(event: dict[str, Any]) -> _KvBlock | None:
    block_id = _first_string(event, ("kv_block_id", "block_id", "cache_key", "prefix_hash"))
    if block_id is None:
        return None
    return _KvBlock(
        block_id=block_id,
        source_refs=tuple(_source_refs_from_value(_first_value(event, ("source_refs", "provenance")))),
        tokens=_safe_int(
            _first_value(event, ("tokens", "kv_tokens", "cacheable_prefix_tokens", "prompt_tokens"))
        ),
    )


def _answer_already_fail_closed(event: dict[str, Any]) -> bool:
    outcome = (_first_string(event, ("runtime_outcome", "cache_outcome")) or "").lower()
    return outcome in {"fail_closed", "refused", "recomputed", "invalidated"} or _optional_bool(
        event.get("fail_closed")
    ) is True


def _answer_is_stale(event: dict[str, Any]) -> bool:
    expected_refs = _source_refs_from_value(_first_value(event, ("expected_source_refs", "fresh_source_refs")))
    answer_refs = _source_refs_from_value(_first_value(event, ("answer_source_refs", "observed_source_refs")))
    if not expected_refs or not answer_refs:
        return _optional_bool(event.get("stale_answer_observed")) is True
    expected_versions = {ref.source_id: ref.version for ref in expected_refs}
    return any(
        expected_versions.get(ref.source_id) is not None
        and expected_versions[ref.source_id] != ref.version
        for ref in answer_refs
    )


def _stats_from_decisions(
    *,
    decisions: tuple[GuardDecision, ...],
    scenario_count: int,
    event_count: int,
    answer_event_count: int,
) -> GuardSimStats:
    invalidate_count = sum(1 for decision in decisions if decision.action == "invalidate")
    recompute_count = sum(1 for decision in decisions if decision.action == "recompute")
    investigate_count = sum(1 for decision in decisions if decision.action == "investigate")
    reuse_count = sum(1 for decision in decisions if decision.action == "reuse")
    return GuardSimStats(
        scenario_count=scenario_count,
        event_count=event_count,
        answer_event_count=answer_event_count,
        cache_decision_count=len(decisions),
        reuse_decision_count=reuse_count,
        invalidate_decision_count=invalidate_count,
        recompute_decision_count=recompute_count,
        investigate_decision_count=investigate_count,
        stale_cache_decision_count=invalidate_count + recompute_count,
        preventable_stale_answer_count=sum(
            1 for decision in decisions if decision.preventable_stale_answer
        ),
        tokens_invalidated_or_recomputed=sum(
            decision.tokens_affected
            for decision in decisions
            if decision.action in {"invalidate", "recompute"}
        ),
    )


def _guard_sim_status(stats: GuardSimStats) -> GuardSimStatus:
    if stats.invalidate_decision_count > 0 or stats.preventable_stale_answer_count > 0:
        return "fail"
    if stats.recompute_decision_count > 0 or stats.investigate_decision_count > 0:
        return "warn"
    return "pass"


def _guard_sim_recommendations(stats: GuardSimStats) -> tuple[dict[str, str], ...]:
    if stats.invalidate_decision_count > 0:
        return (
            {
                "priority": "high",
                "title": "Enforce fail-closed invalidation",
                "rationale": (
                    f"{stats.invalidate_decision_count} cache-hit decisions would reuse "
                    "KV whose source refs lag current source versions."
                ),
            },
        )
    if stats.investigate_decision_count > 0:
        return (
            {
                "priority": "high",
                "title": "Add KV block provenance",
                "rationale": (
                    f"{stats.investigate_decision_count} cache hits could not be judged "
                    "because the trace lacked matching KV block source refs."
                ),
            },
        )
    if stats.recompute_decision_count > 0:
        return (
            {
                "priority": "medium",
                "title": "Measure fail-closed recompute cost",
                "rationale": "The trace already recomputes stale hits; price that repair path.",
            },
        )
    return (
        {
            "priority": "low",
            "title": "Keep the guard in observe mode",
            "rationale": "All cache-hit decisions in this trace were safe to reuse.",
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


def _safe_label(prefix: str, value: str | None) -> str:
    raw = value.strip() if isinstance(value, str) else ""
    if not raw:
        return f"{prefix}-unknown"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}-{digest}"


def _assert_guard_sim_artifacts_safe(report: StaleKvGuardSimReport) -> None:
    serialized = "\n".join(path.read_text(encoding="utf-8") for path in report.outputs.values())
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV guard sim report contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV guard sim report contains a secret-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(f"stale KV guard sim report leaked raw text field name: {forbidden}")


def _escape_table(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")
