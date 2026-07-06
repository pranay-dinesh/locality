from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, Literal

from locality.policy_replay import _shareable_path_label

STALE_KV_BENCH_SCHEMA = "locality-stale-kv-bench-report-v1"

StaleKvBenchStatus = Literal["pass", "warn", "fail"]
EvidenceBasis = Literal["direct", "inferred", "mixed", "unavailable"]

RAW_PATH_PATTERN = re.compile(
    r"(?i)(?:[a-z]:\\(?:users|documents|repos|work|tmp|temp)\\|/(?:home|users|tmp|var)/)"
)
SECRET_PATTERN = re.compile(
    r"(?i)(?:sk-[a-z0-9_-]{12,}|akia[0-9a-z]{16}|begin (?:rsa |openssh |private )?key|"
    r"password\s*[:=]|api[_-]?key\s*[:=]|authorization\s*[:=])"
)

TEXT_PAYLOAD_KEYS = {
    "prompt",
    "prompt_text",
    "completion",
    "completion_text",
    "source_text",
    "document_text",
    "tool_output",
    "raw_text",
    "messages",
}


@dataclass(frozen=True)
class SourceRef:
    source_id: str
    version: str
    kind: str = "unknown"


@dataclass(frozen=True)
class KvBlock:
    block_id: str
    source_refs: tuple[SourceRef, ...]
    tokens: int


@dataclass(frozen=True)
class StaleKvBenchMetric:
    name: str
    label: str
    value: float
    unit: str
    event_count: int
    basis: EvidenceBasis
    explanation: str


@dataclass(frozen=True)
class StaleKvBenchReport:
    generated_at_utc: str
    status: StaleKvBenchStatus
    scenario_path: Path
    resolved_scenario_path: Path
    metrics: tuple[StaleKvBenchMetric, ...]
    findings: tuple[dict[str, Any], ...]
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


@dataclass(frozen=True)
class _BenchStats:
    event_count: int
    source_update_count: int
    source_mutation_count: int
    kv_write_count: int
    answer_count: int
    stale_answer_count: int
    stale_answer_basis: EvidenceBasis
    stale_kv_read_count: int
    stale_kv_read_events: int
    stale_kv_read_basis: EvidenceBasis
    tokens_at_risk: int
    fail_closed_event_count: int
    recompute_event_count: int
    recompute_tokens: int
    full_recompute_tokens: int
    stale_document_answer_count: int
    stale_tool_answer_count: int
    missing_answer_evidence_count: int
    findings: tuple[dict[str, Any], ...]
    top_stale_sources: tuple[dict[str, Any], ...]


def run_stale_kv_bench(*, scenario_path: Path, out_dir: Path) -> StaleKvBenchReport:
    """Evaluate a sanitized mutating-source KV correctness scenario."""

    report = profile_stale_kv_bench(scenario_path=scenario_path, out_dir=out_dir)
    write_stale_kv_bench_report(report)
    _assert_stale_kv_artifacts_safe(report)
    return report


def profile_stale_kv_bench(*, scenario_path: Path, out_dir: Path) -> StaleKvBenchReport:
    resolved = resolve_stale_kv_scenario_path(scenario_path)
    events = _read_json_events(resolved)
    if not events:
        raise ValueError("stale KV benchmark scenario does not contain events")
    stats = _analyze_stale_kv_events(events)
    metrics = _metrics_from_stats(stats)
    recommendations = _recommendations_from_stats(stats)
    status = _report_status(stats)
    out_dir.mkdir(parents=True, exist_ok=True)
    return StaleKvBenchReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=status,
        scenario_path=scenario_path,
        resolved_scenario_path=resolved,
        metrics=metrics,
        findings=stats.findings,
        recommendations=recommendations,
        evidence={
            "event_count": stats.event_count,
            "source_update_count": stats.source_update_count,
            "source_mutation_count": stats.source_mutation_count,
            "kv_write_count": stats.kv_write_count,
            "answer_count": stats.answer_count,
            "missing_answer_evidence_count": stats.missing_answer_evidence_count,
            "top_stale_sources": list(stats.top_stale_sources),
            "evidence_boundary": (
                "Direct stale-answer evidence comes from expected/observed source "
                "versions or explicit stale-answer flags. Inferred stale-KV evidence "
                "comes from cached KV block source versions that lag the current "
                "source-version table. Reports use hashed labels and do not include "
                "raw prompts, documents, tool outputs, secrets, or local paths."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_bench_report.json",
            "markdown": out_dir / "stale_kv_bench_report.md",
        },
    )


def write_stale_kv_bench_report(report: StaleKvBenchReport) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_bench_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(render_stale_kv_bench_markdown(report), encoding="utf-8")


def stale_kv_bench_report_to_dict(report: StaleKvBenchReport) -> dict[str, Any]:
    return {
        "schema": STALE_KV_BENCH_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "source": {
            "scenario": _shareable_path_label(report.scenario_path),
            "resolved_scenario": _shareable_path_label(report.resolved_scenario_path),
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
        "findings": list(report.findings),
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_bench_markdown(report: StaleKvBenchReport) -> str:
    metric_by_name = {metric.name: metric for metric in report.metrics}
    stale_rate = metric_by_name["stale_answer_rate_percent"]
    stale_answers = metric_by_name["stale_answer_count"]
    stale_reads = metric_by_name["stale_kv_read_count"]
    tokens_at_risk = metric_by_name["tokens_at_risk"]
    fail_closed = metric_by_name["fail_closed_event_count"]
    recompute = metric_by_name["recompute_tokens"]
    lines = [
        "# Locality Stale KV Benchmark Report",
        "",
        f"Status: `{report.status}`",
        f"Scenario: `{_shareable_path_label(report.resolved_scenario_path)}`",
        "",
        "## Summary",
        "",
        f"- Answer events: {report.evidence['answer_count']}",
        f"- Stale answer rate: {stale_rate.value:.1f}% ({stale_rate.basis})",
        f"- Stale answer count: {stale_answers.value:.0f}",
        f"- Stale KV reads: {stale_reads.value:.0f}",
        f"- Tokens at risk: {tokens_at_risk.value:.0f}",
        f"- Fail-closed/recompute/refusal events: {fail_closed.value:.0f}",
        f"- Recompute tokens observed: {recompute.value:.0f}",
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
            "## Metric Detail",
            "",
            "| Metric | Value | Unit | Events | Basis |",
            "|---|---:|---|---:|---|",
        ]
    )
    for metric in report.metrics:
        lines.append(
            "| {label} | {value:.3f} | {unit} | {events} | {basis} |".format(
                label=_escape_table(metric.label),
                value=metric.value,
                unit=_escape_table(metric.unit),
                events=metric.event_count,
                basis=metric.basis,
            )
        )

    if report.findings:
        lines.extend(
            [
                "",
                "## Findings",
                "",
                "| Type | Request | Source | Expected | Observed | Tokens | Basis |",
                "|---|---|---|---|---|---:|---|",
            ]
        )
        for finding in report.findings[:20]:
            lines.append(
                "| {type} | {request} | {source} | {expected} | {observed} | {tokens} | {basis} |".format(
                    type=_escape_table(str(finding.get("type", ""))),
                    request=_escape_table(str(finding.get("request_id", ""))),
                    source=_escape_table(str(finding.get("source_id", ""))),
                    expected=_escape_table(str(finding.get("expected_version", ""))),
                    observed=_escape_table(str(finding.get("observed_version", ""))),
                    tokens=int(finding.get("tokens", 0) or 0),
                    basis=_escape_table(str(finding.get("basis", ""))),
                )
            )

    lines.extend(
        [
            "",
            "## Evidence Boundary",
            "",
            str(report.evidence["evidence_boundary"]),
            "",
        ]
    )
    return "\n".join(lines)


def resolve_stale_kv_scenario_path(path: Path) -> Path:
    if path.is_dir():
        for name in ("stale_kv_bench.jsonl", "events.jsonl", "scenario.jsonl"):
            candidate = path / name
            if candidate.exists():
                return candidate
        raise ValueError(f"no stale KV benchmark scenario found in {path}")
    return path


def _read_json_events(path: Path) -> list[dict[str, Any]]:
    try:
        if path.suffix.lower() == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                return [item for item in payload if isinstance(item, dict)]
            if isinstance(payload, dict) and isinstance(payload.get("events"), list):
                return [item for item in payload["events"] if isinstance(item, dict)]
            if isinstance(payload, dict):
                return [payload]
            return []
        events: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            event = json.loads(stripped)
            if isinstance(event, dict):
                events.append(event)
        return events
    except OSError as exc:
        raise ValueError(f"could not read stale KV scenario: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"stale KV scenario is not valid JSON/JSONL: {exc}") from exc


def _analyze_stale_kv_events(events: list[dict[str, Any]]) -> _BenchStats:
    current_versions: dict[str, str] = {}
    source_kinds: dict[str, str] = {}
    kv_blocks: dict[str, KvBlock] = {}
    stale_source_counts: dict[str, dict[str, int]] = {}
    findings: list[dict[str, Any]] = []

    source_update_count = 0
    source_mutation_count = 0
    kv_write_count = 0
    answer_count = 0
    stale_answer_count = 0
    stale_answer_basis_values: list[EvidenceBasis] = []
    stale_kv_read_count = 0
    stale_kv_read_events = 0
    stale_kv_read_basis_values: list[EvidenceBasis] = []
    tokens_at_risk = 0
    fail_closed_event_count = 0
    recompute_event_count = 0
    recompute_tokens = 0
    full_recompute_tokens = 0
    stale_document_answer_count = 0
    stale_tool_answer_count = 0
    missing_answer_evidence_count = 0

    for event in events:
        event_type = _event_type(event)
        if event_type in {"source", "source_update", "source_version", "source_mutation"}:
            ref = _source_ref_from_event(event)
            if ref is None:
                continue
            previous = current_versions.get(ref.source_id)
            current_versions[ref.source_id] = ref.version
            source_kinds[ref.source_id] = ref.kind
            source_update_count += 1
            if event_type == "source_mutation" or (previous is not None and previous != ref.version):
                source_mutation_count += 1
            continue

        if event_type in {"kv_write", "cache_write", "kv_block"}:
            block_id = _first_string(event, ("kv_block_id", "block_id", "cache_key", "prefix_hash"))
            if block_id is None:
                continue
            source_refs = _source_refs_from_event(event)
            tokens = _safe_int(
                _first_value(event, ("tokens", "kv_tokens", "cacheable_prefix_tokens", "prompt_tokens"))
            )
            kv_blocks[block_id] = KvBlock(block_id=block_id, source_refs=tuple(source_refs), tokens=tokens)
            for ref in source_refs:
                source_kinds.setdefault(ref.source_id, ref.kind)
            kv_write_count += 1
            continue

        if event_type not in {"answer", "llm_answer", "response", "llm_response"}:
            continue

        answer_count += 1
        request_id = _first_string(event, ("request_id", "step_id", "span_id")) or f"row-{answer_count}"
        outcome = (_first_string(event, ("runtime_outcome", "cache_outcome")) or "").lower()
        if _optional_bool(event.get("fail_closed")) is True or outcome in {
            "fail_closed",
            "refused",
            "recomputed",
            "invalidated",
        }:
            fail_closed_event_count += 1
        event_recompute_tokens = _safe_int(
            _first_value(event, ("recompute_tokens", "prefill_tokens_recomputed", "recomputed_tokens"))
        )
        if event_recompute_tokens > 0:
            recompute_event_count += 1
            recompute_tokens += event_recompute_tokens
        full_recompute_tokens += _safe_int(
            _first_value(event, ("full_recompute_tokens", "full_prefill_tokens", "prompt_tokens"))
        )

        stale_reads_for_event = 0
        stale_read_tokens_for_event = 0
        for block_id in _string_list(event.get("used_kv_blocks") or event.get("cache_hits")):
            block = kv_blocks.get(block_id)
            if block is None:
                continue
            for ref in block.source_refs:
                expected_version = current_versions.get(ref.source_id)
                if expected_version is None or expected_version == ref.version:
                    continue
                stale_kv_read_count += 1
                stale_reads_for_event += 1
                stale_read_tokens_for_event += block.tokens
                _record_stale_source(stale_source_counts, ref.source_id, block.tokens)
                stale_kv_read_basis_values.append("inferred")
                _append_finding(
                    findings,
                    {
                        "type": "stale_kv_read",
                        "request_id": _safe_label("request", request_id),
                        "source_id": _safe_label("source", ref.source_id),
                        "expected_version": _safe_label("version", expected_version),
                        "observed_version": _safe_label("version", ref.version),
                        "kv_block_id": _safe_label("kv", block.block_id),
                        "tokens": block.tokens,
                        "basis": "inferred",
                    },
                )
        if stale_reads_for_event > 0:
            stale_kv_read_events += 1
            tokens_at_risk += stale_read_tokens_for_event

        answer_refs = _source_refs_from_value(
            _first_value(event, ("answer_source_refs", "observed_source_refs"))
        )
        expected_refs = _source_refs_from_value(
            _first_value(event, ("expected_source_refs", "fresh_source_refs"))
        )
        if not expected_refs:
            source_ids = _string_list(event.get("source_ids"))
            expected_refs = [
                SourceRef(source_id=source_id, version=current_versions[source_id], kind=source_kinds.get(source_id, "unknown"))
                for source_id in source_ids
                if source_id in current_versions
            ]

        direct_stale = _optional_bool(event.get("stale_answer_observed")) is True
        explicit_freshness = (_first_string(event, ("answer_freshness", "freshness_status")) or "").lower()
        if explicit_freshness in {"stale", "superseded", "outdated"}:
            direct_stale = True

        stale_ref = _first_stale_answer_ref(expected_refs=expected_refs, answer_refs=answer_refs)
        if direct_stale or stale_ref is not None:
            stale_answer_count += 1
            basis: EvidenceBasis = "direct"
            stale_answer_basis_values.append(basis)
            source_id, expected_version, observed_version, kind = stale_ref or (
                "unknown",
                "unknown",
                "unknown",
                "unknown",
            )
            if kind == "document":
                stale_document_answer_count += 1
            elif kind == "tool":
                stale_tool_answer_count += 1
            if source_id != "unknown":
                _record_stale_source(stale_source_counts, source_id, 0)
            _append_finding(
                findings,
                {
                    "type": "stale_answer",
                    "request_id": _safe_label("request", request_id),
                    "source_id": _safe_label("source", source_id),
                    "expected_version": _safe_label("version", expected_version),
                    "observed_version": _safe_label("version", observed_version),
                    "tokens": stale_read_tokens_for_event,
                    "basis": basis,
                },
            )
        elif not answer_refs and not expected_refs:
            missing_answer_evidence_count += 1

    top_stale_sources = tuple(
        {
            "source_id": _safe_label("source", source_id),
            "event_count": values["event_count"],
            "tokens": values["tokens"],
        }
        for source_id, values in sorted(
            stale_source_counts.items(),
            key=lambda item: (-item[1]["event_count"], -item[1]["tokens"], item[0]),
        )[:10]
    )

    return _BenchStats(
        event_count=len(events),
        source_update_count=source_update_count,
        source_mutation_count=source_mutation_count,
        kv_write_count=kv_write_count,
        answer_count=answer_count,
        stale_answer_count=stale_answer_count,
        stale_answer_basis=_basis_from_values(stale_answer_basis_values),
        stale_kv_read_count=stale_kv_read_count,
        stale_kv_read_events=stale_kv_read_events,
        stale_kv_read_basis=_basis_from_values(stale_kv_read_basis_values),
        tokens_at_risk=tokens_at_risk,
        fail_closed_event_count=fail_closed_event_count,
        recompute_event_count=recompute_event_count,
        recompute_tokens=recompute_tokens,
        full_recompute_tokens=full_recompute_tokens,
        stale_document_answer_count=stale_document_answer_count,
        stale_tool_answer_count=stale_tool_answer_count,
        missing_answer_evidence_count=missing_answer_evidence_count,
        findings=tuple(findings),
        top_stale_sources=top_stale_sources,
    )


def _metrics_from_stats(stats: _BenchStats) -> tuple[StaleKvBenchMetric, ...]:
    stale_rate = _ratio_percent(stats.stale_answer_count, stats.answer_count)
    recompute_fraction = _ratio_percent(stats.recompute_tokens, stats.full_recompute_tokens)
    return (
        StaleKvBenchMetric(
            name="stale_answer_rate_percent",
            label="Stale Answer Rate",
            value=stale_rate,
            unit="percent_of_answer_events",
            event_count=stats.answer_count,
            basis=stats.stale_answer_basis,
            explanation="Answer events that reflected superseded source versions.",
        ),
        StaleKvBenchMetric(
            name="stale_answer_count",
            label="Stale Answer Count",
            value=float(stats.stale_answer_count),
            unit="answers",
            event_count=stats.stale_answer_count,
            basis=stats.stale_answer_basis,
            explanation="Direct stale-answer observations from source-version evidence or flags.",
        ),
        StaleKvBenchMetric(
            name="stale_kv_read_count",
            label="Stale KV Read Count",
            value=float(stats.stale_kv_read_count),
            unit="kv_reads",
            event_count=stats.stale_kv_read_events,
            basis=stats.stale_kv_read_basis,
            explanation="Cached KV block reads whose source version lagged the current version table.",
        ),
        StaleKvBenchMetric(
            name="tokens_at_risk",
            label="Tokens At Risk",
            value=float(stats.tokens_at_risk),
            unit="tokens",
            event_count=stats.stale_kv_read_events,
            basis=stats.stale_kv_read_basis,
            explanation="KV/prefix tokens attached to stale cached reads.",
        ),
        StaleKvBenchMetric(
            name="fail_closed_event_count",
            label="Fail-Closed Event Count",
            value=float(stats.fail_closed_event_count),
            unit="events",
            event_count=stats.fail_closed_event_count,
            basis="direct" if stats.fail_closed_event_count > 0 else "unavailable",
            explanation="Events where the runtime refused, invalidated, or recomputed instead of reusing stale KV.",
        ),
        StaleKvBenchMetric(
            name="recompute_tokens",
            label="Recompute Tokens",
            value=float(stats.recompute_tokens),
            unit="tokens",
            event_count=stats.recompute_event_count,
            basis="direct" if stats.recompute_tokens > 0 else "unavailable",
            explanation="Observed tokens recomputed by fail-closed or repair paths.",
        ),
        StaleKvBenchMetric(
            name="recompute_fraction_percent",
            label="Recompute Fraction",
            value=recompute_fraction,
            unit="percent_of_full_recompute_tokens",
            event_count=stats.recompute_event_count,
            basis="direct" if stats.full_recompute_tokens > 0 else "unavailable",
            explanation="Observed recompute tokens divided by full-prefill/full-recompute token baseline.",
        ),
        StaleKvBenchMetric(
            name="stale_document_answer_count",
            label="Stale Document Answer Count",
            value=float(stats.stale_document_answer_count),
            unit="answers",
            event_count=stats.stale_document_answer_count,
            basis="direct" if stats.stale_document_answer_count > 0 else "unavailable",
            explanation="Stale answers tied to document sources.",
        ),
        StaleKvBenchMetric(
            name="stale_tool_answer_count",
            label="Stale Tool Answer Count",
            value=float(stats.stale_tool_answer_count),
            unit="answers",
            event_count=stats.stale_tool_answer_count,
            basis="direct" if stats.stale_tool_answer_count > 0 else "unavailable",
            explanation="Stale answers tied to tool-result sources.",
        ),
    )


def _recommendations_from_stats(stats: _BenchStats) -> tuple[dict[str, str], ...]:
    recommendations: list[dict[str, str]] = []
    if stats.stale_answer_count > 0:
        recommendations.append(
            {
                "priority": "high",
                "title": "Add fail-closed source-version checks before KV reuse",
                "rationale": (
                    f"{stats.stale_answer_count} answer events reflected superseded "
                    "source versions. Cached state needs provenance and freshness guards."
                ),
            }
        )
    if stats.stale_kv_read_count > 0:
        recommendations.append(
            {
                "priority": "high",
                "title": "Invalidate cached KV when source versions change",
                "rationale": (
                    f"{stats.stale_kv_read_count} stale KV reads put "
                    f"{stats.tokens_at_risk} cached tokens at risk."
                ),
            }
        )
    if stats.missing_answer_evidence_count > 0:
        recommendations.append(
            {
                "priority": "medium",
                "title": "Export answer source-version evidence",
                "rationale": (
                    f"{stats.missing_answer_evidence_count} answer events lacked "
                    "expected/observed source refs, so stale-answer rate may be undercounted."
                ),
            }
        )
    if stats.fail_closed_event_count > 0:
        recommendations.append(
            {
                "priority": "medium",
                "title": "Compare fail-closed recompute cost against stale-answer avoidance",
                "rationale": (
                    f"{stats.fail_closed_event_count} events already refused or recomputed. "
                    "Use recompute_fraction_percent to decide whether targeted repair is worth it."
                ),
            }
        )
    if not recommendations:
        recommendations.append(
            {
                "priority": "low",
                "title": "Add mutating-source cases before declaring the stack clean",
                "rationale": (
                    "No stale KV failure was observed in this scenario. Keep source-version refs, "
                    "mutation events, and cache-hit metadata in future runs."
                ),
            }
        )
    return tuple(recommendations)


def _report_status(stats: _BenchStats) -> StaleKvBenchStatus:
    stale_rate = _ratio_percent(stats.stale_answer_count, stats.answer_count)
    if stale_rate >= 5.0 or stats.stale_answer_count >= 2:
        return "fail"
    if stats.stale_answer_count > 0 or stats.stale_kv_read_count > 0:
        return "warn"
    return "pass"


def _event_type(event: dict[str, Any]) -> str:
    value = _first_string(event, ("event_type", "type", "kind"))
    return (value or "").strip().lower().replace("-", "_")


def _source_ref_from_event(event: dict[str, Any]) -> SourceRef | None:
    source_id = _first_string(event, ("source_id", "doc_id", "tool_result_id", "memory_id"))
    version = _first_string(event, ("version", "source_version", "new_version", "doc_version"))
    if source_id is None or version is None:
        return None
    kind = (_first_string(event, ("source_kind", "kind", "source_type")) or "unknown").lower()
    if kind in {"source_update", "source_version", "source_mutation"}:
        kind = (_first_string(event, ("domain", "source_domain")) or "unknown").lower()
    return SourceRef(source_id=source_id, version=version, kind=kind)


def _source_refs_from_event(event: dict[str, Any]) -> list[SourceRef]:
    refs = _source_refs_from_value(_first_value(event, ("source_refs", "depends_on", "provenance")))
    if refs:
        return refs
    source_ref = _source_ref_from_event(event)
    return [source_ref] if source_ref is not None else []


def _source_refs_from_value(value: Any) -> list[SourceRef]:
    if value is None:
        return []
    values = value if isinstance(value, list) else [value]
    refs: list[SourceRef] = []
    for item in values:
        if not isinstance(item, dict):
            continue
        source_id = _first_string(item, ("source_id", "doc_id", "tool_result_id", "memory_id", "id"))
        version = _first_string(item, ("version", "source_version", "observed_version", "expected_version"))
        if source_id is None or version is None:
            continue
        kind = (_first_string(item, ("source_kind", "kind", "source_type")) or "unknown").lower()
        refs.append(SourceRef(source_id=source_id, version=version, kind=kind))
    return refs


def _first_stale_answer_ref(
    *,
    expected_refs: list[SourceRef],
    answer_refs: list[SourceRef],
) -> tuple[str, str, str, str] | None:
    if not expected_refs or not answer_refs:
        return None
    expected_by_source = {ref.source_id: ref for ref in expected_refs}
    for answer_ref in answer_refs:
        expected_ref = expected_by_source.get(answer_ref.source_id)
        if expected_ref is None or expected_ref.version == answer_ref.version:
            continue
        kind = expected_ref.kind if expected_ref.kind != "unknown" else answer_ref.kind
        return (answer_ref.source_id, expected_ref.version, answer_ref.version, kind)
    return None


def _append_finding(findings: list[dict[str, Any]], finding: dict[str, Any]) -> None:
    if len(findings) < 50:
        findings.append(finding)


def _record_stale_source(
    stale_source_counts: dict[str, dict[str, int]],
    source_id: str,
    tokens: int,
) -> None:
    entry = stale_source_counts.setdefault(source_id, {"event_count": 0, "tokens": 0})
    entry["event_count"] += 1
    entry["tokens"] += max(0, tokens)


def _first_value(event: dict[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        if key in event:
            return event[key]
        attributes = event.get("attributes")
        if isinstance(attributes, dict) and key in attributes:
            return attributes[key]
    return None


def _first_string(event: dict[str, Any], keys: Iterable[str]) -> str | None:
    value = _first_value(event, keys)
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    return None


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


def _safe_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, float):
        return max(0, int(value))
    if isinstance(value, str):
        try:
            return max(0, int(float(value)))
        except ValueError:
            return 0
    return 0


def _ratio_percent(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return round((float(numerator) / float(denominator)) * 100.0, 3)


def _basis_from_values(values: list[EvidenceBasis]) -> EvidenceBasis:
    if not values:
        return "unavailable"
    unique = set(values)
    if len(unique) == 1:
        return values[0]
    return "mixed"


def _safe_label(prefix: str, value: str | None) -> str:
    if value is None:
        return f"{prefix}-unknown"
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}-{digest}"


def _escape_table(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def _assert_stale_kv_artifacts_safe(report: StaleKvBenchReport) -> None:
    serialized = "\n".join(path.read_text(encoding="utf-8") for path in report.outputs.values())
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV benchmark report contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV benchmark report contains a secret-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(f"stale KV benchmark report leaked raw text field name: {forbidden}")
