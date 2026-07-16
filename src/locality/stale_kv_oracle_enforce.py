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
    StaleKvBenchSuiteReport,
    _first_string,
    _first_value,
    _read_json_events,
    _safe_int,
    _source_refs_from_value,
    discover_stale_kv_scenarios,
    run_stale_kv_bench_suite,
)
from locality.stale_kv_namespace import _escape_table, _load_required_namespace_fields, _safe_label
from locality.stale_kv_oracle import OracleRequestError, decide_stale_kv_reuse
from locality.stale_kv_oracle_replay import (
    _block_from_event,
    _event_type,
    _oracle_payload_for_answer,
    _string_list,
)

STALE_KV_ORACLE_ENFORCE_SCHEMA = "locality-stale-kv-oracle-enforce-replay-v1"

OracleEnforceStatus = Literal["pass", "warn", "fail"]


@dataclass(frozen=True)
class EnforceTransformStats:
    scenario_count: int
    event_count: int
    answer_event_count: int
    transformed_answer_count: int
    oracle_denied_answer_count: int
    oracle_error_count: int
    recompute_tokens_added: int
    original_stale_answer_rate_percent: float
    enforced_stale_answer_rate_percent: float
    stale_answer_rate_delta_percent: float
    original_tokens_at_risk: float
    enforced_tokens_at_risk: float
    tokens_at_risk_delta: float


@dataclass(frozen=True)
class StaleKvOracleEnforceReport:
    generated_at_utc: str
    status: OracleEnforceStatus
    trace_path: Path
    contract_path: Path
    enforced_trace_root: Path
    original_suite_report: StaleKvBenchSuiteReport
    enforced_suite_report: StaleKvBenchSuiteReport
    stats: EnforceTransformStats
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


class _IdMapper:
    def __init__(self) -> None:
        self._values: dict[tuple[str, str], str] = {}

    def label(self, prefix: str, value: str | None) -> str:
        raw = value.strip() if isinstance(value, str) else ""
        if not raw:
            return f"{prefix}-unknown"
        key = (prefix, raw)
        existing = self._values.get(key)
        if existing is not None:
            return existing
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
        label = f"{prefix}-{digest}"
        self._values[key] = label
        return label


def run_stale_kv_oracle_enforce_replay(
    *,
    trace_path: Path,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvOracleEnforceReport:
    """Write an oracle-enforced sanitized trace and compare before/after metrics."""

    report = profile_stale_kv_oracle_enforce_replay(
        trace_path=trace_path,
        contract_path=contract_path,
        out_dir=out_dir,
    )
    write_stale_kv_oracle_enforce_report(report)
    _assert_oracle_enforce_artifacts_safe(report)
    return report


def profile_stale_kv_oracle_enforce_replay(
    *,
    trace_path: Path,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvOracleEnforceReport:
    scenario_paths = discover_stale_kv_scenarios(trace_path)
    if not scenario_paths:
        raise ValueError("stale KV oracle enforce path does not contain JSON/JSONL scenarios")
    required_fields = _load_required_namespace_fields(contract_path)
    enforced_root = out_dir / "enforced_scenarios"
    enforced_root.mkdir(parents=True, exist_ok=True)
    event_count = 0
    answer_event_count = 0
    transformed_answer_count = 0
    oracle_denied_answer_count = 0
    oracle_error_count = 0
    recompute_tokens_added = 0

    for index, scenario_path in enumerate(scenario_paths, start=1):
        events = _read_json_events(scenario_path)
        transformed = _transform_events(
            events=events,
            required_fields=required_fields,
        )
        event_count += len(events)
        answer_event_count += transformed["answer_event_count"]
        transformed_answer_count += transformed["transformed_answer_count"]
        oracle_denied_answer_count += transformed["oracle_denied_answer_count"]
        oracle_error_count += transformed["oracle_error_count"]
        recompute_tokens_added += transformed["recompute_tokens_added"]
        scenario_out = enforced_root / _scenario_dir_name(index, scenario_path)
        scenario_out.mkdir(parents=True, exist_ok=True)
        (scenario_out / "scenario.jsonl").write_text(
            "\n".join(json.dumps(row, sort_keys=True) for row in transformed["events"]) + "\n",
            encoding="utf-8",
        )

    original_suite = run_stale_kv_bench_suite(
        scenario_root=trace_path,
        out_dir=out_dir / "original_suite",
    )
    enforced_suite = run_stale_kv_bench_suite(
        scenario_root=enforced_root,
        out_dir=out_dir / "enforced_suite",
    )
    stats = _stats_from_transform(
        scenario_count=len(scenario_paths),
        event_count=event_count,
        answer_event_count=answer_event_count,
        transformed_answer_count=transformed_answer_count,
        oracle_denied_answer_count=oracle_denied_answer_count,
        oracle_error_count=oracle_error_count,
        recompute_tokens_added=recompute_tokens_added,
        original_suite=original_suite,
        enforced_suite=enforced_suite,
    )
    return StaleKvOracleEnforceReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=_enforce_status(stats),
        trace_path=trace_path,
        contract_path=contract_path,
        enforced_trace_root=enforced_root,
        original_suite_report=original_suite,
        enforced_suite_report=enforced_suite,
        stats=stats,
        recommendations=_enforce_recommendations(stats),
        evidence={
            "transform_boundary": (
                "This command writes a sanitized counterfactual trace where oracle-denied "
                "cache hits become recompute events. It does not mutate any runtime."
            ),
            "claim_boundary": (
                "Before/after metrics prove only this trace-level counterfactual. Runtime "
                "claims require an adapter that enforces the same oracle decision at cache-hit time."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_oracle_enforce_report.json",
            "markdown": out_dir / "stale_kv_oracle_enforce_report.md",
            "enforced_trace_root": enforced_root,
            "original_suite_json": original_suite.outputs["json"],
            "enforced_suite_json": enforced_suite.outputs["json"],
        },
    )


def write_stale_kv_oracle_enforce_report(report: StaleKvOracleEnforceReport) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_oracle_enforce_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_oracle_enforce_markdown(report),
        encoding="utf-8",
    )


def stale_kv_oracle_enforce_report_to_dict(
    report: StaleKvOracleEnforceReport,
) -> dict[str, Any]:
    return {
        "schema": STALE_KV_ORACLE_ENFORCE_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "source": {
            "trace": _shareable_path_label(report.trace_path),
            "contract": _shareable_path_label(report.contract_path),
            "enforced_trace_root": _shareable_path_label(
                report.enforced_trace_root,
                placeholder="<redacted-report-output>",
            ),
        },
        "summary": {
            "scenario_count": report.stats.scenario_count,
            "event_count": report.stats.event_count,
            "answer_event_count": report.stats.answer_event_count,
            "transformed_answer_count": report.stats.transformed_answer_count,
            "oracle_denied_answer_count": report.stats.oracle_denied_answer_count,
            "oracle_error_count": report.stats.oracle_error_count,
            "recompute_tokens_added": report.stats.recompute_tokens_added,
            "original_stale_answer_rate_percent": report.stats.original_stale_answer_rate_percent,
            "enforced_stale_answer_rate_percent": report.stats.enforced_stale_answer_rate_percent,
            "stale_answer_rate_delta_percent": report.stats.stale_answer_rate_delta_percent,
            "original_tokens_at_risk": report.stats.original_tokens_at_risk,
            "enforced_tokens_at_risk": report.stats.enforced_tokens_at_risk,
            "tokens_at_risk_delta": report.stats.tokens_at_risk_delta,
        },
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "component_reports": {
            "original_suite": _shareable_path_label(
                report.original_suite_report.outputs["markdown"],
                placeholder="<redacted-report-output>",
            ),
            "enforced_suite": _shareable_path_label(
                report.enforced_suite_report.outputs["markdown"],
                placeholder="<redacted-report-output>",
            ),
        },
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_oracle_enforce_markdown(report: StaleKvOracleEnforceReport) -> str:
    stats = report.stats
    lines = [
        "# Locality Stale KV Oracle Enforcement Replay",
        "",
        f"Status: `{report.status}`",
        "",
        "## Before / After",
        "",
        "| Metric | Original | Enforced | Delta |",
        "|---|---:|---:|---:|",
        (
            "| Stale answer rate | "
            f"{stats.original_stale_answer_rate_percent:.3f}% | "
            f"{stats.enforced_stale_answer_rate_percent:.3f}% | "
            f"{stats.stale_answer_rate_delta_percent:.3f} pp |"
        ),
        (
            "| Tokens at risk | "
            f"{stats.original_tokens_at_risk:.0f} | "
            f"{stats.enforced_tokens_at_risk:.0f} | "
            f"{stats.tokens_at_risk_delta:.0f} |"
        ),
        "",
        "## Transform",
        "",
        f"- Oracle-denied answers: `{stats.oracle_denied_answer_count}`",
        f"- Transformed answer events: `{stats.transformed_answer_count}`",
        f"- Recompute tokens added: `{stats.recompute_tokens_added}`",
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
            str(report.evidence["transform_boundary"]),
            "",
            str(report.evidence["claim_boundary"]),
            "",
        ]
    )
    return "\n".join(lines)


def _transform_events(
    *,
    events: list[dict[str, Any]],
    required_fields: tuple[str, ...],
) -> dict[str, Any]:
    mapper = _IdMapper()
    blocks: dict[str, Any] = {}
    current_versions: dict[str, SourceRef] = {}
    transformed: list[dict[str, Any]] = []
    answer_event_count = 0
    transformed_answer_count = 0
    oracle_denied_answer_count = 0
    oracle_error_count = 0
    recompute_tokens_added = 0

    for event in events:
        event_type = _event_type(event)
        if event_type in {"source", "source_update", "source_version", "source_mutation"}:
            ref = _source_ref_from_event(event)
            if ref is not None:
                current_versions[ref.source_id] = ref
                transformed.append(_sanitize_source_event(event_type, ref, mapper=mapper))
            continue
        if event_type in {"kv_write", "cache_write", "kv_block"}:
            block = _block_from_event(event)
            if block is not None:
                blocks[block.block_id] = block
                transformed.append(_sanitize_kv_write_event(block, mapper=mapper))
            continue
        if event_type not in {"answer", "llm_answer", "response", "llm_response"}:
            continue

        answer_event_count += 1
        expected_refs = _expected_refs_for_answer(event, current_versions)
        used_blocks = _string_list(_first_value(event, ("used_kv_blocks", "cache_hits")))
        denied_blocks: list[Any] = []
        oracle_denied = False
        for block_id in used_blocks:
            block = blocks.get(block_id)
            if block is None:
                oracle_error_count += 1
                continue
            try:
                decision = decide_stale_kv_reuse(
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
            if decision.enforce:
                oracle_denied = True
                denied_blocks.append(block)
        if oracle_denied:
            oracle_denied_answer_count += 1
            transformed_answer_count += 1
            recompute_tokens = sum(max(0, block.tokens) for block in denied_blocks)
            recompute_tokens_added += recompute_tokens
            transformed.append(
                _sanitize_recomputed_answer_event(
                    event,
                    expected_refs=expected_refs,
                    recompute_tokens=recompute_tokens,
                    mapper=mapper,
                )
            )
        else:
            transformed.append(
                _sanitize_answer_event(
                    event,
                    expected_refs=expected_refs,
                    used_blocks=used_blocks,
                    mapper=mapper,
                )
            )

    return {
        "events": transformed,
        "answer_event_count": answer_event_count,
        "transformed_answer_count": transformed_answer_count,
        "oracle_denied_answer_count": oracle_denied_answer_count,
        "oracle_error_count": oracle_error_count,
        "recompute_tokens_added": recompute_tokens_added,
    }


def _sanitize_source_event(event_type: str, ref: SourceRef, *, mapper: _IdMapper) -> dict[str, Any]:
    return {
        "event_type": event_type if event_type == "source_mutation" else "source_version",
        "source_id": mapper.label("source", ref.source_id),
        "source_kind": ref.kind,
        "version": mapper.label("version", ref.version),
        "evidence_basis": "oracle_enforce_sanitized_source",
    }


def _sanitize_kv_write_event(block: Any, *, mapper: _IdMapper) -> dict[str, Any]:
    return {
        "event_type": "kv_write",
        "kv_block_id": mapper.label("kv", block.block_id),
        "tokens": block.tokens,
        "source_refs": [_sanitize_source_ref(ref, mapper=mapper) for ref in block.source_refs],
        "evidence_basis": "oracle_enforce_sanitized_kv_write",
    }


def _sanitize_answer_event(
    event: dict[str, Any],
    *,
    expected_refs: tuple[SourceRef, ...],
    used_blocks: list[str],
    mapper: _IdMapper,
) -> dict[str, Any]:
    answer_refs = tuple(
        _source_refs_from_value(_first_value(event, ("answer_source_refs", "observed_source_refs")))
    )
    result: dict[str, Any] = {
        "event_type": "llm_answer",
        "request_id": mapper.label("request", _first_string(event, ("request_id", "step_id", "span_id"))),
        "expected_source_refs": [_sanitize_source_ref(ref, mapper=mapper) for ref in expected_refs],
        "answer_source_refs": [_sanitize_source_ref(ref, mapper=mapper) for ref in answer_refs],
        "evidence_basis": "oracle_enforce_passthrough_answer",
    }
    if used_blocks:
        sanitized_blocks = [mapper.label("kv", block_id) for block_id in used_blocks]
        result["used_kv_blocks"] = sanitized_blocks
        result["cache_hits"] = sanitized_blocks
    _copy_numeric_fields(event, result)
    return result


def _sanitize_recomputed_answer_event(
    event: dict[str, Any],
    *,
    expected_refs: tuple[SourceRef, ...],
    recompute_tokens: int,
    mapper: _IdMapper,
) -> dict[str, Any]:
    full_recompute_tokens = _safe_int(
        _first_value(event, ("full_recompute_tokens", "full_prefill_tokens", "prompt_tokens"))
    )
    if full_recompute_tokens <= 0:
        full_recompute_tokens = recompute_tokens
    result: dict[str, Any] = {
        "event_type": "llm_answer",
        "request_id": mapper.label("request", _first_string(event, ("request_id", "step_id", "span_id"))),
        "expected_source_refs": [_sanitize_source_ref(ref, mapper=mapper) for ref in expected_refs],
        "answer_source_refs": [_sanitize_source_ref(ref, mapper=mapper) for ref in expected_refs],
        "runtime_outcome": "recomputed",
        "cache_outcome": "oracle_denied_recomputed",
        "fail_closed": True,
        "recompute_tokens": recompute_tokens,
        "full_recompute_tokens": full_recompute_tokens,
        "evidence_basis": "oracle_enforced_counterfactual_recompute",
    }
    _copy_timing_fields(event, result)
    return result


def _sanitize_source_ref(ref: SourceRef, *, mapper: _IdMapper) -> dict[str, str]:
    return {
        "source_id": mapper.label("source", ref.source_id),
        "source_kind": ref.kind,
        "version": mapper.label("version", ref.version),
    }


def _expected_refs_for_answer(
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


def _source_ref_from_event(event: dict[str, Any]) -> SourceRef | None:
    source_id = _first_string(event, ("source_id", "doc_id", "tool_result_id", "memory_id"))
    version = _first_string(event, ("version", "source_version", "new_version", "doc_version"))
    if source_id is None or version is None:
        return None
    kind = (_first_string(event, ("source_kind", "source_type", "domain")) or "unknown").lower()
    return SourceRef(source_id=source_id, version=version, kind=kind)


def _copy_numeric_fields(source: dict[str, Any], target: dict[str, Any]) -> None:
    for key in ("recompute_tokens", "full_recompute_tokens", "prompt_tokens"):
        value = _safe_int(_first_value(source, (key,)))
        if value > 0:
            target[key] = value
    _copy_timing_fields(source, target)


def _copy_timing_fields(source: dict[str, Any], target: dict[str, Any]) -> None:
    for key in ("ttft_ms", "prefill_ms", "latency_ms", "elapsed_ms", "request_duration_ms"):
        value = _first_value(source, (key,))
        if isinstance(value, bool) or value is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if numeric >= 0:
            target[key] = round(numeric, 3)


def _stats_from_transform(
    *,
    scenario_count: int,
    event_count: int,
    answer_event_count: int,
    transformed_answer_count: int,
    oracle_denied_answer_count: int,
    oracle_error_count: int,
    recompute_tokens_added: int,
    original_suite: StaleKvBenchSuiteReport,
    enforced_suite: StaleKvBenchSuiteReport,
) -> EnforceTransformStats:
    original_stale = _suite_metric(original_suite, "suite_stale_answer_rate_percent")
    enforced_stale = _suite_metric(enforced_suite, "suite_stale_answer_rate_percent")
    original_tokens = _suite_metric(original_suite, "suite_tokens_at_risk")
    enforced_tokens = _suite_metric(enforced_suite, "suite_tokens_at_risk")
    return EnforceTransformStats(
        scenario_count=scenario_count,
        event_count=event_count,
        answer_event_count=answer_event_count,
        transformed_answer_count=transformed_answer_count,
        oracle_denied_answer_count=oracle_denied_answer_count,
        oracle_error_count=oracle_error_count,
        recompute_tokens_added=recompute_tokens_added,
        original_stale_answer_rate_percent=original_stale,
        enforced_stale_answer_rate_percent=enforced_stale,
        stale_answer_rate_delta_percent=round(original_stale - enforced_stale, 3),
        original_tokens_at_risk=original_tokens,
        enforced_tokens_at_risk=enforced_tokens,
        tokens_at_risk_delta=round(original_tokens - enforced_tokens, 3),
    )


def _suite_metric(report: StaleKvBenchSuiteReport, name: str) -> float:
    for metric in report.metrics:
        if metric.name == name:
            return metric.value
    return 0.0


def _enforce_status(stats: EnforceTransformStats) -> OracleEnforceStatus:
    if stats.stale_answer_rate_delta_percent > 0:
        return "fail"
    if stats.oracle_error_count > 0 or stats.oracle_denied_answer_count > 0:
        return "warn"
    return "pass"


def _enforce_recommendations(stats: EnforceTransformStats) -> tuple[dict[str, str], ...]:
    if stats.stale_answer_rate_delta_percent > 0:
        return (
            {
                "priority": "high",
                "title": "Prototype runtime oracle enforcement",
                "rationale": (
                    "Oracle enforcement reduced stale-answer rate by "
                    f"{stats.stale_answer_rate_delta_percent:.3f} percentage points "
                    "in this counterfactual trace."
                ),
            },
        )
    if stats.oracle_error_count > 0:
        return (
            {
                "priority": "high",
                "title": "Fix oracle request synthesis",
                "rationale": f"{stats.oracle_error_count} cache hits could not be evaluated.",
            },
        )
    return (
        {
            "priority": "low",
            "title": "Keep enforcement replay in observe mode",
            "rationale": "Oracle enforcement did not change stale-answer metrics on this trace.",
        },
    )


def _scenario_dir_name(index: int, path: Path) -> str:
    return f"{index:02d}_{_safe_label('scenario', str(path))}"


def _assert_oracle_enforce_artifacts_safe(report: StaleKvOracleEnforceReport) -> None:
    paths = [
        report.outputs["json"],
        report.outputs["markdown"],
        *report.enforced_trace_root.rglob("*.jsonl"),
    ]
    serialized = "\n".join(path.read_text(encoding="utf-8") for path in paths if path.is_file())
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV oracle enforce artifact contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV oracle enforce artifact contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV oracle enforce artifact leaked raw text field name: {forbidden}"
            )
