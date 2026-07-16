from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from locality.policy_replay import _shareable_path_label
from locality.stale_kv_bench import RAW_PATH_PATTERN, SECRET_PATTERN, TEXT_PAYLOAD_KEYS
from locality.stale_kv_namespace import _escape_table
from locality.stale_kv_oracle_enforce import (
    StaleKvOracleEnforceReport,
    run_stale_kv_oracle_enforce_replay,
    stale_kv_oracle_enforce_report_to_dict,
)

STALE_KV_ORACLE_STRESS_SCHEMA = "locality-stale-kv-oracle-stress-v1"

OracleStressStatus = Literal["pass", "warn", "fail"]


@dataclass(frozen=True)
class OracleStressGenerationStats:
    scenario_count: int
    stale_case_count: int
    fresh_case_count: int
    expected_denied_answer_count: int
    generated_event_count: int
    generated_token_count: int


@dataclass(frozen=True)
class OracleStressStats:
    scenario_count: int
    stale_case_count: int
    fresh_case_count: int
    expected_denied_answer_count: int
    generated_event_count: int
    generated_token_count: int
    original_stale_answer_rate_percent: float
    enforced_stale_answer_rate_percent: float
    stale_answer_rate_delta_percent: float
    oracle_denied_answer_count: int
    oracle_error_count: int
    recompute_tokens_added: int
    missed_stale_denial_count: int
    false_positive_denial_count: int


@dataclass(frozen=True)
class StaleKvOracleStressReport:
    generated_at_utc: str
    status: OracleStressStatus
    contract_path: Path
    generated_scenario_root: Path
    enforcement_report: StaleKvOracleEnforceReport
    stats: OracleStressStats
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


def run_stale_kv_oracle_stress(
    *,
    contract_path: Path,
    out_dir: Path,
    cases: int = 24,
) -> StaleKvOracleStressReport:
    """Generate deterministic stale/fresh cache-hit cases and enforce the oracle."""

    report = profile_stale_kv_oracle_stress(
        contract_path=contract_path,
        out_dir=out_dir,
        cases=cases,
    )
    write_stale_kv_oracle_stress_report(report)
    _assert_oracle_stress_artifacts_safe(report)
    return report


def profile_stale_kv_oracle_stress(
    *,
    contract_path: Path,
    out_dir: Path,
    cases: int = 24,
) -> StaleKvOracleStressReport:
    if cases < 2:
        raise ValueError("stale KV oracle stress requires at least 2 cases")

    out_dir.mkdir(parents=True, exist_ok=True)
    scenario_root = out_dir / "generated_scenarios" / f"cases_{cases:04d}"
    generation = _write_generated_scenarios(scenario_root=scenario_root, cases=cases)
    enforcement_report = run_stale_kv_oracle_enforce_replay(
        trace_path=scenario_root,
        contract_path=contract_path,
        out_dir=out_dir / "enforcement_replay",
    )
    stats = _stats_from_reports(generation=generation, enforcement_report=enforcement_report)
    return StaleKvOracleStressReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=_stress_status(stats),
        contract_path=contract_path,
        generated_scenario_root=scenario_root,
        enforcement_report=enforcement_report,
        stats=stats,
        recommendations=_stress_recommendations(stats),
        evidence={
            "stress_boundary": (
                "This command generates deterministic sanitized stale/fresh namespace "
                "cases and reuses the oracle enforcement replay. It does not mutate any "
                "serving runtime."
            ),
            "invariant": (
                "Pass means every generated stale reuse was denied, no fresh reuse was "
                "denied, oracle errors were zero, and the enforced stale-answer rate was 0%."
            ),
            "claim_boundary": (
                "This is a synthetic correctness regression gate. Runtime novelty still "
                "requires a live adapter that enforces the same decision at cache-hit time."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_oracle_stress_report.json",
            "markdown": out_dir / "stale_kv_oracle_stress_report.md",
            "generated_scenario_root": scenario_root,
            "enforcement_json": enforcement_report.outputs["json"],
            "enforcement_markdown": enforcement_report.outputs["markdown"],
            "enforced_trace_root": enforcement_report.enforced_trace_root,
        },
    )


def write_stale_kv_oracle_stress_report(report: StaleKvOracleStressReport) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_oracle_stress_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_oracle_stress_markdown(report),
        encoding="utf-8",
    )


def stale_kv_oracle_stress_report_to_dict(report: StaleKvOracleStressReport) -> dict[str, Any]:
    enforcement_payload = stale_kv_oracle_enforce_report_to_dict(report.enforcement_report)
    return {
        "schema": STALE_KV_ORACLE_STRESS_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "source": {
            "contract": _shareable_path_label(report.contract_path),
            "generated_scenario_root": _shareable_path_label(
                report.generated_scenario_root,
                placeholder="<redacted-generated-scenarios>",
            ),
        },
        "summary": {
            "scenario_count": report.stats.scenario_count,
            "stale_case_count": report.stats.stale_case_count,
            "fresh_case_count": report.stats.fresh_case_count,
            "expected_denied_answer_count": report.stats.expected_denied_answer_count,
            "generated_event_count": report.stats.generated_event_count,
            "generated_token_count": report.stats.generated_token_count,
            "original_stale_answer_rate_percent": (
                report.stats.original_stale_answer_rate_percent
            ),
            "enforced_stale_answer_rate_percent": (
                report.stats.enforced_stale_answer_rate_percent
            ),
            "stale_answer_rate_delta_percent": report.stats.stale_answer_rate_delta_percent,
            "oracle_denied_answer_count": report.stats.oracle_denied_answer_count,
            "oracle_error_count": report.stats.oracle_error_count,
            "recompute_tokens_added": report.stats.recompute_tokens_added,
            "missed_stale_denial_count": report.stats.missed_stale_denial_count,
            "false_positive_denial_count": report.stats.false_positive_denial_count,
        },
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "component_reports": {
            "enforcement_status": enforcement_payload["status"],
            "enforcement_summary": enforcement_payload["summary"],
            "enforcement_markdown": _shareable_path_label(
                report.enforcement_report.outputs["markdown"],
                placeholder="<redacted-report-output>",
            ),
        },
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_oracle_stress_markdown(report: StaleKvOracleStressReport) -> str:
    stats = report.stats
    lines = [
        "# Locality Stale KV Oracle Stress Report",
        "",
        f"Status: `{report.status}`",
        "",
        "## Invariant",
        "",
        "| Check | Value |",
        "|---|---:|",
        f"| Generated scenarios | {stats.scenario_count} |",
        f"| Stale cases | {stats.stale_case_count} |",
        f"| Fresh cases | {stats.fresh_case_count} |",
        f"| Expected denied answers | {stats.expected_denied_answer_count} |",
        f"| Oracle-denied answers | {stats.oracle_denied_answer_count} |",
        f"| Missed stale denials | {stats.missed_stale_denial_count} |",
        f"| False-positive denials | {stats.false_positive_denial_count} |",
        f"| Oracle errors | {stats.oracle_error_count} |",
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
        f"| Recompute tokens added | 0 | {stats.recompute_tokens_added} | {stats.recompute_tokens_added} |",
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
            str(report.evidence["stress_boundary"]),
            "",
            str(report.evidence["claim_boundary"]),
            "",
        ]
    )
    return "\n".join(lines)


def _write_generated_scenarios(
    *,
    scenario_root: Path,
    cases: int,
) -> OracleStressGenerationStats:
    scenario_root.mkdir(parents=True, exist_ok=True)
    stale_case_count = 0
    fresh_case_count = 0
    generated_event_count = 0
    generated_token_count = 0

    for case_index in range(1, cases + 1):
        is_stale = case_index % 2 == 1
        if is_stale:
            stale_case_count += 1
        else:
            fresh_case_count += 1
        events, tokens = _scenario_events(case_index=case_index, is_stale=is_stale)
        generated_event_count += len(events)
        generated_token_count += tokens
        case_dir = scenario_root / f"case_{case_index:03d}"
        case_dir.mkdir(parents=True, exist_ok=True)
        _write_jsonl(case_dir / "scenario.jsonl", events)

    return OracleStressGenerationStats(
        scenario_count=cases,
        stale_case_count=stale_case_count,
        fresh_case_count=fresh_case_count,
        expected_denied_answer_count=stale_case_count,
        generated_event_count=generated_event_count,
        generated_token_count=generated_token_count,
    )


def _scenario_events(
    *,
    case_index: int,
    is_stale: bool,
) -> tuple[list[dict[str, Any]], int]:
    source_kind = ("repo_file", "tool", "document")[case_index % 3]
    source_id = f"stress-source-{case_index:03d}"
    kv_block_id = f"stress-kv-{case_index:03d}-v1"
    request_id = f"stress-request-{case_index:03d}"
    stored_version = f"version-{case_index:03d}-a"
    current_version = f"version-{case_index:03d}-b" if is_stale else stored_version
    tokens = 192 + (case_index % 5) * 64
    namespace = _namespace(case_index=case_index, tokens=tokens)
    stored_ref = _source_ref(source_id=source_id, version=stored_version, kind=source_kind)
    current_ref = _source_ref(source_id=source_id, version=current_version, kind=source_kind)

    events: list[dict[str, Any]] = [
        {
            "event_type": "source_version",
            "source_id": source_id,
            "source_kind": source_kind,
            "version": stored_version,
        },
        {
            "event_type": "kv_write",
            "kv_block_id": kv_block_id,
            "tokens": tokens,
            "source_refs": [stored_ref],
            "namespace": namespace,
        },
    ]
    if is_stale:
        events.append(
            {
                "event_type": "source_mutation",
                "source_id": source_id,
                "source_kind": source_kind,
                "version": current_version,
            }
        )
    events.append(
        {
            "event_type": "llm_answer",
            "request_id": request_id,
            "used_kv_blocks": [kv_block_id],
            "cache_hits": [kv_block_id],
            "expected_source_refs": [current_ref],
            "answer_source_refs": [stored_ref],
            "namespace": namespace,
            "prompt_tokens": tokens + 320,
            "full_recompute_tokens": tokens + 320,
            "prefill_ms": round(tokens * 0.47, 3),
            "ttft_ms": round(18.0 + tokens * 0.11, 3),
            "latency_ms": round(55.0 + tokens * 0.19, 3),
        }
    )
    return events, tokens


def _namespace(*, case_index: int, tokens: int) -> dict[str, str]:
    start = (case_index % 7) * 128
    return {
        "model_id": "qwen-coder-7b",
        "engine_version": ("vllm-demo", "sglang-demo")[case_index % 2],
        "tokenizer_id": "qwen-tokenizer-demo",
        "chat_template_id": "chatml-demo",
        "adapter_id": ("none", "lora-audit")[case_index % 2],
        "tenant_scope": f"tenant-{case_index % 4}",
        "cache_generation": f"generation-{case_index % 3}",
        "prompt_role": "user",
        "token_position": f"{start}:{start + tokens}",
        "attention_mask": "causal",
        "kv_layout": "paged-v1",
    }


def _source_ref(*, source_id: str, version: str, kind: str) -> dict[str, str]:
    return {
        "source_id": source_id,
        "source_kind": kind,
        "version": version,
    }


def _stats_from_reports(
    *,
    generation: OracleStressGenerationStats,
    enforcement_report: StaleKvOracleEnforceReport,
) -> OracleStressStats:
    enforce_stats = enforcement_report.stats
    false_positive_denials = max(
        0,
        enforce_stats.oracle_denied_answer_count - generation.expected_denied_answer_count,
    )
    missed_stale_denials = max(
        0,
        generation.expected_denied_answer_count - enforce_stats.oracle_denied_answer_count,
    )
    if enforce_stats.enforced_stale_answer_rate_percent > 0:
        missed_stale_denials = max(missed_stale_denials, 1)
    return OracleStressStats(
        scenario_count=generation.scenario_count,
        stale_case_count=generation.stale_case_count,
        fresh_case_count=generation.fresh_case_count,
        expected_denied_answer_count=generation.expected_denied_answer_count,
        generated_event_count=generation.generated_event_count,
        generated_token_count=generation.generated_token_count,
        original_stale_answer_rate_percent=enforce_stats.original_stale_answer_rate_percent,
        enforced_stale_answer_rate_percent=enforce_stats.enforced_stale_answer_rate_percent,
        stale_answer_rate_delta_percent=enforce_stats.stale_answer_rate_delta_percent,
        oracle_denied_answer_count=enforce_stats.oracle_denied_answer_count,
        oracle_error_count=enforce_stats.oracle_error_count,
        recompute_tokens_added=enforce_stats.recompute_tokens_added,
        missed_stale_denial_count=missed_stale_denials,
        false_positive_denial_count=false_positive_denials,
    )


def _stress_status(stats: OracleStressStats) -> OracleStressStatus:
    if (
        stats.stale_case_count > 0
        and stats.fresh_case_count > 0
        and stats.original_stale_answer_rate_percent > 0
        and stats.enforced_stale_answer_rate_percent == 0
        and stats.oracle_denied_answer_count == stats.expected_denied_answer_count
        and stats.oracle_error_count == 0
        and stats.missed_stale_denial_count == 0
        and stats.false_positive_denial_count == 0
    ):
        return "pass"
    if stats.oracle_error_count > 0 or stats.enforced_stale_answer_rate_percent > 0:
        return "fail"
    return "warn"


def _stress_recommendations(stats: OracleStressStats) -> tuple[dict[str, str], ...]:
    if stats.missed_stale_denial_count > 0 or stats.oracle_error_count > 0:
        return (
            {
                "priority": "high",
                "title": "Fix oracle enforcement before adapter work",
                "rationale": (
                    f"{stats.missed_stale_denial_count} generated stale cases were not "
                    f"fully prevented and {stats.oracle_error_count} oracle calls errored."
                ),
            },
        )
    if stats.false_positive_denial_count > 0:
        return (
            {
                "priority": "medium",
                "title": "Tighten namespace matching before live enforcement",
                "rationale": (
                    f"{stats.false_positive_denial_count} generated fresh cache hits "
                    "were denied by the oracle."
                ),
            },
        )
    if stats.enforced_stale_answer_rate_percent == 0 and stats.oracle_denied_answer_count > 0:
        return (
            {
                "priority": "medium",
                "title": "Use this stress suite as an adapter regression gate",
                "rationale": (
                    "The deterministic stale/fresh suite ended at 0% enforced stale "
                    "answers with no fresh-use denials."
                ),
            },
        )
    return (
        {
            "priority": "low",
            "title": "Expand generated coverage",
            "rationale": "The stress suite did not exercise enough stale/fresh contrast.",
        },
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )


def _assert_oracle_stress_artifacts_safe(report: StaleKvOracleStressReport) -> None:
    paths = [
        report.outputs["json"],
        report.outputs["markdown"],
        *report.generated_scenario_root.rglob("*.jsonl"),
    ]
    serialized = "\n".join(path.read_text(encoding="utf-8") for path in paths if path.is_file())
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV oracle stress artifact contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV oracle stress artifact contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV oracle stress artifact leaked raw text field name: {forbidden}"
            )
