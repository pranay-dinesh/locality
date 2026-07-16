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
    StaleKvBenchSuiteReport,
    StaleKvEvidenceReport,
    run_stale_kv_bench_suite,
    run_stale_kv_evidence_check,
)
from locality.stale_kv_contract import (
    FreshnessContractValidationReport,
    validate_stale_kv_freshness_contract,
)

STALE_KV_WORKFLOW_SCHEMA = "locality-stale-kv-workflow-report-v1"

WorkflowStatus = Literal["pass", "warn", "fail"]


@dataclass(frozen=True)
class StaleKvWorkflowReport:
    generated_at_utc: str
    status: WorkflowStatus
    scenarios_path: Path
    contract_path: Path
    evidence_report: StaleKvEvidenceReport
    contract_report: FreshnessContractValidationReport
    suite_report: StaleKvBenchSuiteReport
    decision: dict[str, str]
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


def run_stale_kv_workflow(
    *,
    scenarios_path: Path,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvWorkflowReport:
    report = profile_stale_kv_workflow(
        scenarios_path=scenarios_path,
        contract_path=contract_path,
        out_dir=out_dir,
    )
    write_stale_kv_workflow_report(report)
    _assert_stale_kv_workflow_artifacts_safe(report)
    return report


def profile_stale_kv_workflow(
    *,
    scenarios_path: Path,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvWorkflowReport:
    out_dir.mkdir(parents=True, exist_ok=True)
    evidence_report = run_stale_kv_evidence_check(
        trace_path=scenarios_path,
        out_dir=out_dir / "evidence",
    )
    contract_report = validate_stale_kv_freshness_contract(
        contract_path=contract_path,
        evidence_check_path=evidence_report.outputs["json"],
        out_dir=out_dir / "contract",
    )
    suite_report = run_stale_kv_bench_suite(
        scenario_root=scenarios_path,
        out_dir=out_dir / "suite",
    )
    decision = _workflow_decision(
        evidence_report=evidence_report,
        contract_report=contract_report,
        suite_report=suite_report,
    )
    status = _workflow_status(
        evidence_report=evidence_report,
        contract_report=contract_report,
        suite_report=suite_report,
    )
    return StaleKvWorkflowReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=status,
        scenarios_path=scenarios_path,
        contract_path=contract_path,
        evidence_report=evidence_report,
        contract_report=contract_report,
        suite_report=suite_report,
        decision=decision,
        recommendations=_workflow_recommendations(decision),
        evidence={
            "evidence_status": evidence_report.status,
            "contract_status": contract_report.status,
            "suite_status": suite_report.status,
            "synthetic_boundary": (
                "Bundled examples prove workflow mechanics only. Breakthrough claims require "
                "the same workflow on live vLLM, SGLang, LMCache, or rented OpenAI-compatible "
                "endpoint traces."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_workflow_report.json",
            "markdown": out_dir / "stale_kv_workflow_report.md",
        },
    )


def write_stale_kv_workflow_report(report: StaleKvWorkflowReport) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_workflow_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_workflow_markdown(report),
        encoding="utf-8",
    )


def stale_kv_workflow_report_to_dict(report: StaleKvWorkflowReport) -> dict[str, Any]:
    return {
        "schema": STALE_KV_WORKFLOW_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "source": {
            "scenarios": _shareable_path_label(report.scenarios_path),
            "contract": _shareable_path_label(report.contract_path),
        },
        "decision": report.decision,
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "component_reports": {
            "evidence": {
                "status": report.evidence_report.status,
                "json": _shareable_path_label(
                    report.evidence_report.outputs["json"],
                    placeholder="<redacted-report-output>",
                ),
                "markdown": _shareable_path_label(
                    report.evidence_report.outputs["markdown"],
                    placeholder="<redacted-report-output>",
                ),
            },
            "contract": {
                "status": report.contract_report.status,
                "json": _shareable_path_label(
                    report.contract_report.outputs["json"],
                    placeholder="<redacted-report-output>",
                ),
                "markdown": _shareable_path_label(
                    report.contract_report.outputs["markdown"],
                    placeholder="<redacted-report-output>",
                ),
            },
            "suite": {
                "status": report.suite_report.status,
                "json": _shareable_path_label(
                    report.suite_report.outputs["json"],
                    placeholder="<redacted-report-output>",
                ),
                "markdown": _shareable_path_label(
                    report.suite_report.outputs["markdown"],
                    placeholder="<redacted-report-output>",
                ),
            },
        },
        "suite_metrics": {
            metric.name: {
                "value": metric.value,
                "unit": metric.unit,
                "basis": metric.basis,
            }
            for metric in report.suite_report.metrics
        },
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_workflow_markdown(report: StaleKvWorkflowReport) -> str:
    suite_metrics = {
        metric.name: metric.value
        for metric in report.suite_report.metrics
    }
    lines = [
        "# Locality Stale KV Workflow Report",
        "",
        f"Status: `{report.status}`",
        f"Decision: `{report.decision['action']}`",
        f"Scenarios: `{_shareable_path_label(report.scenarios_path)}`",
        "",
        "## Component Status",
        "",
        "| Component | Status | Report |",
        "|---|---|---|",
        "| Evidence | {status} | {path} |".format(
            status=report.evidence_report.status,
            path=_escape_table(_shareable_path_label(report.evidence_report.outputs["markdown"], placeholder="<redacted-report-output>")),
        ),
        "| Contract | {status} | {path} |".format(
            status=report.contract_report.status,
            path=_escape_table(_shareable_path_label(report.contract_report.outputs["markdown"], placeholder="<redacted-report-output>")),
        ),
        "| Suite | {status} | {path} |".format(
            status=report.suite_report.status,
            path=_escape_table(_shareable_path_label(report.suite_report.outputs["markdown"], placeholder="<redacted-report-output>")),
        ),
        "",
        "## Decision",
        "",
        f"- Action: `{report.decision['action']}`",
        f"- Rationale: {report.decision['rationale']}",
        f"- Stale answer rate: {suite_metrics.get('suite_stale_answer_rate_percent', 0.0):.3f}%",
        f"- Conditional false-hit rate: {suite_metrics.get('suite_conditional_false_hit_rate_percent', 0.0):.3f}%",
        f"- Tokens at risk: {suite_metrics.get('suite_tokens_at_risk', 0.0):.0f}",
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
            str(report.evidence["synthetic_boundary"]),
            "",
        ]
    )
    return "\n".join(lines)


def _workflow_status(
    *,
    evidence_report: StaleKvEvidenceReport,
    contract_report: FreshnessContractValidationReport,
    suite_report: StaleKvBenchSuiteReport,
) -> WorkflowStatus:
    if evidence_report.status == "fail" or contract_report.status == "fail" or suite_report.status == "fail":
        return "fail"
    if evidence_report.status == "warn" or contract_report.status == "warn" or suite_report.status == "warn":
        return "warn"
    return "pass"


def _workflow_decision(
    *,
    evidence_report: StaleKvEvidenceReport,
    contract_report: FreshnessContractValidationReport,
    suite_report: StaleKvBenchSuiteReport,
) -> dict[str, str]:
    if evidence_report.status == "fail":
        return {
            "action": "instrument_more",
            "rationale": "Trace evidence is insufficient for stale-KV correctness claims.",
        }
    if contract_report.status == "fail":
        return {
            "action": "fix_contract",
            "rationale": "Freshness contract is not strong enough for runtime claims.",
        }
    stale_rate = _metric_value(suite_report, "suite_stale_answer_rate_percent")
    false_hit_rate = _metric_value(suite_report, "suite_conditional_false_hit_rate_percent")
    if stale_rate >= 10.0 or false_hit_rate >= 10.0:
        return {
            "action": "prototype_fail_closed_runtime_contract",
            "rationale": (
                f"Stale answer rate {stale_rate:.1f}% or false-hit rate "
                f"{false_hit_rate:.1f}% crosses the double-digit prototype threshold."
            ),
        }
    if stale_rate < 2.0 and false_hit_rate < 2.0:
        return {
            "action": "kill_or_narrow_runtime_idea",
            "rationale": (
                f"Stale answer rate {stale_rate:.1f}% and false-hit rate "
                f"{false_hit_rate:.1f}% are below the 2% kill threshold."
            ),
        }
    return {
        "action": "collect_more_live_traces",
        "rationale": (
            f"Stale answer rate {stale_rate:.1f}% and false-hit rate "
            f"{false_hit_rate:.1f}% are inconclusive."
        ),
    }


def _workflow_recommendations(decision: dict[str, str]) -> tuple[dict[str, str], ...]:
    action = decision["action"]
    if action == "prototype_fail_closed_runtime_contract":
        return (
            {
                "priority": "high",
                "title": "Prototype only the fail-closed boundary",
                "rationale": (
                    "Build the smallest adapter/runtime guard that rejects stale source versions "
                    "before KV reuse; avoid broad framework work until live evidence agrees."
                ),
            },
            {
                "priority": "medium",
                "title": "Repeat on a live OpenAI-compatible endpoint",
                "rationale": "Synthetic failures prove workflow mechanics, not production prevalence.",
            },
        )
    if action == "kill_or_narrow_runtime_idea":
        return (
            {
                "priority": "high",
                "title": "Do not build a runtime layer yet",
                "rationale": "Measured stale failures are below the current threshold.",
            },
        )
    return (
        {
            "priority": "high",
            "title": "Improve evidence before runtime work",
            "rationale": decision["rationale"],
        },
    )


def _metric_value(report: StaleKvBenchSuiteReport, name: str) -> float:
    for metric in report.metrics:
        if metric.name == name:
            return metric.value
    return 0.0


def _assert_stale_kv_workflow_artifacts_safe(report: StaleKvWorkflowReport) -> None:
    serialized = "\n".join(path.read_text(encoding="utf-8") for path in report.outputs.values())
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV workflow report contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV workflow report contains a secret-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(f"stale KV workflow report leaked raw text field name: {forbidden}")


def _escape_table(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")
