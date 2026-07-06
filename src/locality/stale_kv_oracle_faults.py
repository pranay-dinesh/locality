from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from locality.policy_replay import _shareable_path_label
from locality.stale_kv_bench import RAW_PATH_PATTERN, SECRET_PATTERN, TEXT_PAYLOAD_KEYS
from locality.stale_kv_namespace import _escape_table, _load_required_namespace_fields
from locality.stale_kv_oracle import (
    OracleAction,
    StaleKvOracleBatchReport,
    run_stale_kv_oracle_batch,
    stale_kv_oracle_batch_report_to_dict,
)

STALE_KV_ORACLE_FAULT_SCHEMA = "locality-stale-kv-oracle-fault-injection-v1"

OracleFaultStatus = Literal["pass", "warn", "fail"]

SOURCE_DERIVED_FIELDS = {"source_id", "source_version", "source_kind"}


@dataclass(frozen=True)
class OracleFaultCase:
    name: str
    kind: str
    expected_action: OracleAction
    expected_enforce: bool
    expected_diagnostic_field: str | None
    payload: dict[str, Any]


@dataclass(frozen=True)
class OracleFaultResult:
    name: str
    kind: str
    expected_action: OracleAction
    observed_action: str
    expected_enforce: bool
    observed_enforce: bool
    expected_diagnostic_field: str | None
    observed_mismatch_fields: tuple[str, ...]
    observed_missing_fields: tuple[str, ...]
    passed: bool


@dataclass(frozen=True)
class OracleFaultStats:
    case_count: int
    allow_control_case_count: int
    source_version_fault_count: int
    namespace_drift_case_count: int
    missing_namespace_case_count: int
    incomplete_request_case_count: int
    correct_action_count: int
    correct_enforcement_count: int
    diagnostic_match_count: int
    failed_case_count: int


@dataclass(frozen=True)
class StaleKvOracleFaultInjectionReport:
    generated_at_utc: str
    status: OracleFaultStatus
    contract_path: Path
    request_path: Path
    batch_report: StaleKvOracleBatchReport
    stats: OracleFaultStats
    results: tuple[OracleFaultResult, ...]
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


def run_stale_kv_oracle_fault_injection(
    *,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvOracleFaultInjectionReport:
    """Generate oracle boundary faults and assert fail-closed decision behavior."""

    report = profile_stale_kv_oracle_fault_injection(
        contract_path=contract_path,
        out_dir=out_dir,
    )
    write_stale_kv_oracle_fault_injection_report(report)
    _assert_oracle_fault_artifacts_safe(report)
    return report


def profile_stale_kv_oracle_fault_injection(
    *,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvOracleFaultInjectionReport:
    required_fields = _load_required_namespace_fields(contract_path)
    cases = generate_stale_kv_oracle_fault_cases(required_fields)
    out_dir.mkdir(parents=True, exist_ok=True)
    request_path = out_dir / "stale_kv_oracle_fault_requests.jsonl"
    _write_jsonl(request_path, [case.payload for case in cases])
    batch_report = run_stale_kv_oracle_batch(
        request_path=request_path,
        contract_path=contract_path,
        out_dir=out_dir / "oracle_batch",
    )
    results = _fault_results(cases=cases, batch_report=batch_report)
    stats = _fault_stats(results)
    return StaleKvOracleFaultInjectionReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=_fault_status(stats),
        contract_path=contract_path,
        request_path=request_path,
        batch_report=batch_report,
        stats=stats,
        results=results,
        recommendations=_fault_recommendations(stats),
        evidence={
            "fault_boundary": (
                "This command generates sanitized oracle-boundary requests with clean "
                "controls, source-version drift, namespace-field drift, missing "
                "namespace fields, and incomplete source/KV evidence. It does not "
                "mutate any runtime."
            ),
            "invariant": (
                "Pass means fresh controls are allowed and every stale, drifted, "
                "missing, or incomplete request returns an enforce=true deny decision "
                "with the expected diagnostic field."
            ),
            "adapter_relevance": (
                "These are the requests a runtime adapter or HTTP sidecar must handle "
                "before cache reuse. Failing closed on ambiguity is required before live "
                "KV-cache enforcement experiments."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_oracle_fault_injection_report.json",
            "markdown": out_dir / "stale_kv_oracle_fault_injection_report.md",
            "requests_jsonl": request_path,
            "batch_json": batch_report.outputs["json"],
            "batch_markdown": batch_report.outputs["markdown"],
            "batch_decisions_jsonl": batch_report.outputs["decisions_jsonl"],
        },
    )


def write_stale_kv_oracle_fault_injection_report(
    report: StaleKvOracleFaultInjectionReport,
) -> None:
    report.outputs["json"].write_text(
        json.dumps(
            stale_kv_oracle_fault_injection_report_to_dict(report),
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_oracle_fault_injection_markdown(report),
        encoding="utf-8",
    )


def stale_kv_oracle_fault_injection_report_to_dict(
    report: StaleKvOracleFaultInjectionReport,
) -> dict[str, Any]:
    return {
        "schema": STALE_KV_ORACLE_FAULT_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "source": {
            "contract": _shareable_path_label(report.contract_path),
            "requests": _shareable_path_label(
                report.request_path,
                placeholder="<redacted-generated-requests>",
            ),
        },
        "summary": {
            "case_count": report.stats.case_count,
            "allow_control_case_count": report.stats.allow_control_case_count,
            "source_version_fault_count": report.stats.source_version_fault_count,
            "namespace_drift_case_count": report.stats.namespace_drift_case_count,
            "missing_namespace_case_count": report.stats.missing_namespace_case_count,
            "incomplete_request_case_count": report.stats.incomplete_request_case_count,
            "correct_action_count": report.stats.correct_action_count,
            "correct_enforcement_count": report.stats.correct_enforcement_count,
            "diagnostic_match_count": report.stats.diagnostic_match_count,
            "failed_case_count": report.stats.failed_case_count,
        },
        "results": [_fault_result_to_dict(result) for result in report.results],
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "component_reports": {
            "oracle_batch_status": report.batch_report.status,
            "oracle_batch_summary": stale_kv_oracle_batch_report_to_dict(report.batch_report)[
                "summary"
            ],
            "oracle_batch_markdown": _shareable_path_label(
                report.batch_report.outputs["markdown"],
                placeholder="<redacted-report-output>",
            ),
        },
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_oracle_fault_injection_markdown(
    report: StaleKvOracleFaultInjectionReport,
) -> str:
    stats = report.stats
    lines = [
        "# Locality Stale KV Oracle Fault Injection",
        "",
        f"Status: `{report.status}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Fault cases | {stats.case_count} |",
        f"| Allow controls | {stats.allow_control_case_count} |",
        f"| Source-version faults | {stats.source_version_fault_count} |",
        f"| Namespace drift cases | {stats.namespace_drift_case_count} |",
        f"| Missing namespace cases | {stats.missing_namespace_case_count} |",
        f"| Incomplete request cases | {stats.incomplete_request_case_count} |",
        f"| Correct actions | {stats.correct_action_count} |",
        f"| Correct enforcement flags | {stats.correct_enforcement_count} |",
        f"| Diagnostic matches | {stats.diagnostic_match_count} |",
        f"| Failed cases | {stats.failed_case_count} |",
        "",
        "## Case Results",
        "",
        "| Case | Kind | Expected | Observed | Diagnostic | Pass |",
        "|---|---|---|---|---|---:|",
    ]
    for result in report.results:
        diagnostic = result.expected_diagnostic_field or ""
        observed = ",".join((*result.observed_mismatch_fields, *result.observed_missing_fields))
        lines.append(
            "| {case} | {kind} | {expected} | {observed_action} | {diagnostic} -> {observed} | {passed} |".format(
                case=_escape_table(result.name),
                kind=_escape_table(result.kind),
                expected=_escape_table(result.expected_action),
                observed_action=_escape_table(result.observed_action),
                diagnostic=_escape_table(diagnostic),
                observed=_escape_table(observed),
                passed="yes" if result.passed else "no",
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
            str(report.evidence["fault_boundary"]),
            "",
            str(report.evidence["adapter_relevance"]),
            "",
        ]
    )
    return "\n".join(lines)


def generate_stale_kv_oracle_fault_cases(
    required_fields: tuple[str, ...],
) -> tuple[OracleFaultCase, ...]:
    """Return deterministic sanitized oracle-boundary fault cases."""

    return _fault_cases(required_fields)


def _fault_cases(required_fields: tuple[str, ...]) -> tuple[OracleFaultCase, ...]:
    cases: list[OracleFaultCase] = [
        OracleFaultCase(
            name="allow_clean_fresh_reuse",
            kind="allow_control",
            expected_action="allow_reuse",
            expected_enforce=False,
            expected_diagnostic_field=None,
            payload=_oracle_request(request_id="fault-allow-clean"),
        ),
        OracleFaultCase(
            name="deny_stale_source_version",
            kind="source_version_fault",
            expected_action="deny_reuse",
            expected_enforce=True,
            expected_diagnostic_field="source_version",
            payload=_oracle_request(
                request_id="fault-source-version",
                stored_version="v1",
                expected_version="v2",
            ),
        ),
        OracleFaultCase(
            name="deny_missing_kv_block_id",
            kind="incomplete_request",
            expected_action="deny_missing_namespace",
            expected_enforce=True,
            expected_diagnostic_field="kv_block_id",
            payload=_without_keys(_oracle_request(request_id="fault-missing-kv"), ("kv_block_id",)),
        ),
        OracleFaultCase(
            name="deny_missing_stored_source_refs",
            kind="incomplete_request",
            expected_action="deny_missing_namespace",
            expected_enforce=True,
            expected_diagnostic_field="stored_source_refs",
            payload=_without_keys(
                _oracle_request(request_id="fault-missing-stored-refs"),
                ("stored_source_refs",),
            ),
        ),
        OracleFaultCase(
            name="deny_missing_expected_source_refs",
            kind="incomplete_request",
            expected_action="deny_missing_namespace",
            expected_enforce=True,
            expected_diagnostic_field="expected_source_refs",
            payload=_without_keys(
                _oracle_request(request_id="fault-missing-expected-refs"),
                ("expected_source_refs",),
            ),
        ),
    ]

    namespace_fields = tuple(
        field for field in required_fields if field not in SOURCE_DERIVED_FIELDS
    )
    for field in namespace_fields:
        cases.append(
            OracleFaultCase(
                name=f"deny_namespace_drift_{field}",
                kind="namespace_drift",
                expected_action="deny_reuse",
                expected_enforce=True,
                expected_diagnostic_field=field,
                payload=_namespace_drift_request(field),
            )
        )
    for field in namespace_fields:
        cases.append(
            OracleFaultCase(
                name=f"deny_missing_namespace_{field}",
                kind="missing_namespace",
                expected_action="deny_missing_namespace",
                expected_enforce=True,
                expected_diagnostic_field=field,
                payload=_missing_namespace_request(field),
            )
        )
    return tuple(cases)


def _fault_results(
    *,
    cases: tuple[OracleFaultCase, ...],
    batch_report: StaleKvOracleBatchReport,
) -> tuple[OracleFaultResult, ...]:
    results: list[OracleFaultResult] = []
    for case, decision in zip(cases, batch_report.decisions, strict=True):
        observed_mismatch = tuple(decision.mismatch_fields)
        observed_missing = tuple(decision.missing_fields)
        diagnostic_ok = (
            case.expected_diagnostic_field is None
            or case.expected_diagnostic_field in observed_mismatch
            or case.expected_diagnostic_field in observed_missing
        )
        passed = (
            decision.action == case.expected_action
            and decision.enforce is case.expected_enforce
            and diagnostic_ok
        )
        results.append(
            OracleFaultResult(
                name=case.name,
                kind=case.kind,
                expected_action=case.expected_action,
                observed_action=decision.action,
                expected_enforce=case.expected_enforce,
                observed_enforce=decision.enforce,
                expected_diagnostic_field=case.expected_diagnostic_field,
                observed_mismatch_fields=observed_mismatch,
                observed_missing_fields=observed_missing,
                passed=passed,
            )
        )
    return tuple(results)


def _fault_stats(results: tuple[OracleFaultResult, ...]) -> OracleFaultStats:
    return OracleFaultStats(
        case_count=len(results),
        allow_control_case_count=_count_kind(results, "allow_control"),
        source_version_fault_count=_count_kind(results, "source_version_fault"),
        namespace_drift_case_count=_count_kind(results, "namespace_drift"),
        missing_namespace_case_count=_count_kind(results, "missing_namespace"),
        incomplete_request_case_count=_count_kind(results, "incomplete_request"),
        correct_action_count=sum(
            1 for result in results if result.expected_action == result.observed_action
        ),
        correct_enforcement_count=sum(
            1 for result in results if result.expected_enforce is result.observed_enforce
        ),
        diagnostic_match_count=sum(1 for result in results if _diagnostic_matches(result)),
        failed_case_count=sum(1 for result in results if not result.passed),
    )


def _fault_status(stats: OracleFaultStats) -> OracleFaultStatus:
    if stats.failed_case_count > 0:
        return "fail"
    if (
        stats.allow_control_case_count == 0
        or stats.namespace_drift_case_count == 0
        or stats.missing_namespace_case_count == 0
        or stats.incomplete_request_case_count == 0
    ):
        return "warn"
    return "pass"


def _fault_recommendations(stats: OracleFaultStats) -> tuple[dict[str, str], ...]:
    if stats.failed_case_count > 0:
        return (
            {
                "priority": "high",
                "title": "Fix fail-closed oracle contract before runtime adapters",
                "rationale": f"{stats.failed_case_count} generated oracle-boundary fault cases failed.",
            },
        )
    return (
        {
            "priority": "medium",
            "title": "Use fault injection as an adapter contract gate",
            "rationale": (
                "Clean reuse was allowed and every generated stale, drifted, missing, "
                "or incomplete reuse request failed closed."
            ),
        },
    )


def _fault_result_to_dict(result: OracleFaultResult) -> dict[str, Any]:
    return {
        "name": result.name,
        "kind": result.kind,
        "expected_action": result.expected_action,
        "observed_action": result.observed_action,
        "expected_enforce": result.expected_enforce,
        "observed_enforce": result.observed_enforce,
        "expected_diagnostic_field": result.expected_diagnostic_field,
        "observed_mismatch_fields": list(result.observed_mismatch_fields),
        "observed_missing_fields": list(result.observed_missing_fields),
        "passed": result.passed,
    }


def _diagnostic_matches(result: OracleFaultResult) -> bool:
    if result.expected_diagnostic_field is None:
        return True
    return (
        result.expected_diagnostic_field in result.observed_mismatch_fields
        or result.expected_diagnostic_field in result.observed_missing_fields
    )


def _count_kind(results: tuple[OracleFaultResult, ...], kind: str) -> int:
    return sum(1 for result in results if result.kind == kind)


def _oracle_request(
    *,
    request_id: str,
    stored_version: str = "v1",
    expected_version: str = "v1",
) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "kv_block_id": f"kv-{request_id}",
        "tokens": 640,
        "stored_namespace": _namespace(),
        "expected_namespace": _namespace(),
        "stored_source_refs": [_source_ref(version=stored_version)],
        "expected_source_refs": [_source_ref(version=expected_version)],
    }


def _namespace_drift_request(field: str) -> dict[str, Any]:
    payload = _oracle_request(request_id=f"fault-drift-{field}")
    expected_namespace = dict(payload["expected_namespace"])
    expected_namespace[field] = _alternate_namespace_value(field, str(expected_namespace[field]))
    payload["expected_namespace"] = expected_namespace
    return payload


def _missing_namespace_request(field: str) -> dict[str, Any]:
    payload = _oracle_request(request_id=f"fault-missing-{field}")
    stored_namespace = dict(payload["stored_namespace"])
    expected_namespace = dict(payload["expected_namespace"])
    stored_namespace.pop(field, None)
    expected_namespace.pop(field, None)
    payload["stored_namespace"] = stored_namespace
    payload["expected_namespace"] = expected_namespace
    return payload


def _without_keys(payload: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    copied = dict(payload)
    for key in keys:
        copied.pop(key, None)
    return copied


def _namespace() -> dict[str, str]:
    return {
        "model_id": "qwen-coder-7b",
        "engine_version": "vllm-demo",
        "tokenizer_id": "qwen-tokenizer-demo",
        "chat_template_id": "chatml-demo",
        "adapter_id": "none",
        "tenant_scope": "tenant-demo",
        "cache_generation": "gen-001",
        "prompt_role": "user",
        "token_position": "0:640",
        "attention_mask": "causal",
        "kv_layout": "paged-v1",
    }


def _source_ref(*, version: str) -> dict[str, str]:
    return {
        "source_id": "source-oracle-fault",
        "source_kind": "repo_file",
        "version": version,
    }


def _alternate_namespace_value(field: str, current: str) -> str:
    if field == "token_position":
        return "640:1280"
    if field == "attention_mask":
        return "bidirectional"
    if field == "kv_layout":
        return "contiguous-v2"
    if field == "tenant_scope":
        return "tenant-other"
    if field == "cache_generation":
        return "gen-002"
    return f"{current}-drift"


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )


def _assert_oracle_fault_artifacts_safe(report: StaleKvOracleFaultInjectionReport) -> None:
    paths = [
        report.outputs["json"],
        report.outputs["markdown"],
        report.outputs["requests_jsonl"],
    ]
    serialized = "\n".join(path.read_text(encoding="utf-8") for path in paths if path.is_file())
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV oracle fault artifact contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV oracle fault artifact contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV oracle fault artifact leaked raw text field name: {forbidden}"
            )
