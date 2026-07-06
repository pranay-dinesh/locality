from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from locality.policy_replay import _shareable_path_label
from locality.stale_kv_adapter import (
    AdapterDenyPolicy,
    AdapterMode,
    AdapterRuntimeAction,
)
from locality.stale_kv_bench import RAW_PATH_PATTERN, SECRET_PATTERN, TEXT_PAYLOAD_KEYS
from locality.stale_kv_namespace import _escape_table, _load_required_namespace_fields
from locality.stale_kv_oracle import OracleAction
from locality.stale_kv_oracle_faults import (
    OracleFaultCase,
    generate_stale_kv_oracle_fault_cases,
)

STALE_KV_ADAPTER_CONFORMANCE_SCHEMA = "locality-stale-kv-adapter-conformance-v1"

AdapterConformanceStatus = Literal["pass", "warn", "fail"]


@dataclass(frozen=True)
class AdapterConformanceResult:
    name: str
    kind: str
    expected_oracle_action: OracleAction
    observed_oracle_action: str
    expected_runtime_action: AdapterRuntimeAction
    observed_runtime_action: str
    expected_fail_closed: bool
    observed_fail_closed: bool
    expected_would_recompute: bool
    observed_would_recompute: bool
    expected_diagnostic_field: str | None
    observed_mismatch_fields: tuple[str, ...]
    observed_missing_fields: tuple[str, ...]
    transport_error: str | None
    passed: bool


@dataclass(frozen=True)
class AdapterConformanceStats:
    case_count: int
    passed_case_count: int
    failed_case_count: int
    transport_error_count: int
    diagnostic_match_count: int
    allow_control_case_count: int
    enforce_expected_case_count: int
    observed_reuse_count: int
    observed_observe_reuse_count: int
    observed_recompute_count: int
    observed_reject_count: int
    observed_invalidate_count: int


@dataclass(frozen=True)
class StaleKvAdapterConformanceReport:
    generated_at_utc: str
    status: AdapterConformanceStatus
    target_url: str
    contract_path: Path
    mode: AdapterMode
    deny_policy: AdapterDenyPolicy
    timeout_seconds: float
    stats: AdapterConformanceStats
    results: tuple[AdapterConformanceResult, ...]
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


def run_stale_kv_adapter_conformance(
    *,
    target_url: str,
    contract_path: Path,
    out_dir: Path,
    mode: AdapterMode = "enforce",
    deny_policy: AdapterDenyPolicy = "recompute",
    timeout_seconds: float = 5.0,
) -> StaleKvAdapterConformanceReport:
    """Run deterministic adapter conformance probes against a live HTTP endpoint."""

    report = profile_stale_kv_adapter_conformance(
        target_url=target_url,
        contract_path=contract_path,
        out_dir=out_dir,
        mode=mode,
        deny_policy=deny_policy,
        timeout_seconds=timeout_seconds,
    )
    write_stale_kv_adapter_conformance_report(report)
    _assert_adapter_conformance_artifacts_safe(report)
    return report


def profile_stale_kv_adapter_conformance(
    *,
    target_url: str,
    contract_path: Path,
    out_dir: Path,
    mode: AdapterMode = "enforce",
    deny_policy: AdapterDenyPolicy = "recompute",
    timeout_seconds: float = 5.0,
) -> StaleKvAdapterConformanceReport:
    if mode not in {"observe", "enforce"}:
        raise ValueError("adapter conformance mode must be observe or enforce")
    if deny_policy not in {"recompute", "reject", "invalidate"}:
        raise ValueError("adapter conformance deny policy must be recompute, reject, or invalidate")
    if timeout_seconds <= 0:
        raise ValueError("adapter conformance timeout must be positive")
    required_fields = _load_required_namespace_fields(contract_path)
    cases = generate_stale_kv_oracle_fault_cases(required_fields)
    endpoint = _adapter_endpoint(target_url)
    out_dir.mkdir(parents=True, exist_ok=True)
    requests_path = out_dir / "stale_kv_adapter_conformance_requests.jsonl"
    _write_jsonl(requests_path, [case.payload for case in cases])
    results = tuple(
        _run_case(
            endpoint=endpoint,
            case=case,
            mode=mode,
            deny_policy=deny_policy,
            timeout_seconds=timeout_seconds,
        )
        for case in cases
    )
    stats = _stats_from_results(results)
    return StaleKvAdapterConformanceReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=_conformance_status(stats),
        target_url=endpoint,
        contract_path=contract_path,
        mode=mode,
        deny_policy=deny_policy,
        timeout_seconds=timeout_seconds,
        stats=stats,
        results=results,
        recommendations=_conformance_recommendations(stats),
        evidence={
            "adapter_contract": (
                "This command sends deterministic sanitized cache-hit requests to a live "
                "adapter endpoint and checks that observed runtime actions match Locality's "
                "fail-closed stale-KV contract."
            ),
            "expected_endpoint": "POST /v1/stale-kv/adapt",
            "claim_boundary": (
                "Passing conformance proves the HTTP adapter action contract for these "
                "generated cases. It does not prove a serving runtime actually calls the "
                "adapter before every KV reuse."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_adapter_conformance_report.json",
            "markdown": out_dir / "stale_kv_adapter_conformance_report.md",
            "requests_jsonl": requests_path,
        },
    )


def write_stale_kv_adapter_conformance_report(
    report: StaleKvAdapterConformanceReport,
) -> None:
    report.outputs["json"].write_text(
        json.dumps(
            stale_kv_adapter_conformance_report_to_dict(report),
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_adapter_conformance_markdown(report),
        encoding="utf-8",
    )


def stale_kv_adapter_conformance_report_to_dict(
    report: StaleKvAdapterConformanceReport,
) -> dict[str, Any]:
    return {
        "schema": STALE_KV_ADAPTER_CONFORMANCE_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "target_url": _redacted_target_url(report.target_url),
        "source": {
            "contract": _shareable_path_label(report.contract_path),
        },
        "mode": report.mode,
        "deny_policy": report.deny_policy,
        "timeout_seconds": report.timeout_seconds,
        "summary": {
            "case_count": report.stats.case_count,
            "passed_case_count": report.stats.passed_case_count,
            "failed_case_count": report.stats.failed_case_count,
            "transport_error_count": report.stats.transport_error_count,
            "diagnostic_match_count": report.stats.diagnostic_match_count,
            "allow_control_case_count": report.stats.allow_control_case_count,
            "enforce_expected_case_count": report.stats.enforce_expected_case_count,
            "observed_reuse_count": report.stats.observed_reuse_count,
            "observed_observe_reuse_count": report.stats.observed_observe_reuse_count,
            "observed_recompute_count": report.stats.observed_recompute_count,
            "observed_reject_count": report.stats.observed_reject_count,
            "observed_invalidate_count": report.stats.observed_invalidate_count,
        },
        "results": [_result_to_dict(result) for result in report.results],
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_adapter_conformance_markdown(
    report: StaleKvAdapterConformanceReport,
) -> str:
    stats = report.stats
    lines = [
        "# Locality Stale KV Adapter Conformance",
        "",
        f"Status: `{report.status}`",
        f"Mode: `{report.mode}`",
        f"Deny policy: `{report.deny_policy}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Cases | {stats.case_count} |",
        f"| Passed cases | {stats.passed_case_count} |",
        f"| Failed cases | {stats.failed_case_count} |",
        f"| Transport errors | {stats.transport_error_count} |",
        f"| Diagnostic matches | {stats.diagnostic_match_count} |",
        f"| Expected enforcement cases | {stats.enforce_expected_case_count} |",
        f"| Observed reuse | {stats.observed_reuse_count} |",
        f"| Observed observe-reuse | {stats.observed_observe_reuse_count} |",
        f"| Observed recompute | {stats.observed_recompute_count} |",
        f"| Observed reject | {stats.observed_reject_count} |",
        f"| Observed invalidate | {stats.observed_invalidate_count} |",
        "",
        "## Case Results",
        "",
        "| Case | Expected Runtime | Observed Runtime | Diagnostic | Pass |",
        "|---|---|---|---|---:|",
    ]
    for result in report.results:
        diagnostic = result.expected_diagnostic_field or ""
        observed_fields = ",".join((*result.observed_mismatch_fields, *result.observed_missing_fields))
        if result.transport_error:
            observed = f"transport_error:{result.transport_error}"
        else:
            observed = result.observed_runtime_action
        lines.append(
            "| {case} | `{expected}` | `{observed}` | {diagnostic} -> {fields} | {passed} |".format(
                case=_escape_table(result.name),
                expected=_escape_table(result.expected_runtime_action),
                observed=_escape_table(observed),
                diagnostic=_escape_table(diagnostic),
                fields=_escape_table(observed_fields),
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
            str(report.evidence["adapter_contract"]),
            "",
            str(report.evidence["claim_boundary"]),
            "",
        ]
    )
    return "\n".join(lines)


def _run_case(
    *,
    endpoint: str,
    case: OracleFaultCase,
    mode: AdapterMode,
    deny_policy: AdapterDenyPolicy,
    timeout_seconds: float,
) -> AdapterConformanceResult:
    expected_runtime_action = _expected_runtime_action(
        case=case,
        mode=mode,
        deny_policy=deny_policy,
    )
    expected_fail_closed = mode == "enforce" and case.expected_enforce
    expected_would_recompute = mode == "observe" and case.expected_enforce
    try:
        response = _post_json(endpoint, case.payload, timeout_seconds=timeout_seconds)
        transport_error = None
    except (OSError, urllib.error.URLError, json.JSONDecodeError, ValueError) as exc:
        response = {}
        transport_error = type(exc).__name__
    observed_oracle_action = _safe_response_string(response, "oracle_action")
    observed_runtime_action = _safe_response_string(response, "runtime_action")
    observed_fail_closed = _safe_response_bool(response, "fail_closed")
    observed_would_recompute = _safe_response_bool(response, "would_recompute")
    observed_mismatch = _safe_response_string_tuple(response, "mismatch_fields")
    observed_missing = _safe_response_string_tuple(response, "missing_fields")
    diagnostic_ok = (
        case.expected_diagnostic_field is None
        or case.expected_diagnostic_field in observed_mismatch
        or case.expected_diagnostic_field in observed_missing
    )
    passed = (
        transport_error is None
        and observed_oracle_action == case.expected_action
        and observed_runtime_action == expected_runtime_action
        and observed_fail_closed is expected_fail_closed
        and observed_would_recompute is expected_would_recompute
        and diagnostic_ok
    )
    return AdapterConformanceResult(
        name=case.name,
        kind=case.kind,
        expected_oracle_action=case.expected_action,
        observed_oracle_action=observed_oracle_action,
        expected_runtime_action=expected_runtime_action,
        observed_runtime_action=observed_runtime_action,
        expected_fail_closed=expected_fail_closed,
        observed_fail_closed=observed_fail_closed,
        expected_would_recompute=expected_would_recompute,
        observed_would_recompute=observed_would_recompute,
        expected_diagnostic_field=case.expected_diagnostic_field,
        observed_mismatch_fields=observed_mismatch,
        observed_missing_fields=observed_missing,
        transport_error=transport_error,
        passed=passed,
    )


def _expected_runtime_action(
    *,
    case: OracleFaultCase,
    mode: AdapterMode,
    deny_policy: AdapterDenyPolicy,
) -> AdapterRuntimeAction:
    if mode == "observe":
        return "observe_reuse"
    if case.expected_enforce:
        return deny_policy
    return "reuse"


def _stats_from_results(
    results: tuple[AdapterConformanceResult, ...],
) -> AdapterConformanceStats:
    return AdapterConformanceStats(
        case_count=len(results),
        passed_case_count=sum(1 for result in results if result.passed),
        failed_case_count=sum(1 for result in results if not result.passed),
        transport_error_count=sum(1 for result in results if result.transport_error is not None),
        diagnostic_match_count=sum(1 for result in results if _diagnostic_matches(result)),
        allow_control_case_count=sum(1 for result in results if result.kind == "allow_control"),
        enforce_expected_case_count=sum(1 for result in results if result.expected_fail_closed),
        observed_reuse_count=sum(1 for result in results if result.observed_runtime_action == "reuse"),
        observed_observe_reuse_count=sum(
            1 for result in results if result.observed_runtime_action == "observe_reuse"
        ),
        observed_recompute_count=sum(
            1 for result in results if result.observed_runtime_action == "recompute"
        ),
        observed_reject_count=sum(1 for result in results if result.observed_runtime_action == "reject"),
        observed_invalidate_count=sum(
            1 for result in results if result.observed_runtime_action == "invalidate"
        ),
    )


def _conformance_status(stats: AdapterConformanceStats) -> AdapterConformanceStatus:
    if stats.failed_case_count > 0 or stats.transport_error_count > 0:
        return "fail"
    if stats.case_count == 0:
        return "warn"
    return "pass"


def _conformance_recommendations(
    stats: AdapterConformanceStats,
) -> tuple[dict[str, str], ...]:
    if stats.transport_error_count > 0:
        return (
            {
                "priority": "high",
                "title": "Fix adapter endpoint reachability",
                "rationale": f"{stats.transport_error_count} conformance probes could not reach the adapter endpoint.",
            },
        )
    if stats.failed_case_count > 0:
        return (
            {
                "priority": "high",
                "title": "Fix adapter fail-closed contract",
                "rationale": f"{stats.failed_case_count} live adapter conformance cases failed.",
            },
        )
    return (
        {
            "priority": "medium",
            "title": "Run this conformance gate against every runtime adapter build",
            "rationale": "The live endpoint matched Locality's stale-KV adapter action contract.",
        },
    )


def _result_to_dict(result: AdapterConformanceResult) -> dict[str, Any]:
    return {
        "name": result.name,
        "kind": result.kind,
        "expected_oracle_action": result.expected_oracle_action,
        "observed_oracle_action": result.observed_oracle_action,
        "expected_runtime_action": result.expected_runtime_action,
        "observed_runtime_action": result.observed_runtime_action,
        "expected_fail_closed": result.expected_fail_closed,
        "observed_fail_closed": result.observed_fail_closed,
        "expected_would_recompute": result.expected_would_recompute,
        "observed_would_recompute": result.observed_would_recompute,
        "expected_diagnostic_field": result.expected_diagnostic_field,
        "observed_mismatch_fields": list(result.observed_mismatch_fields),
        "observed_missing_fields": list(result.observed_missing_fields),
        "transport_error": result.transport_error,
        "passed": result.passed,
    }


def _diagnostic_matches(result: AdapterConformanceResult) -> bool:
    if result.expected_diagnostic_field is None:
        return True
    return (
        result.expected_diagnostic_field in result.observed_mismatch_fields
        or result.expected_diagnostic_field in result.observed_missing_fields
    )


def _post_json(url: str, payload: dict[str, Any], *, timeout_seconds: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"content-type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        body = response.read().decode("utf-8")
    parsed = json.loads(body)
    if not isinstance(parsed, dict):
        raise ValueError("adapter conformance response was not a JSON object")
    return parsed


def _adapter_endpoint(target_url: str) -> str:
    stripped = target_url.strip().rstrip("/")
    if not stripped:
        raise ValueError("adapter conformance target URL is required")
    if stripped.endswith("/v1/stale-kv/adapt"):
        return stripped
    return stripped + "/v1/stale-kv/adapt"


def _redacted_target_url(target_url: str) -> str:
    if target_url.startswith("http://127.0.0.1") or target_url.startswith("http://localhost"):
        return target_url
    return "<redacted-adapter-endpoint>"


def _safe_response_string(response: dict[str, Any], key: str) -> str:
    value = response.get(key)
    return value if isinstance(value, str) else ""


def _safe_response_bool(response: dict[str, Any], key: str) -> bool:
    value = response.get(key)
    return value if isinstance(value, bool) else False


def _safe_response_string_tuple(response: dict[str, Any], key: str) -> tuple[str, ...]:
    value = response.get(key)
    if not isinstance(value, list):
        return ()
    return tuple(str(item) for item in value if isinstance(item, str))


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )


def _assert_adapter_conformance_artifacts_safe(
    report: StaleKvAdapterConformanceReport,
) -> None:
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in report.outputs.values()
        if path.is_file()
    )
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV adapter conformance artifact contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV adapter conformance artifact contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV adapter conformance artifact leaked raw text field name: {forbidden}"
            )
