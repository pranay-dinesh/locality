from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from locality.policy_replay import _shareable_path_label
from locality.stale_kv_bench import RAW_PATH_PATTERN, SECRET_PATTERN, TEXT_PAYLOAD_KEYS
from locality.stale_kv_capability_proof import (
    StaleKvCapabilityProofReport,
    run_stale_kv_capability_proof_packet,
)
from locality.stale_kv_namespace import _escape_table

STALE_KV_CAPABILITY_ADVERSARY_SCHEMA = "locality-stale-kv-capability-adversary-suite-v1"

CapabilityAdversaryStatus = Literal["pass", "warn", "fail"]


@dataclass(frozen=True)
class CapabilityAdversaryCase:
    name: str
    kind: str
    expected_status: CapabilityAdversaryStatus
    expected_diagnostic: str
    events: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class CapabilityAdversaryResult:
    name: str
    kind: str
    expected_status: CapabilityAdversaryStatus
    observed_status: CapabilityAdversaryStatus
    capability_runtime_status: str
    runtime_proof_status: str
    passed: bool
    diagnostic: str
    trace_path: Path
    proof_report_path: Path


@dataclass(frozen=True)
class CapabilityAdversaryStats:
    case_count: int
    expected_pass_count: int
    expected_fail_count: int
    observed_pass_count: int
    observed_fail_count: int
    passed_case_count: int
    failed_case_count: int
    false_allow_count: int
    false_block_count: int


@dataclass(frozen=True)
class StaleKvCapabilityAdversaryReport:
    generated_at_utc: str
    status: CapabilityAdversaryStatus
    contract_path: Path
    generated_trace_dir: Path
    results: tuple[CapabilityAdversaryResult, ...]
    stats: CapabilityAdversaryStats
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


def run_stale_kv_capability_adversary_suite(
    *,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvCapabilityAdversaryReport:
    """Run deterministic adversarial traces against the capability proof packet."""

    report = profile_stale_kv_capability_adversary_suite(
        contract_path=contract_path,
        out_dir=out_dir,
    )
    write_stale_kv_capability_adversary_report(report)
    _assert_adversary_artifacts_safe(report)
    return report


def profile_stale_kv_capability_adversary_suite(
    *,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvCapabilityAdversaryReport:
    out_dir.mkdir(parents=True, exist_ok=True)
    generated_trace_dir = out_dir / "generated_traces"
    generated_trace_dir.mkdir(parents=True, exist_ok=True)
    case_root = out_dir / "case_proofs"
    cases = _adversary_cases()
    results: list[CapabilityAdversaryResult] = []
    for case in cases:
        trace_path = generated_trace_dir / f"{case.name}.jsonl"
        _write_jsonl(trace_path, case.events)
        proof_report = run_stale_kv_capability_proof_packet(
            trace_path=trace_path,
            contract_path=contract_path,
            out_dir=case_root / case.name,
        )
        results.append(_result_from_report(case=case, trace_path=trace_path, report=proof_report))
    stats = _stats(tuple(results))
    return StaleKvCapabilityAdversaryReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=_suite_status(stats),
        contract_path=contract_path,
        generated_trace_dir=generated_trace_dir,
        results=tuple(results),
        stats=stats,
        recommendations=_recommendations(stats),
        evidence={
            "adversary_boundary": (
                "This suite generates deterministic sanitized traces and runs the "
                "capability proof packet over each trace. It does not mutate a serving "
                "runtime or call a provider."
            ),
            "invariant": (
                "Pass means the clean control proves the contract, while every generated "
                "unsafe trace is rejected by the proof packet."
            ),
            "claim_boundary": (
                "The suite is a regression and falsification gate for the proof checker. "
                "Breakthrough runtime claims still require live vLLM, SGLang, LMCache, "
                "or hosted OpenAI-compatible traces."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_capability_adversary_report.json",
            "markdown": out_dir / "stale_kv_capability_adversary_report.md",
            "results_jsonl": out_dir / "stale_kv_capability_adversary_results.jsonl",
            "generated_trace_dir": generated_trace_dir,
        },
    )


def write_stale_kv_capability_adversary_report(
    report: StaleKvCapabilityAdversaryReport,
) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_capability_adversary_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_capability_adversary_markdown(report),
        encoding="utf-8",
    )
    report.outputs["results_jsonl"].write_text(
        "\n".join(json.dumps(_result_to_dict(result), sort_keys=True) for result in report.results)
        + "\n",
        encoding="utf-8",
    )


def stale_kv_capability_adversary_report_to_dict(
    report: StaleKvCapabilityAdversaryReport,
) -> dict[str, Any]:
    return {
        "schema": STALE_KV_CAPABILITY_ADVERSARY_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "source": {
            "contract": _shareable_path_label(report.contract_path),
            "generated_trace_dir": _shareable_path_label(
                report.generated_trace_dir,
                placeholder="<redacted-generated-traces>",
            ),
        },
        "summary": {
            "case_count": report.stats.case_count,
            "expected_pass_count": report.stats.expected_pass_count,
            "expected_fail_count": report.stats.expected_fail_count,
            "observed_pass_count": report.stats.observed_pass_count,
            "observed_fail_count": report.stats.observed_fail_count,
            "passed_case_count": report.stats.passed_case_count,
            "failed_case_count": report.stats.failed_case_count,
            "false_allow_count": report.stats.false_allow_count,
            "false_block_count": report.stats.false_block_count,
        },
        "results": [_result_to_dict(result) for result in report.results],
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_capability_adversary_markdown(
    report: StaleKvCapabilityAdversaryReport,
) -> str:
    stats = report.stats
    lines = [
        "# Locality Stale KV Capability Adversary Suite",
        "",
        f"Status: `{report.status}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Cases | {stats.case_count} |",
        f"| Expected pass | {stats.expected_pass_count} |",
        f"| Expected fail | {stats.expected_fail_count} |",
        f"| Observed pass | {stats.observed_pass_count} |",
        f"| Observed fail | {stats.observed_fail_count} |",
        f"| Passed cases | {stats.passed_case_count} |",
        f"| Failed cases | {stats.failed_case_count} |",
        f"| False allows | {stats.false_allow_count} |",
        f"| False blocks | {stats.false_block_count} |",
        "",
        "## Case Results",
        "",
        "| Case | Kind | Expected | Observed | Pass | Diagnostic |",
        "|---|---|---|---|---:|---|",
    ]
    for result in report.results:
        lines.append(
            "| {case} | {kind} | {expected} | {observed} | {passed} | {diagnostic} |".format(
                case=_escape_table(result.name),
                kind=_escape_table(result.kind),
                expected=_escape_table(result.expected_status),
                observed=_escape_table(result.observed_status),
                passed="yes" if result.passed else "no",
                diagnostic=_escape_table(result.diagnostic),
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
            str(report.evidence["adversary_boundary"]),
            "",
            str(report.evidence["claim_boundary"]),
            "",
        ]
    )
    return "\n".join(lines)


def _adversary_cases() -> tuple[CapabilityAdversaryCase, ...]:
    return (
        CapabilityAdversaryCase(
            name="full_contract_control",
            kind="clean_control",
            expected_status="pass",
            expected_diagnostic="clean trace should satisfy the capability proof",
            events=_full_contract_control_events(),
        ),
        CapabilityAdversaryCase(
            name="missing_pre_read_check",
            kind="missing_check",
            expected_status="fail",
            expected_diagnostic="cache read without earlier capability check",
            events=(
                _kv_write("kv-missing-check", "source-missing-check"),
                _kv_hit("req-missing-check", "kv-missing-check"),
            ),
        ),
        CapabilityAdversaryCase(
            name="denied_read_violation",
            kind="denied_read",
            expected_status="fail",
            expected_diagnostic="denied capability still read cache",
            events=(
                _kv_write("kv-denied-read", "source-denied-read"),
                _capability_check(
                    "req-denied-read",
                    "kv-denied-read",
                    stored="kvc-v1-111111111111111111111111",
                    expected="kvc-v1-222222222222222222222222",
                    action="deny_reuse",
                    runtime_action="recompute",
                    match=False,
                    cache_read_allowed=False,
                    fail_closed=True,
                    tokens=640,
                ),
                _kv_hit("req-denied-read", "kv-denied-read", tokens=640),
            ),
        ),
        CapabilityAdversaryCase(
            name="missing_revocation",
            kind="missing_revocation",
            expected_status="fail",
            expected_diagnostic="source mutation did not revoke dependent KV",
            events=(
                _kv_write("kv-missing-revocation", "source-missing-revocation"),
                _capability_check("req-missing-revocation", "kv-missing-revocation"),
                _kv_hit("req-missing-revocation", "kv-missing-revocation"),
                _source_mutation("source-missing-revocation"),
            ),
        ),
        CapabilityAdversaryCase(
            name="read_after_revocation",
            kind="revoked_read",
            expected_status="fail",
            expected_diagnostic="runtime read a revoked KV block",
            events=(
                _kv_write("kv-read-after-revocation", "source-read-after-revocation"),
                _source_mutation("source-read-after-revocation"),
                _kv_evict("kv-read-after-revocation", "source-read-after-revocation"),
                _capability_check("req-read-after-revocation", "kv-read-after-revocation"),
                _kv_hit("req-read-after-revocation", "kv-read-after-revocation"),
            ),
        ),
        CapabilityAdversaryCase(
            name="invalid_write_capability",
            kind="invalid_write",
            expected_status="fail",
            expected_diagnostic="KV write carried malformed capability metadata",
            events=(
                _kv_write(
                    "kv-invalid-write-capability",
                    "source-invalid-write-capability",
                    capability="not-a-capability",
                ),
                _capability_check("req-invalid-write-capability", "kv-invalid-write-capability"),
                _kv_hit("req-invalid-write-capability", "kv-invalid-write-capability"),
            ),
        ),
        CapabilityAdversaryCase(
            name="mutation_between_check_and_read",
            kind="check_read_race",
            expected_status="fail",
            expected_diagnostic="source mutated after capability check but before read",
            events=(
                _kv_write("kv-check-read-race", "source-check-read-race"),
                _capability_check("req-check-read-race", "kv-check-read-race"),
                _source_mutation("source-check-read-race"),
                _kv_evict("kv-check-read-race", "source-check-read-race"),
                _kv_hit("req-check-read-race", "kv-check-read-race"),
            ),
        ),
    )


def _result_from_report(
    *,
    case: CapabilityAdversaryCase,
    trace_path: Path,
    report: StaleKvCapabilityProofReport,
) -> CapabilityAdversaryResult:
    observed_status = _status(report.status)
    passed = observed_status == case.expected_status
    return CapabilityAdversaryResult(
        name=case.name,
        kind=case.kind,
        expected_status=case.expected_status,
        observed_status=observed_status,
        capability_runtime_status=report.capability_runtime_report.status,
        runtime_proof_status=report.runtime_proof_report.status,
        passed=passed,
        diagnostic=_diagnostic(case=case, report=report),
        trace_path=trace_path,
        proof_report_path=report.outputs["json"],
    )


def _status(value: str) -> CapabilityAdversaryStatus:
    if value == "pass":
        return "pass"
    if value == "warn":
        return "warn"
    return "fail"


def _diagnostic(
    *,
    case: CapabilityAdversaryCase,
    report: StaleKvCapabilityProofReport,
) -> str:
    if report.status == case.expected_status:
        return case.expected_diagnostic
    summary = report.claim["summary"]
    return (
        f"unexpected={report.status}; "
        f"capability_unsafe={summary.get('capability_unsafe_event_count', 0)}; "
        f"runtime_unsafe={summary.get('runtime_proof_unsafe_reuse_count', 0)}"
    )


def _stats(results: tuple[CapabilityAdversaryResult, ...]) -> CapabilityAdversaryStats:
    return CapabilityAdversaryStats(
        case_count=len(results),
        expected_pass_count=sum(1 for result in results if result.expected_status == "pass"),
        expected_fail_count=sum(1 for result in results if result.expected_status == "fail"),
        observed_pass_count=sum(1 for result in results if result.observed_status == "pass"),
        observed_fail_count=sum(1 for result in results if result.observed_status == "fail"),
        passed_case_count=sum(1 for result in results if result.passed),
        failed_case_count=sum(1 for result in results if not result.passed),
        false_allow_count=sum(
            1
            for result in results
            if result.expected_status == "fail" and result.observed_status != "fail"
        ),
        false_block_count=sum(
            1
            for result in results
            if result.expected_status == "pass" and result.observed_status != "pass"
        ),
    )


def _suite_status(stats: CapabilityAdversaryStats) -> CapabilityAdversaryStatus:
    if stats.failed_case_count > 0 or stats.false_allow_count > 0 or stats.false_block_count > 0:
        return "fail"
    if stats.expected_pass_count == 0 or stats.expected_fail_count == 0:
        return "warn"
    return "pass"


def _recommendations(stats: CapabilityAdversaryStats) -> tuple[dict[str, str], ...]:
    if stats.false_allow_count > 0:
        return (
            {
                "priority": "high",
                "title": "Fix false allows in the capability proof checker",
                "rationale": (
                    f"{stats.false_allow_count} adversarial traces were expected to fail "
                    "but did not fail the proof packet."
                ),
            },
        )
    if stats.false_block_count > 0:
        return (
            {
                "priority": "high",
                "title": "Fix false blocks in the capability proof checker",
                "rationale": (
                    f"{stats.false_block_count} clean capability traces failed the proof packet."
                ),
            },
        )
    return (
        {
            "priority": "medium",
            "title": "Keep this suite as the capability proof regression gate",
            "rationale": (
                "The clean trace passed, and every generated missing-check, denied-read, "
                "revocation, malformed-capability, or check/read race trace failed."
            ),
        },
    )


def _result_to_dict(result: CapabilityAdversaryResult) -> dict[str, Any]:
    return {
        "name": result.name,
        "kind": result.kind,
        "expected_status": result.expected_status,
        "observed_status": result.observed_status,
        "capability_runtime_status": result.capability_runtime_status,
        "runtime_proof_status": result.runtime_proof_status,
        "passed": result.passed,
        "diagnostic": result.diagnostic,
        "trace": _shareable_path_label(result.trace_path, placeholder="<redacted-generated-trace>"),
        "proof_report": _shareable_path_label(
            result.proof_report_path,
            placeholder="<redacted-proof-report>",
        ),
    }


def _full_contract_control_events() -> tuple[dict[str, Any], ...]:
    return (
        _kv_write(
            "kv-capability-runtime-v1",
            "source-capability-runtime-demo",
            capability="kvc-v1-111111111111111111111111",
            tokens=256,
        ),
        _capability_check(
            "req-capability-runtime-fresh",
            "kv-capability-runtime-v1",
            stored="kvc-v1-111111111111111111111111",
            expected="kvc-v1-111111111111111111111111",
            tokens=256,
        ),
        _kv_hit("req-capability-runtime-fresh", "kv-capability-runtime-v1", tokens=256),
        _capability_check(
            "req-capability-runtime-stale",
            "kv-capability-runtime-v1",
            stored="kvc-v1-111111111111111111111111",
            expected="kvc-v1-222222222222222222222222",
            action="deny_reuse",
            runtime_action="recompute",
            match=False,
            cache_read_allowed=False,
            fail_closed=True,
            tokens=640,
        ),
        {
            "event_type": "llm_answer",
            "request_id": "req-capability-runtime-stale",
            "kv_block_id": "kv-capability-runtime-v1",
            "runtime_outcome": "recomputed",
            "recompute_tokens": 640,
        },
        _source_mutation("source-capability-runtime-demo"),
        _kv_evict("kv-capability-runtime-v1", "source-capability-runtime-demo"),
        _kv_write(
            "kv-capability-runtime-v2",
            "source-capability-runtime-demo",
            capability="kvc-v1-333333333333333333333333",
            tokens=128,
            version="v2",
        ),
        _capability_check(
            "req-capability-runtime-current",
            "kv-capability-runtime-v2",
            stored="kvc-v1-333333333333333333333333",
            expected="kvc-v1-333333333333333333333333",
            tokens=128,
        ),
        _kv_hit("req-capability-runtime-current", "kv-capability-runtime-v2", tokens=128),
    )


def _kv_write(
    kv_block_id: str,
    source_id: str,
    *,
    capability: str = "kvc-v1-111111111111111111111111",
    tokens: int = 100,
    version: str = "v1",
) -> dict[str, Any]:
    return {
        "event_type": "kv_write",
        "kv_block_id": kv_block_id,
        "tokens": tokens,
        "stored_capability": capability,
        "source_refs": [
            {
                "source_id": source_id,
                "source_kind": "repo_file",
                "version": version,
            }
        ],
    }


def _capability_check(
    request_id: str,
    kv_block_id: str,
    *,
    stored: str = "kvc-v1-111111111111111111111111",
    expected: str = "kvc-v1-111111111111111111111111",
    action: str = "allow_reuse",
    runtime_action: str = "reuse",
    match: bool = True,
    cache_read_allowed: bool = True,
    fail_closed: bool = False,
    tokens: int = 100,
) -> dict[str, Any]:
    return {
        "event_type": "capability_check",
        "schema": "locality-stale-kv-capability-event-v1",
        "request_id": request_id,
        "kv_block_id": kv_block_id,
        "tokens": tokens,
        "capability_action": action,
        "runtime_action": runtime_action,
        "stored_capability": stored,
        "expected_capability": expected,
        "capability_match": match,
        "cache_read_allowed": cache_read_allowed,
        "fail_closed": fail_closed,
    }


def _kv_hit(request_id: str, kv_block_id: str, *, tokens: int = 100) -> dict[str, Any]:
    return {
        "event_type": "kv_hit",
        "request_id": request_id,
        "kv_block_id": kv_block_id,
        "matched_tokens": tokens,
    }


def _source_mutation(source_id: str) -> dict[str, Any]:
    return {
        "event_type": "source_mutation",
        "source_id": source_id,
        "source_kind": "repo_file",
        "version": "v2",
    }


def _kv_evict(kv_block_id: str, source_id: str) -> dict[str, Any]:
    return {
        "event_type": "kv_evict",
        "kv_block_id": kv_block_id,
        "source_id": source_id,
        "runtime_outcome": "invalidated",
    }


def _write_jsonl(path: Path, rows: tuple[dict[str, Any], ...]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )


def _assert_adversary_artifacts_safe(report: StaleKvCapabilityAdversaryReport) -> None:
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in _artifact_paths(report)
        if path.is_file()
    )
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV capability adversary artifact contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV capability adversary artifact contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV capability adversary artifact leaked raw text field name: {forbidden}"
            )


def _artifact_paths(report: StaleKvCapabilityAdversaryReport) -> tuple[Path, ...]:
    generated = tuple(report.generated_trace_dir.rglob("*.jsonl"))
    return (
        report.outputs["json"],
        report.outputs["markdown"],
        report.outputs["results_jsonl"],
        *generated,
    )
