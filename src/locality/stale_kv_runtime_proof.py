from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from locality.policy_replay import _shareable_path_label
from locality.stale_kv_bench import RAW_PATH_PATTERN, SECRET_PATTERN, TEXT_PAYLOAD_KEYS
from locality.stale_kv_namespace import _escape_table
from locality.stale_kv_runtime_adjustment import (
    StaleKvRuntimeAdjustmentReport,
    run_stale_kv_runtime_adjustment_check,
    stale_kv_runtime_adjustment_report_to_dict,
)
from locality.stale_kv_runtime_trace import (
    StaleKvRuntimeTraceReport,
    run_stale_kv_runtime_trace_check,
    stale_kv_runtime_trace_report_to_dict,
)

STALE_KV_RUNTIME_PROOF_SCHEMA = "locality-stale-kv-runtime-proof-packet-v1"
STALE_KV_RUNTIME_PROOF_CLAIM_SCHEMA = "locality-stale-kv-runtime-proof-claim-v1"
STALE_KV_RUNTIME_PROOF_MANIFEST_SCHEMA = "locality-stale-kv-runtime-proof-manifest-v1"

RuntimeProofStatus = Literal["pass", "warn", "fail"]


@dataclass(frozen=True)
class StaleKvRuntimeProofReport:
    generated_at_utc: str
    status: RuntimeProofStatus
    trace_path: Path
    trace_report: StaleKvRuntimeTraceReport
    adjustment_report: StaleKvRuntimeAdjustmentReport
    claim: dict[str, Any]
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


def run_stale_kv_runtime_proof_packet(
    *,
    trace_path: Path,
    out_dir: Path,
) -> StaleKvRuntimeProofReport:
    """Write a claim-level stale-KV runtime proof packet from runtime trace evidence."""

    report = profile_stale_kv_runtime_proof_packet(
        trace_path=trace_path,
        out_dir=out_dir,
    )
    write_stale_kv_runtime_proof_packet(report)
    _assert_runtime_proof_artifacts_safe(report)
    return report


def profile_stale_kv_runtime_proof_packet(
    *,
    trace_path: Path,
    out_dir: Path,
) -> StaleKvRuntimeProofReport:
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_report = run_stale_kv_runtime_trace_check(
        trace_path=trace_path,
        out_dir=out_dir / "runtime_trace",
    )
    adjustment_report = run_stale_kv_runtime_adjustment_check(
        trace_path=trace_path,
        out_dir=out_dir / "runtime_adjustment",
    )
    generated_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    status = _proof_status(trace_report.status, adjustment_report.status)
    claim = _claim_payload(
        generated_at_utc=generated_at,
        status=status,
        trace_report=trace_report,
        adjustment_report=adjustment_report,
    )
    return StaleKvRuntimeProofReport(
        generated_at_utc=generated_at,
        status=status,
        trace_path=trace_path,
        trace_report=trace_report,
        adjustment_report=adjustment_report,
        claim=claim,
        recommendations=_proof_recommendations(
            status=status,
            trace_report=trace_report,
            adjustment_report=adjustment_report,
        ),
        evidence={
            "direct_evidence": (
                "The packet is built from direct runtime trace events: hook decisions, "
                "KV/cache reuse observations, and recompute/reject/invalidate outcomes."
            ),
            "inferred_evidence": (
                "The packet infers a runtime safety claim only for request/KV pairs "
                "present in the checked trace and only from event order plus matching "
                "sanitized request/KV labels."
            ),
            "claim_boundary": (
                "This packet proves pre-reuse hook invocation and blocking-action "
                "obedience for the checked trace. It does not prove correctness for "
                "uninstrumented runtimes, missing trace spans, or future deployments."
            ),
            "privacy_boundary": (
                "Reports include hashed request/KV labels, event indexes, safe action "
                "names, token counts, artifact hashes, and redacted path labels only. "
                "Raw prompts, tool outputs, source text, local paths, and credentials "
                "are not written."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_runtime_proof_packet.json",
            "markdown": out_dir / "stale_kv_runtime_proof_packet.md",
            "claim_json": out_dir / "claim.json",
            "manifest_json": out_dir / "manifest.json",
        },
    )


def write_stale_kv_runtime_proof_packet(report: StaleKvRuntimeProofReport) -> None:
    report.outputs["claim_json"].write_text(
        json.dumps(report.claim, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_runtime_proof_markdown(report),
        encoding="utf-8",
    )
    report.outputs["json"].write_text(
        json.dumps(stale_kv_runtime_proof_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["manifest_json"].write_text(
        json.dumps(_manifest_payload(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def stale_kv_runtime_proof_report_to_dict(
    report: StaleKvRuntimeProofReport,
) -> dict[str, Any]:
    return {
        "schema": STALE_KV_RUNTIME_PROOF_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "source": {
            "trace": _shareable_path_label(report.trace_path),
        },
        "claim": report.claim,
        "component_status": {
            "pre_reuse_hook_invocation": report.trace_report.status,
            "blocking_action_obedience": report.adjustment_report.status,
        },
        "component_summaries": {
            "runtime_trace": stale_kv_runtime_trace_report_to_dict(report.trace_report)[
                "summary"
            ],
            "runtime_adjustment": stale_kv_runtime_adjustment_report_to_dict(
                report.adjustment_report
            )["summary"],
        },
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_runtime_proof_markdown(report: StaleKvRuntimeProofReport) -> str:
    claim_summary = report.claim["summary"]
    lines = [
        "# Locality Stale KV Runtime Proof Packet",
        "",
        f"Status: `{report.status}`",
        "",
        "## Claim",
        "",
        "| Claim Part | Result |",
        "|---|---:|",
        f"| Pre-reuse hook invocation | `{report.claim['claim']['pre_reuse_hook_invocation']}` |",
        f"| Blocking action obedience | `{report.claim['claim']['blocking_action_obedience']}` |",
        f"| Hook coverage | {claim_summary['hook_coverage_percent']:.1f}% |",
        f"| Adjustment verification | {claim_summary['adjustment_verification_percent']:.1f}% |",
        f"| Unsafe reuse | {claim_summary['unsafe_reuse_count']} |",
        f"| Missing hook decisions | {claim_summary['missing_hook_decision_count']} |",
        f"| Late hook decisions | {claim_summary['late_hook_decision_count']} |",
        f"| Denied-reuse violations | {claim_summary['denied_reuse_violation_count']} |",
        f"| Missing adjustments | {claim_summary['adjustment_missing_count']} |",
        f"| Tokens protected | {claim_summary['tokens_protected']} |",
        f"| Tokens adjusted | {claim_summary['tokens_adjusted']} |",
        "",
        "## Generated Artifacts",
        "",
        "| Artifact | Purpose |",
        "|---|---|",
        "| `stale_kv_runtime_proof_packet.json` | Full proof packet with component summaries. |",
        "| `claim.json` | Minimal machine-readable claim and boundary. |",
        "| `manifest.json` | SHA-256 and size metadata for generated artifacts. |",
        "| `runtime_trace/` | Pre-reuse hook invocation report. |",
        "| `runtime_adjustment/` | Blocking action obedience report. |",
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
            str(report.evidence["direct_evidence"]),
            "",
            str(report.evidence["inferred_evidence"]),
            "",
            str(report.evidence["claim_boundary"]),
            "",
            str(report.evidence["privacy_boundary"]),
            "",
        ]
    )
    return "\n".join(lines)


def _claim_payload(
    *,
    generated_at_utc: str,
    status: RuntimeProofStatus,
    trace_report: StaleKvRuntimeTraceReport,
    adjustment_report: StaleKvRuntimeAdjustmentReport,
) -> dict[str, Any]:
    trace_stats = trace_report.stats
    adjustment_stats = adjustment_report.stats
    denied_reuse_count = max(
        trace_stats.denied_reuse_violation_count,
        adjustment_stats.denied_reuse_violation_count,
    )
    return {
        "schema": STALE_KV_RUNTIME_PROOF_CLAIM_SCHEMA,
        "generated_at_utc": generated_at_utc,
        "status": status,
        "claim": {
            "pre_reuse_hook_invocation": trace_report.status,
            "blocking_action_obedience": adjustment_report.status,
            "runtime_safety_claim": _runtime_safety_claim(status),
        },
        "summary": {
            "hook_coverage_percent": trace_stats.hook_coverage_percent,
            "adjustment_verification_percent": adjustment_stats.adjustment_verification_percent,
            "unsafe_reuse_count": trace_stats.unsafe_reuse_count,
            "missing_hook_decision_count": trace_stats.missing_hook_decision_count,
            "late_hook_decision_count": trace_stats.late_hook_decision_count,
            "denied_reuse_violation_count": denied_reuse_count,
            "adjustment_missing_count": adjustment_stats.adjustment_missing_count,
            "unsafe_adjustment_count": adjustment_stats.unsafe_adjustment_count,
            "protected_reuse_count": trace_stats.protected_reuse_count,
            "blocking_hook_count": trace_stats.blocking_hook_count,
            "adjustment_required_count": adjustment_stats.adjustment_required_count,
            "adjustment_verified_count": adjustment_stats.adjustment_verified_count,
            "tokens_protected": trace_stats.tokens_protected,
            "tokens_unprotected": trace_stats.tokens_unprotected,
            "tokens_adjusted": adjustment_stats.tokens_adjusted,
            "tokens_missing_adjustment": adjustment_stats.tokens_missing_adjustment,
            "tokens_violating_denial": max(
                trace_stats.tokens_violating_denial,
                adjustment_stats.tokens_violating_denial,
            ),
        },
        "claim_boundary": (
            "Applies only to the checked runtime trace and the sanitized request/KV "
            "labels in that trace. Repeat this packet on live traces after runtime "
            "or adapter changes."
        ),
        "evidence_basis": {
            "pre_reuse_hook_invocation": "direct runtime trace ordering",
            "blocking_action_obedience": "direct runtime outcome events",
            "runtime_safety_claim": "inferred from both component reports",
        },
    }


def _proof_status(
    trace_status: str,
    adjustment_status: str,
) -> RuntimeProofStatus:
    if trace_status == "fail" or adjustment_status == "fail":
        return "fail"
    if trace_status == "warn" or adjustment_status == "warn":
        return "warn"
    return "pass"


def _runtime_safety_claim(status: RuntimeProofStatus) -> str:
    if status == "pass":
        return "checked_trace_proves_pre_reuse_hook_and_obedience"
    if status == "warn":
        return "checked_trace_is_incomplete_for_full_runtime_claim"
    return "checked_trace_contains_runtime_safety_violation"


def _proof_recommendations(
    *,
    status: RuntimeProofStatus,
    trace_report: StaleKvRuntimeTraceReport,
    adjustment_report: StaleKvRuntimeAdjustmentReport,
) -> tuple[dict[str, str], ...]:
    if trace_report.status == "fail":
        return (
            {
                "priority": "high",
                "title": "Fix the pre-reuse hook invocation path",
                "rationale": (
                    "The trace contains KV/cache reuse without a prior allowing hook "
                    "decision, a late hook, or reuse after a blocking hook action."
                ),
            },
        )
    if adjustment_report.status == "fail":
        return (
            {
                "priority": "high",
                "title": "Fix runtime obedience after blocking hook actions",
                "rationale": (
                    "The trace contains recompute, reject, or invalidate hook actions "
                    "without matching runtime evidence, or later reuse after denial."
                ),
            },
        )
    if status == "warn":
        return (
            {
                "priority": "medium",
                "title": "Collect stronger runtime traces",
                "rationale": (
                    "A proof packet needs both real KV/cache reuse and blocking hook "
                    "cases with runtime outcomes to support the full claim."
                ),
            },
        )
    return (
        {
            "priority": "medium",
            "title": "Use this packet as checked-trace runtime evidence",
            "rationale": (
                "The checked trace shows prior hook decisions for observed reuse and "
                "matching runtime evidence for every blocking action."
            ),
        },
    )


def _manifest_payload(report: StaleKvRuntimeProofReport) -> dict[str, Any]:
    artifacts = {
        key: _artifact_metadata(path)
        for key, path in _artifact_paths(report).items()
        if key != "manifest_json" and path.is_file()
    }
    return {
        "schema": STALE_KV_RUNTIME_PROOF_MANIFEST_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "artifacts": artifacts,
        "privacy": {
            "contains_private_source_text": False,
            "contains_tool_results": False,
            "contains_local_absolute_paths": False,
            "contains_credentials": False,
        },
        "claim_boundary": report.claim["claim_boundary"],
    }


def _artifact_paths(report: StaleKvRuntimeProofReport) -> dict[str, Path]:
    artifacts: dict[str, Path] = dict(report.outputs)
    artifacts.update(
        {
            f"runtime_trace_{key}": path
            for key, path in report.trace_report.outputs.items()
        }
    )
    artifacts.update(
        {
            f"runtime_adjustment_{key}": path
            for key, path in report.adjustment_report.outputs.items()
        }
    )
    return artifacts


def _artifact_metadata(path: Path) -> dict[str, Any]:
    payload = path.read_bytes()
    return {
        "name": path.name,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "size_bytes": len(payload),
    }


def _assert_runtime_proof_artifacts_safe(report: StaleKvRuntimeProofReport) -> None:
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in _artifact_paths(report).values()
        if path.is_file()
    )
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV runtime proof packet contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV runtime proof packet contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV runtime proof packet leaked raw text field name: {forbidden}"
            )
