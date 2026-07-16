from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from locality.policy_replay import _shareable_path_label
from locality.stale_kv_bench import RAW_PATH_PATTERN, SECRET_PATTERN, TEXT_PAYLOAD_KEYS
from locality.stale_kv_capability_contract import (
    StaleKvCapabilityContractPacketReport,
    run_stale_kv_capability_contract_packet,
    stale_kv_capability_contract_packet_to_dict,
)
from locality.stale_kv_capability_runtime import (
    StaleKvCapabilityRuntimeReport,
    run_stale_kv_capability_runtime_check,
    stale_kv_capability_runtime_report_to_dict,
)
from locality.stale_kv_namespace import _escape_table
from locality.stale_kv_runtime_proof import (
    StaleKvRuntimeProofReport,
    run_stale_kv_runtime_proof_packet,
    stale_kv_runtime_proof_report_to_dict,
)

STALE_KV_CAPABILITY_PROOF_SCHEMA = "locality-stale-kv-capability-proof-packet-v1"
STALE_KV_CAPABILITY_PROOF_CLAIM_SCHEMA = "locality-stale-kv-capability-proof-claim-v1"
STALE_KV_CAPABILITY_PROOF_MANIFEST_SCHEMA = "locality-stale-kv-capability-proof-manifest-v1"

CapabilityProofStatus = Literal["pass", "warn", "fail"]


@dataclass(frozen=True)
class StaleKvCapabilityProofReport:
    generated_at_utc: str
    status: CapabilityProofStatus
    trace_path: Path
    contract_path: Path
    capability_runtime_report: StaleKvCapabilityRuntimeReport
    runtime_proof_report: StaleKvRuntimeProofReport
    contract_report: StaleKvCapabilityContractPacketReport
    claim: dict[str, Any]
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


def run_stale_kv_capability_proof_packet(
    *,
    trace_path: Path,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvCapabilityProofReport:
    """Write a proof packet for proof-carrying KV capability runtime evidence."""

    report = profile_stale_kv_capability_proof_packet(
        trace_path=trace_path,
        contract_path=contract_path,
        out_dir=out_dir,
    )
    write_stale_kv_capability_proof_packet(report)
    _assert_capability_proof_artifacts_safe(report)
    return report


def profile_stale_kv_capability_proof_packet(
    *,
    trace_path: Path,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvCapabilityProofReport:
    out_dir.mkdir(parents=True, exist_ok=True)
    contract_report = run_stale_kv_capability_contract_packet(
        contract_path=contract_path,
        out_dir=out_dir / "capability_contract",
    )
    capability_runtime_report = run_stale_kv_capability_runtime_check(
        trace_path=trace_path,
        out_dir=out_dir / "capability_runtime",
    )
    runtime_proof_report = run_stale_kv_runtime_proof_packet(
        trace_path=trace_path,
        out_dir=out_dir / "runtime_proof",
    )
    generated_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    status = _capability_proof_status(
        contract_report.status,
        capability_runtime_report.status,
        runtime_proof_report.status,
    )
    claim = _claim_payload(
        generated_at_utc=generated_at,
        status=status,
        capability_runtime_report=capability_runtime_report,
        runtime_proof_report=runtime_proof_report,
        contract_report=contract_report,
    )
    return StaleKvCapabilityProofReport(
        generated_at_utc=generated_at,
        status=status,
        trace_path=trace_path,
        contract_path=contract_path,
        capability_runtime_report=capability_runtime_report,
        runtime_proof_report=runtime_proof_report,
        contract_report=contract_report,
        claim=claim,
        recommendations=_proof_recommendations(
            status=status,
            capability_runtime_report=capability_runtime_report,
            runtime_proof_report=runtime_proof_report,
        ),
        evidence={
            "direct_evidence": (
                "The packet is built from direct capability runtime events: KV writes "
                "with capability tags, capability checks before reads, KV/cache reads, "
                "runtime outcomes, source mutations, and revocation evidence."
            ),
            "contract_evidence": (
                "The nested capability contract packet supplies the runtime obligations "
                "and schema fields expected from a patched serving runtime."
            ),
            "claim_boundary": (
                "The packet proves only the checked trace. It does not claim an "
                "uninstrumented runtime, missing trace spans, or future deployment will "
                "obey the capability contract."
            ),
            "privacy_boundary": (
                "Reports include hashed request/KV/source labels, event indexes, safe "
                "action names, token counts, artifact hashes, and redacted path labels "
                "only. Raw prompts, tool outputs, source text, local paths, and "
                "credentials are not written."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_capability_proof_packet.json",
            "markdown": out_dir / "stale_kv_capability_proof_packet.md",
            "claim_json": out_dir / "claim.json",
            "manifest_json": out_dir / "manifest.json",
        },
    )


def write_stale_kv_capability_proof_packet(
    report: StaleKvCapabilityProofReport,
) -> None:
    report.outputs["claim_json"].write_text(
        json.dumps(report.claim, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_capability_proof_markdown(report),
        encoding="utf-8",
    )
    report.outputs["json"].write_text(
        json.dumps(
            stale_kv_capability_proof_report_to_dict(report),
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    report.outputs["manifest_json"].write_text(
        json.dumps(_manifest_payload(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def stale_kv_capability_proof_report_to_dict(
    report: StaleKvCapabilityProofReport,
) -> dict[str, Any]:
    return {
        "schema": STALE_KV_CAPABILITY_PROOF_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "source": {
            "trace": _shareable_path_label(report.trace_path),
            "freshness_contract": _shareable_path_label(report.contract_path),
        },
        "claim": report.claim,
        "component_status": {
            "capability_contract": report.contract_report.status,
            "capability_runtime": report.capability_runtime_report.status,
            "runtime_hook_and_obedience": report.runtime_proof_report.status,
        },
        "component_summaries": {
            "capability_contract": stale_kv_capability_contract_packet_to_dict(
                report.contract_report
            )["summary"],
            "capability_runtime": stale_kv_capability_runtime_report_to_dict(
                report.capability_runtime_report
            )["summary"],
            "runtime_proof": stale_kv_runtime_proof_report_to_dict(
                report.runtime_proof_report
            )["claim"]["summary"],
        },
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_capability_proof_markdown(
    report: StaleKvCapabilityProofReport,
) -> str:
    claim_summary = report.claim["summary"]
    lines = [
        "# Locality Stale KV Capability Proof Packet",
        "",
        f"Status: `{report.status}`",
        "",
        "## Claim",
        "",
        "| Claim Part | Result |",
        "|---|---:|",
        f"| Runtime contract packet | `{report.claim['claim']['capability_contract']}` |",
        f"| Capability runtime evidence | `{report.claim['claim']['capability_runtime']}` |",
        f"| Runtime hook and action proof | `{report.claim['claim']['runtime_hook_and_obedience']}` |",
        f"| Runtime safety claim | `{report.claim['claim']['runtime_safety_claim']}` |",
        f"| Direct capability evidence | {claim_summary['direct_capability_evidence_percent']:.1f}% |",
        f"| Protected cache reads | {claim_summary['protected_cache_read_count']} |",
        f"| Missing capability checks | {claim_summary['missing_capability_check_count']} |",
        f"| Denied-read violations | {claim_summary['denied_read_violation_count']} |",
        f"| Revocations required | {claim_summary['revocation_required_count']} |",
        f"| Revocations observed | {claim_summary['revocation_observed_count']} |",
        f"| Missing revocations | {claim_summary['missing_revocation_count']} |",
        f"| Reads after revocation | {claim_summary['read_after_revocation_count']} |",
        f"| Runtime proof unsafe reuse | {claim_summary['runtime_proof_unsafe_reuse_count']} |",
        f"| Tokens protected | {claim_summary['tokens_protected']} |",
        f"| Tokens violating denial | {claim_summary['tokens_violating_denial']} |",
        "",
        "## Generated Artifacts",
        "",
        "| Artifact | Purpose |",
        "|---|---|",
        "| `stale_kv_capability_proof_packet.json` | Full proof packet with component summaries. |",
        "| `claim.json` | Minimal machine-readable capability claim and boundary. |",
        "| `manifest.json` | SHA-256 and size metadata for generated artifacts. |",
        "| `capability_contract/` | Runtime contract packet for implementers. |",
        "| `capability_runtime/` | Direct capability trace verifier. |",
        "| `runtime_proof/` | Generic hook invocation and action obedience proof. |",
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
            str(report.evidence["contract_evidence"]),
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
    status: CapabilityProofStatus,
    capability_runtime_report: StaleKvCapabilityRuntimeReport,
    runtime_proof_report: StaleKvRuntimeProofReport,
    contract_report: StaleKvCapabilityContractPacketReport,
) -> dict[str, Any]:
    capability_stats = capability_runtime_report.stats
    runtime_claim = runtime_proof_report.claim["summary"]
    tokens_violating_denial = max(
        capability_stats.tokens_violating_denial,
        int(runtime_claim.get("tokens_violating_denial", 0)),
    )
    return {
        "schema": STALE_KV_CAPABILITY_PROOF_CLAIM_SCHEMA,
        "generated_at_utc": generated_at_utc,
        "status": status,
        "claim": {
            "capability_contract": contract_report.status,
            "capability_runtime": capability_runtime_report.status,
            "runtime_hook_and_obedience": runtime_proof_report.status,
            "runtime_safety_claim": _runtime_safety_claim(status),
        },
        "summary": {
            "contract_runtime_obligation_count": contract_report.runtime_obligation_count,
            "contract_example_count": contract_report.example_count,
            "direct_capability_evidence_percent": capability_stats.direct_evidence_percent,
            "kv_write_count": capability_stats.kv_write_count,
            "valid_kv_write_capability_count": capability_stats.valid_kv_write_capability_count,
            "capability_check_count": capability_stats.capability_check_count,
            "cache_read_count": capability_stats.cache_read_count,
            "protected_cache_read_count": capability_stats.protected_cache_read_count,
            "missing_capability_check_count": capability_stats.missing_capability_check_count,
            "denied_read_violation_count": capability_stats.denied_read_violation_count,
            "revocation_required_count": capability_stats.revocation_required_count,
            "revocation_observed_count": capability_stats.revocation_observed_count,
            "missing_revocation_count": capability_stats.missing_revocation_count,
            "read_after_revocation_count": capability_stats.read_after_revocation_count,
            "capability_unsafe_event_count": capability_stats.unsafe_event_count,
            "runtime_proof_unsafe_reuse_count": int(runtime_claim.get("unsafe_reuse_count", 0)),
            "runtime_proof_adjustment_missing_count": int(
                runtime_claim.get("adjustment_missing_count", 0)
            ),
            "tokens_protected": max(
                capability_stats.tokens_protected,
                int(runtime_claim.get("tokens_protected", 0)),
            ),
            "tokens_unprotected": capability_stats.tokens_unprotected,
            "tokens_violating_denial": tokens_violating_denial,
        },
        "claim_boundary": (
            "Applies only to the checked runtime trace, the checked freshness contract, "
            "and sanitized labels in those artifacts. Repeat the packet after runtime, "
            "adapter, cache, model, tokenizer, or source-versioning changes."
        ),
        "evidence_basis": {
            "capability_contract": "generated runtime obligation packet",
            "capability_runtime": "direct capability trace events",
            "runtime_hook_and_obedience": "direct event ordering and runtime outcomes",
            "runtime_safety_claim": "inferred from all component reports",
        },
    }


def _capability_proof_status(
    contract_status: str,
    capability_runtime_status: str,
    runtime_proof_status: str,
) -> CapabilityProofStatus:
    if "fail" in {contract_status, capability_runtime_status, runtime_proof_status}:
        return "fail"
    if "warn" in {contract_status, capability_runtime_status, runtime_proof_status}:
        return "warn"
    return "pass"


def _runtime_safety_claim(status: CapabilityProofStatus) -> str:
    if status == "pass":
        return "checked_trace_proves_proof_carrying_kv_contract"
    if status == "warn":
        return "checked_trace_is_incomplete_for_capability_contract_claim"
    return "checked_trace_contains_capability_contract_violation"


def _proof_recommendations(
    *,
    status: CapabilityProofStatus,
    capability_runtime_report: StaleKvCapabilityRuntimeReport,
    runtime_proof_report: StaleKvRuntimeProofReport,
) -> tuple[dict[str, str], ...]:
    if capability_runtime_report.status == "fail":
        return (
            {
                "priority": "high",
                "title": "Fix proof-carrying KV capability enforcement",
                "rationale": (
                    "The capability trace has missing write tags, missing pre-read "
                    "checks, denied reads, missing revocations, or reads after revocation."
                ),
            },
        )
    if runtime_proof_report.status == "fail":
        return (
            {
                "priority": "high",
                "title": "Fix runtime hook invocation or action obedience",
                "rationale": (
                    "The generic runtime proof found missing hooks, late hooks, missing "
                    "blocking-action evidence, or reuse after denial."
                ),
            },
        )
    if status == "warn":
        return (
            {
                "priority": "medium",
                "title": "Collect a fuller capability runtime trace",
                "rationale": (
                    "The packet needs KV writes, capability checks, cache reads, source "
                    "mutations, revocations, and blocking outcomes to support the full claim."
                ),
            },
        )
    return (
        {
            "priority": "medium",
            "title": "Use this as checked-trace capability evidence",
            "rationale": (
                "The checked trace satisfies the proof-carrying KV capability contract "
                "and the broader runtime hook/action proof."
            ),
        },
    )


def _manifest_payload(report: StaleKvCapabilityProofReport) -> dict[str, Any]:
    artifacts = {
        key: _artifact_metadata(path)
        for key, path in _artifact_paths(report).items()
        if key != "manifest_json" and path.is_file()
    }
    return {
        "schema": STALE_KV_CAPABILITY_PROOF_MANIFEST_SCHEMA,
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


def _artifact_paths(report: StaleKvCapabilityProofReport) -> dict[str, Path]:
    artifacts: dict[str, Path] = dict(report.outputs)
    artifacts.update(
        {
            f"capability_contract_{key}": path
            for key, path in report.contract_report.outputs.items()
        }
    )
    artifacts.update(
        {
            f"capability_runtime_{key}": path
            for key, path in report.capability_runtime_report.outputs.items()
        }
    )
    artifacts.update(
        {
            f"runtime_proof_{key}": path
            for key, path in report.runtime_proof_report.outputs.items()
        }
    )
    artifacts.update(
        {
            f"runtime_proof_trace_{key}": path
            for key, path in report.runtime_proof_report.trace_report.outputs.items()
        }
    )
    artifacts.update(
        {
            f"runtime_proof_adjustment_{key}": path
            for key, path in report.runtime_proof_report.adjustment_report.outputs.items()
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


def _assert_capability_proof_artifacts_safe(
    report: StaleKvCapabilityProofReport,
) -> None:
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in _artifact_paths(report).values()
        if path.is_file()
    )
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV capability proof packet contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV capability proof packet contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV capability proof packet leaked raw text field name: {forbidden}"
            )
