from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from locality.policy_replay import _shareable_path_label
from locality.stale_kv_bench import RAW_PATH_PATTERN, SECRET_PATTERN, TEXT_PAYLOAD_KEYS
from locality.stale_kv_capability_patch_kit import (
    StaleKvCapabilityPatchKitReport,
    run_stale_kv_capability_patch_kit,
    stale_kv_capability_patch_kit_to_dict,
)
from locality.stale_kv_lmcache_persistence import (
    StaleKvLmcachePersistenceReport,
    run_stale_kv_lmcache_persistence_check,
    stale_kv_lmcache_persistence_report_to_dict,
)
from locality.stale_kv_lmcache_shim import (
    StaleKvLmcacheShimReport,
    run_stale_kv_lmcache_shim_check,
    stale_kv_lmcache_shim_report_to_dict,
)
from locality.stale_kv_namespace import _escape_table

STALE_KV_LMCACHE_DOSSIER_SCHEMA = "locality-stale-kv-lmcache-proof-dossier-v1"
STALE_KV_LMCACHE_DOSSIER_CLAIM_SCHEMA = "locality-stale-kv-lmcache-proof-claim-v1"
STALE_KV_LMCACHE_DOSSIER_MANIFEST_SCHEMA = "locality-stale-kv-lmcache-proof-manifest-v1"

LmcacheDossierStatus = Literal["pass", "warn", "fail"]


@dataclass(frozen=True)
class StaleKvLmcacheDossierReport:
    generated_at_utc: str
    status: LmcacheDossierStatus
    request_path: Path
    contract_path: Path
    patch_kit_report: StaleKvCapabilityPatchKitReport
    shim_report: StaleKvLmcacheShimReport
    persistence_report: StaleKvLmcachePersistenceReport
    claim: dict[str, Any]
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


def run_stale_kv_lmcache_proof_dossier(
    *,
    request_path: Path,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvLmcacheDossierReport:
    """Bundle the LMCache capability prototype evidence into one claim packet."""

    report = profile_stale_kv_lmcache_proof_dossier(
        request_path=request_path,
        contract_path=contract_path,
        out_dir=out_dir,
    )
    write_stale_kv_lmcache_proof_dossier(report)
    _assert_lmcache_dossier_artifacts_safe(report)
    return report


def profile_stale_kv_lmcache_proof_dossier(
    *,
    request_path: Path,
    contract_path: Path,
    out_dir: Path,
) -> StaleKvLmcacheDossierReport:
    out_dir.mkdir(parents=True, exist_ok=True)
    patch_kit_report = run_stale_kv_capability_patch_kit(
        contract_path=contract_path,
        out_dir=out_dir / "patch_kit",
    )
    shim_report = run_stale_kv_lmcache_shim_check(
        request_path=request_path,
        contract_path=contract_path,
        out_dir=out_dir / "lmcache_shim",
    )
    persistence_report = run_stale_kv_lmcache_persistence_check(
        request_path=request_path,
        contract_path=contract_path,
        out_dir=out_dir / "lmcache_persistence",
    )
    generated_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    status = _status(
        patch_kit_report=patch_kit_report,
        shim_report=shim_report,
        persistence_report=persistence_report,
    )
    claim = _claim_payload(
        generated_at_utc=generated_at,
        status=status,
        patch_kit_report=patch_kit_report,
        shim_report=shim_report,
        persistence_report=persistence_report,
    )
    return StaleKvLmcacheDossierReport(
        generated_at_utc=generated_at,
        status=status,
        request_path=request_path,
        contract_path=contract_path,
        patch_kit_report=patch_kit_report,
        shim_report=shim_report,
        persistence_report=persistence_report,
        claim=claim,
        recommendations=_recommendations(status=status),
        evidence={
            "claim_boundary": (
                "This dossier proves a Locality LMCache-style external KV prototype, "
                "not an upstream LMCache patch. It bundles the implementer patch kit, "
                "a mutable external-KV shim proof, and a persistence/restart proof."
            ),
            "direct_evidence": (
                "Direct evidence is the generated native/capability event logs that "
                "pass Locality's `--runtime lmcache` patch acceptance gate."
            ),
            "persistence_evidence": (
                "The persistence proof writes a sanitized store snapshot, reloads it "
                "as a new worker, then denies stale post-restart reuse before KV "
                "materialization."
            ),
            "privacy_boundary": (
                "Dossier artifacts contain sanitized IDs, capability tokens, counters, "
                "actions, artifact hashes, and redacted paths only. They do not contain "
                "raw prompts, source text, tool results, local paths, credentials, KV "
                "tensors, or model weights."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_lmcache_proof_dossier.json",
            "markdown": out_dir / "stale_kv_lmcache_proof_dossier.md",
            "claim_json": out_dir / "claim.json",
            "manifest_json": out_dir / "manifest.json",
        },
    )


def write_stale_kv_lmcache_proof_dossier(report: StaleKvLmcacheDossierReport) -> None:
    report.outputs["claim_json"].write_text(
        json.dumps(report.claim, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["json"].write_text(
        json.dumps(stale_kv_lmcache_dossier_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_lmcache_dossier_markdown(report),
        encoding="utf-8",
    )
    report.outputs["manifest_json"].write_text(
        json.dumps(_manifest_payload(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def stale_kv_lmcache_dossier_report_to_dict(
    report: StaleKvLmcacheDossierReport,
) -> dict[str, Any]:
    return {
        "schema": STALE_KV_LMCACHE_DOSSIER_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "source": {
            "request": _shareable_path_label(report.request_path),
            "contract": _shareable_path_label(report.contract_path),
        },
        "claim": report.claim,
        "component_status": _component_status(report),
        "component_summaries": {
            "patch_kit": stale_kv_capability_patch_kit_to_dict(
                report.patch_kit_report
            )["summary"],
            "lmcache_shim": stale_kv_lmcache_shim_report_to_dict(report.shim_report)[
                "summary"
            ],
            "lmcache_persistence": stale_kv_lmcache_persistence_report_to_dict(
                report.persistence_report
            )["summary"],
        },
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_lmcache_dossier_markdown(
    report: StaleKvLmcacheDossierReport,
) -> str:
    claim_summary = report.claim["summary"]
    lines = [
        "# Locality Stale KV LMCache Proof Dossier",
        "",
        f"Status: `{report.status}`",
        "",
        "## Claim",
        "",
        str(report.claim["claim"]),
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Patch kit status | `{report.patch_kit_report.status}` |",
        f"| Shim proof status | `{report.shim_report.status}` |",
        f"| Shim acceptance status | `{report.shim_report.acceptance_report.status}` |",
        f"| Persistence proof status | `{report.persistence_report.status}` |",
        f"| Persistence acceptance status | `{report.persistence_report.acceptance_report.status}` |",
        f"| LMCache hits | {claim_summary['lmcache_hit_count']} |",
        f"| Stale denials | {claim_summary['stale_denial_count']} |",
        f"| Stale denied after restart | {claim_summary['stale_denied_after_restart_count']} |",
        f"| Unsafe denied reads | {claim_summary['unsafe_denied_read_count']} |",
        f"| Unsafe restored reads | {claim_summary['unsafe_restored_read_count']} |",
        "",
        "## Component Artifacts",
        "",
        "| Component | Artifact |",
        "|---|---|",
        f"| Patch kit | `{_shareable_path_label(report.patch_kit_report.outputs['markdown'])}` |",
        f"| LMCache shim | `{_shareable_path_label(report.shim_report.outputs['markdown'])}` |",
        f"| LMCache persistence | `{_shareable_path_label(report.persistence_report.outputs['markdown'])}` |",
        f"| Persistence snapshot | `{_shareable_path_label(report.persistence_report.outputs['snapshot_json'])}` |",
        f"| Shim acceptance | `{_shareable_path_label(report.shim_report.acceptance_report.outputs['markdown'])}` |",
        f"| Persistence acceptance | `{_shareable_path_label(report.persistence_report.acceptance_report.outputs['markdown'])}` |",
        "",
        "## Boundary",
        "",
        str(report.evidence["claim_boundary"]),
        "",
        str(report.evidence["direct_evidence"]),
        "",
        str(report.evidence["persistence_evidence"]),
        "",
        str(report.evidence["privacy_boundary"]),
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
    lines.append("")
    return "\n".join(lines)


def _claim_payload(
    *,
    generated_at_utc: str,
    status: LmcacheDossierStatus,
    patch_kit_report: StaleKvCapabilityPatchKitReport,
    shim_report: StaleKvLmcacheShimReport,
    persistence_report: StaleKvLmcachePersistenceReport,
) -> dict[str, Any]:
    return {
        "schema": STALE_KV_LMCACHE_DOSSIER_CLAIM_SCHEMA,
        "generated_at_utc": generated_at_utc,
        "status": status,
        "claim": (
            "Locality has a proof-carrying LMCache-style external KV capability "
            "prototype: it defines runtime hook obligations, emits direct "
            "native/capability evidence, blocks stale KV reuse, and preserves the "
            "capability guard across a persisted store/restart boundary."
        ),
        "scope": {
            "runtime_target": "LMCache-style external KV prototype",
            "upstream_lmcache_patch": False,
            "provider_runtime_mutation": False,
            "checked_trace_only": True,
        },
        "summary": {
            "patch_kit_status": patch_kit_report.status,
            "shim_status": shim_report.status,
            "shim_acceptance_status": shim_report.acceptance_report.status,
            "persistence_status": persistence_report.status,
            "persistence_acceptance_status": persistence_report.acceptance_report.status,
            "lmcache_hit_count": shim_report.stats.lmcache_hit_count
            + persistence_report.stats.lmcache_hit_count,
            "stale_denial_count": shim_report.stats.capability_deny_count,
            "stale_denied_after_restart_count": (
                persistence_report.stats.stale_denied_after_restart_count
            ),
            "unsafe_denied_read_count": shim_report.stats.unsafe_denied_read_count,
            "unsafe_restored_read_count": persistence_report.stats.unsafe_restored_read_count,
        },
        "requirements_checked": [
            "provider-neutral patch kit exported",
            "mutable external-KV shim emits accepted LMCache-style runtime logs",
            "persistent store snapshot reloads capability metadata after restart",
            "stale post-restart KV reuse is denied before materialization",
            "acceptance artifacts avoid raw text, local paths, secrets, and KV tensors",
        ],
        "next_required_evidence": [
            "upstream LMCache store/load hook patch",
            "multi-worker persistence-tier traces",
            "live workload traces from coding-agent traffic",
        ],
    }


def _status(
    *,
    patch_kit_report: StaleKvCapabilityPatchKitReport,
    shim_report: StaleKvLmcacheShimReport,
    persistence_report: StaleKvLmcachePersistenceReport,
) -> LmcacheDossierStatus:
    statuses = (
        patch_kit_report.status,
        shim_report.status,
        shim_report.acceptance_report.status,
        persistence_report.status,
        persistence_report.acceptance_report.status,
    )
    if "fail" in statuses:
        return "fail"
    if "warn" in statuses:
        return "warn"
    return "pass"


def _component_status(report: StaleKvLmcacheDossierReport) -> dict[str, str]:
    return {
        "patch_kit": report.patch_kit_report.status,
        "lmcache_shim": report.shim_report.status,
        "lmcache_shim_acceptance": report.shim_report.acceptance_report.status,
        "lmcache_persistence": report.persistence_report.status,
        "lmcache_persistence_acceptance": report.persistence_report.acceptance_report.status,
    }


def _recommendations(status: LmcacheDossierStatus) -> tuple[dict[str, str], ...]:
    if status != "pass":
        return (
            {
                "priority": "high",
                "title": "Fix failing nested evidence before sharing the dossier",
                "rationale": "A proof dossier is only useful when every nested claim gate passes.",
            },
        )
    return (
        {
            "priority": "high",
            "title": "Patch upstream LMCache store/load metadata next",
            "rationale": (
                "The Locality prototype now proves the metadata contract, runtime log "
                "shape, and restart semantics; the remaining gap is direct upstream "
                "LMCache hook evidence."
            ),
        },
        {
            "priority": "medium",
            "title": "Collect multi-worker persistence traces",
            "rationale": (
                "The dossier is strongest after repeated traces across worker restart, "
                "tier migration, and cache replication paths."
            ),
        },
    )


def _manifest_payload(report: StaleKvLmcacheDossierReport) -> dict[str, Any]:
    artifact_keys = ("json", "markdown", "claim_json")
    return {
        "schema": STALE_KV_LMCACHE_DOSSIER_MANIFEST_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "artifacts": {
            report.outputs[key].name: _artifact_metadata(report.outputs[key])
            for key in artifact_keys
        },
        "nested_manifests": {
            "patch_kit": _shareable_path_label(report.patch_kit_report.outputs["manifest_json"]),
            "lmcache_shim": _shareable_path_label(report.shim_report.outputs["manifest_json"]),
            "lmcache_persistence": _shareable_path_label(
                report.persistence_report.outputs["manifest_json"]
            ),
        },
        "privacy": {
            "contains_raw_kv_tensors": False,
            "contains_private_source_text": False,
            "contains_tool_results": False,
            "contains_local_absolute_paths": False,
            "contains_credentials": False,
        },
    }


def _artifact_metadata(path: Path) -> dict[str, Any]:
    payload = path.read_bytes()
    return {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "size_bytes": len(payload),
    }


def _assert_lmcache_dossier_artifacts_safe(report: StaleKvLmcacheDossierReport) -> None:
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in _artifact_paths(report)
        if path.is_file()
    )
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV LMCache proof dossier contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("stale KV LMCache proof dossier contains a credential-looking value")
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV LMCache proof dossier leaked raw text field name: {forbidden}"
            )


def _artifact_paths(report: StaleKvLmcacheDossierReport) -> tuple[Path, ...]:
    return (
        *report.outputs.values(),
        *report.patch_kit_report.outputs.values(),
        *report.shim_report.outputs.values(),
        *report.shim_report.acceptance_report.outputs.values(),
        *report.shim_report.acceptance_report.native_bridge_report.outputs.values(),
        *report.shim_report.acceptance_report.native_bridge_report.proof_report.outputs.values(),
        *report.persistence_report.outputs.values(),
        *report.persistence_report.acceptance_report.outputs.values(),
        *report.persistence_report.acceptance_report.native_bridge_report.outputs.values(),
        *report.persistence_report.acceptance_report.native_bridge_report.proof_report.outputs.values(),
    )
