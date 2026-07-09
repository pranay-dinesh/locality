from __future__ import annotations

import hashlib
import json
import zipfile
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
from locality.stale_kv_lmcache_modal_evidence import (
    load_modal_lmcache_freshness_evidence_metrics,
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
LMCACHE_PR_PATCH_PATH = (
    Path("patches") / "lmcache" / "0001-add-request-configs-hook-for-cache-keys.patch"
)
LMCACHE_SOURCE_PATCH_PATH = Path("patches") / "lmcache" / "locality_request_configs_hook.patch"
LMCACHE_VALIDATION_PATH = Path("patches") / "lmcache" / "VALIDATION.md"
MODAL_REDIS_STRESS_ARTIFACT_PATH = Path("runs") / "modal_vllm_lmcache_freshness_1783553265.zip"
MODAL_REDIS_STRESS_RUN_URL = "https://modal.com/apps/lootcopper/main/ap-mmoU14bYc3uxGJ9A8KJBCl"
MODAL_REDIS_STRESS_MIN_FRESH_REQUESTS = 256
MODAL_REDIS_STRESS_MIN_STALE_REQUESTS = 256
MODAL_REDIS_STRESS_MIN_CONCURRENCY = 32
MODAL_REDIS_STRESS_MIN_FRESH_HIT_TOKENS = 786432
MODAL_REDIS_CURRENT_DEV_ARTIFACT_PATH = (
    Path("runs") / "modal_vllm_lmcache_freshness_1783560519.zip"
)
MODAL_REDIS_CURRENT_DEV_RUN_URL = "https://modal.com/apps/lootcopper/main/ap-ZDVX73VwIpbPobrSQIU8I4"
MODAL_REDIS_CURRENT_DEV_LMCACHE_BASE_COMMIT = "495cc9a8"
MODAL_REDIS_CURRENT_DEV_PATCH_SOURCE_COMMIT = (
    "41acdd0a85e59022bde3ebbdacb39fbc9f1fd585"
)
MODAL_REDIS_CURRENT_DEV_MIN_FRESH_REQUESTS = 256
MODAL_REDIS_CURRENT_DEV_MIN_STALE_REQUESTS = 256
MODAL_REDIS_CURRENT_DEV_MIN_CONCURRENCY = 32
MODAL_REDIS_CURRENT_DEV_MIN_FRESH_HIT_TOKENS = 786432
MODAL_REDIS_CURRENT_DEV_LONG_CONTEXT_ARTIFACT_PATH = (
    Path("runs") / "modal_vllm_lmcache_freshness_1783561384.zip"
)
MODAL_REDIS_CURRENT_DEV_LONG_CONTEXT_RUN_URL = (
    "https://modal.com/apps/lootcopper/main/ap-mb8mo4mQRlbwuxX2Wlsp1q"
)
MODAL_REDIS_CURRENT_DEV_LONG_CONTEXT_MIN_FRESH_REQUESTS = 128
MODAL_REDIS_CURRENT_DEV_LONG_CONTEXT_MIN_STALE_REQUESTS = 128
MODAL_REDIS_CURRENT_DEV_LONG_CONTEXT_MIN_CONCURRENCY = 16
MODAL_REDIS_CURRENT_DEV_LONG_CONTEXT_MIN_FRESH_HIT_TOKENS = 786432
MODAL_REDIS_CURRENT_DEV_LONG_CONTEXT_MIN_STATIC_REPETITIONS = 160
MODAL_REDIS_CURRENT_DEV_LONG_CONTEXT_MIN_MODEL_LEN = 8192
MODAL_REDIS_HOOK_DISABLED_CONTROL_ARTIFACT_PATH = (
    Path("runs") / "modal_vllm_lmcache_freshness_1783562493.zip"
)
MODAL_REDIS_HOOK_DISABLED_CONTROL_RUN_URL = (
    "https://modal.com/apps/lootcopper/main/ap-LvzE7M7P0O8HqucffALLoB"
)
MODAL_REDIS_HOOK_DISABLED_CONTROL_MIN_FRESH_REQUESTS = 16
MODAL_REDIS_HOOK_DISABLED_CONTROL_MIN_STALE_REQUESTS = 16
MODAL_REDIS_HOOK_DISABLED_CONTROL_MIN_CONCURRENCY = 8
MODAL_REDIS_HOOK_DISABLED_CONTROL_MIN_STALE_HIT_TOKENS = 49152
MODAL_REDIS_HOOK_ENABLED_PAIR_ARTIFACT_PATH = (
    Path("runs") / "modal_vllm_lmcache_freshness_1783563713.zip"
)
MODAL_REDIS_HOOK_ENABLED_PAIR_RUN_URL = (
    "https://modal.com/apps/lootcopper/main/ap-kRzGvqH7ZWkjb51DtH2gi7"
)
MODAL_REDIS_HOOK_EFFECT_MIN_STALE_HIT_DELTA = 49152
MODAL_EVIDENCE_MATRIX_ROWS: tuple[dict[str, object], ...] = (
    {
        "storage_backend": "disk",
        "fresh_requests": 48,
        "stale_requests": 48,
        "concurrency": 12,
        "fresh_hit_tokens": 147456,
        "stale_hit_tokens": 0,
    },
    {
        "storage_backend": "disk",
        "fresh_requests": 96,
        "stale_requests": 96,
        "concurrency": 24,
        "fresh_hit_tokens": 294912,
        "stale_hit_tokens": 0,
    },
    {
        "storage_backend": "resp",
        "fresh_requests": 24,
        "stale_requests": 24,
        "concurrency": 8,
        "fresh_hit_tokens": 73728,
        "stale_hit_tokens": 0,
    },
    {
        "storage_backend": "redis",
        "fresh_requests": 24,
        "stale_requests": 24,
        "concurrency": 8,
        "fresh_hit_tokens": 73728,
        "stale_hit_tokens": 0,
    },
    {
        "storage_backend": "redis",
        "fresh_requests": 96,
        "stale_requests": 96,
        "concurrency": 24,
        "fresh_hit_tokens": 294912,
        "stale_hit_tokens": 0,
    },
    {
        "storage_backend": "redis",
        "fresh_requests": 256,
        "stale_requests": 256,
        "concurrency": 32,
        "fresh_hit_tokens": 786432,
        "stale_hit_tokens": 0,
    },
    {
        "storage_backend": "redis",
        "fresh_requests": 64,
        "stale_requests": 64,
        "concurrency": 16,
        "static_context_repetitions": 160,
        "max_model_len": 8192,
        "fresh_hit_tokens": 393216,
        "stale_hit_tokens": 0,
    },
    {
        "storage_backend": "redis",
        "fresh_requests": 64,
        "stale_requests": 64,
        "concurrency": 16,
        "static_context_repetitions": 80,
        "max_model_len": 4096,
        "lmcache_base_commit": "495cc9a8",
        "lmcache_patch_source_commit": "41acdd0a85e59022bde3ebbdacb39fbc9f1fd585",
        "fresh_hit_tokens": 196608,
        "stale_hit_tokens": 0,
    },
    {
        "storage_backend": "redis",
        "fresh_requests": 256,
        "stale_requests": 256,
        "concurrency": 32,
        "static_context_repetitions": 80,
        "max_model_len": 4096,
        "lmcache_base_commit": "495cc9a8",
        "lmcache_patch_source_commit": "41acdd0a85e59022bde3ebbdacb39fbc9f1fd585",
        "fresh_hit_tokens": 786432,
        "stale_hit_tokens": 0,
    },
    {
        "storage_backend": "redis",
        "fresh_requests": 128,
        "stale_requests": 128,
        "concurrency": 16,
        "static_context_repetitions": 160,
        "max_model_len": 8192,
        "lmcache_base_commit": "495cc9a8",
        "lmcache_patch_source_commit": "41acdd0a85e59022bde3ebbdacb39fbc9f1fd585",
        "fresh_hit_tokens": 786432,
        "stale_hit_tokens": 0,
    },
)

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
    upstream_evidence: dict[str, Any]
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
    upstream_evidence = _upstream_patch_candidate_evidence()
    generated_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    status = _status(
        patch_kit_report=patch_kit_report,
        shim_report=shim_report,
        persistence_report=persistence_report,
        upstream_evidence=upstream_evidence,
    )
    claim = _claim_payload(
        generated_at_utc=generated_at,
        status=status,
        patch_kit_report=patch_kit_report,
        shim_report=shim_report,
        persistence_report=persistence_report,
        upstream_evidence=upstream_evidence,
    )
    return StaleKvLmcacheDossierReport(
        generated_at_utc=generated_at,
        status=status,
        request_path=request_path,
        contract_path=contract_path,
        patch_kit_report=patch_kit_report,
        shim_report=shim_report,
        persistence_report=persistence_report,
        upstream_evidence=upstream_evidence,
        claim=claim,
        recommendations=_recommendations(status=status),
        evidence={
            "claim_boundary": (
                "This dossier proves a Locality LMCache-style external KV prototype "
                "and an upstream-shaped LMCache patch candidate. The patch is not "
                "merged upstream; the evidence is bounded to the tracked patch "
                "artifacts, local synthetic proofs, and Modal vLLM/LMCache runs."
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
            "upstream_patch_evidence": (
                "The upstream-shaped evidence is the tracked LMCache patch candidate, "
                "the validation dossier, and Modal L4 vLLM/LMCache direct Redis "
                "restart-stress evidence showing fresh cache hits and zero stale hits."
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
            "lmcache_upstream_patch_candidate": report.upstream_evidence["summary"],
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
        f"| Upstream patch candidate status | `{report.upstream_evidence['status']}` |",
        f"| LMCache hits | {claim_summary['lmcache_hit_count']} |",
        f"| Stale denials | {claim_summary['stale_denial_count']} |",
        f"| Stale denied after restart | {claim_summary['stale_denied_after_restart_count']} |",
        f"| Modal Redis stress fresh hit tokens | {claim_summary['modal_redis_stress_fresh_hit_tokens']} |",
        f"| Modal Redis stress stale hit tokens | {claim_summary['modal_redis_stress_stale_hit_tokens']} |",
        f"| Modal Redis current-dev fresh hit tokens | {claim_summary['modal_redis_current_dev_fresh_hit_tokens']} |",
        f"| Modal Redis current-dev stale hit tokens | {claim_summary['modal_redis_current_dev_stale_hit_tokens']} |",
        f"| Modal Redis current-dev long-context fresh hit tokens | {claim_summary['modal_redis_current_dev_long_context_fresh_hit_tokens']} |",
        f"| Modal Redis current-dev long-context stale hit tokens | {claim_summary['modal_redis_current_dev_long_context_stale_hit_tokens']} |",
        f"| Modal Redis hook-disabled control stale hit tokens | {claim_summary['modal_redis_hook_disabled_control_stale_hit_tokens']} |",
        f"| Modal Redis hook-effect stale hit delta | {claim_summary['modal_redis_hook_effect_stale_hit_delta_tokens']} |",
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
        f"| LMCache PR patch | `{_shareable_path_label(LMCACHE_PR_PATCH_PATH)}` |",
        f"| LMCache source patch | `{_shareable_path_label(LMCACHE_SOURCE_PATCH_PATH)}` |",
        f"| LMCache validation | `{_shareable_path_label(LMCACHE_VALIDATION_PATH)}` |",
        "",
        "## Upstream-Shaped Evidence",
        "",
        "| Evidence | Value |",
        "|---|---:|",
        f"| Patch candidate present | `{report.upstream_evidence['summary']['patch_candidate_present']}` |",
        f"| Modal Redis stress run | `{report.upstream_evidence['modal_redis_stress']['run_url']}` |",
        f"| Modal Redis stress fresh requests | {report.upstream_evidence['modal_redis_stress']['fresh_requests']} |",
        f"| Modal Redis stress stale requests | {report.upstream_evidence['modal_redis_stress']['stale_requests']} |",
        f"| Modal Redis stress concurrency | {report.upstream_evidence['modal_redis_stress']['concurrency']} |",
        f"| Modal Redis stress fresh hit tokens | {report.upstream_evidence['modal_redis_stress']['fresh_hit_tokens']} |",
        f"| Modal Redis stress stale hit tokens | {report.upstream_evidence['modal_redis_stress']['stale_hit_tokens']} |",
        f"| Modal Redis current-dev run | `{report.upstream_evidence['modal_redis_current_dev']['run_url']}` |",
        f"| Modal Redis current-dev LMCache base | `{report.upstream_evidence['modal_redis_current_dev']['lmcache_base_commit']}` |",
        f"| Modal Redis current-dev patch source | `{report.upstream_evidence['modal_redis_current_dev']['lmcache_patch_source_commit']}` |",
        f"| Modal Redis current-dev fresh hit tokens | {report.upstream_evidence['modal_redis_current_dev']['fresh_hit_tokens']} |",
        f"| Modal Redis current-dev stale hit tokens | {report.upstream_evidence['modal_redis_current_dev']['stale_hit_tokens']} |",
        f"| Modal Redis current-dev long-context run | `{report.upstream_evidence['modal_redis_current_dev_long_context']['run_url']}` |",
        f"| Modal Redis current-dev long-context fresh hit tokens | {report.upstream_evidence['modal_redis_current_dev_long_context']['fresh_hit_tokens']} |",
        f"| Modal Redis current-dev long-context stale hit tokens | {report.upstream_evidence['modal_redis_current_dev_long_context']['stale_hit_tokens']} |",
        f"| Modal Redis hook-disabled control run | `{report.upstream_evidence['modal_redis_hook_disabled_control']['run_url']}` |",
        f"| Modal Redis hook-disabled control stale hit tokens | {report.upstream_evidence['modal_redis_hook_disabled_control']['stale_hit_tokens']} |",
        f"| Modal Redis matched hook-effect stale hit delta | {report.upstream_evidence['modal_redis_hook_effect']['stale_hit_delta_tokens']} |",
        f"| Modal matrix artifacts | {report.upstream_evidence['modal_evidence_matrix']['artifact_count']} |",
        f"| Modal matrix backends | `{', '.join(report.upstream_evidence['modal_evidence_matrix']['backends'])}` |",
        f"| Modal matrix total fresh hit tokens | {report.upstream_evidence['modal_evidence_matrix']['total_fresh_hit_tokens']} |",
        f"| Modal matrix total stale hit tokens | {report.upstream_evidence['modal_evidence_matrix']['total_stale_hit_tokens']} |",
        "",
        "## Boundary",
        "",
        str(report.evidence["claim_boundary"]),
        "",
        str(report.evidence["direct_evidence"]),
        "",
        str(report.evidence["persistence_evidence"]),
        "",
        str(report.evidence["upstream_patch_evidence"]),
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
    upstream_evidence: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema": STALE_KV_LMCACHE_DOSSIER_CLAIM_SCHEMA,
        "generated_at_utc": generated_at_utc,
        "status": status,
        "claim": (
            "Locality has a proof-carrying LMCache capability path: it defines "
            "runtime hook obligations, emits native/capability evidence, blocks "
            "stale KV reuse, preserves the capability guard across restart, and "
            "carries an upstream-shaped LMCache patch candidate with Modal "
            "vLLM/LMCache direct Redis restart-stress evidence."
        ),
        "scope": {
            "runtime_target": "LMCache-style external KV prototype plus upstream-shaped LMCache patch candidate",
            "upstream_lmcache_patch": False,
            "upstream_lmcache_patch_candidate": upstream_evidence["status"] == "pass",
            "modal_gpu_runtime_evidence": True,
            "provider_runtime_mutation": False,
            "checked_trace_only": False,
        },
        "summary": {
            "patch_kit_status": patch_kit_report.status,
            "shim_status": shim_report.status,
            "shim_acceptance_status": shim_report.acceptance_report.status,
            "persistence_status": persistence_report.status,
            "persistence_acceptance_status": persistence_report.acceptance_report.status,
            "upstream_patch_candidate_status": upstream_evidence["status"],
            "upstream_patch_candidate_present": upstream_evidence["summary"][
                "patch_candidate_present"
            ],
            "modal_redis_stress_fresh_hit_tokens": upstream_evidence[
                "modal_redis_stress"
            ]["fresh_hit_tokens"],
            "modal_redis_stress_stale_hit_tokens": upstream_evidence[
                "modal_redis_stress"
            ]["stale_hit_tokens"],
            "modal_redis_stress_concurrency": upstream_evidence["modal_redis_stress"][
                "concurrency"
            ],
            "modal_redis_current_dev_fresh_hit_tokens": upstream_evidence[
                "modal_redis_current_dev"
            ]["fresh_hit_tokens"],
            "modal_redis_current_dev_stale_hit_tokens": upstream_evidence[
                "modal_redis_current_dev"
            ]["stale_hit_tokens"],
            "modal_redis_current_dev_lmcache_base_commit": upstream_evidence[
                "modal_redis_current_dev"
            ]["lmcache_base_commit"],
            "modal_redis_current_dev_patch_source_commit": upstream_evidence[
                "modal_redis_current_dev"
            ]["lmcache_patch_source_commit"],
            "modal_redis_current_dev_long_context_fresh_hit_tokens": upstream_evidence[
                "modal_redis_current_dev_long_context"
            ]["fresh_hit_tokens"],
            "modal_redis_current_dev_long_context_stale_hit_tokens": upstream_evidence[
                "modal_redis_current_dev_long_context"
            ]["stale_hit_tokens"],
            "modal_redis_hook_disabled_control_fresh_hit_tokens": upstream_evidence[
                "modal_redis_hook_disabled_control"
            ]["fresh_hit_tokens"],
            "modal_redis_hook_disabled_control_stale_hit_tokens": upstream_evidence[
                "modal_redis_hook_disabled_control"
            ]["stale_hit_tokens"],
            "modal_redis_hook_effect_stale_hit_delta_tokens": upstream_evidence[
                "modal_redis_hook_effect"
            ]["stale_hit_delta_tokens"],
            "modal_evidence_matrix_artifact_count": upstream_evidence[
                "modal_evidence_matrix"
            ]["artifact_count"],
            "modal_evidence_matrix_backends": upstream_evidence["modal_evidence_matrix"][
                "backends"
            ],
            "modal_evidence_matrix_total_fresh_hit_tokens": upstream_evidence[
                "modal_evidence_matrix"
            ]["total_fresh_hit_tokens"],
            "modal_evidence_matrix_total_stale_hit_tokens": upstream_evidence[
                "modal_evidence_matrix"
            ]["total_stale_hit_tokens"],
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
            "upstream-shaped LMCache request_configs hook patch is tracked",
            "Modal direct Redis restart stress evidence reports zero stale KV hits",
            "Modal current-dev long-context Redis restart evidence reports zero stale KV hits",
            "Modal hook-disabled negative control reproduces stale KV reuse",
            "Modal matched hook-on/off control isolates the stale-hit delta",
            "acceptance artifacts avoid raw text, local paths, secrets, and KV tensors",
        ],
        "next_required_evidence": [
            "upstream LMCache PR review and merge",
            "multi-worker persistence-tier traces",
            "live workload traces from coding-agent traffic",
        ],
    }


def _status(
    *,
    patch_kit_report: StaleKvCapabilityPatchKitReport,
    shim_report: StaleKvLmcacheShimReport,
    persistence_report: StaleKvLmcachePersistenceReport,
    upstream_evidence: dict[str, Any],
) -> LmcacheDossierStatus:
    statuses = (
        patch_kit_report.status,
        shim_report.status,
        shim_report.acceptance_report.status,
        persistence_report.status,
        persistence_report.acceptance_report.status,
        upstream_evidence["status"],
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
        "lmcache_upstream_patch_candidate": str(report.upstream_evidence["status"]),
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
            "title": "Open the upstream LMCache patch for review",
            "rationale": (
                "The Locality evidence now includes a PR-shaped LMCache patch, local "
                "storage tests, restart semantics, and Modal Redis stress proof; the "
                "remaining gap is upstream review and merge."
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
        "upstream_evidence": report.upstream_evidence["manifest"],
        "privacy": {
            "contains_raw_kv_tensors": False,
            "contains_private_source_text": False,
            "contains_tool_results": False,
            "contains_local_absolute_paths": False,
            "contains_credentials": False,
        },
    }


def _upstream_patch_candidate_evidence() -> dict[str, Any]:
    pr_patch = _tracked_file_evidence(LMCACHE_PR_PATCH_PATH)
    source_patch = _tracked_file_evidence(LMCACHE_SOURCE_PATCH_PATH)
    validation = _tracked_file_evidence(LMCACHE_VALIDATION_PATH)
    stress_artifact = _tracked_file_evidence(MODAL_REDIS_STRESS_ARTIFACT_PATH)
    stress_metrics = _load_tracked_modal_metrics(MODAL_REDIS_STRESS_ARTIFACT_PATH)
    current_dev_artifact = _tracked_file_evidence(MODAL_REDIS_CURRENT_DEV_ARTIFACT_PATH)
    current_dev_metrics = _load_tracked_modal_metrics(MODAL_REDIS_CURRENT_DEV_ARTIFACT_PATH)
    current_dev_long_context_artifact = _tracked_file_evidence(
        MODAL_REDIS_CURRENT_DEV_LONG_CONTEXT_ARTIFACT_PATH
    )
    current_dev_long_context_metrics = _load_tracked_modal_metrics(
        MODAL_REDIS_CURRENT_DEV_LONG_CONTEXT_ARTIFACT_PATH
    )
    hook_disabled_control_artifact = _tracked_file_evidence(
        MODAL_REDIS_HOOK_DISABLED_CONTROL_ARTIFACT_PATH
    )
    hook_disabled_control_metrics = _load_tracked_modal_metrics(
        MODAL_REDIS_HOOK_DISABLED_CONTROL_ARTIFACT_PATH
    )
    hook_enabled_pair_artifact = _tracked_file_evidence(
        MODAL_REDIS_HOOK_ENABLED_PAIR_ARTIFACT_PATH
    )
    hook_enabled_pair_metrics = _load_tracked_modal_metrics(
        MODAL_REDIS_HOOK_ENABLED_PAIR_ARTIFACT_PATH
    )
    patch_candidate_present = bool(
        pr_patch["exists"] and source_patch["exists"] and validation["exists"]
    )
    modal_redis_stress = _modal_redis_stress_evidence(
        artifact=stress_artifact,
        metrics=stress_metrics,
    )
    modal_redis_stress_pass = _modal_redis_stress_evidence_passes(modal_redis_stress)
    modal_redis_current_dev = _modal_redis_current_dev_evidence(
        artifact=current_dev_artifact,
        metrics=current_dev_metrics,
    )
    modal_redis_current_dev_pass = _modal_redis_current_dev_evidence_passes(
        modal_redis_current_dev
    )
    modal_redis_current_dev_long_context = (
        _modal_redis_current_dev_long_context_evidence(
            artifact=current_dev_long_context_artifact,
            metrics=current_dev_long_context_metrics,
        )
    )
    modal_redis_current_dev_long_context_pass = (
        _modal_redis_current_dev_long_context_evidence_passes(
            modal_redis_current_dev_long_context
        )
    )
    modal_redis_hook_disabled_control = _modal_redis_hook_disabled_control_evidence(
        artifact=hook_disabled_control_artifact,
        metrics=hook_disabled_control_metrics,
    )
    modal_redis_hook_disabled_control_pass = (
        _modal_redis_hook_disabled_control_evidence_passes(
            modal_redis_hook_disabled_control
        )
    )
    modal_redis_hook_enabled_pair = _modal_redis_hook_enabled_pair_evidence(
        artifact=hook_enabled_pair_artifact,
        metrics=hook_enabled_pair_metrics,
    )
    modal_redis_hook_enabled_pair_pass = _modal_redis_hook_enabled_pair_evidence_passes(
        modal_redis_hook_enabled_pair
    )
    modal_redis_hook_effect = _modal_redis_hook_effect_evidence(
        hook_enabled=modal_redis_hook_enabled_pair,
        hook_disabled=modal_redis_hook_disabled_control,
    )
    modal_redis_hook_effect_pass = _modal_redis_hook_effect_evidence_passes(
        modal_redis_hook_effect
    )
    status: LmcacheDossierStatus = (
        "pass"
        if patch_candidate_present
        and modal_redis_stress_pass
        and modal_redis_current_dev_pass
        and modal_redis_current_dev_long_context_pass
        and modal_redis_hook_disabled_control_pass
        and modal_redis_hook_enabled_pair_pass
        and modal_redis_hook_effect_pass
        else "warn"
    )
    modal_evidence_matrix = _modal_evidence_matrix_summary()
    return {
        "status": status,
        "summary": {
            "patch_candidate_present": patch_candidate_present,
            "pr_patch_present": pr_patch["exists"],
            "source_patch_present": source_patch["exists"],
            "validation_doc_present": validation["exists"],
            "modal_redis_stress_artifact_present": stress_artifact["exists"],
            "modal_redis_stress_metrics_source": modal_redis_stress[
                "metrics_source"
            ],
            "modal_redis_stress_fresh_hit_tokens": modal_redis_stress[
                "fresh_hit_tokens"
            ],
            "modal_redis_stress_stale_hit_tokens": modal_redis_stress[
                "stale_hit_tokens"
            ],
            "modal_redis_current_dev_artifact_present": current_dev_artifact["exists"],
            "modal_redis_current_dev_metrics_source": modal_redis_current_dev[
                "metrics_source"
            ],
            "modal_redis_current_dev_fresh_hit_tokens": modal_redis_current_dev[
                "fresh_hit_tokens"
            ],
            "modal_redis_current_dev_stale_hit_tokens": modal_redis_current_dev[
                "stale_hit_tokens"
            ],
            "modal_redis_current_dev_long_context_artifact_present": current_dev_long_context_artifact[
                "exists"
            ],
            "modal_redis_current_dev_long_context_metrics_source": (
                modal_redis_current_dev_long_context["metrics_source"]
            ),
            "modal_redis_current_dev_long_context_fresh_hit_tokens": (
                modal_redis_current_dev_long_context["fresh_hit_tokens"]
            ),
            "modal_redis_current_dev_long_context_stale_hit_tokens": (
                modal_redis_current_dev_long_context["stale_hit_tokens"]
            ),
            "modal_redis_hook_disabled_control_artifact_present": hook_disabled_control_artifact[
                "exists"
            ],
            "modal_redis_hook_disabled_control_metrics_source": (
                modal_redis_hook_disabled_control["metrics_source"]
            ),
            "modal_redis_hook_disabled_control_fresh_hit_tokens": (
                modal_redis_hook_disabled_control["fresh_hit_tokens"]
            ),
            "modal_redis_hook_disabled_control_stale_hit_tokens": (
                modal_redis_hook_disabled_control["stale_hit_tokens"]
            ),
            "modal_redis_hook_enabled_pair_artifact_present": hook_enabled_pair_artifact[
                "exists"
            ],
            "modal_redis_hook_enabled_pair_metrics_source": (
                modal_redis_hook_enabled_pair["metrics_source"]
            ),
            "modal_redis_hook_enabled_pair_stale_hit_tokens": (
                modal_redis_hook_enabled_pair["stale_hit_tokens"]
            ),
            "modal_redis_hook_effect_comparable": modal_redis_hook_effect[
                "comparable"
            ],
            "modal_redis_hook_effect_stale_hit_delta_tokens": modal_redis_hook_effect[
                "stale_hit_delta_tokens"
            ],
            "modal_evidence_matrix_artifact_count": modal_evidence_matrix[
                "artifact_count"
            ],
            "modal_evidence_matrix_total_fresh_hit_tokens": modal_evidence_matrix[
                "total_fresh_hit_tokens"
            ],
            "modal_evidence_matrix_total_stale_hit_tokens": modal_evidence_matrix[
                "total_stale_hit_tokens"
            ],
        },
        "patches": {
            "pr_patch": pr_patch,
            "source_patch": source_patch,
            "validation": validation,
        },
        "modal_redis_stress": modal_redis_stress,
        "modal_redis_current_dev": modal_redis_current_dev,
        "modal_redis_current_dev_long_context": modal_redis_current_dev_long_context,
        "modal_redis_hook_disabled_control": modal_redis_hook_disabled_control,
        "modal_redis_hook_enabled_pair": modal_redis_hook_enabled_pair,
        "modal_redis_hook_effect": modal_redis_hook_effect,
        "modal_evidence_matrix": modal_evidence_matrix,
        "manifest": {
            "patches": {
                "pr_patch": pr_patch,
                "source_patch": source_patch,
                "validation": validation,
            },
            "modal_redis_stress": {
                "run_url": MODAL_REDIS_STRESS_RUN_URL,
                "artifact": stress_artifact,
                "summary_member": modal_redis_stress.get("summary_member"),
                "storage_backend": modal_redis_stress["storage_backend"],
                "restart_after_warm": modal_redis_stress["restart_after_warm"],
                "fresh_requests": modal_redis_stress["fresh_requests"],
                "stale_requests": modal_redis_stress["stale_requests"],
                "concurrency": modal_redis_stress["concurrency"],
                "fresh_hit_tokens": modal_redis_stress["fresh_hit_tokens"],
                "stale_hit_tokens": modal_redis_stress["stale_hit_tokens"],
                "fresh_after_stale_hit_tokens": modal_redis_stress[
                    "fresh_after_stale_hit_tokens"
                ],
            },
            "modal_redis_current_dev": {
                "run_url": MODAL_REDIS_CURRENT_DEV_RUN_URL,
                "artifact": current_dev_artifact,
                "summary_member": modal_redis_current_dev.get("summary_member"),
                "storage_backend": modal_redis_current_dev["storage_backend"],
                "restart_after_warm": modal_redis_current_dev["restart_after_warm"],
                "fresh_requests": modal_redis_current_dev["fresh_requests"],
                "stale_requests": modal_redis_current_dev["stale_requests"],
                "concurrency": modal_redis_current_dev["concurrency"],
                "lmcache_base_commit": modal_redis_current_dev["lmcache_base_commit"],
                "lmcache_patch_source_commit": modal_redis_current_dev[
                    "lmcache_patch_source_commit"
                ],
                "fresh_hit_tokens": modal_redis_current_dev["fresh_hit_tokens"],
                "stale_hit_tokens": modal_redis_current_dev["stale_hit_tokens"],
                "fresh_after_stale_hit_tokens": modal_redis_current_dev[
                    "fresh_after_stale_hit_tokens"
                ],
            },
            "modal_redis_current_dev_long_context": {
                "run_url": MODAL_REDIS_CURRENT_DEV_LONG_CONTEXT_RUN_URL,
                "artifact": current_dev_long_context_artifact,
                "summary_member": modal_redis_current_dev_long_context.get(
                    "summary_member"
                ),
                "storage_backend": modal_redis_current_dev_long_context[
                    "storage_backend"
                ],
                "restart_after_warm": modal_redis_current_dev_long_context[
                    "restart_after_warm"
                ],
                "fresh_requests": modal_redis_current_dev_long_context[
                    "fresh_requests"
                ],
                "stale_requests": modal_redis_current_dev_long_context[
                    "stale_requests"
                ],
                "concurrency": modal_redis_current_dev_long_context["concurrency"],
                "static_context_repetitions": modal_redis_current_dev_long_context[
                    "static_context_repetitions"
                ],
                "max_model_len": modal_redis_current_dev_long_context["max_model_len"],
                "lmcache_base_commit": modal_redis_current_dev_long_context[
                    "lmcache_base_commit"
                ],
                "lmcache_patch_source_commit": modal_redis_current_dev_long_context[
                    "lmcache_patch_source_commit"
                ],
                "fresh_hit_tokens": modal_redis_current_dev_long_context[
                    "fresh_hit_tokens"
                ],
                "stale_hit_tokens": modal_redis_current_dev_long_context[
                    "stale_hit_tokens"
                ],
                "fresh_after_stale_hit_tokens": modal_redis_current_dev_long_context[
                    "fresh_after_stale_hit_tokens"
                ],
            },
            "modal_redis_hook_disabled_control": {
                "run_url": MODAL_REDIS_HOOK_DISABLED_CONTROL_RUN_URL,
                "artifact": hook_disabled_control_artifact,
                "summary_member": modal_redis_hook_disabled_control.get(
                    "summary_member"
                ),
                "storage_backend": modal_redis_hook_disabled_control[
                    "storage_backend"
                ],
                "restart_after_warm": modal_redis_hook_disabled_control[
                    "restart_after_warm"
                ],
                "request_configs_hook_enabled": modal_redis_hook_disabled_control[
                    "request_configs_hook_enabled"
                ],
                "fresh_requests": modal_redis_hook_disabled_control[
                    "fresh_requests"
                ],
                "stale_requests": modal_redis_hook_disabled_control[
                    "stale_requests"
                ],
                "concurrency": modal_redis_hook_disabled_control["concurrency"],
                "lmcache_base_commit": modal_redis_hook_disabled_control[
                    "lmcache_base_commit"
                ],
                "lmcache_patch_source_commit": modal_redis_hook_disabled_control[
                    "lmcache_patch_source_commit"
                ],
                "fresh_hit_tokens": modal_redis_hook_disabled_control[
                    "fresh_hit_tokens"
                ],
                "stale_hit_tokens": modal_redis_hook_disabled_control[
                    "stale_hit_tokens"
                ],
                "fresh_after_stale_hit_tokens": modal_redis_hook_disabled_control[
                    "fresh_after_stale_hit_tokens"
                ],
                "kv_bytes_keys": modal_redis_hook_disabled_control["kv_bytes_keys"],
                "metadata_keys": modal_redis_hook_disabled_control["metadata_keys"],
                "capability_tag": modal_redis_hook_disabled_control["capability_tag"],
            },
            "modal_redis_hook_enabled_pair": {
                "run_url": MODAL_REDIS_HOOK_ENABLED_PAIR_RUN_URL,
                "artifact": hook_enabled_pair_artifact,
                "summary_member": modal_redis_hook_enabled_pair.get("summary_member"),
                "storage_backend": modal_redis_hook_enabled_pair["storage_backend"],
                "restart_after_warm": modal_redis_hook_enabled_pair[
                    "restart_after_warm"
                ],
                "request_configs_hook_enabled": modal_redis_hook_enabled_pair[
                    "request_configs_hook_enabled"
                ],
                "fresh_requests": modal_redis_hook_enabled_pair["fresh_requests"],
                "stale_requests": modal_redis_hook_enabled_pair["stale_requests"],
                "concurrency": modal_redis_hook_enabled_pair["concurrency"],
                "lmcache_base_commit": modal_redis_hook_enabled_pair[
                    "lmcache_base_commit"
                ],
                "lmcache_patch_source_commit": modal_redis_hook_enabled_pair[
                    "lmcache_patch_source_commit"
                ],
                "fresh_hit_tokens": modal_redis_hook_enabled_pair[
                    "fresh_hit_tokens"
                ],
                "stale_hit_tokens": modal_redis_hook_enabled_pair[
                    "stale_hit_tokens"
                ],
                "fresh_after_stale_hit_tokens": modal_redis_hook_enabled_pair[
                    "fresh_after_stale_hit_tokens"
                ],
                "kv_bytes_keys": modal_redis_hook_enabled_pair["kv_bytes_keys"],
                "metadata_keys": modal_redis_hook_enabled_pair["metadata_keys"],
                "capability_tag": modal_redis_hook_enabled_pair["capability_tag"],
            },
            "modal_redis_hook_effect": modal_redis_hook_effect,
            "modal_evidence_matrix": modal_evidence_matrix,
        },
    }


def _load_tracked_modal_metrics(path: Path) -> dict[str, Any]:
    real_path = _repo_root() / path
    try:
        return load_modal_lmcache_freshness_evidence_metrics(evidence_path=real_path)
    except (
        FileNotFoundError,
        OSError,
        ValueError,
        json.JSONDecodeError,
        zipfile.BadZipFile,
    ) as exc:
        return {"metrics_error": str(exc)}


def _modal_redis_stress_evidence(
    *,
    artifact: dict[str, Any],
    metrics: dict[str, Any],
) -> dict[str, Any]:
    storage_artifacts = _dict(metrics.get("storage_artifacts"))
    return {
        "run_url": MODAL_REDIS_STRESS_RUN_URL,
        "artifact": artifact,
        "summary_member": metrics.get("summary_member"),
        "metrics_source": (
            _shareable_path_label(MODAL_REDIS_STRESS_ARTIFACT_PATH)
            if "metrics_error" not in metrics
            else "unavailable"
        ),
        "metrics_error": metrics.get("metrics_error"),
        "storage_backend": str(metrics.get("storage_backend") or ""),
        "restart_after_warm": metrics.get("restart_after_warm") is True,
        "request_configs_hook_enabled": metrics.get("request_configs_hook_enabled"),
        "lmcache_base_commit": str(metrics.get("lmcache_base_commit") or ""),
        "lmcache_patch_source_commit": str(
            metrics.get("lmcache_patch_source_commit") or ""
        ),
        "fresh_requests": _matrix_int(metrics.get("fresh_requests")),
        "stale_requests": _matrix_int(metrics.get("stale_requests")),
        "concurrency": _matrix_int(metrics.get("concurrency")),
        "static_context_repetitions": _matrix_int(
            metrics.get("static_context_repetitions")
        ),
        "max_model_len": _matrix_int(metrics.get("max_model_len")),
        "fresh_hit_tokens": _matrix_int(metrics.get("fresh_hit_tokens")),
        "stale_hit_tokens": _matrix_int(metrics.get("stale_hit_tokens")),
        "fresh_after_stale_hit_tokens": _matrix_int(
            metrics.get("fresh_after_stale_hit_tokens")
        ),
        "kv_bytes_keys": _matrix_int(storage_artifacts.get("kv_bytes_keys")),
        "metadata_keys": _matrix_int(storage_artifacts.get("metadata_keys")),
        "capability_tag": _capability_tag(storage_artifacts),
    }


def _modal_redis_stress_evidence_passes(evidence: dict[str, Any]) -> bool:
    return (
        _dict(evidence.get("artifact")).get("exists") is True
        and evidence.get("metrics_error") is None
        and evidence.get("storage_backend") == "redis"
        and evidence.get("restart_after_warm") is True
        and _matrix_int(evidence.get("fresh_requests"))
        >= MODAL_REDIS_STRESS_MIN_FRESH_REQUESTS
        and _matrix_int(evidence.get("stale_requests"))
        >= MODAL_REDIS_STRESS_MIN_STALE_REQUESTS
        and _matrix_int(evidence.get("concurrency")) >= MODAL_REDIS_STRESS_MIN_CONCURRENCY
        and _matrix_int(evidence.get("fresh_hit_tokens"))
        >= MODAL_REDIS_STRESS_MIN_FRESH_HIT_TOKENS
        and _matrix_int(evidence.get("stale_hit_tokens")) == 0
        and _matrix_int(evidence.get("fresh_after_stale_hit_tokens")) > 0
        and _matrix_int(evidence.get("kv_bytes_keys")) > 0
        and _matrix_int(evidence.get("metadata_keys")) > 0
        and evidence.get("capability_tag") == "kvc-v1-modal-fresh"
    )


def _modal_redis_current_dev_evidence(
    *,
    artifact: dict[str, Any],
    metrics: dict[str, Any],
) -> dict[str, Any]:
    evidence = _modal_redis_stress_evidence(artifact=artifact, metrics=metrics)
    evidence["run_url"] = MODAL_REDIS_CURRENT_DEV_RUN_URL
    evidence["metrics_source"] = (
        _shareable_path_label(MODAL_REDIS_CURRENT_DEV_ARTIFACT_PATH)
        if "metrics_error" not in metrics
        else "unavailable"
    )
    return evidence


def _modal_redis_current_dev_evidence_passes(evidence: dict[str, Any]) -> bool:
    return (
        _dict(evidence.get("artifact")).get("exists") is True
        and evidence.get("metrics_error") is None
        and evidence.get("storage_backend") == "redis"
        and evidence.get("restart_after_warm") is True
        and evidence.get("lmcache_base_commit")
        == MODAL_REDIS_CURRENT_DEV_LMCACHE_BASE_COMMIT
        and evidence.get("lmcache_patch_source_commit")
        == MODAL_REDIS_CURRENT_DEV_PATCH_SOURCE_COMMIT
        and _matrix_int(evidence.get("fresh_requests"))
        >= MODAL_REDIS_CURRENT_DEV_MIN_FRESH_REQUESTS
        and _matrix_int(evidence.get("stale_requests"))
        >= MODAL_REDIS_CURRENT_DEV_MIN_STALE_REQUESTS
        and _matrix_int(evidence.get("concurrency"))
        >= MODAL_REDIS_CURRENT_DEV_MIN_CONCURRENCY
        and _matrix_int(evidence.get("fresh_hit_tokens"))
        >= MODAL_REDIS_CURRENT_DEV_MIN_FRESH_HIT_TOKENS
        and _matrix_int(evidence.get("stale_hit_tokens")) == 0
        and _matrix_int(evidence.get("fresh_after_stale_hit_tokens")) > 0
        and _matrix_int(evidence.get("kv_bytes_keys")) > 0
        and _matrix_int(evidence.get("metadata_keys")) > 0
        and evidence.get("capability_tag") == "kvc-v1-modal-fresh"
    )


def _modal_redis_current_dev_long_context_evidence(
    *,
    artifact: dict[str, Any],
    metrics: dict[str, Any],
) -> dict[str, Any]:
    evidence = _modal_redis_stress_evidence(artifact=artifact, metrics=metrics)
    evidence["run_url"] = MODAL_REDIS_CURRENT_DEV_LONG_CONTEXT_RUN_URL
    evidence["metrics_source"] = (
        _shareable_path_label(MODAL_REDIS_CURRENT_DEV_LONG_CONTEXT_ARTIFACT_PATH)
        if "metrics_error" not in metrics
        else "unavailable"
    )
    return evidence


def _modal_redis_current_dev_long_context_evidence_passes(
    evidence: dict[str, Any],
) -> bool:
    return (
        _dict(evidence.get("artifact")).get("exists") is True
        and evidence.get("metrics_error") is None
        and evidence.get("storage_backend") == "redis"
        and evidence.get("restart_after_warm") is True
        and evidence.get("lmcache_base_commit")
        == MODAL_REDIS_CURRENT_DEV_LMCACHE_BASE_COMMIT
        and evidence.get("lmcache_patch_source_commit")
        == MODAL_REDIS_CURRENT_DEV_PATCH_SOURCE_COMMIT
        and _matrix_int(evidence.get("fresh_requests"))
        >= MODAL_REDIS_CURRENT_DEV_LONG_CONTEXT_MIN_FRESH_REQUESTS
        and _matrix_int(evidence.get("stale_requests"))
        >= MODAL_REDIS_CURRENT_DEV_LONG_CONTEXT_MIN_STALE_REQUESTS
        and _matrix_int(evidence.get("concurrency"))
        >= MODAL_REDIS_CURRENT_DEV_LONG_CONTEXT_MIN_CONCURRENCY
        and _matrix_int(evidence.get("static_context_repetitions"))
        >= MODAL_REDIS_CURRENT_DEV_LONG_CONTEXT_MIN_STATIC_REPETITIONS
        and _matrix_int(evidence.get("max_model_len"))
        >= MODAL_REDIS_CURRENT_DEV_LONG_CONTEXT_MIN_MODEL_LEN
        and _matrix_int(evidence.get("fresh_hit_tokens"))
        >= MODAL_REDIS_CURRENT_DEV_LONG_CONTEXT_MIN_FRESH_HIT_TOKENS
        and _matrix_int(evidence.get("stale_hit_tokens")) == 0
        and _matrix_int(evidence.get("fresh_after_stale_hit_tokens")) > 0
        and _matrix_int(evidence.get("kv_bytes_keys")) > 0
        and _matrix_int(evidence.get("metadata_keys")) > 0
        and evidence.get("capability_tag") == "kvc-v1-modal-fresh"
    )


def _modal_redis_hook_disabled_control_evidence(
    *,
    artifact: dict[str, Any],
    metrics: dict[str, Any],
) -> dict[str, Any]:
    evidence = _modal_redis_stress_evidence(artifact=artifact, metrics=metrics)
    evidence["run_url"] = MODAL_REDIS_HOOK_DISABLED_CONTROL_RUN_URL
    evidence["metrics_source"] = (
        _shareable_path_label(MODAL_REDIS_HOOK_DISABLED_CONTROL_ARTIFACT_PATH)
        if "metrics_error" not in metrics
        else "unavailable"
    )
    return evidence


def _modal_redis_hook_disabled_control_evidence_passes(
    evidence: dict[str, Any],
) -> bool:
    return (
        _dict(evidence.get("artifact")).get("exists") is True
        and evidence.get("metrics_error") is None
        and evidence.get("storage_backend") == "redis"
        and evidence.get("restart_after_warm") is True
        and evidence.get("request_configs_hook_enabled") is False
        and evidence.get("lmcache_base_commit")
        == MODAL_REDIS_CURRENT_DEV_LMCACHE_BASE_COMMIT
        and evidence.get("lmcache_patch_source_commit")
        == MODAL_REDIS_CURRENT_DEV_PATCH_SOURCE_COMMIT
        and _matrix_int(evidence.get("fresh_requests"))
        >= MODAL_REDIS_HOOK_DISABLED_CONTROL_MIN_FRESH_REQUESTS
        and _matrix_int(evidence.get("stale_requests"))
        >= MODAL_REDIS_HOOK_DISABLED_CONTROL_MIN_STALE_REQUESTS
        and _matrix_int(evidence.get("concurrency"))
        >= MODAL_REDIS_HOOK_DISABLED_CONTROL_MIN_CONCURRENCY
        and _matrix_int(evidence.get("fresh_hit_tokens")) > 0
        and _matrix_int(evidence.get("stale_hit_tokens"))
        >= MODAL_REDIS_HOOK_DISABLED_CONTROL_MIN_STALE_HIT_TOKENS
        and _matrix_int(evidence.get("fresh_after_stale_hit_tokens")) > 0
        and _matrix_int(evidence.get("kv_bytes_keys")) > 0
        and _matrix_int(evidence.get("metadata_keys")) > 0
        and evidence.get("capability_tag") == ""
    )


def _modal_redis_hook_enabled_pair_evidence(
    *,
    artifact: dict[str, Any],
    metrics: dict[str, Any],
) -> dict[str, Any]:
    evidence = _modal_redis_stress_evidence(artifact=artifact, metrics=metrics)
    evidence["run_url"] = MODAL_REDIS_HOOK_ENABLED_PAIR_RUN_URL
    evidence["metrics_source"] = (
        _shareable_path_label(MODAL_REDIS_HOOK_ENABLED_PAIR_ARTIFACT_PATH)
        if "metrics_error" not in metrics
        else "unavailable"
    )
    return evidence


def _modal_redis_hook_enabled_pair_evidence_passes(evidence: dict[str, Any]) -> bool:
    return (
        _dict(evidence.get("artifact")).get("exists") is True
        and evidence.get("metrics_error") is None
        and evidence.get("storage_backend") == "redis"
        and evidence.get("restart_after_warm") is True
        and evidence.get("request_configs_hook_enabled") is True
        and evidence.get("lmcache_base_commit")
        == MODAL_REDIS_CURRENT_DEV_LMCACHE_BASE_COMMIT
        and evidence.get("lmcache_patch_source_commit")
        == MODAL_REDIS_CURRENT_DEV_PATCH_SOURCE_COMMIT
        and _matrix_int(evidence.get("fresh_requests"))
        >= MODAL_REDIS_HOOK_DISABLED_CONTROL_MIN_FRESH_REQUESTS
        and _matrix_int(evidence.get("stale_requests"))
        >= MODAL_REDIS_HOOK_DISABLED_CONTROL_MIN_STALE_REQUESTS
        and _matrix_int(evidence.get("concurrency"))
        >= MODAL_REDIS_HOOK_DISABLED_CONTROL_MIN_CONCURRENCY
        and _matrix_int(evidence.get("fresh_hit_tokens")) > 0
        and _matrix_int(evidence.get("stale_hit_tokens")) == 0
        and _matrix_int(evidence.get("fresh_after_stale_hit_tokens")) > 0
        and _matrix_int(evidence.get("kv_bytes_keys")) > 0
        and _matrix_int(evidence.get("metadata_keys")) > 0
        and evidence.get("capability_tag") == "kvc-v1-modal-fresh"
    )


def _modal_redis_hook_effect_evidence(
    *,
    hook_enabled: dict[str, Any],
    hook_disabled: dict[str, Any],
) -> dict[str, Any]:
    match_fields = (
        "storage_backend",
        "fresh_requests",
        "stale_requests",
        "concurrency",
        "static_context_repetitions",
        "max_model_len",
        "lmcache_base_commit",
        "lmcache_patch_source_commit",
    )
    matched_fields = {
        field: {
            "hook_enabled": hook_enabled.get(field),
            "hook_disabled": hook_disabled.get(field),
            "matches": hook_enabled.get(field) == hook_disabled.get(field),
        }
        for field in match_fields
    }
    hook_enabled_stale = _matrix_int(hook_enabled.get("stale_hit_tokens"))
    hook_disabled_stale = _matrix_int(hook_disabled.get("stale_hit_tokens"))
    return {
        "comparable": all(
            bool(_dict(values).get("matches")) for values in matched_fields.values()
        ),
        "matched_fields": matched_fields,
        "hook_enabled_metrics_source": hook_enabled.get("metrics_source"),
        "hook_disabled_metrics_source": hook_disabled.get("metrics_source"),
        "hook_enabled_stale_hit_tokens": hook_enabled_stale,
        "hook_disabled_stale_hit_tokens": hook_disabled_stale,
        "stale_hit_delta_tokens": hook_disabled_stale - hook_enabled_stale,
    }


def _modal_redis_hook_effect_evidence_passes(evidence: dict[str, Any]) -> bool:
    return (
        evidence.get("comparable") is True
        and _matrix_int(evidence.get("hook_enabled_stale_hit_tokens")) == 0
        and _matrix_int(evidence.get("hook_disabled_stale_hit_tokens"))
        >= MODAL_REDIS_HOOK_DISABLED_CONTROL_MIN_STALE_HIT_TOKENS
        and _matrix_int(evidence.get("stale_hit_delta_tokens"))
        >= MODAL_REDIS_HOOK_EFFECT_MIN_STALE_HIT_DELTA
    )


def _capability_tag(storage_artifacts: dict[str, Any]) -> str:
    tags = _dict(storage_artifacts.get("capability_tags"))
    if not tags:
        return ""
    return sorted(str(tag) for tag in tags)[0]


def _modal_evidence_matrix_summary() -> dict[str, Any]:
    rows = [dict(row) for row in MODAL_EVIDENCE_MATRIX_ROWS]
    return {
        "artifact_count": len(rows),
        "backends": sorted({str(row["storage_backend"]) for row in rows}),
        "total_fresh_hit_tokens": sum(
            _matrix_int(row["fresh_hit_tokens"]) for row in rows
        ),
        "total_stale_hit_tokens": sum(
            _matrix_int(row["stale_hit_tokens"]) for row in rows
        ),
        "rows": rows,
    }


def _matrix_int(value: object) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        return int(float(value))
    return 0


def _dict(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _tracked_file_evidence(path: Path) -> dict[str, Any]:
    real_path = _repo_root() / path
    payload = real_path.read_bytes() if real_path.is_file() else b""
    result: dict[str, Any] = {
        "path": _shareable_path_label(path),
        "exists": real_path.is_file(),
    }
    if payload:
        result["sha256"] = hashlib.sha256(payload).hexdigest()
        result["size_bytes"] = len(payload)
    return result


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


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
