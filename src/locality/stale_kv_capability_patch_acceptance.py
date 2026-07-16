from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from locality.policy_replay import _shareable_path_label
from locality.stale_kv_bench import RAW_PATH_PATTERN, SECRET_PATTERN, TEXT_PAYLOAD_KEYS
from locality.stale_kv_capability_native import (
    StaleKvCapabilityNativeReport,
    run_stale_kv_capability_native_bridge,
    stale_kv_capability_native_report_to_dict,
)
from locality.stale_kv_namespace import _escape_table

STALE_KV_CAPABILITY_PATCH_ACCEPTANCE_SCHEMA = (
    "locality-stale-kv-capability-patch-acceptance-v1"
)
STALE_KV_CAPABILITY_PATCH_ACCEPTANCE_MANIFEST_SCHEMA = (
    "locality-stale-kv-capability-patch-acceptance-manifest-v1"
)

PatchAcceptanceStatus = Literal["pass", "warn", "fail"]
RuntimeTarget = Literal["vllm", "sglang", "lmcache"]

_REQUIRED_EVENT_TYPES = (
    "kv_write",
    "capability_check",
    "kv_hit",
    "llm_answer",
    "source_mutation",
    "kv_evict",
)
_RUNTIME_LABELS = {
    "vllm": {"vllm", "vllm-openai", "vllm_worker"},
    "sglang": {"sglang", "sgl", "sglang-runtime"},
    "lmcache": {"lmcache", "lm_cache"},
}


@dataclass(frozen=True)
class PatchAcceptanceStats:
    normalized_event_count: int
    observed_event_types: tuple[str, ...]
    missing_event_types: tuple[str, ...]
    runtime_label_count: int
    capability_check_count: int
    protected_cache_read_count: int
    denied_read_violation_count: int
    nested_bridge_status: str
    nested_proof_status: str


@dataclass(frozen=True)
class StaleKvCapabilityPatchAcceptanceReport:
    generated_at_utc: str
    status: PatchAcceptanceStatus
    runtime: RuntimeTarget
    native_events_path: Path
    capability_events_path: Path
    contract_path: Path
    stats: PatchAcceptanceStats
    native_bridge_report: StaleKvCapabilityNativeReport
    recommendations: tuple[dict[str, str], ...]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


def run_stale_kv_capability_patch_acceptance(
    *,
    native_events_path: Path,
    capability_events_path: Path,
    contract_path: Path,
    runtime: RuntimeTarget,
    out_dir: Path,
) -> StaleKvCapabilityPatchAcceptanceReport:
    """Run the acceptance gate for a patched runtime's capability logs."""

    report = profile_stale_kv_capability_patch_acceptance(
        native_events_path=native_events_path,
        capability_events_path=capability_events_path,
        contract_path=contract_path,
        runtime=runtime,
        out_dir=out_dir,
    )
    write_stale_kv_capability_patch_acceptance(report)
    _assert_patch_acceptance_artifacts_safe(report)
    return report


def profile_stale_kv_capability_patch_acceptance(
    *,
    native_events_path: Path,
    capability_events_path: Path,
    contract_path: Path,
    runtime: RuntimeTarget,
    out_dir: Path,
) -> StaleKvCapabilityPatchAcceptanceReport:
    if runtime not in _RUNTIME_LABELS:
        allowed = ", ".join(sorted(_RUNTIME_LABELS))
        raise ValueError(f"runtime must be one of: {allowed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    native_bridge_report = run_stale_kv_capability_native_bridge(
        native_events_path=native_events_path,
        capability_events_path=capability_events_path,
        contract_path=contract_path,
        out_dir=out_dir / "native_bridge",
    )
    normalized_events = _load_jsonl(native_bridge_report.stats.normalized_trace_path)
    stats = _stats(
        runtime=runtime,
        normalized_events=normalized_events,
        native_bridge_report=native_bridge_report,
    )
    status = _status(stats)
    generated_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    return StaleKvCapabilityPatchAcceptanceReport(
        generated_at_utc=generated_at,
        status=status,
        runtime=runtime,
        native_events_path=native_events_path,
        capability_events_path=capability_events_path,
        contract_path=contract_path,
        stats=stats,
        native_bridge_report=native_bridge_report,
        recommendations=_recommendations(status=status, stats=stats, runtime=runtime),
        evidence={
            "acceptance_boundary": (
                "This gate accepts only the supplied runtime logs. It wraps the native "
                "bridge and capability proof packet, then checks that the patch emitted "
                "the implementation event classes expected by the patch kit."
            ),
            "runtime_boundary": (
                "The selected runtime label is evidence that the logs came from the "
                "target patch path, but it is not a blanket proof for every worker, "
                "model, deployment mode, or future runtime version."
            ),
            "privacy_boundary": (
                "Acceptance artifacts include sanitized identifiers, event counts, "
                "actions, proof status, and artifact hashes only. Raw input text, tool "
                "results, local absolute paths, credentials, and headers are excluded."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_capability_patch_acceptance.json",
            "markdown": out_dir / "stale_kv_capability_patch_acceptance.md",
            "manifest_json": out_dir / "manifest.json",
            "native_bridge_json": native_bridge_report.outputs["json"],
            "native_bridge_markdown": native_bridge_report.outputs["markdown"],
            "normalized_trace_jsonl": native_bridge_report.outputs["normalized_trace_jsonl"],
        },
    )


def write_stale_kv_capability_patch_acceptance(
    report: StaleKvCapabilityPatchAcceptanceReport,
) -> None:
    report.outputs["json"].write_text(
        json.dumps(
            stale_kv_capability_patch_acceptance_to_dict(report),
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_capability_patch_acceptance_markdown(report),
        encoding="utf-8",
    )
    report.outputs["manifest_json"].write_text(
        json.dumps(_manifest_payload(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def stale_kv_capability_patch_acceptance_to_dict(
    report: StaleKvCapabilityPatchAcceptanceReport,
) -> dict[str, Any]:
    stats = report.stats
    return {
        "schema": STALE_KV_CAPABILITY_PATCH_ACCEPTANCE_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "runtime": report.runtime,
        "source": {
            "native_events": _shareable_path_label(report.native_events_path),
            "capability_events": _shareable_path_label(report.capability_events_path),
            "contract": _shareable_path_label(report.contract_path),
        },
        "summary": {
            "normalized_event_count": stats.normalized_event_count,
            "observed_event_types": list(stats.observed_event_types),
            "missing_event_types": list(stats.missing_event_types),
            "runtime_label_count": stats.runtime_label_count,
            "capability_check_count": stats.capability_check_count,
            "protected_cache_read_count": stats.protected_cache_read_count,
            "denied_read_violation_count": stats.denied_read_violation_count,
            "nested_bridge_status": stats.nested_bridge_status,
            "nested_proof_status": stats.nested_proof_status,
        },
        "component_reports": {
            "native_bridge": stale_kv_capability_native_report_to_dict(
                report.native_bridge_report
            )["summary"],
        },
        "recommendations": list(report.recommendations),
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_capability_patch_acceptance_markdown(
    report: StaleKvCapabilityPatchAcceptanceReport,
) -> str:
    stats = report.stats
    missing = ", ".join(f"`{event_type}`" for event_type in stats.missing_event_types)
    missing = missing or "none"
    lines = [
        "# Locality Stale KV Capability Patch Acceptance",
        "",
        f"Status: `{report.status}`",
        f"Runtime target: `{report.runtime}`",
        "",
        "## Acceptance Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Normalized events | {stats.normalized_event_count} |",
        f"| Runtime label events | {stats.runtime_label_count} |",
        f"| Capability checks | {stats.capability_check_count} |",
        f"| Protected cache reads | {stats.protected_cache_read_count} |",
        f"| Denied-read violations | {stats.denied_read_violation_count} |",
        f"| Nested bridge status | `{stats.nested_bridge_status}` |",
        f"| Nested proof status | `{stats.nested_proof_status}` |",
        "",
        f"Missing required event types: {missing}",
        "",
        "## Required Event Types",
        "",
        "| Event Type | Present |",
        "|---|---:|",
    ]
    observed = set(stats.observed_event_types)
    for event_type in _REQUIRED_EVENT_TYPES:
        lines.append(f"| `{event_type}` | `{str(event_type in observed).lower()}` |")
    lines.extend(
        [
            "",
            "## Generated Artifacts",
            "",
            "| Artifact | Purpose |",
            "|---|---|",
            "| `stale_kv_capability_patch_acceptance.json` | Machine-readable acceptance result. |",
            "| `stale_kv_capability_patch_acceptance.md` | Human-readable acceptance report. |",
            "| `native_bridge/` | Nested native bridge and capability proof packet. |",
            "| `manifest.json` | SHA-256 and size metadata for top-level artifacts. |",
            "",
            "## Boundary",
            "",
            str(report.evidence["acceptance_boundary"]),
            "",
            str(report.evidence["runtime_boundary"]),
            "",
            str(report.evidence["privacy_boundary"]),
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
    lines.append("")
    return "\n".join(lines)


def _stats(
    *,
    runtime: RuntimeTarget,
    normalized_events: tuple[dict[str, Any], ...],
    native_bridge_report: StaleKvCapabilityNativeReport,
) -> PatchAcceptanceStats:
    observed_event_types = tuple(
        sorted(
            {
                event_type
                for event_type in (
                    event.get("event_type")
                    for event in normalized_events
                    if isinstance(event.get("event_type"), str)
                )
                if isinstance(event_type, str)
            }
        )
    )
    missing_event_types = tuple(
        event_type
        for event_type in _REQUIRED_EVENT_TYPES
        if event_type not in observed_event_types
    )
    capability_summary = native_bridge_report.proof_report.capability_runtime_report.stats
    return PatchAcceptanceStats(
        normalized_event_count=len(normalized_events),
        observed_event_types=observed_event_types,
        missing_event_types=missing_event_types,
        runtime_label_count=_runtime_label_count(runtime=runtime, events=normalized_events),
        capability_check_count=capability_summary.capability_check_count,
        protected_cache_read_count=capability_summary.protected_cache_read_count,
        denied_read_violation_count=capability_summary.denied_read_violation_count,
        nested_bridge_status=native_bridge_report.status,
        nested_proof_status=native_bridge_report.proof_report.status,
    )


def _runtime_label_count(
    *,
    runtime: RuntimeTarget,
    events: tuple[dict[str, Any], ...],
) -> int:
    labels = _RUNTIME_LABELS[runtime]
    count = 0
    for event in events:
        value = event.get("runtime")
        if isinstance(value, str) and value.lower() in labels:
            count += 1
    return count


def _status(stats: PatchAcceptanceStats) -> PatchAcceptanceStatus:
    if stats.nested_bridge_status == "fail" or stats.nested_proof_status == "fail":
        return "fail"
    if stats.missing_event_types or stats.runtime_label_count == 0:
        return "fail"
    if stats.denied_read_violation_count > 0:
        return "fail"
    if stats.nested_bridge_status == "warn" or stats.nested_proof_status == "warn":
        return "warn"
    return "pass"


def _recommendations(
    *,
    status: PatchAcceptanceStatus,
    stats: PatchAcceptanceStats,
    runtime: RuntimeTarget,
) -> tuple[dict[str, str], ...]:
    recommendations: list[dict[str, str]] = []
    if stats.missing_event_types:
        recommendations.append(
            {
                "priority": "high",
                "title": "Emit the missing patch-kit event classes",
                "rationale": (
                    "Acceptance requires direct write, guard, hit, outcome, mutation, "
                    "and eviction evidence. Missing classes were: "
                    + ", ".join(stats.missing_event_types)
                ),
            }
        )
    if stats.runtime_label_count == 0:
        recommendations.append(
            {
                "priority": "high",
                "title": f"Label events from the {runtime} patch path",
                "rationale": (
                    "The normalized trace did not contain a sanitized runtime label for "
                    "the selected implementation target."
                ),
            }
        )
    if stats.nested_proof_status != "pass":
        recommendations.append(
            {
                "priority": "high",
                "title": "Fix the nested capability proof before claiming acceptance",
                "rationale": (
                    "The acceptance gate wraps the native bridge proof packet; a failing "
                    "or warning nested proof keeps the runtime claim bounded."
                ),
            }
        )
    if status == "pass":
        recommendations.append(
            {
                "priority": "medium",
                "title": "Repeat on multiple models, workers, and source-mutation cases",
                "rationale": (
                    "This acceptance result covers only the supplied trace. Broader "
                    "runtime claims need traces from more deployment paths."
                ),
            }
        )
    return tuple(recommendations)


def _load_jsonl(path: Path) -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        payload = json.loads(stripped)
        if not isinstance(payload, dict):
            raise ValueError(f"normalized trace row {line_number} is not a JSON object")
        rows.append(payload)
    return tuple(rows)


def _manifest_payload(report: StaleKvCapabilityPatchAcceptanceReport) -> dict[str, Any]:
    artifact_keys = ("json", "markdown")
    return {
        "schema": STALE_KV_CAPABILITY_PATCH_ACCEPTANCE_MANIFEST_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "runtime": report.runtime,
        "artifacts": {
            report.outputs[key].name: _artifact_metadata(report.outputs[key])
            for key in artifact_keys
        },
        "nested_bridge": {
            "status": report.native_bridge_report.status,
            "proof_status": report.native_bridge_report.proof_report.status,
            "normalized_trace": _shareable_path_label(
                report.native_bridge_report.stats.normalized_trace_path
            ),
        },
        "privacy": {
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


def _assert_patch_acceptance_artifacts_safe(
    report: StaleKvCapabilityPatchAcceptanceReport,
) -> None:
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in _artifact_paths(report)
        if path.is_file()
    )
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("stale KV capability patch acceptance contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError(
            "stale KV capability patch acceptance contains a credential-looking value"
        )
    for forbidden in TEXT_PAYLOAD_KEYS:
        if f'"{forbidden}"' in serialized:
            raise ValueError(
                f"stale KV capability patch acceptance leaked raw text field name: {forbidden}"
            )


def _artifact_paths(report: StaleKvCapabilityPatchAcceptanceReport) -> tuple[Path, ...]:
    return (
        *report.outputs.values(),
        *report.native_bridge_report.outputs.values(),
        *report.native_bridge_report.proof_report.outputs.values(),
        *report.native_bridge_report.proof_report.capability_runtime_report.outputs.values(),
        *report.native_bridge_report.proof_report.runtime_proof_report.outputs.values(),
    )
