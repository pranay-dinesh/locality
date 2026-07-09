from __future__ import annotations

import json
import re
import zipfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Sequence

STALE_KV_LMCACHE_MODAL_EVIDENCE_SCHEMA = (
    "locality-stale-kv-lmcache-modal-evidence-check-v1"
)
STALE_KV_LMCACHE_MODAL_EVIDENCE_MATRIX_SCHEMA = (
    "locality-stale-kv-lmcache-modal-evidence-matrix-v1"
)
STALE_KV_LMCACHE_MODAL_NEGATIVE_CONTROL_SCHEMA = (
    "locality-stale-kv-lmcache-modal-negative-control-check-v1"
)
STALE_KV_LMCACHE_MODAL_HOOK_EFFECT_SCHEMA = (
    "locality-stale-kv-lmcache-modal-hook-effect-check-v1"
)
MODAL_LMCACHE_FRESHNESS_SUMMARY_SCHEMA = (
    "locality-modal-vllm-lmcache-freshness-traffic-v1"
)
Status = Literal["pass", "warn", "fail"]
MAX_MODAL_LMCACHE_EVIDENCE_MEMBER_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True)
class ModalLmcacheEvidenceCheck:
    name: str
    status: Status
    evidence: str
    remediation: str


@dataclass(frozen=True)
class ModalLmcacheEvidenceReport:
    generated_at_utc: str
    schema: str
    status: Status
    evidence_path: Path
    summary_member: str | None
    require_restart: bool
    min_fresh_requests: int
    min_stale_requests: int
    min_concurrency: int
    checks: tuple[ModalLmcacheEvidenceCheck, ...]
    metrics: dict[str, Any]
    outputs: dict[str, Path]


@dataclass(frozen=True)
class ModalLmcacheEvidenceMatrixReport:
    generated_at_utc: str
    schema: str
    status: Status
    require_restart: bool
    min_fresh_requests: int
    min_stale_requests: int
    min_concurrency: int
    rows: tuple[dict[str, Any], ...]
    outputs: dict[str, Path]


@dataclass(frozen=True)
class ModalLmcacheHookEffectReport:
    generated_at_utc: str
    schema: str
    status: Status
    hook_enabled_report: ModalLmcacheEvidenceReport
    hook_disabled_report: ModalLmcacheEvidenceReport
    comparison: dict[str, Any]
    outputs: dict[str, Path]


def validate_modal_lmcache_freshness_evidence(
    *,
    evidence_path: Path,
    out_dir: Path | None = None,
    require_restart: bool = False,
    min_fresh_requests: int = 1,
    min_stale_requests: int = 1,
    min_concurrency: int = 1,
) -> ModalLmcacheEvidenceReport:
    """Validate a Modal vLLM/LMCache freshness run archive or extracted run directory."""

    output_dir = out_dir or evidence_path.parent / f"{evidence_path.stem}_lmcache_check"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] | None = None
    server_events: list[dict[str, Any]] = []
    vllm_text = ""
    summary_member: str | None = None
    evidence_error: str | None = None
    if not evidence_path.exists():
        evidence_error = "evidence path is missing"
    elif evidence_path.is_dir():
        try:
            summary, summary_member = _read_directory_summary(evidence_path)
            server_events = _read_directory_jsonl(evidence_path, "server_events.jsonl")
            vllm_text = _read_directory_texts(evidence_path, ("vllm_after_restart.log", "vllm_combined.log"))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            evidence_error = str(exc)
    elif evidence_path.suffix.lower() == ".zip":
        if not zipfile.is_zipfile(evidence_path):
            evidence_error = "evidence path is not a zip file"
        else:
            try:
                summary, summary_member = _read_zip_summary(evidence_path)
                server_events = _read_zip_jsonl(evidence_path, "server_events.jsonl")
                vllm_text = _read_zip_texts(
                    evidence_path,
                    ("vllm_after_restart.log", "vllm_combined.log"),
                )
            except (OSError, ValueError, zipfile.BadZipFile, json.JSONDecodeError) as exc:
                evidence_error = str(exc)
    else:
        evidence_error = "evidence path must be a directory or .zip file"

    summary_dict = summary or {}
    checks = [
        _check_evidence_loaded(evidence_path, evidence_error, summary),
        _check_summary_schema(summary_dict),
        _check_workload_floor(summary_dict, min_fresh_requests, min_stale_requests, min_concurrency),
        _check_fresh_hits(summary_dict),
        _check_stale_blocks_reuse(summary_dict),
        _check_fresh_after_stale(summary_dict),
        _check_storage_artifacts(summary_dict),
        _check_restart_boundary(summary_dict, server_events, vllm_text, require_restart),
    ]
    status = _rollup_status(checks)
    metrics = _extract_metrics(summary_dict)
    report = ModalLmcacheEvidenceReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        schema=STALE_KV_LMCACHE_MODAL_EVIDENCE_SCHEMA,
        status=status,
        evidence_path=evidence_path,
        summary_member=summary_member,
        require_restart=require_restart,
        min_fresh_requests=min_fresh_requests,
        min_stale_requests=min_stale_requests,
        min_concurrency=min_concurrency,
        checks=tuple(checks),
        metrics=metrics,
        outputs={
            "json": output_dir / "stale_kv_lmcache_modal_evidence_check.json",
            "markdown": output_dir / "stale_kv_lmcache_modal_evidence_check.md",
        },
    )
    _write_report(report)
    return report


def validate_modal_lmcache_negative_control_evidence(
    *,
    evidence_path: Path,
    out_dir: Path | None = None,
    require_restart: bool = False,
    min_fresh_requests: int = 1,
    min_stale_requests: int = 1,
    min_concurrency: int = 1,
    min_stale_hit_tokens: int = 1,
) -> ModalLmcacheEvidenceReport:
    """Validate a hook-disabled Modal LMCache run reproduces unsafe stale reuse."""

    output_dir = (
        out_dir or evidence_path.parent / f"{evidence_path.stem}_lmcache_negative_control"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] | None = None
    server_events: list[dict[str, Any]] = []
    vllm_text = ""
    summary_member: str | None = None
    evidence_error: str | None = None
    if not evidence_path.exists():
        evidence_error = "evidence path is missing"
    elif evidence_path.is_dir():
        try:
            summary, summary_member = _read_directory_summary(evidence_path)
            server_events = _read_directory_jsonl(evidence_path, "server_events.jsonl")
            vllm_text = _read_directory_texts(evidence_path, ("vllm_after_restart.log", "vllm_combined.log"))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            evidence_error = str(exc)
    elif evidence_path.suffix.lower() == ".zip":
        if not zipfile.is_zipfile(evidence_path):
            evidence_error = "evidence path is not a zip file"
        else:
            try:
                summary, summary_member = _read_zip_summary(evidence_path)
                server_events = _read_zip_jsonl(evidence_path, "server_events.jsonl")
                vllm_text = _read_zip_texts(
                    evidence_path,
                    ("vllm_after_restart.log", "vllm_combined.log"),
                )
            except (OSError, ValueError, zipfile.BadZipFile, json.JSONDecodeError) as exc:
                evidence_error = str(exc)
    else:
        evidence_error = "evidence path must be a directory or .zip file"

    summary_dict = summary or {}
    checks = [
        _check_evidence_loaded(evidence_path, evidence_error, summary),
        _check_summary_schema(summary_dict),
        _check_workload_floor(
            summary_dict, min_fresh_requests, min_stale_requests, min_concurrency
        ),
        _check_hook_disabled(summary_dict),
        _check_fresh_hits(summary_dict),
        _check_stale_reuse_present(summary_dict, min_stale_hit_tokens),
        _check_fresh_after_stale(summary_dict),
        _check_storage_artifacts_untagged(summary_dict),
        _check_restart_boundary(summary_dict, server_events, vllm_text, require_restart),
    ]
    status = _rollup_status(checks)
    metrics = _extract_metrics(summary_dict)
    report = ModalLmcacheEvidenceReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        schema=STALE_KV_LMCACHE_MODAL_NEGATIVE_CONTROL_SCHEMA,
        status=status,
        evidence_path=evidence_path,
        summary_member=summary_member,
        require_restart=require_restart,
        min_fresh_requests=min_fresh_requests,
        min_stale_requests=min_stale_requests,
        min_concurrency=min_concurrency,
        checks=tuple(checks),
        metrics=metrics,
        outputs={
            "json": output_dir / "stale_kv_lmcache_modal_negative_control_check.json",
            "markdown": output_dir / "stale_kv_lmcache_modal_negative_control_check.md",
        },
    )
    _write_report(report)
    return report


def validate_modal_lmcache_hook_effect_evidence(
    *,
    hook_enabled_evidence_path: Path,
    hook_disabled_evidence_path: Path,
    out_dir: Path,
    require_restart: bool = False,
    min_fresh_requests: int = 1,
    min_stale_requests: int = 1,
    min_concurrency: int = 1,
    min_hook_disabled_stale_hit_tokens: int = 1,
) -> ModalLmcacheHookEffectReport:
    """Validate matched hook-on/off Modal evidence isolates stale-reuse blocking."""

    out_dir.mkdir(parents=True, exist_ok=True)
    hook_enabled_report = validate_modal_lmcache_freshness_evidence(
        evidence_path=hook_enabled_evidence_path,
        out_dir=out_dir / "hook_enabled",
        require_restart=require_restart,
        min_fresh_requests=min_fresh_requests,
        min_stale_requests=min_stale_requests,
        min_concurrency=min_concurrency,
    )
    hook_disabled_report = validate_modal_lmcache_negative_control_evidence(
        evidence_path=hook_disabled_evidence_path,
        out_dir=out_dir / "hook_disabled",
        require_restart=require_restart,
        min_fresh_requests=min_fresh_requests,
        min_stale_requests=min_stale_requests,
        min_concurrency=min_concurrency,
        min_stale_hit_tokens=min_hook_disabled_stale_hit_tokens,
    )
    comparison = _hook_effect_comparison(
        hook_enabled_report=hook_enabled_report,
        hook_disabled_report=hook_disabled_report,
    )
    status: Status = (
        "pass"
        if hook_enabled_report.status == "pass"
        and hook_disabled_report.status == "pass"
        and comparison["comparable"] is True
        and _int(comparison["hook_enabled_stale_hit_tokens"]) == 0
        and _int(comparison["hook_disabled_stale_hit_tokens"])
        >= min_hook_disabled_stale_hit_tokens
        and _int(comparison["stale_hit_delta_tokens"]) > 0
        else "fail"
    )
    report = ModalLmcacheHookEffectReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        schema=STALE_KV_LMCACHE_MODAL_HOOK_EFFECT_SCHEMA,
        status=status,
        hook_enabled_report=hook_enabled_report,
        hook_disabled_report=hook_disabled_report,
        comparison=comparison,
        outputs={
            "json": out_dir / "stale_kv_lmcache_modal_hook_effect_check.json",
            "markdown": out_dir / "stale_kv_lmcache_modal_hook_effect_check.md",
        },
    )
    _write_hook_effect_report(report)
    return report


def build_modal_lmcache_evidence_matrix(
    *,
    evidence_paths: Sequence[Path],
    out_dir: Path,
    require_restart: bool = False,
    min_fresh_requests: int = 1,
    min_stale_requests: int = 1,
    min_concurrency: int = 1,
) -> ModalLmcacheEvidenceMatrixReport:
    """Validate multiple Modal LMCache evidence artifacts and emit a comparison matrix."""

    if not evidence_paths:
        raise ValueError("At least one Modal LMCache evidence path is required")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for index, evidence_path in enumerate(evidence_paths, start=1):
        evidence_report = validate_modal_lmcache_freshness_evidence(
            evidence_path=evidence_path,
            out_dir=out_dir / "checks" / f"{index:02d}_{evidence_path.stem}",
            require_restart=require_restart,
            min_fresh_requests=min_fresh_requests,
            min_stale_requests=min_stale_requests,
            min_concurrency=min_concurrency,
        )
        rows.append(_matrix_row(evidence_report))
    status = _rollup_matrix_status(rows)
    matrix_report = ModalLmcacheEvidenceMatrixReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        schema=STALE_KV_LMCACHE_MODAL_EVIDENCE_MATRIX_SCHEMA,
        status=status,
        require_restart=require_restart,
        min_fresh_requests=min_fresh_requests,
        min_stale_requests=min_stale_requests,
        min_concurrency=min_concurrency,
        rows=tuple(rows),
        outputs={
            "json": out_dir / "stale_kv_lmcache_modal_evidence_matrix.json",
            "markdown": out_dir / "stale_kv_lmcache_modal_evidence_matrix.md",
        },
    )
    _write_matrix_report(matrix_report)
    return matrix_report


def modal_lmcache_evidence_report_to_dict(report: ModalLmcacheEvidenceReport) -> dict[str, Any]:
    payload = asdict(report)
    payload["evidence_path"] = str(report.evidence_path)
    payload["outputs"] = {key: str(value) for key, value in report.outputs.items()}
    return payload


def modal_lmcache_evidence_matrix_report_to_dict(
    report: ModalLmcacheEvidenceMatrixReport,
) -> dict[str, Any]:
    payload = asdict(report)
    payload["outputs"] = {key: str(value) for key, value in report.outputs.items()}
    return payload


def modal_lmcache_hook_effect_report_to_dict(
    report: ModalLmcacheHookEffectReport,
) -> dict[str, Any]:
    return {
        "generated_at_utc": report.generated_at_utc,
        "schema": report.schema,
        "status": report.status,
        "hook_enabled_report": modal_lmcache_evidence_report_to_dict(
            report.hook_enabled_report
        ),
        "hook_disabled_report": modal_lmcache_evidence_report_to_dict(
            report.hook_disabled_report
        ),
        "comparison": report.comparison,
        "outputs": {key: str(value) for key, value in report.outputs.items()},
    }


def load_modal_lmcache_freshness_evidence_metrics(
    *,
    evidence_path: Path,
) -> dict[str, Any]:
    """Read a Modal LMCache evidence archive and return summary-derived metrics."""

    if not evidence_path.exists():
        raise FileNotFoundError(evidence_path)
    if evidence_path.is_dir():
        summary, summary_member = _read_directory_summary(evidence_path)
    elif evidence_path.suffix.lower() == ".zip":
        if not zipfile.is_zipfile(evidence_path):
            raise ValueError("evidence path is not a zip file")
        summary, summary_member = _read_zip_summary(evidence_path)
    else:
        raise ValueError("evidence path must be a directory or .zip file")
    metrics = _extract_metrics(summary)
    metrics["schema"] = summary.get("schema")
    metrics["summary_member"] = summary_member
    return metrics


def render_modal_lmcache_evidence_markdown(report: ModalLmcacheEvidenceReport) -> str:
    metrics = report.metrics
    title = (
        "# Modal LMCache Hook-Disabled Negative Control Check"
        if report.schema == STALE_KV_LMCACHE_MODAL_NEGATIVE_CONTROL_SCHEMA
        else "# Modal LMCache Freshness Evidence Check"
    )
    lines = [
        title,
        "",
        f"Status: `{report.status}`",
        f"Evidence: `{report.evidence_path}`",
        f"Summary member: `{report.summary_member or '<missing>'}`",
        f"Require restart: `{report.require_restart}`",
        "",
        "## Metrics",
        "",
        f"- Model: `{_format_metric(metrics.get('model'))}`",
        f"- GPU: `{_format_metric(metrics.get('gpu'))}`",
        f"- Concurrency: `{_format_metric(metrics.get('concurrency'))}`",
        f"- Fresh requests: `{_format_metric(metrics.get('fresh_requests'))}`",
        f"- Stale requests: `{_format_metric(metrics.get('stale_requests'))}`",
        f"- Fresh hit tokens: `{_format_metric(metrics.get('fresh_hit_tokens'))}`",
        f"- Stale hit tokens: `{_format_metric(metrics.get('stale_hit_tokens'))}`",
        f"- Fresh-after-stale hit tokens: `{_format_metric(metrics.get('fresh_after_stale_hit_tokens'))}`",
        f"- Storage backend: `{_format_metric(metrics.get('storage_backend'))}`",
        f"- Server restart count: `{_format_metric(metrics.get('server_restart_count'))}`",
        f"- Request-config hook enabled: `{_format_metric(metrics.get('request_configs_hook_enabled'))}`",
        "",
        "## Checks",
        "",
    ]
    for check in report.checks:
        lines.append(f"- `{check.status}` `{check.name}`: {check.evidence}")
        if check.status != "pass":
            lines.append(f"  Remediation: {check.remediation}")
    lines.append("")
    return "\n".join(lines)


def render_modal_lmcache_evidence_matrix_markdown(
    report: ModalLmcacheEvidenceMatrixReport,
) -> str:
    lines = [
        "# Modal LMCache Freshness Evidence Matrix",
        "",
        f"Status: `{report.status}`",
        f"Require restart: `{report.require_restart}`",
        "",
        "| Evidence | Status | Backend | Fresh req | Stale req | Concurrency | Fresh hit tokens | Stale hit tokens | Fresh-after-stale hit tokens | Restarts |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report.rows:
        lines.append(
            "| {evidence} | `{status}` | `{storage_backend}` | {fresh_requests} | "
            "{stale_requests} | {concurrency} | {fresh_hit_tokens} | "
            "{stale_hit_tokens} | {fresh_after_stale_hit_tokens} | "
            "{server_restart_count} |".format(
                evidence=_escape_markdown_table(str(row.get("evidence", ""))),
                status=_escape_markdown_table(str(row.get("status", ""))),
                storage_backend=_escape_markdown_table(
                    str(row.get("storage_backend", ""))
                ),
                fresh_requests=_format_metric(row.get("fresh_requests")),
                stale_requests=_format_metric(row.get("stale_requests")),
                concurrency=_format_metric(row.get("concurrency")),
                fresh_hit_tokens=_format_metric(row.get("fresh_hit_tokens")),
                stale_hit_tokens=_format_metric(row.get("stale_hit_tokens")),
                fresh_after_stale_hit_tokens=_format_metric(
                    row.get("fresh_after_stale_hit_tokens")
                ),
                server_restart_count=_format_metric(row.get("server_restart_count")),
            )
        )
    lines.append("")
    return "\n".join(lines)


def render_modal_lmcache_hook_effect_markdown(
    report: ModalLmcacheHookEffectReport,
) -> str:
    comparison = report.comparison
    lines = [
        "# Modal LMCache Hook Effect Check",
        "",
        f"Status: `{report.status}`",
        "",
        "## Comparison",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Comparable workload | `{comparison.get('comparable')}` |",
        f"| Hook-enabled stale hit tokens | {comparison.get('hook_enabled_stale_hit_tokens')} |",
        f"| Hook-disabled stale hit tokens | {comparison.get('hook_disabled_stale_hit_tokens')} |",
        f"| Stale hit delta tokens | {comparison.get('stale_hit_delta_tokens')} |",
        f"| Hook-enabled fresh hit tokens | {comparison.get('hook_enabled_fresh_hit_tokens')} |",
        f"| Hook-disabled fresh hit tokens | {comparison.get('hook_disabled_fresh_hit_tokens')} |",
        "",
        "## Matched Fields",
        "",
        "| Field | Hook Enabled | Hook Disabled |",
        "|---|---:|---:|",
    ]
    matched_fields = _dict(comparison.get("matched_fields"))
    for field in sorted(matched_fields):
        values = _dict(matched_fields[field])
        lines.append(
            "| {field} | {enabled} | {disabled} |".format(
                field=_escape_markdown_table(field),
                enabled=_format_metric(values.get("hook_enabled")),
                disabled=_format_metric(values.get("hook_disabled")),
            )
        )
    lines.extend(
        [
            "",
            "## Child Reports",
            "",
            f"- Hook enabled: `{report.hook_enabled_report.outputs['markdown']}`",
            f"- Hook disabled: `{report.hook_disabled_report.outputs['markdown']}`",
            "",
        ]
    )
    return "\n".join(lines)


def _write_report(report: ModalLmcacheEvidenceReport) -> None:
    report.outputs["json"].parent.mkdir(parents=True, exist_ok=True)
    report.outputs["json"].write_text(
        json.dumps(modal_lmcache_evidence_report_to_dict(report), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_modal_lmcache_evidence_markdown(report),
        encoding="utf-8",
    )


def _write_matrix_report(report: ModalLmcacheEvidenceMatrixReport) -> None:
    report.outputs["json"].parent.mkdir(parents=True, exist_ok=True)
    report.outputs["json"].write_text(
        json.dumps(modal_lmcache_evidence_matrix_report_to_dict(report), indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_modal_lmcache_evidence_matrix_markdown(report),
        encoding="utf-8",
    )


def _write_hook_effect_report(report: ModalLmcacheHookEffectReport) -> None:
    report.outputs["json"].parent.mkdir(parents=True, exist_ok=True)
    report.outputs["json"].write_text(
        json.dumps(
            modal_lmcache_hook_effect_report_to_dict(report),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_modal_lmcache_hook_effect_markdown(report),
        encoding="utf-8",
    )


def _matrix_row(report: ModalLmcacheEvidenceReport) -> dict[str, Any]:
    metrics = report.metrics
    return {
        "evidence": str(report.evidence_path),
        "summary_member": report.summary_member,
        "status": report.status,
        "storage_backend": metrics.get("storage_backend"),
        "model": metrics.get("model"),
        "gpu": metrics.get("gpu"),
        "fresh_requests": metrics.get("fresh_requests"),
        "stale_requests": metrics.get("stale_requests"),
        "concurrency": metrics.get("concurrency"),
        "fresh_hit_tokens": metrics.get("fresh_hit_tokens"),
        "stale_hit_tokens": metrics.get("stale_hit_tokens"),
        "fresh_after_stale_hit_tokens": metrics.get("fresh_after_stale_hit_tokens"),
        "restart_after_warm": metrics.get("restart_after_warm"),
        "server_restart_count": metrics.get("server_restart_count"),
        "check_report": str(report.outputs["json"]),
    }


def _rollup_matrix_status(rows: list[dict[str, Any]]) -> Status:
    statuses = {str(row.get("status")) for row in rows}
    if "fail" in statuses:
        return "fail"
    if "warn" in statuses:
        return "warn"
    return "pass"


def _hook_effect_comparison(
    *,
    hook_enabled_report: ModalLmcacheEvidenceReport,
    hook_disabled_report: ModalLmcacheEvidenceReport,
) -> dict[str, Any]:
    enabled = hook_enabled_report.metrics
    disabled = hook_disabled_report.metrics
    fields = (
        "model",
        "gpu",
        "storage_backend",
        "fresh_requests",
        "stale_requests",
        "concurrency",
        "static_context_repetitions",
        "max_model_len",
        "restart_after_warm",
        "server_restart_count",
        "lmcache_base_commit",
        "lmcache_patch_source_commit",
    )
    matched_fields = {
        field: {
            "hook_enabled": enabled.get(field),
            "hook_disabled": disabled.get(field),
            "matches": enabled.get(field) == disabled.get(field),
        }
        for field in fields
    }
    comparable = all(bool(values["matches"]) for values in matched_fields.values())
    enabled_stale = _int(enabled.get("stale_hit_tokens"))
    disabled_stale = _int(disabled.get("stale_hit_tokens"))
    return {
        "comparable": comparable,
        "matched_fields": matched_fields,
        "hook_enabled_request_configs_hook_enabled": enabled.get(
            "request_configs_hook_enabled"
        ),
        "hook_disabled_request_configs_hook_enabled": disabled.get(
            "request_configs_hook_enabled"
        ),
        "hook_enabled_fresh_hit_tokens": _int(enabled.get("fresh_hit_tokens")),
        "hook_disabled_fresh_hit_tokens": _int(disabled.get("fresh_hit_tokens")),
        "hook_enabled_stale_hit_tokens": enabled_stale,
        "hook_disabled_stale_hit_tokens": disabled_stale,
        "stale_hit_delta_tokens": disabled_stale - enabled_stale,
    }


def _read_directory_summary(path: Path) -> tuple[dict[str, Any], str]:
    candidates = sorted(path.rglob("summary.json"))
    if len(candidates) != 1:
        raise ValueError(f"expected exactly one summary.json, found {len(candidates)}")
    return _json_object(candidates[0].read_text(encoding="utf-8")), str(candidates[0])


def _read_directory_jsonl(path: Path, suffix: str) -> list[dict[str, Any]]:
    candidates = sorted(path.rglob(suffix))
    if len(candidates) != 1:
        return []
    return _parse_jsonl(candidates[0].read_text(encoding="utf-8"))


def _read_directory_texts(path: Path, suffixes: tuple[str, ...]) -> str:
    parts: list[str] = []
    for suffix in suffixes:
        for candidate in sorted(path.rglob(suffix)):
            parts.append(candidate.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(parts)


def _read_zip_summary(path: Path) -> tuple[dict[str, Any], str]:
    with zipfile.ZipFile(path) as archive:
        names = _safe_zip_names(archive)
        candidates = [name for name in names if PurePosixPath(name).name == "summary.json"]
        if len(candidates) != 1:
            raise ValueError(f"expected exactly one summary.json, found {len(candidates)}")
        return _json_object(_read_zip_text(archive, candidates[0])), candidates[0]


def _read_zip_jsonl(path: Path, suffix: str) -> list[dict[str, Any]]:
    with zipfile.ZipFile(path) as archive:
        names = _safe_zip_names(archive)
        candidates = [name for name in names if PurePosixPath(name).name == suffix]
        if len(candidates) != 1:
            return []
        return _parse_jsonl(_read_zip_text(archive, candidates[0]))


def _read_zip_texts(path: Path, suffixes: tuple[str, ...]) -> str:
    parts: list[str] = []
    with zipfile.ZipFile(path) as archive:
        names = _safe_zip_names(archive)
        for suffix in suffixes:
            for name in names:
                if PurePosixPath(name).name == suffix:
                    parts.append(_read_zip_text(archive, name))
    return "\n".join(parts)


def _safe_zip_names(archive: zipfile.ZipFile) -> list[str]:
    names: list[str] = []
    for info in archive.infolist():
        name = _safe_zip_member_name(info)
        if name is not None:
            names.append(name)
    return names


def _safe_zip_member_name(info: zipfile.ZipInfo) -> str | None:
    name = info.filename.replace("\\", "/")
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"unsafe zip member path: {info.filename}")
    return name


def _read_zip_text(archive: zipfile.ZipFile, name: str) -> str:
    info = archive.getinfo(name)
    if info.file_size > MAX_MODAL_LMCACHE_EVIDENCE_MEMBER_BYTES:
        raise ValueError(f"zip member is too large to verify as text: {name}")
    return archive.read(name).decode("utf-8", errors="replace")


def _parse_jsonl(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        rows.append(_json_object(line))
    return rows


def _json_object(text: str) -> dict[str, Any]:
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("expected a JSON object")
    return payload


def _check_evidence_loaded(
    evidence_path: Path,
    evidence_error: str | None,
    summary: dict[str, Any] | None,
) -> ModalLmcacheEvidenceCheck:
    if evidence_error is None and summary is not None:
        return ModalLmcacheEvidenceCheck(
            "evidence-loaded",
            "pass",
            f"loaded summary from {evidence_path}",
            "No remediation required.",
        )
    return ModalLmcacheEvidenceCheck(
        "evidence-loaded",
        "fail",
        evidence_error or "summary.json was not loaded",
        "Provide a Modal LMCache freshness zip or extracted run directory with summary.json.",
    )


def _check_summary_schema(summary: dict[str, Any]) -> ModalLmcacheEvidenceCheck:
    schema = summary.get("schema")
    if schema == MODAL_LMCACHE_FRESHNESS_SUMMARY_SCHEMA:
        return ModalLmcacheEvidenceCheck(
            "summary-schema",
            "pass",
            f"schema={schema}",
            "No remediation required.",
        )
    return ModalLmcacheEvidenceCheck(
        "summary-schema",
        "fail",
        f"schema={schema!r}",
        f"Regenerate evidence with schema {MODAL_LMCACHE_FRESHNESS_SUMMARY_SCHEMA}.",
    )


def _check_workload_floor(
    summary: dict[str, Any],
    min_fresh_requests: int,
    min_stale_requests: int,
    min_concurrency: int,
) -> ModalLmcacheEvidenceCheck:
    fresh_requests = _int(summary.get("fresh_requests"))
    stale_requests = _int(summary.get("stale_requests"))
    concurrency = _int(summary.get("concurrency"))
    ok = (
        fresh_requests >= min_fresh_requests
        and stale_requests >= min_stale_requests
        and concurrency >= min_concurrency
    )
    status: Status = "pass" if ok else "fail"
    return ModalLmcacheEvidenceCheck(
        "workload-floor",
        status,
        (
            f"fresh_requests={fresh_requests}, stale_requests={stale_requests}, "
            f"concurrency={concurrency}"
        ),
        "Run a larger Modal probe or lower the verifier floor.",
    )


def _check_fresh_hits(summary: dict[str, Any]) -> ModalLmcacheEvidenceCheck:
    fresh = _phase_log(summary, "fresh_burst")
    phase = _phase_summary(summary, "fresh_burst")
    hit_tokens = _int(fresh.get("total_lmcache_hit_tokens"))
    retrieve_events = _int(fresh.get("retrieve_events"))
    ok_count = _int(phase.get("ok"))
    failed = _int(phase.get("failed"))
    status: Status = "pass" if hit_tokens > 0 and retrieve_events > 0 and ok_count > 0 and failed == 0 else "fail"
    return ModalLmcacheEvidenceCheck(
        "fresh-cache-reuse",
        status,
        (
            f"hit_tokens={hit_tokens}, retrieve_events={retrieve_events}, "
            f"ok={ok_count}, failed={failed}"
        ),
        "Inspect the request-config hook, LMCache tags, and fresh burst logs.",
    )


def _check_stale_blocks_reuse(summary: dict[str, Any]) -> ModalLmcacheEvidenceCheck:
    stale = _phase_log(summary, "stale_burst_skip_save")
    phase = _phase_summary(summary, "stale_burst_skip_save")
    hit_tokens = _int(stale.get("total_lmcache_hit_tokens"))
    retrieve_events = _int(stale.get("retrieve_events"))
    store_events = _int(stale.get("store_events"))
    ok_count = _int(phase.get("ok"))
    failed = _int(phase.get("failed"))
    status: Status = (
        "pass"
        if hit_tokens == 0 and retrieve_events == 0 and store_events == 0 and ok_count > 0 and failed == 0
        else "fail"
    )
    return ModalLmcacheEvidenceCheck(
        "stale-cache-blocked",
        status,
        (
            f"hit_tokens={hit_tokens}, retrieve_events={retrieve_events}, "
            f"store_events={store_events}, ok={ok_count}, failed={failed}"
        ),
        "Stale traffic must use a different capability tag and skip_save=true.",
    )


def _check_hook_disabled(summary: dict[str, Any]) -> ModalLmcacheEvidenceCheck:
    enabled = summary.get("request_configs_hook_enabled")
    status: Status = "pass" if enabled is False else "fail"
    return ModalLmcacheEvidenceCheck(
        "request-configs-hook-disabled",
        status,
        f"request_configs_hook_enabled={enabled!r}",
        "Run the control probe with --no-enable-request-configs-hook.",
    )


def _check_stale_reuse_present(
    summary: dict[str, Any],
    min_stale_hit_tokens: int,
) -> ModalLmcacheEvidenceCheck:
    stale = _phase_log(summary, "stale_burst_skip_save")
    phase = _phase_summary(summary, "stale_burst_skip_save")
    capability_checks = _dict(summary.get("capability_checks"))
    hit_tokens = _int(stale.get("total_lmcache_hit_tokens"))
    retrieve_events = _int(stale.get("retrieve_events"))
    store_events = _int(stale.get("store_events"))
    ok_count = _int(phase.get("ok"))
    failed = _int(phase.get("failed"))
    skip_save = capability_checks.get("stale_requests_used_skip_save") is True
    status: Status = (
        "pass"
        if hit_tokens >= min_stale_hit_tokens
        and retrieve_events > 0
        and store_events == 0
        and ok_count > 0
        and failed == 0
        and skip_save
        else "fail"
    )
    return ModalLmcacheEvidenceCheck(
        "stale-cache-reuse-reproduced",
        status,
        (
            f"hit_tokens={hit_tokens}, retrieve_events={retrieve_events}, "
            f"store_events={store_events}, ok={ok_count}, failed={failed}, "
            f"skip_save={skip_save}"
        ),
        "Hook-disabled control traffic must reproduce stale LMCache reuse with skip_save=true.",
    )


def _check_fresh_after_stale(summary: dict[str, Any]) -> ModalLmcacheEvidenceCheck:
    fresh = _phase_log(summary, "fresh_after_stale")
    phase = _phase_summary(summary, "fresh_after_stale")
    hit_tokens = _int(fresh.get("total_lmcache_hit_tokens"))
    retrieve_events = _int(fresh.get("retrieve_events"))
    failed = _int(phase.get("failed"))
    status: Status = "pass" if hit_tokens > 0 and retrieve_events > 0 and failed == 0 else "fail"
    return ModalLmcacheEvidenceCheck(
        "fresh-survives-stale-traffic",
        status,
        f"hit_tokens={hit_tokens}, retrieve_events={retrieve_events}, failed={failed}",
        "Fresh-after-stale must still hit the capability-tagged fresh cache path.",
    )


def _check_storage_artifacts(summary: dict[str, Any]) -> ModalLmcacheEvidenceCheck:
    storage_backend = _storage_backend(summary)
    artifacts = _storage_artifacts(summary)
    capability_tags = _dict(artifacts.get("capability_tags"))
    fresh_capability = _dict(summary.get("capability_checks")).get("fresh_capability")
    stale_capability = _dict(summary.get("capability_checks")).get("stale_capability")
    data_units = _int(
        artifacts.get("data_files")
        if storage_backend == "disk"
        else artifacts.get("key_count")
    )
    metadata_units = _int(
        artifacts.get("metadata_files")
        if storage_backend == "disk"
        else artifacts.get("key_count")
    )
    tags = {str(key): _int(value) for key, value in capability_tags.items()}
    ok = (
        data_units > 0
        and metadata_units > 0
        and isinstance(fresh_capability, str)
        and tags.get(fresh_capability, 0) > 0
        and (not isinstance(stale_capability, str) or tags.get(stale_capability, 0) == 0)
        and len(tags) == 1
    )
    status: Status = "pass" if ok else "fail"
    return ModalLmcacheEvidenceCheck(
        "storage-artifacts-fresh-only",
        status,
        (
            f"storage_backend={storage_backend}, data_units={data_units}, "
            f"metadata_units={metadata_units}, capability_tags={tags}"
        ),
        "The LMCache storage backend should contain only the fresh Locality capability tag.",
    )


def _check_storage_artifacts_untagged(summary: dict[str, Any]) -> ModalLmcacheEvidenceCheck:
    storage_backend = _storage_backend(summary)
    artifacts = _storage_artifacts(summary)
    capability_tags = _dict(artifacts.get("capability_tags"))
    data_units = _int(
        artifacts.get("data_files")
        if storage_backend == "disk"
        else artifacts.get("key_count")
    )
    metadata_units = _int(
        artifacts.get("metadata_files")
        if storage_backend == "disk"
        else artifacts.get("key_count")
    )
    tags = {str(key): _int(value) for key, value in capability_tags.items()}
    status: Status = "pass" if data_units > 0 and metadata_units > 0 and not tags else "fail"
    return ModalLmcacheEvidenceCheck(
        "storage-artifacts-untagged",
        status,
        (
            f"storage_backend={storage_backend}, data_units={data_units}, "
            f"metadata_units={metadata_units}, capability_tags={tags}"
        ),
        "Hook-disabled control storage should persist untagged LMCache keys.",
    )


def _check_restart_boundary(
    summary: dict[str, Any],
    server_events: list[dict[str, Any]],
    vllm_text: str,
    require_restart: bool,
) -> ModalLmcacheEvidenceCheck:
    if not require_restart:
        return ModalLmcacheEvidenceCheck(
            "restart-boundary",
            "pass",
            "restart evidence was not required for this check",
            "Use --require-restart when validating persistence/reload claims.",
        )
    restart_after_warm = summary.get("restart_after_warm") is True
    restart_count = _int(summary.get("server_restart_count"))
    storage_backend = _storage_backend(summary)
    has_flush = any(
        event.get("event_type")
        in {"lmcache_disk_flush_observed", "lmcache_storage_flush_observed"}
        and event.get("observed") is True
        and (_int(event.get("metadata_files")) > 0 or _int(event.get("key_count")) > 0)
        for event in server_events
    )
    has_stop = any(
        event.get("event_type") == "vllm_stop" and event.get("boundary") == "after_warm"
        for event in server_events
    )
    has_start = any(
        event.get("event_type") == "vllm_start" and event.get("boundary") == "after_restart"
        for event in server_events
    )
    disk_reload_match = re.search(r"Loaded \d+ local disk cache metadata sidecars", vllm_text)
    remote_reload_match = (
        "Connected to remote storage" in vllm_text or "Creating RESP connector" in vllm_text
    )
    reload_evidence = disk_reload_match if storage_backend == "disk" else remote_reload_match
    ok = (
        restart_after_warm
        and restart_count >= 1
        and has_flush
        and has_stop
        and has_start
        and reload_evidence
    )
    status: Status = "pass" if ok else "fail"
    return ModalLmcacheEvidenceCheck(
        "restart-boundary",
        status,
        (
            f"restart_after_warm={restart_after_warm}, restart_count={restart_count}, "
            f"flush={has_flush}, stop={has_stop}, start={has_start}, "
            f"storage_backend={storage_backend}, reload_log={bool(reload_evidence)}"
        ),
        "Run the Modal probe with --restart-after-warm and include vLLM restart logs.",
    )


def _extract_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": summary.get("model"),
        "gpu": summary.get("gpu"),
        "concurrency": summary.get("concurrency"),
        "fresh_requests": summary.get("fresh_requests"),
        "stale_requests": summary.get("stale_requests"),
        "static_context_repetitions": summary.get("static_context_repetitions"),
        "max_model_len": summary.get("max_model_len"),
        "storage_backend": _storage_backend(summary),
        "restart_after_warm": summary.get("restart_after_warm"),
        "server_restart_count": summary.get("server_restart_count"),
        "request_configs_hook_enabled": summary.get("request_configs_hook_enabled"),
        "lmcache_base_commit": summary.get("lmcache_base_commit"),
        "lmcache_patch_source_commit": summary.get("lmcache_patch_source_commit"),
        "fresh_hit_tokens": _phase_log(summary, "fresh_burst").get("total_lmcache_hit_tokens"),
        "stale_hit_tokens": _phase_log(summary, "stale_burst_skip_save").get("total_lmcache_hit_tokens"),
        "fresh_after_stale_hit_tokens": _phase_log(summary, "fresh_after_stale").get(
            "total_lmcache_hit_tokens"
        ),
        "storage_artifacts": _storage_artifacts(summary),
    }


def _phase_log(summary: dict[str, Any], phase: str) -> dict[str, Any]:
    return _dict(_dict(summary.get("lmcache_log_summary")).get(phase))


def _phase_summary(summary: dict[str, Any], phase: str) -> dict[str, Any]:
    return _dict(_dict(summary.get("phase_summaries")).get(phase))


def _storage_backend(summary: dict[str, Any]) -> str:
    storage_backend = summary.get("storage_backend")
    return str(storage_backend) if isinstance(storage_backend, str) else "disk"


def _storage_artifacts(summary: dict[str, Any]) -> dict[str, Any]:
    storage_artifacts = _dict(summary.get("lmcache_storage_artifacts"))
    if storage_artifacts:
        return storage_artifacts
    redis_artifacts = _dict(summary.get("lmcache_redis_artifacts"))
    if redis_artifacts:
        return redis_artifacts
    return _dict(summary.get("lmcache_disk_artifacts"))


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _int(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(float(value))
        except ValueError:
            return 0
    return 0


def _rollup_status(checks: list[ModalLmcacheEvidenceCheck]) -> Status:
    if any(check.status == "fail" for check in checks):
        return "fail"
    if any(check.status == "warn" for check in checks):
        return "warn"
    return "pass"


def _format_metric(value: Any) -> str:
    if value is None:
        return "<missing>"
    return str(value)


def _escape_markdown_table(value: str) -> str:
    return value.replace("|", r"\|").replace("\n", " ")
