from __future__ import annotations

import hashlib
import json
import stat
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from locality.live_connect_check import (
    LIVE_CONNECT_CHECK_SCHEMA,
    LIVE_CONNECTOR_POLL_CHECK_SCHEMA,
    LiveConnectCheck,
    _raw_text_and_secret_findings,
    _rollup_status,
    _shareable_path_label,
)
from locality.live_connect_sidecar import (
    LIVE_CONNECTOR_SIDECAR_CHECK_SCHEMA,
    LIVE_CONNECTOR_SIDECAR_SUMMARY_SCHEMA,
    validate_live_connector_sidecar,
)

CONNECTOR_SIDECAR_HARNESS_PLAN_SCHEMA = "locality-connector-sidecar-harness-plan-v1"
CONNECTOR_SIDECAR_HARNESS_PLAN_CHECK_SCHEMA = (
    "locality-connector-sidecar-harness-plan-check-v1"
)
CONNECTOR_SIDECAR_HARNESS_RUN_CHECK_SCHEMA = (
    "locality-connector-sidecar-harness-run-check-v1"
)
CONNECTOR_SIDECAR_HARNESS_RUN_ARCHIVE_MANIFEST_SCHEMA = (
    "locality-connector-sidecar-harness-run-archive-manifest-v1"
)
CONNECTOR_SIDECAR_HARNESS_RUN_ARCHIVE_CHECK_SCHEMA = (
    "locality-connector-sidecar-harness-run-archive-check-v1"
)
MAX_CONNECTOR_SIDECAR_RUN_ARCHIVE_BYTES = 40 * 1024 * 1024
_SIDECAR_HARNESS_PRIVACY_FLAGS = (
    "stored_prompt_text",
    "stored_completion_text",
    "stored_tool_output",
    "stored_kv_tensors",
    "stored_provider_secret",
)
_CONNECTOR_SIDECAR_RUN_ARCHIVE_ALLOWED_MEMBERS = {
    "plan/connector_sidecar_harness_plan.json",
    "plan/connector_sidecar_harness_plan.md",
    "plan/connector_sidecar_harness_plan_check.json",
    "plan/connector_sidecar_harness_plan_check.md",
    "run_check/connector_sidecar_harness_run_check.json",
    "run_check/connector_sidecar_harness_run_check.md",
    "connect_check/live_connect_check.json",
    "connect_check/live_connect_check.md",
    "poll/connector_poll_check.json",
    "poll/connector_poll_check.md",
    "poll/connector_poll_summary.json",
    "poll/connector_poll_summary.md",
    "sidecar/sidecar_check.json",
    "sidecar/sidecar_check.md",
    "sidecar/sidecar_summary.json",
    "sidecar/sidecar_summary.md",
    "sidecar/sidecar_events.jsonl",
    "sidecar/sidecar_events.tsv",
}
Status = Literal["pass", "warn", "fail"]


@dataclass(frozen=True)
class ConnectorSidecarHarnessPlanValidationReport:
    generated_at_utc: str
    status: Status
    plan_path: Path
    checks: tuple[LiveConnectCheck, ...]
    outputs: dict[str, Path]


@dataclass(frozen=True)
class ConnectorSidecarHarnessRunValidationReport:
    generated_at_utc: str
    status: Status
    plan_path: Path
    workspace_dir: Path
    checks: tuple[LiveConnectCheck, ...]
    outputs: dict[str, Path]


@dataclass(frozen=True)
class ConnectorSidecarHarnessRunArchiveResult:
    plan_path: Path
    workspace_dir: Path
    archive_path: Path
    run_validation: ConnectorSidecarHarnessRunValidationReport
    artifact_count: int


@dataclass(frozen=True)
class ConnectorSidecarHarnessRunArchiveValidationReport:
    generated_at_utc: str
    status: Status
    archive_path: Path
    checks: tuple[LiveConnectCheck, ...]
    outputs: dict[str, Path]


def build_connector_sidecar_harness_plan(
    *,
    target_url: str,
    model: str,
    provider_label: str,
    accelerator_label: str | None,
    deployment_label: str | None,
    plan_dir: Path,
    out_root: Path,
    calls: int,
    max_tokens: int,
    static_context_repetitions: int,
    min_requests: int,
    lease_ms: int,
    min_prefix_tokens: int,
    poll_samples: int,
    sidecar_iterations: int,
    connect_port: int,
) -> dict[str, Any]:
    """Build a dry-run connector-sidecar harness plan for an existing endpoint."""

    if "@" in target_url:
        raise ValueError("target_url must not include embedded credentials")
    connect_dir = out_root / "connect"
    packet_dir = out_root / "packet_probe"
    connect_check_dir = out_root / "connect_check"
    poll_dir = out_root / "poll"
    sidecar_dir = out_root / "sidecar"
    run_archive_path = out_root / "connector_sidecar_harness_run.zip"
    command_steps = [
        {
            "name": "start_locality_connect",
            "command": _command(
                [
                    "locality",
                    "connect",
                    "--target",
                    target_url,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(connect_port),
                    "--out",
                    _path_label(connect_dir),
                    "--provider-label",
                    provider_label,
                    "--analysis-window-sec",
                    "0",
                    "--min-requests",
                    str(min_requests),
                    "--lease-ms",
                    str(lease_ms),
                    "--min-prefix-tokens",
                    str(min_prefix_tokens),
                    *(
                        ["--accelerator-label", accelerator_label]
                        if accelerator_label
                        else []
                    ),
                    *(
                        ["--deployment-label", deployment_label]
                        if deployment_label
                        else []
                    ),
                ]
            ),
            "runs_until_stopped": True,
        },
        {
            "name": "run_sanitized_probe",
            "command": _command(
                [
                    "locality-packet-probe",
                    "--engine",
                    "openai-compatible",
                    "--base-url",
                    f"http://127.0.0.1:{connect_port}/v1",
                    "--model",
                    model,
                    "--scenario",
                    "coding-agent",
                    "--calls",
                    str(calls),
                    "--max-tokens",
                    str(max_tokens),
                    "--repeat-prefix-heavy",
                    "--static-context-repetitions",
                    str(static_context_repetitions),
                    "--out-dir",
                    _path_label(packet_dir),
                ]
            ),
            "runs_until_stopped": False,
        },
        {
            "name": "connect_check",
            "command": _command(
                [
                    "locality",
                    "connect-check",
                    "--run",
                    _path_label(connect_dir),
                    "--out",
                    _path_label(connect_check_dir),
                ]
            ),
            "runs_until_stopped": False,
        },
        {
            "name": "connect_poll",
            "command": _command(
                [
                    "locality",
                    "connect-poll",
                    "--connector",
                    f"http://127.0.0.1:{connect_port}",
                    "--out",
                    _path_label(poll_dir),
                    "--watch",
                    "--interval-sec",
                    "1",
                    "--max-samples",
                    str(poll_samples),
                ]
            ),
            "runs_until_stopped": False,
        },
        {
            "name": "connect_poll_check",
            "command": _command(
                [
                    "locality",
                    "connect-poll-check",
                    "--poll-dir",
                    _path_label(poll_dir),
                    "--strict",
                ]
            ),
            "runs_until_stopped": False,
        },
        {
            "name": "connect_sidecar",
            "command": _command(
                [
                    "locality",
                    "connect-sidecar",
                    "--poll-dir",
                    _path_label(poll_dir),
                    "--out",
                    _path_label(sidecar_dir),
                    "--dry-run",
                    "--watch",
                    "--interval-sec",
                    "1",
                    "--max-samples",
                    str(sidecar_iterations),
                ]
            ),
            "runs_until_stopped": False,
        },
        {
            "name": "connect_sidecar_check",
            "command": _command(
                [
                    "locality",
                    "connect-sidecar-check",
                    "--sidecar-dir",
                    _path_label(sidecar_dir),
                    "--strict",
                ]
            ),
            "runs_until_stopped": False,
        },
        {
            "name": "connect_sidecar_run_check",
            "command": _command(
                [
                    "locality",
                    "connect-sidecar-run-check",
                    "--plan",
                    _path_label(plan_dir),
                    "--strict",
                ]
            ),
            "runs_until_stopped": False,
        },
        {
            "name": "connect_sidecar_run_archive",
            "command": _command(
                [
                    "locality",
                    "connect-sidecar-run-archive",
                    "--plan",
                    _path_label(plan_dir),
                    "--out",
                    _path_label(run_archive_path),
                    "--strict",
                ]
            ),
            "runs_until_stopped": False,
        },
        {
            "name": "connect_sidecar_run_archive_check",
            "command": _command(
                [
                    "locality",
                    "connect-sidecar-run-archive-check",
                    "--archive",
                    _path_label(run_archive_path),
                    "--strict",
                ]
            ),
            "runs_until_stopped": False,
        },
    ]
    return {
        "schema": CONNECTOR_SIDECAR_HARNESS_PLAN_SCHEMA,
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "mode": "connector-sidecar-harness-plan",
        "dry_run_only": True,
        "runtime_mutation_allowed": False,
        "provider_mutation_allowed": False,
        "sidecar_execute_mode": "dry-run",
        "provider_context": {
            key: value
            for key, value in {
                "provider_label": provider_label,
                "accelerator_label": accelerator_label,
                "deployment_label": deployment_label,
            }.items()
            if value
        },
        "target": {
            "base_url": _redact_url(target_url),
            "connect_url": f"http://127.0.0.1:{connect_port}",
            "model": model,
        },
        "workload": {
            "calls": calls,
            "max_tokens": max_tokens,
            "static_context_repetitions": static_context_repetitions,
            "source": "sanitized Locality packet probe through Locality Connect",
        },
        "polling": {
            "poll_samples": poll_samples,
            "sidecar_iterations": sidecar_iterations,
            "dedupe_key": "decision_fingerprint",
        },
        "artifacts": {
            "out_root": _path_label(out_root),
            "connect_dir": _path_label(connect_dir),
            "packet_probe_dir": _path_label(packet_dir),
            "connect_check_dir": _path_label(connect_check_dir),
            "poll_dir": _path_label(poll_dir),
            "sidecar_dir": _path_label(sidecar_dir),
            "run_archive": _path_label(run_archive_path),
        },
        "command_steps": command_steps,
        "privacy": {
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
            "stored_kv_tensors": False,
            "stored_provider_secret": False,
        },
        "control_boundary": (
            "This plan targets an existing OpenAI-compatible sandbox endpoint, "
            "starts Locality Connect as an advisory proxy, records sanitized "
            "probe traffic, validates poll artifacts, and runs the connector "
            "sidecar in dry-run mode. It does not mutate provider/runtime state, "
            "KV cache state, production routing, GPU allocation, or external "
            "deployment policy."
        ),
        "evidence_boundary": (
            "The plan is an operator runbook and not an executed claim. Trust only "
            "the artifacts produced after connect-check, connect-poll-check, "
            "connect-sidecar-check, connect-sidecar-run-check, and "
            "connect-sidecar-run-archive-check pass."
        ),
    }


def render_connector_sidecar_harness_plan_markdown(plan: dict[str, Any]) -> str:
    provider = _dict_value(plan.get("provider_context"))
    target = _dict_value(plan.get("target"))
    workload = _dict_value(plan.get("workload"))
    lines = [
        "# Connector Sidecar Harness Plan",
        "",
        f"Mode: `{plan['mode']}`",
        f"Dry-run only: `{plan['dry_run_only']}`",
        f"Runtime mutation allowed: `{plan['runtime_mutation_allowed']}`",
        f"Provider mutation allowed: `{plan['provider_mutation_allowed']}`",
        "",
        "## Provider",
        "",
        f"Provider: `{_format_text(provider.get('provider_label'))}`",
        f"Accelerator: `{_format_text(provider.get('accelerator_label'))}`",
        f"Deployment: `{_format_text(provider.get('deployment_label'))}`",
        "",
        "## Target",
        "",
        f"Base URL: `{_format_text(target.get('base_url'))}`",
        f"Connect URL: `{_format_text(target.get('connect_url'))}`",
        f"Model: `{_format_text(target.get('model'))}`",
        "",
        "## Workload",
        "",
        f"Calls: `{_format_text(workload.get('calls'))}`",
        f"Max tokens: `{_format_text(workload.get('max_tokens'))}`",
        (
            "Static context repetitions: `"
            + _format_text(workload.get("static_context_repetitions"))
            + "`"
        ),
        "",
        "## Commands",
        "",
    ]
    for step in _list_value(plan.get("command_steps")):
        if isinstance(step, dict):
            lines.append(f"- `{_format_text(step.get('name'))}`: `{_format_text(step.get('command'))}`")
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            str(plan["control_boundary"]),
            "",
            str(plan["evidence_boundary"]),
            "",
        ]
    )
    return "\n".join(lines)


def write_connector_sidecar_harness_plan(
    *,
    out_dir: Path,
    plan: dict[str, Any],
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "connector_sidecar_harness_plan.json"
    markdown_path = out_dir / "connector_sidecar_harness_plan.md"
    json_path.write_text(
        json.dumps(plan, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(
        render_connector_sidecar_harness_plan_markdown(plan),
        encoding="utf-8",
    )
    return {"json": json_path, "markdown": markdown_path}


def validate_connector_sidecar_harness_plan(
    *,
    plan_path: Path,
    out_dir: Path | None = None,
) -> ConnectorSidecarHarnessPlanValidationReport:
    """Validate a connector-sidecar harness plan before an operator runs it."""

    output_dir = out_dir or (
        plan_path if plan_path.is_dir() else plan_path.parent
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    effective_plan_path = (
        plan_path / "connector_sidecar_harness_plan.json"
        if plan_path.is_dir()
        else plan_path
    )
    plan, load_error = _load_json(effective_plan_path)
    checks = (
        _check_plan_present(effective_plan_path, load_error),
        _check_plan_schema_and_boundary(plan),
        _check_plan_command_steps(plan),
        _check_plan_privacy(plan),
    )
    report = ConnectorSidecarHarnessPlanValidationReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=_rollup_status(checks),
        plan_path=effective_plan_path,
        checks=checks,
        outputs={
            "json": output_dir / "connector_sidecar_harness_plan_check.json",
            "markdown": output_dir / "connector_sidecar_harness_plan_check.md",
        },
    )
    _write_plan_validation_report(report)
    return report


def validate_connector_sidecar_harness_run(
    *,
    plan_path: Path,
    workspace_dir: Path = Path("."),
    out_dir: Path | None = None,
) -> ConnectorSidecarHarnessRunValidationReport:
    """Validate artifacts produced by running a connector-sidecar harness plan."""

    effective_plan_path = (
        plan_path / "connector_sidecar_harness_plan.json"
        if plan_path.is_dir()
        else plan_path
    )
    output_dir = out_dir or (
        effective_plan_path.parent / "connector_sidecar_harness_run_check"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    plan_report = validate_connector_sidecar_harness_plan(
        plan_path=effective_plan_path,
        out_dir=output_dir / "plan_check",
    )
    plan, load_error = _load_json(effective_plan_path)
    resolved_workspace = workspace_dir.resolve()
    checks = [
        LiveConnectCheck(
            "connector_sidecar_run_plan_check",
            plan_report.status,
            f"plan_check={plan_report.status}",
            "Fix the plan before trusting run artifacts.",
        ),
        _check_run_plan_loaded(effective_plan_path, load_error),
        _check_run_artifact_labels(plan, resolved_workspace),
        _check_run_required_artifacts(plan, resolved_workspace),
        _check_run_validation_statuses(plan, resolved_workspace),
        _check_run_sidecar_summary(plan, resolved_workspace),
        _check_run_sidecar_replay(plan, resolved_workspace, output_dir),
        _check_run_privacy(plan, resolved_workspace),
    ]
    report = ConnectorSidecarHarnessRunValidationReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=_rollup_status(tuple(checks)),
        plan_path=effective_plan_path,
        workspace_dir=resolved_workspace,
        checks=tuple(checks),
        outputs={
            "json": output_dir / "connector_sidecar_harness_run_check.json",
            "markdown": output_dir / "connector_sidecar_harness_run_check.md",
        },
    )
    _write_run_validation_report(report)
    return report


def create_connector_sidecar_harness_run_archive(
    *,
    plan_path: Path,
    workspace_dir: Path,
    archive_path: Path,
    strict: bool = True,
) -> ConnectorSidecarHarnessRunArchiveResult:
    """Create a shareable archive for a checked connector-sidecar harness run."""

    run_validation = validate_connector_sidecar_harness_run(
        plan_path=plan_path,
        workspace_dir=workspace_dir,
    )
    if run_validation.status == "fail" or (strict and run_validation.status == "warn"):
        rejected = ", ".join(
            check.name
            for check in run_validation.checks
            if check.status == "fail" or (strict and check.status == "warn")
        )
        raise ValueError(f"connector sidecar run failed validation: {rejected}")
    plan, load_error = _load_json(run_validation.plan_path)
    if load_error is not None:
        raise ValueError(load_error)
    members = _collect_run_archive_members(
        plan=plan,
        plan_path=run_validation.plan_path,
        run_validation=run_validation,
        workspace_dir=workspace_dir.resolve(),
    )
    _raise_for_unsafe_run_archive_members(members)
    manifest = _run_archive_manifest(
        plan=plan,
        run_validation=run_validation,
        members=members,
    )
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        archive_path,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as archive:
        _write_archive_bytes(
            archive,
            "manifest.json",
            json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"),
        )
        for archive_name, source_path in members.items():
            _write_archive_bytes(archive, archive_name, source_path.read_bytes())
    return ConnectorSidecarHarnessRunArchiveResult(
        plan_path=run_validation.plan_path,
        workspace_dir=workspace_dir.resolve(),
        archive_path=archive_path,
        run_validation=run_validation,
        artifact_count=len(members),
    )


def validate_connector_sidecar_harness_run_archive(
    *,
    archive_path: Path,
    out_dir: Path | None = None,
    max_uncompressed_bytes: int = MAX_CONNECTOR_SIDECAR_RUN_ARCHIVE_BYTES,
) -> ConnectorSidecarHarnessRunArchiveValidationReport:
    """Validate a zipped connector-sidecar harness run packet."""

    output_dir = out_dir or archive_path.parent / f"{archive_path.stem}_sidecar_run_archive_check"
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_members: dict[str, bytes] = {}
    archive_error: str | None = None
    if not archive_path.exists() or not archive_path.is_file():
        archive_error = "archive is missing"
    elif not zipfile.is_zipfile(archive_path):
        archive_error = "archive is not a zip file"
    else:
        try:
            archive_members = _read_archive_members(
                archive_path=archive_path,
                max_uncompressed_bytes=max_uncompressed_bytes,
            )
        except (OSError, zipfile.BadZipFile, ValueError) as exc:
            archive_error = str(exc)
    manifest = _archive_manifest_payload(archive_members)
    checks = (
        _check_run_archive_present(archive_path, archive_error, archive_members),
        _check_run_archive_manifest(manifest),
        _check_run_archive_context(manifest, archive_members),
        _check_run_archive_members(manifest, archive_members),
        _check_run_archive_hashes(manifest, archive_members),
        _check_run_archive_payloads(archive_members),
        _check_run_archive_sidecar_replay(archive_members, output_dir=output_dir),
        _check_run_archive_replay(archive_members, output_dir=output_dir),
    )
    report = ConnectorSidecarHarnessRunArchiveValidationReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=_rollup_status(checks),
        archive_path=archive_path,
        checks=checks,
        outputs={
            "json": output_dir / "connector_sidecar_harness_run_archive_check.json",
            "markdown": output_dir / "connector_sidecar_harness_run_archive_check.md",
        },
    )
    _write_run_archive_validation_report(report)
    return report


def connector_sidecar_harness_plan_validation_report_to_dict(
    report: ConnectorSidecarHarnessPlanValidationReport,
) -> dict[str, Any]:
    return {
        "schema": CONNECTOR_SIDECAR_HARNESS_PLAN_CHECK_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "plan_path": _shareable_path_label(
            report.plan_path,
            placeholder="<redacted-connector-sidecar-plan>",
        ),
        "checks": [
            {
                "name": check.name,
                "status": check.status,
                "evidence": check.evidence,
                "remediation": check.remediation,
            }
            for check in report.checks
        ],
        "outputs": {
            key: _shareable_path_label(path, placeholder=f"<redacted-{key}-output>")
            for key, path in report.outputs.items()
        },
    }


def connector_sidecar_harness_run_validation_report_to_dict(
    report: ConnectorSidecarHarnessRunValidationReport,
) -> dict[str, Any]:
    return {
        "schema": CONNECTOR_SIDECAR_HARNESS_RUN_CHECK_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "plan_path": _shareable_path_label(
            report.plan_path,
            placeholder="<redacted-connector-sidecar-plan>",
        ),
        "workspace_dir": _shareable_path_label(
            report.workspace_dir,
            placeholder="<redacted-workspace>",
        ),
        "checks": [
            {
                "name": check.name,
                "status": check.status,
                "evidence": check.evidence,
                "remediation": check.remediation,
            }
            for check in report.checks
        ],
        "outputs": {
            key: _shareable_path_label(path, placeholder=f"<redacted-{key}-output>")
            for key, path in report.outputs.items()
        },
    }


def connector_sidecar_harness_run_archive_validation_report_to_dict(
    report: ConnectorSidecarHarnessRunArchiveValidationReport,
) -> dict[str, Any]:
    return {
        "schema": CONNECTOR_SIDECAR_HARNESS_RUN_ARCHIVE_CHECK_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "archive_path": _shareable_path_label(
            report.archive_path,
            placeholder="<redacted-connector-sidecar-run-archive>",
        ),
        "checks": [
            {
                "name": check.name,
                "status": check.status,
                "evidence": check.evidence,
                "remediation": check.remediation,
            }
            for check in report.checks
        ],
        "outputs": {
            key: _shareable_path_label(path, placeholder=f"<redacted-{key}-output>")
            for key, path in report.outputs.items()
        },
    }


def render_connector_sidecar_harness_plan_validation_markdown(
    report: ConnectorSidecarHarnessPlanValidationReport,
) -> str:
    lines = [
        "# Connector Sidecar Harness Plan Check",
        "",
        f"Status: `{report.status}`",
        "Plan: `"
        + _shareable_path_label(
            report.plan_path,
            placeholder="<redacted-connector-sidecar-plan>",
        )
        + "`",
        "",
        "| Check | Status | Evidence | Remediation |",
        "|---|---:|---|---|",
    ]
    for check in report.checks:
        lines.append(
            "| {name} | {status} | {evidence} | {remediation} |".format(
                name=check.name,
                status=check.status,
                evidence=_escape_table(check.evidence),
                remediation=_escape_table(check.remediation),
            )
        )
    return "\n".join(lines) + "\n"


def render_connector_sidecar_harness_run_validation_markdown(
    report: ConnectorSidecarHarnessRunValidationReport,
) -> str:
    lines = [
        "# Connector Sidecar Harness Run Check",
        "",
        f"Status: `{report.status}`",
        "Plan: `"
        + _shareable_path_label(
            report.plan_path,
            placeholder="<redacted-connector-sidecar-plan>",
        )
        + "`",
        "",
        "| Check | Status | Evidence | Remediation |",
        "|---|---:|---|---|",
    ]
    for check in report.checks:
        lines.append(
            "| {name} | {status} | {evidence} | {remediation} |".format(
                name=check.name,
                status=check.status,
                evidence=_escape_table(check.evidence),
                remediation=_escape_table(check.remediation),
            )
        )
    return "\n".join(lines) + "\n"


def render_connector_sidecar_harness_run_archive_validation_markdown(
    report: ConnectorSidecarHarnessRunArchiveValidationReport,
) -> str:
    lines = [
        "# Connector Sidecar Harness Run Archive Check",
        "",
        f"Status: `{report.status}`",
        "Archive: `"
        + _shareable_path_label(
            report.archive_path,
            placeholder="<redacted-connector-sidecar-run-archive>",
        )
        + "`",
        "",
        "| Check | Status | Evidence | Remediation |",
        "|---|---:|---|---|",
    ]
    for check in report.checks:
        lines.append(
            "| {name} | {status} | {evidence} | {remediation} |".format(
                name=check.name,
                status=check.status,
                evidence=_escape_table(check.evidence),
                remediation=_escape_table(check.remediation),
            )
        )
    return "\n".join(lines) + "\n"


def _write_plan_validation_report(
    report: ConnectorSidecarHarnessPlanValidationReport,
) -> None:
    report.outputs["json"].parent.mkdir(parents=True, exist_ok=True)
    report.outputs["markdown"].parent.mkdir(parents=True, exist_ok=True)
    report.outputs["json"].write_text(
        json.dumps(
            connector_sidecar_harness_plan_validation_report_to_dict(report),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_connector_sidecar_harness_plan_validation_markdown(report),
        encoding="utf-8",
    )


def _write_run_validation_report(
    report: ConnectorSidecarHarnessRunValidationReport,
) -> None:
    report.outputs["json"].parent.mkdir(parents=True, exist_ok=True)
    report.outputs["markdown"].parent.mkdir(parents=True, exist_ok=True)
    report.outputs["json"].write_text(
        json.dumps(
            connector_sidecar_harness_run_validation_report_to_dict(report),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_connector_sidecar_harness_run_validation_markdown(report),
        encoding="utf-8",
    )


def _write_run_archive_validation_report(
    report: ConnectorSidecarHarnessRunArchiveValidationReport,
) -> None:
    report.outputs["json"].parent.mkdir(parents=True, exist_ok=True)
    report.outputs["markdown"].parent.mkdir(parents=True, exist_ok=True)
    report.outputs["json"].write_text(
        json.dumps(
            connector_sidecar_harness_run_archive_validation_report_to_dict(report),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_connector_sidecar_harness_run_archive_validation_markdown(report),
        encoding="utf-8",
    )


def _check_run_plan_loaded(path: Path, load_error: str | None) -> LiveConnectCheck:
    if load_error is not None:
        return LiveConnectCheck(
            "connector_sidecar_run_plan_loaded",
            "fail",
            load_error,
            "Provide a readable connector_sidecar_harness_plan.json.",
        )
    return LiveConnectCheck(
        "connector_sidecar_run_plan_loaded",
        "pass",
        _shareable_path_label(
            path,
            placeholder="<redacted-connector-sidecar-plan>",
        ),
        "Run plan is readable.",
    )


def _collect_run_archive_members(
    *,
    plan: dict[str, Any],
    plan_path: Path,
    run_validation: ConnectorSidecarHarnessRunValidationReport,
    workspace_dir: Path,
) -> dict[str, Path]:
    plan_dir = plan_path.parent
    paths = _run_artifact_paths(plan, workspace_dir)
    candidates = {
        "plan/connector_sidecar_harness_plan.json": plan_path,
        "plan/connector_sidecar_harness_plan.md": plan_dir
        / "connector_sidecar_harness_plan.md",
        "plan/connector_sidecar_harness_plan_check.json": plan_dir
        / "connector_sidecar_harness_plan_check.json",
        "plan/connector_sidecar_harness_plan_check.md": plan_dir
        / "connector_sidecar_harness_plan_check.md",
        "run_check/connector_sidecar_harness_run_check.json": run_validation.outputs[
            "json"
        ],
        "run_check/connector_sidecar_harness_run_check.md": run_validation.outputs[
            "markdown"
        ],
        "connect_check/live_connect_check.json": paths["connect_check_json"],
        "connect_check/live_connect_check.md": paths["connect_check_json"].with_suffix(
            ".md"
        ),
        "poll/connector_poll_check.json": paths["poll_check_json"],
        "poll/connector_poll_check.md": paths["poll_check_json"].with_suffix(".md"),
        "poll/connector_poll_summary.json": paths["poll_summary_json"],
        "poll/connector_poll_summary.md": paths["poll_summary_json"].with_suffix(".md"),
        "sidecar/sidecar_check.json": paths["sidecar_check_json"],
        "sidecar/sidecar_check.md": paths["sidecar_check_json"].with_suffix(".md"),
        "sidecar/sidecar_summary.json": paths["sidecar_summary_json"],
        "sidecar/sidecar_summary.md": paths["sidecar_summary_json"].with_suffix(".md"),
        "sidecar/sidecar_events.jsonl": paths["sidecar_summary_json"].parent
        / "sidecar_events.jsonl",
        "sidecar/sidecar_events.tsv": paths["sidecar_summary_json"].parent
        / "sidecar_events.tsv",
    }
    return {
        archive_name: path
        for archive_name, path in candidates.items()
        if path.exists() and path.is_file()
    }


def _raise_for_unsafe_run_archive_members(members: dict[str, Path]) -> None:
    findings: list[str] = []
    for archive_name, path in members.items():
        if archive_name.endswith(".json"):
            payload, error = _load_json(path)
            if error is None:
                findings.extend(_raw_text_and_secret_findings(payload, path=archive_name))
        elif archive_name.endswith((".md", ".tsv", ".jsonl")):
            findings.extend(_text_file_findings(path, archive_name=archive_name))
    if findings:
        raise ValueError(
            "connector sidecar run archive contains unsafe strings: "
            + "; ".join(findings[:5])
        )


def _run_archive_manifest(
    *,
    plan: dict[str, Any],
    run_validation: ConnectorSidecarHarnessRunValidationReport,
    members: dict[str, Path],
) -> dict[str, Any]:
    provider = _dict_value(plan.get("provider_context"))
    target = _dict_value(plan.get("target"))
    workload = _dict_value(plan.get("workload"))
    polling = _dict_value(plan.get("polling"))
    return {
        "schema": CONNECTOR_SIDECAR_HARNESS_RUN_ARCHIVE_MANIFEST_SCHEMA,
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "run_check_status": run_validation.status,
        "dry_run_only": True,
        "runtime_mutation_allowed": False,
        "provider_mutation_allowed": False,
        "provider_context": provider,
        "target": {
            "base_url": target.get("base_url"),
            "model": target.get("model"),
        },
        "workload": {
            "calls": workload.get("calls"),
            "max_tokens": workload.get("max_tokens"),
            "static_context_repetitions": workload.get("static_context_repetitions"),
        },
        "polling": {
            "poll_samples": polling.get("poll_samples"),
            "sidecar_iterations": polling.get("sidecar_iterations"),
            "dedupe_key": polling.get("dedupe_key"),
        },
        "artifacts": {
            archive_name: {
                "sha256": _sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for archive_name, path in sorted(members.items())
        },
        "privacy": {
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
            "stored_kv_tensors": False,
            "stored_provider_secret": False,
        },
        "control_boundary": (
            "This archive contains a checked connector-sidecar harness run. It "
            "records Locality evidence automation only and does not authorize "
            "provider/runtime mutation or production policy promotion."
        ),
    }


def _check_run_archive_present(
    archive_path: Path,
    archive_error: str | None,
    archive_members: dict[str, bytes],
) -> LiveConnectCheck:
    if archive_error is not None:
        return LiveConnectCheck(
            "connector_sidecar_run_archive_present",
            "fail",
            archive_error,
            "Provide the zip produced by `locality connect-sidecar-run-archive`.",
        )
    return LiveConnectCheck(
        "connector_sidecar_run_archive_present",
        "pass",
        f"{len(archive_members)} files in "
        + _shareable_path_label(
            archive_path,
            placeholder="<redacted-connector-sidecar-run-archive>",
        ),
        "Archive is readable.",
    )


def _check_run_archive_manifest(manifest: dict[str, Any] | None) -> LiveConnectCheck:
    if manifest is None:
        return LiveConnectCheck(
            "connector_sidecar_run_archive_manifest",
            "fail",
            "missing or unreadable manifest.json",
            "Regenerate the archive with the current Locality version.",
        )
    failures = []
    if manifest.get("schema") != CONNECTOR_SIDECAR_HARNESS_RUN_ARCHIVE_MANIFEST_SCHEMA:
        failures.append(f"schema={manifest.get('schema')!r}")
    if manifest.get("dry_run_only") is not True:
        failures.append(f"dry_run_only={manifest.get('dry_run_only')!r}")
    if manifest.get("runtime_mutation_allowed") is not False:
        failures.append(
            f"runtime_mutation_allowed={manifest.get('runtime_mutation_allowed')!r}"
        )
    if manifest.get("provider_mutation_allowed") is not False:
        failures.append(
            f"provider_mutation_allowed={manifest.get('provider_mutation_allowed')!r}"
        )
    privacy_failure = _privacy_flags_failure(_dict_value(manifest.get("privacy")))
    if privacy_failure is not None:
        failures.append(f"privacy.{privacy_failure}")
    workload = _dict_value(manifest.get("workload"))
    for key in ("calls", "max_tokens", "static_context_repetitions"):
        if not _is_non_bool_int(workload.get(key)):
            failures.append(f"workload.{key}={workload.get(key)!r}")
    polling = _dict_value(manifest.get("polling"))
    for key in ("poll_samples", "sidecar_iterations"):
        if not _is_non_bool_int(polling.get(key)):
            failures.append(f"polling.{key}={polling.get(key)!r}")
    if polling.get("dedupe_key") != "decision_fingerprint":
        failures.append(f"polling.dedupe_key={polling.get('dedupe_key')!r}")
    if failures:
        return LiveConnectCheck(
            "connector_sidecar_run_archive_manifest",
            "fail",
            ", ".join(failures),
            "Regenerate the archive after a passing dry-run harness run check.",
        )
    if manifest.get("run_check_status") != "pass":
        if manifest.get("run_check_status") == "warn":
            return LiveConnectCheck(
                "connector_sidecar_run_archive_manifest",
                "warn",
                "run_check_status='warn'",
                "Review warnings before trusting this dry-run evidence packet.",
            )
        return LiveConnectCheck(
            "connector_sidecar_run_archive_manifest",
            "fail",
            f"run_check_status={manifest.get('run_check_status')!r}",
            "Regenerate the archive after a passing dry-run harness run check.",
        )
    return LiveConnectCheck(
        "connector_sidecar_run_archive_manifest",
        "pass",
        "manifest schema and non-mutating boundary verified",
        "Archive manifest is valid.",
    )


def _check_run_archive_members(
    manifest: dict[str, Any] | None,
    archive_members: dict[str, bytes],
) -> LiveConnectCheck:
    artifacts = _dict_value(_dict_value(manifest).get("artifacts"))
    required = {
        "plan/connector_sidecar_harness_plan.json",
        "run_check/connector_sidecar_harness_run_check.json",
        "connect_check/live_connect_check.json",
        "poll/connector_poll_check.json",
        "poll/connector_poll_summary.json",
        "sidecar/sidecar_check.json",
        "sidecar/sidecar_summary.json",
        "sidecar/sidecar_summary.md",
        "sidecar/sidecar_events.jsonl",
        "sidecar/sidecar_events.tsv",
    }
    missing = sorted(required - set(archive_members))
    unexpected = sorted(
        set(archive_members)
        - {"manifest.json"}
        - _CONNECTOR_SIDECAR_RUN_ARCHIVE_ALLOWED_MEMBERS
    )
    manifest_missing = sorted(set(archive_members) - {"manifest.json"} - set(artifacts))
    manifest_extra = sorted(set(artifacts) - set(archive_members))
    if missing or unexpected or manifest_missing or manifest_extra:
        evidence = []
        if missing:
            evidence.append("missing: " + ", ".join(missing))
        if unexpected:
            evidence.append("unexpected: " + ", ".join(unexpected[:5]))
        if manifest_missing:
            evidence.append("not in manifest: " + ", ".join(manifest_missing[:5]))
        if manifest_extra:
            evidence.append("manifest extra: " + ", ".join(manifest_extra[:5]))
        return LiveConnectCheck(
            "connector_sidecar_run_archive_members",
            "fail",
            "; ".join(evidence),
            "Regenerate the archive with all required manifest-covered artifacts.",
        )
    return LiveConnectCheck(
        "connector_sidecar_run_archive_members",
        "pass",
        f"{len(archive_members)} archive members covered",
        "Required archive members are present.",
    )


def _check_run_archive_context(
    manifest: dict[str, Any] | None,
    archive_members: dict[str, bytes],
) -> LiveConnectCheck:
    payload = _dict_value(manifest)
    plan = _json_member(archive_members, "plan/connector_sidecar_harness_plan.json")
    if not plan:
        return LiveConnectCheck(
            "connector_sidecar_run_archive_context",
            "fail",
            "sidecar harness plan is missing or unreadable",
            "Regenerate the archive with a valid sidecar harness plan.",
        )
    manifest_context = _dict_value(payload.get("provider_context"))
    plan_context = _dict_value(plan.get("provider_context"))
    manifest_target = _dict_value(payload.get("target"))
    plan_target = _dict_value(plan.get("target"))
    manifest_workload = _dict_value(payload.get("workload"))
    plan_workload = _dict_value(plan.get("workload"))
    manifest_polling = _dict_value(payload.get("polling"))
    plan_polling = _dict_value(plan.get("polling"))
    failures = []
    for key in ("provider_label", "accelerator_label", "deployment_label"):
        if manifest_context.get(key) != plan_context.get(key):
            failures.append(
                f"{key}: manifest={manifest_context.get(key)!r} "
                f"plan={plan_context.get(key)!r}"
            )
    for key in ("base_url", "model"):
        if manifest_target.get(key) != plan_target.get(key):
            failures.append(
                f"target.{key}: manifest={manifest_target.get(key)!r} "
                f"plan={plan_target.get(key)!r}"
            )
    for key in ("calls", "max_tokens", "static_context_repetitions"):
        if manifest_workload.get(key) != plan_workload.get(key):
            failures.append(
                f"workload.{key}: manifest={manifest_workload.get(key)!r} "
                f"plan={plan_workload.get(key)!r}"
            )
    for key in ("poll_samples", "sidecar_iterations", "dedupe_key"):
        if manifest_polling.get(key) != plan_polling.get(key):
            failures.append(
                f"polling.{key}: manifest={manifest_polling.get(key)!r} "
                f"plan={plan_polling.get(key)!r}"
            )
    if failures:
        return LiveConnectCheck(
            "connector_sidecar_run_archive_context",
            "fail",
            "; ".join(failures[:5]),
            "Regenerate the archive so manifest context matches the embedded plan.",
        )
    return LiveConnectCheck(
        "connector_sidecar_run_archive_context",
        "pass",
        "manifest provider, target, workload, and polling context match embedded plan",
        "Archive manifest context agrees with the embedded plan.",
    )


def _check_run_archive_hashes(
    manifest: dict[str, Any] | None,
    archive_members: dict[str, bytes],
) -> LiveConnectCheck:
    artifacts = _dict_value(_dict_value(manifest).get("artifacts"))
    mismatches = []
    for archive_name, metadata in artifacts.items():
        payload = archive_members.get(archive_name)
        if payload is None:
            mismatches.append(f"{archive_name}=missing")
            continue
        if not isinstance(metadata, dict):
            mismatches.append(f"{archive_name}=metadata")
            continue
        expected = metadata.get("sha256")
        if not _is_sha256_digest(expected):
            mismatches.append(f"{archive_name}=sha256_metadata")
            continue
        actual = hashlib.sha256(payload).hexdigest()
        if expected != actual:
            mismatches.append(f"{archive_name}=sha256")
        expected_bytes = metadata.get("bytes")
        if not isinstance(expected_bytes, int) or isinstance(expected_bytes, bool):
            mismatches.append(f"{archive_name}=bytes_metadata")
            continue
        if expected_bytes != len(payload):
            mismatches.append(f"{archive_name}=bytes")
    if mismatches:
        return LiveConnectCheck(
            "connector_sidecar_run_archive_hashes",
            "fail",
            ", ".join(mismatches[:5]),
            "Regenerate the archive; manifest hashes do not match payloads.",
        )
    return LiveConnectCheck(
        "connector_sidecar_run_archive_hashes",
        "pass",
        f"{len(artifacts)} manifest hashes verified",
        "Archive payload hashes match the manifest.",
    )


def _is_sha256_digest(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _is_non_bool_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_run_archive_payloads(archive_members: dict[str, bytes]) -> LiveConnectCheck:
    findings: list[str] = []
    run_check = _json_member(
        archive_members,
        "run_check/connector_sidecar_harness_run_check.json",
    )
    sidecar_summary = _json_member(
        archive_members,
        "sidecar/sidecar_summary.json",
    )
    if run_check.get("schema") != CONNECTOR_SIDECAR_HARNESS_RUN_CHECK_SCHEMA:
        findings.append(f"run_check.schema={run_check.get('schema')!r}")
    if sidecar_summary.get("schema") != LIVE_CONNECTOR_SIDECAR_SUMMARY_SCHEMA:
        findings.append(f"sidecar_summary.schema={sidecar_summary.get('schema')!r}")
    if run_check.get("status") != "pass":
        findings.append(f"run_check.status={run_check.get('status')!r}")
    if sidecar_summary.get("status") != "pass":
        findings.append(f"sidecar_summary.status={sidecar_summary.get('status')!r}")
    if sidecar_summary.get("mode") != "dry-run":
        latest = _dict_value(sidecar_summary.get("latest_event"))
        if latest.get("mode") != "dry-run":
            findings.append("sidecar_mode!=dry-run")
    for name, raw in archive_members.items():
        if name.endswith(".json"):
            payload = _json_member(archive_members, name)
            findings.extend(_raw_text_and_secret_findings(payload, path=name))
        elif name.endswith((".md", ".tsv", ".jsonl")):
            findings.extend(_text_payload_findings(raw, archive_name=name))
    if findings:
        return LiveConnectCheck(
            "connector_sidecar_run_archive_payloads",
            "fail",
            "; ".join(findings[:5]),
            "Remove unsafe strings or failed summaries and regenerate the archive.",
        )
    return LiveConnectCheck(
        "connector_sidecar_run_archive_payloads",
        "pass",
        "run check, sidecar summary, and privacy scan passed",
        "Archive payloads are consistent.",
    )


def _check_run_archive_replay(
    archive_members: dict[str, bytes],
    *,
    output_dir: Path,
) -> LiveConnectCheck:
    plan = _json_member(archive_members, "plan/connector_sidecar_harness_plan.json")
    if not plan:
        return LiveConnectCheck(
            "connector_sidecar_run_archive_replay",
            "fail",
            "sidecar harness plan is missing or unreadable",
            "Regenerate the archive with a valid sidecar harness plan.",
        )
    with tempfile.TemporaryDirectory(prefix="locality-sidecar-archive-run-") as temp_dir:
        workspace_dir = Path(temp_dir)
        try:
            plan_path = _materialize_run_archive_workspace(
                archive_members=archive_members,
                plan=plan,
                workspace_dir=workspace_dir,
            )
            report = validate_connector_sidecar_harness_run(
                plan_path=plan_path,
                workspace_dir=workspace_dir,
                out_dir=output_dir / "replayed_sidecar_run_validation",
            )
        except Exception as exc:
            return LiveConnectCheck(
                "connector_sidecar_run_archive_replay",
                "fail",
                str(exc),
                "Regenerate the archive so embedded artifacts can be replay-validated.",
            )
    if report.status != "pass":
        failed = ", ".join(
            check.name for check in report.checks if check.status == "fail"
        )
        evidence = failed or f"status={report.status}"
        return LiveConnectCheck(
            "connector_sidecar_run_archive_replay",
            "fail" if report.status == "fail" else "warn",
            evidence,
            "Fix archived run artifacts before trusting the sidecar run packet.",
        )
    return LiveConnectCheck(
        "connector_sidecar_run_archive_replay",
        "pass",
        "embedded sidecar run artifacts replay-validated",
        "Archived run evidence matches the provider-neutral run validator.",
    )


def _check_run_archive_sidecar_replay(
    archive_members: dict[str, bytes],
    *,
    output_dir: Path,
) -> LiveConnectCheck:
    with tempfile.TemporaryDirectory(
        prefix="locality-sidecar-archive-sidecar-"
    ) as temp_dir:
        sidecar_dir = Path(temp_dir) / "sidecar"
        try:
            _materialize_sidecar_archive_members(
                archive_members=archive_members,
                sidecar_dir=sidecar_dir,
            )
            report = validate_live_connector_sidecar(
                sidecar_dir=sidecar_dir,
                out_dir=output_dir / "replayed_sidecar_validation",
            )
        except Exception as exc:
            return LiveConnectCheck(
                "connector_sidecar_run_archive_sidecar_replay",
                "fail",
                str(exc),
                "Regenerate the archive so sidecar artifacts can be replay-validated.",
            )
    if report.status != "pass":
        failed = ", ".join(
            check.name for check in report.checks if check.status == "fail"
        )
        evidence = failed or f"status={report.status}"
        return LiveConnectCheck(
            "connector_sidecar_run_archive_sidecar_replay",
            "fail" if report.status == "fail" else "warn",
            evidence,
            "Fix archived sidecar artifacts before trusting the sidecar run packet.",
        )
    return LiveConnectCheck(
        "connector_sidecar_run_archive_sidecar_replay",
        "pass",
        "embedded sidecar artifacts replay-validated",
        "Archived sidecar evidence matches the sidecar validator.",
    )


def _materialize_sidecar_archive_members(
    *,
    archive_members: dict[str, bytes],
    sidecar_dir: Path,
) -> None:
    for archive_name in (
        "sidecar/sidecar_events.jsonl",
        "sidecar/sidecar_events.tsv",
        "sidecar/sidecar_summary.json",
        "sidecar/sidecar_summary.md",
    ):
        payload = archive_members.get(archive_name)
        if payload is None:
            continue
        _write_materialized_payload(
            path=sidecar_dir / Path(archive_name).name,
            payload=payload,
            workspace_dir=sidecar_dir.parent,
        )


def _materialize_run_archive_workspace(
    *,
    archive_members: dict[str, bytes],
    plan: dict[str, Any],
    workspace_dir: Path,
) -> Path:
    plan_path = workspace_dir / "plan" / "connector_sidecar_harness_plan.json"
    _write_materialized_payload(
        path=plan_path,
        payload=archive_members["plan/connector_sidecar_harness_plan.json"],
        workspace_dir=workspace_dir,
    )
    paths = _run_artifact_paths_for_materialization(plan, workspace_dir)
    archive_to_workspace = {
        "connect_check/live_connect_check.json": paths["connect_check_json"],
        "poll/connector_poll_check.json": paths["poll_check_json"],
        "poll/connector_poll_summary.json": paths["poll_summary_json"],
        "sidecar/sidecar_check.json": paths["sidecar_check_json"],
        "sidecar/sidecar_summary.json": paths["sidecar_summary_json"],
        "sidecar/sidecar_summary.md": paths["sidecar_summary_json"].with_suffix(".md"),
        "sidecar/sidecar_events.jsonl": paths["sidecar_summary_json"].parent
        / "sidecar_events.jsonl",
        "sidecar/sidecar_events.tsv": paths["sidecar_summary_json"].parent
        / "sidecar_events.tsv",
    }
    for archive_name, path in archive_to_workspace.items():
        payload = archive_members.get(archive_name)
        if payload is None:
            continue
        _write_materialized_payload(
            path=path,
            payload=payload,
            workspace_dir=workspace_dir,
        )
    return plan_path


def _run_artifact_paths_for_materialization(
    plan: dict[str, Any],
    workspace_dir: Path,
) -> dict[str, Path]:
    artifacts = _dict_value(plan.get("artifacts"))
    connect_check_dir = _resolve_materialized_workspace_path(
        workspace_dir,
        str(artifacts.get("connect_check_dir") or ""),
    )
    poll_dir = _resolve_materialized_workspace_path(
        workspace_dir,
        str(artifacts.get("poll_dir") or ""),
    )
    sidecar_dir = _resolve_materialized_workspace_path(
        workspace_dir,
        str(artifacts.get("sidecar_dir") or ""),
    )
    return {
        "connect_check_json": connect_check_dir / "live_connect_check.json",
        "poll_check_json": poll_dir / "connector_poll_check.json",
        "poll_summary_json": poll_dir / "connector_poll_summary.json",
        "sidecar_check_json": sidecar_dir / "sidecar_check.json",
        "sidecar_summary_json": sidecar_dir / "sidecar_summary.json",
    }


def _resolve_materialized_workspace_path(workspace_dir: Path, label: str) -> Path:
    if not label:
        raise ValueError("archive plan artifact label is missing")
    raw_path = Path(label)
    if raw_path.is_absolute():
        raise ValueError(f"archive plan artifact must be relative: {label}")
    target = (workspace_dir / raw_path).resolve()
    workspace_root = workspace_dir.resolve()
    try:
        target.relative_to(workspace_root)
    except ValueError as exc:
        raise ValueError(f"archive plan artifact escapes workspace: {label}") from exc
    return target


def _write_materialized_payload(
    *,
    path: Path,
    payload: bytes,
    workspace_dir: Path,
) -> None:
    workspace_root = workspace_dir.resolve()
    target = path.resolve()
    try:
        target.relative_to(workspace_root)
    except ValueError as exc:
        raise ValueError(f"archive member escapes replay workspace: {path}") from exc
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)


def _write_archive_bytes(
    archive: zipfile.ZipFile,
    archive_path: str,
    data: bytes,
) -> None:
    info = zipfile.ZipInfo(archive_path)
    info.date_time = (1980, 1, 1, 0, 0, 0)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o600 << 16
    archive.writestr(info, data)


def _read_archive_members(
    *,
    archive_path: Path,
    max_uncompressed_bytes: int,
) -> dict[str, bytes]:
    total_size = 0
    members: dict[str, bytes] = {}
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            member_name = _safe_archive_member_name(info)
            if info.is_dir():
                continue
            total_size += info.file_size
            if total_size > max_uncompressed_bytes:
                raise ValueError(
                    "archive exceeds "
                    f"{max_uncompressed_bytes} uncompressed bytes"
                )
            if member_name in members:
                raise ValueError(f"archive has duplicate file: {member_name}")
            members[member_name] = archive.read(info)
    return members


def _safe_archive_member_name(info: zipfile.ZipInfo) -> str:
    name = info.filename
    if "\\" in name:
        raise ValueError(f"archive member must use POSIX paths: {name}")
    raw_path = PurePosixPath(name)
    if raw_path.is_absolute():
        raise ValueError(f"archive member must be relative: {name}")
    parts = raw_path.parts
    if not parts or any(part in {"", ".", ".."} or ":" in part for part in parts):
        raise ValueError(f"archive member has unsafe path: {name}")
    if stat.S_IFMT(info.external_attr >> 16) == stat.S_IFLNK:
        raise ValueError(f"archive member must not be a symlink: {name}")
    return raw_path.as_posix()


def _archive_manifest_payload(
    archive_members: dict[str, bytes],
) -> dict[str, Any] | None:
    raw_manifest = archive_members.get("manifest.json")
    if raw_manifest is None:
        return None
    try:
        payload = json.loads(raw_manifest.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _json_member(archive_members: dict[str, bytes], archive_name: str) -> dict[str, Any]:
    raw_payload = archive_members.get(archive_name)
    if raw_payload is None:
        return {}
    try:
        payload = json.loads(raw_payload.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _text_file_findings(path: Path, *, archive_name: str) -> list[str]:
    return _text_payload_findings(
        path.read_bytes(),
        archive_name=archive_name,
    )


def _text_payload_findings(data: bytes, *, archive_name: str) -> list[str]:
    text = data.decode("utf-8", errors="replace")
    findings = _raw_text_and_secret_findings(text, path=archive_name)
    if archive_name.endswith(".jsonl"):
        findings.extend(_jsonl_payload_findings(data, archive_name=archive_name))
    return findings


def _jsonl_payload_findings(data: bytes, *, archive_name: str) -> list[str]:
    findings: list[str] = []
    for line_number, line in enumerate(data.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            findings.append(f"{archive_name}:{line_number}: {exc}")
            continue
        findings.extend(
            _raw_text_and_secret_findings(
                payload,
                path=f"{archive_name}:{line_number}",
            )
        )
    return findings


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_run_required_artifacts(
    plan: dict[str, Any],
    workspace_dir: Path,
) -> LiveConnectCheck:
    paths = _run_artifact_paths(plan, workspace_dir)
    missing = [label for label, path in paths.items() if not path.exists()]
    if missing:
        return LiveConnectCheck(
            "connector_sidecar_run_required_artifacts",
            "fail",
            "missing: " + ", ".join(missing),
            "Run the harness plan through connect, poll, sidecar, and all checks.",
        )
    return LiveConnectCheck(
        "connector_sidecar_run_required_artifacts",
        "pass",
        f"{len(paths)} required artifacts present",
        "Required run artifacts are present.",
    )


def _check_run_artifact_labels(
    plan: dict[str, Any],
    workspace_dir: Path,
) -> LiveConnectCheck:
    artifacts = _dict_value(plan.get("artifacts"))
    required_labels = {"connect_check_dir", "poll_dir", "sidecar_dir"}
    failures = []
    for key in sorted(required_labels - set(artifacts)):
        failures.append(f"{key}=missing")
    for key, raw_label in sorted(artifacts.items()):
        if not isinstance(raw_label, str) or not raw_label.strip():
            failures.append(f"{key}=empty")
            continue
        label = raw_label.strip()
        path = Path(label)
        if path.is_absolute():
            failures.append(f"{key}=absolute")
            continue
        target = (workspace_dir / path).resolve()
        try:
            target.relative_to(workspace_dir)
        except ValueError:
            failures.append(f"{key}=escapes-workspace")
    if failures:
        return LiveConnectCheck(
            "connector_sidecar_run_artifact_labels",
            "fail",
            ", ".join(failures[:5]),
            "Regenerate the sidecar harness plan with relative artifact labels inside the workspace.",
        )
    return LiveConnectCheck(
        "connector_sidecar_run_artifact_labels",
        "pass",
        f"{len(artifacts)} relative artifact labels verified",
        "Run artifact labels stay inside the declared workspace.",
    )


def _check_run_validation_statuses(
    plan: dict[str, Any],
    workspace_dir: Path,
) -> LiveConnectCheck:
    paths = _run_artifact_paths(plan, workspace_dir)
    connect_check = _load_json(paths["connect_check_json"])[0]
    poll_check = _load_json(paths["poll_check_json"])[0]
    sidecar_check = _load_json(paths["sidecar_check_json"])[0]
    failures = []
    expected_schemas = (
        ("connect_check", connect_check, LIVE_CONNECT_CHECK_SCHEMA),
        ("poll_check", poll_check, LIVE_CONNECTOR_POLL_CHECK_SCHEMA),
        ("sidecar_check", sidecar_check, LIVE_CONNECTOR_SIDECAR_CHECK_SCHEMA),
    )
    for label, payload, expected_schema in expected_schemas:
        if payload.get("schema") != expected_schema:
            failures.append(f"{label}.schema={payload.get('schema')!r}")
    if not connect_check:
        failures.append("connect_check=missing")
    elif connect_check.get("status") == "fail":
        failures.append("connect_check.status=fail")
    if poll_check.get("status") != "pass":
        failures.append(f"poll_check.status={poll_check.get('status')!r}")
    if sidecar_check.get("status") != "pass":
        failures.append(f"sidecar_check.status={sidecar_check.get('status')!r}")
    if failures:
        return LiveConnectCheck(
            "connector_sidecar_run_validation_statuses",
            "fail",
            ", ".join(failures),
            "Fix failed connect, poll, or sidecar checks before trusting run evidence.",
        )
    return LiveConnectCheck(
        "connector_sidecar_run_validation_statuses",
        "pass",
        (
            f"connect={connect_check.get('status')}, "
            f"poll={poll_check.get('status')}, "
            f"sidecar={sidecar_check.get('status')}"
        ),
        "Run validation statuses are acceptable.",
    )


def _check_run_sidecar_summary(
    plan: dict[str, Any],
    workspace_dir: Path,
) -> LiveConnectCheck:
    paths = _run_artifact_paths(plan, workspace_dir)
    poll_summary = _load_json(paths["poll_summary_json"])[0]
    sidecar_summary = _load_json(paths["sidecar_summary_json"])[0]
    latest = _dict_value(sidecar_summary.get("latest_event"))
    polling = _dict_value(plan.get("polling"))
    failures = []
    if poll_summary.get("schema") != "locality-live-connector-poll-history-summary-v1":
        failures.append(f"poll_summary.schema={poll_summary.get('schema')!r}")
    if sidecar_summary.get("schema") != "locality-connector-sidecar-summary-v1":
        failures.append(f"sidecar_summary.schema={sidecar_summary.get('schema')!r}")
    if sidecar_summary.get("status") != "pass":
        failures.append(f"sidecar_summary.status={sidecar_summary.get('status')!r}")
    if sidecar_summary.get("mode") != "dry-run" and latest.get("mode") != "dry-run":
        failures.append("sidecar_mode!=dry-run")
    if poll_summary.get("poll_count") != polling.get("poll_samples"):
        failures.append(
            f"poll_count={poll_summary.get('poll_count')!r}, "
            f"expected={polling.get('poll_samples')!r}"
        )
    if sidecar_summary.get("event_count") != polling.get("sidecar_iterations"):
        failures.append(
            f"sidecar_events={sidecar_summary.get('event_count')!r}, "
            f"expected={polling.get('sidecar_iterations')!r}"
        )
    if failures:
        return LiveConnectCheck(
            "connector_sidecar_run_summary_boundary",
            "fail",
            ", ".join(failures),
            "Regenerate poll and sidecar summaries with the dry-run sidecar loop.",
        )
    return LiveConnectCheck(
        "connector_sidecar_run_summary_boundary",
        "pass",
        (
            f"polls={poll_summary.get('poll_count', 'n/a')}, "
            f"sidecar_events={sidecar_summary.get('event_count', 'n/a')}"
        ),
        "Poll and sidecar summaries preserve the dry-run boundary.",
    )


def _check_run_sidecar_replay(
    plan: dict[str, Any],
    workspace_dir: Path,
    output_dir: Path,
) -> LiveConnectCheck:
    artifacts = _dict_value(plan.get("artifacts"))
    sidecar_dir = _resolve_workspace_path(
        workspace_dir,
        str(artifacts.get("sidecar_dir") or ""),
    )
    try:
        report = validate_live_connector_sidecar(
            sidecar_dir=sidecar_dir,
            out_dir=output_dir / "sidecar_validation_replay",
        )
    except Exception as exc:
        return LiveConnectCheck(
            "connector_sidecar_run_sidecar_replay",
            "fail",
            str(exc),
            "Regenerate sidecar artifacts before trusting run evidence.",
        )
    if report.status != "pass":
        failed = ", ".join(
            check.name for check in report.checks if check.status == "fail"
        )
        evidence = failed or f"status={report.status}"
        return LiveConnectCheck(
            "connector_sidecar_run_sidecar_replay",
            "fail" if report.status == "fail" else "warn",
            evidence,
            "Fix sidecar artifacts before trusting run evidence.",
        )
    return LiveConnectCheck(
        "connector_sidecar_run_sidecar_replay",
        "pass",
        "sidecar artifacts replay-validated",
        "Sidecar event and summary artifacts match the sidecar validator.",
    )


def _check_run_privacy(
    plan: dict[str, Any],
    workspace_dir: Path,
) -> LiveConnectCheck:
    paths = _run_artifact_paths(plan, workspace_dir)
    findings: list[str] = []
    for label, path in paths.items():
        if not path.exists():
            continue
        payload, error = _load_json(path)
        if error is None:
            findings.extend(_raw_text_and_secret_findings(payload, path=label))
    if findings:
        return LiveConnectCheck(
            "connector_sidecar_run_raw_text_and_secret_absent",
            "fail",
            "; ".join(findings[:5]),
            "Remove raw text fields, local paths, or secrets and regenerate run artifacts.",
        )
    return LiveConnectCheck(
        "connector_sidecar_run_raw_text_and_secret_absent",
        "pass",
        "checked connect/poll/sidecar check and summary JSON",
        "No raw text fields, local paths, or common secret patterns were found.",
    )


def _run_artifact_paths(plan: dict[str, Any], workspace_dir: Path) -> dict[str, Path]:
    artifacts = _dict_value(plan.get("artifacts"))
    connect_check_dir = _resolve_workspace_path(
        workspace_dir,
        str(artifacts.get("connect_check_dir") or ""),
    )
    poll_dir = _resolve_workspace_path(workspace_dir, str(artifacts.get("poll_dir") or ""))
    sidecar_dir = _resolve_workspace_path(
        workspace_dir,
        str(artifacts.get("sidecar_dir") or ""),
    )
    return {
        "connect_check_json": connect_check_dir / "live_connect_check.json",
        "poll_check_json": poll_dir / "connector_poll_check.json",
        "poll_summary_json": poll_dir / "connector_poll_summary.json",
        "sidecar_check_json": sidecar_dir / "sidecar_check.json",
        "sidecar_summary_json": sidecar_dir / "sidecar_summary.json",
    }


def _resolve_workspace_path(workspace_dir: Path, label: str) -> Path:
    if not label:
        return workspace_dir / "<missing>"
    path = Path(label)
    if path.is_absolute():
        return workspace_dir / "<invalid-absolute-artifact-label>"
    target = (workspace_dir / path).resolve()
    try:
        target.relative_to(workspace_dir)
    except ValueError:
        return workspace_dir / "<invalid-escaping-artifact-label>"
    return target


def _check_plan_present(path: Path, load_error: str | None) -> LiveConnectCheck:
    if load_error is not None:
        return LiveConnectCheck(
            "connector_sidecar_plan_present",
            "fail",
            load_error,
            "Run `locality connect-sidecar-plan` to generate a plan JSON.",
        )
    return LiveConnectCheck(
        "connector_sidecar_plan_present",
        "pass",
        _shareable_path_label(
            path,
            placeholder="<redacted-connector-sidecar-plan>",
        ),
        "Plan JSON is present.",
    )


def _check_plan_schema_and_boundary(plan: dict[str, Any]) -> LiveConnectCheck:
    failures = []
    if plan.get("schema") != CONNECTOR_SIDECAR_HARNESS_PLAN_SCHEMA:
        failures.append(f"schema={plan.get('schema')!r}")
    if plan.get("dry_run_only") is not True:
        failures.append(f"dry_run_only={plan.get('dry_run_only')!r}")
    if plan.get("runtime_mutation_allowed") is not False:
        failures.append(
            f"runtime_mutation_allowed={plan.get('runtime_mutation_allowed')!r}"
        )
    if plan.get("provider_mutation_allowed") is not False:
        failures.append(
            f"provider_mutation_allowed={plan.get('provider_mutation_allowed')!r}"
        )
    if plan.get("sidecar_execute_mode") != "dry-run":
        failures.append(f"sidecar_execute_mode={plan.get('sidecar_execute_mode')!r}")
    workload = _dict_value(plan.get("workload"))
    for key in ("calls", "max_tokens", "static_context_repetitions"):
        if not _is_non_bool_int(workload.get(key)):
            failures.append(f"workload.{key}={workload.get(key)!r}")
    polling = _dict_value(plan.get("polling"))
    for key in ("poll_samples", "sidecar_iterations"):
        if not _is_non_bool_int(polling.get(key)):
            failures.append(f"polling.{key}={polling.get(key)!r}")
    if polling.get("dedupe_key") != "decision_fingerprint":
        failures.append(f"polling.dedupe_key={polling.get('dedupe_key')!r}")
    if failures:
        return LiveConnectCheck(
            "connector_sidecar_plan_boundary",
            "fail",
            ", ".join(failures),
            "Regenerate the plan; it must remain dry-run and non-mutating.",
        )
    return LiveConnectCheck(
        "connector_sidecar_plan_boundary",
        "pass",
        "plan is dry-run with runtime/provider mutation disabled",
        "Plan control boundary is explicit.",
    )


def _check_plan_command_steps(plan: dict[str, Any]) -> LiveConnectCheck:
    raw_steps = plan.get("command_steps")
    steps: list[dict[str, Any]] = []
    step_shape_failures: list[str] = []
    if not isinstance(raw_steps, list):
        step_shape_failures.append("command_steps=list required")
    else:
        for index, item in enumerate(raw_steps):
            if not isinstance(item, dict):
                step_shape_failures.append(f"command_steps[{index}]=object required")
                continue
            name = item.get("name")
            command = item.get("command")
            if not isinstance(name, str) or not name.strip():
                step_shape_failures.append(f"command_steps[{index}].name=string required")
            if not isinstance(command, str) or not command.strip():
                step_shape_failures.append(
                    f"command_steps[{index}].command=string required"
                )
            steps.append(item)
    required_steps = {
        "start_locality_connect": "locality connect ",
        "run_sanitized_probe": "locality-packet-probe",
        "connect_check": "locality connect-check",
        "connect_poll": "locality connect-poll",
        "connect_poll_check": "locality connect-poll-check",
        "connect_sidecar": "locality connect-sidecar",
        "connect_sidecar_check": "locality connect-sidecar-check",
        "connect_sidecar_run_check": "locality connect-sidecar-run-check",
        "connect_sidecar_run_archive": "locality connect-sidecar-run-archive",
        "connect_sidecar_run_archive_check": (
            "locality connect-sidecar-run-archive-check"
        ),
    }
    step_names = [str(item.get("name") or "") for item in steps]
    command_by_name = {
        str(item.get("name") or ""): str(item.get("command") or "")
        for item in steps
    }
    commands = [str(item.get("command") or "") for item in steps]
    failures = step_shape_failures[:]
    duplicate_names = _duplicate_command_step_names(step_names)
    if duplicate_names:
        failures.append("duplicate step: " + duplicate_names[0])
    unknown_names = sorted(set(step_names) - set(required_steps))
    if unknown_names:
        failures.append("unknown step: " + (unknown_names[0] or "<empty>"))
    for name, expected_fragment in required_steps.items():
        command = command_by_name.get(name)
        if command is None:
            failures.append(f"missing step: {name}")
            break
        if expected_fragment not in command:
            failures.append(f"{name}.command={command!r}")
            break
    sidecar_command = command_by_name.get("connect_sidecar", "")
    if "--dry-run" not in sidecar_command:
        failures.append("connect-sidecar.--dry-run=missing")
    if any("--execute" in command for command in commands):
        failures.append("connect-sidecar.--execute=present")
    for name, command in zip(step_names, commands, strict=True):
        if _contains_shell_control(command):
            failures.append(f"{name}.shell_control=present")
            break
    if any("@" in command and "://" in command for command in commands):
        failures.append("credential-like-url=present")
    if failures:
        return LiveConnectCheck(
            "connector_sidecar_plan_commands",
            "fail",
            ", ".join(failures),
            "Regenerate the plan; command steps must be complete and dry-run only.",
        )
    return LiveConnectCheck(
        "connector_sidecar_plan_commands",
        "pass",
        f"{len(required_steps)} command steps verified",
        "Plan command sequence is complete.",
    )


def _duplicate_command_step_names(step_names: list[str]) -> list[str]:
    seen: set[str] = set()
    duplicates: list[str] = []
    for name in step_names:
        if name in seen and name not in duplicates:
            duplicates.append(name)
        seen.add(name)
    return duplicates


def _contains_shell_control(command: str) -> bool:
    return any(token in command for token in (";", "&&", "||", "|", "`", "$("))


def _check_plan_privacy(plan: dict[str, Any]) -> LiveConnectCheck:
    findings = _raw_text_and_secret_findings(
        plan,
        path="connector_sidecar_harness_plan.json",
    )
    if findings:
        return LiveConnectCheck(
            "connector_sidecar_plan_raw_text_and_secret_absent",
            "fail",
            "; ".join(findings[:5]),
            "Remove raw text fields, local paths, or secrets and regenerate the plan.",
        )
    return LiveConnectCheck(
        "connector_sidecar_plan_raw_text_and_secret_absent",
        "pass",
        "checked plan JSON",
        "No raw text fields, local paths, or common secret patterns were found.",
    )


def _privacy_flags_failure(privacy: dict[str, Any]) -> str | None:
    for key in _SIDECAR_HARNESS_PRIVACY_FLAGS:
        if privacy.get(key) is not False:
            return key
    return None


def _load_json(path: Path) -> tuple[dict[str, Any], str | None]:
    if not path.exists():
        return {}, f"missing {path.name}"
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        return {}, str(exc)
    if not isinstance(payload, dict):
        return {}, f"{path.name} must contain a JSON object"
    return payload, None


def _command(parts: list[str]) -> str:
    return " ".join(parts)


def _path_label(path: Path) -> str:
    if path.is_absolute():
        return "<redacted-absolute-path>"
    return path.as_posix()


def _redact_url(url: str) -> str:
    if "@" not in url:
        return url
    scheme, rest = url.split("://", 1) if "://" in url else ("", url)
    host = rest.rsplit("@", 1)[-1]
    return f"{scheme}://<redacted-auth>@{host}" if scheme else f"<redacted-auth>@{host}"


def _dict_value(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list_value(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _format_text(value: Any) -> str:
    if value is None:
        return "n/a"
    return str(value).replace("|", "\\|")


def _escape_table(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")
