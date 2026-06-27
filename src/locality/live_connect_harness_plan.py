from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from locality.live_connect_check import (
    LiveConnectCheck,
    _raw_text_and_secret_findings,
    _rollup_status,
    _shareable_path_label,
)

CONNECTOR_SIDECAR_HARNESS_PLAN_SCHEMA = "locality-connector-sidecar-harness-plan-v1"
CONNECTOR_SIDECAR_HARNESS_PLAN_CHECK_SCHEMA = (
    "locality-connector-sidecar-harness-plan-check-v1"
)
CONNECTOR_SIDECAR_HARNESS_RUN_CHECK_SCHEMA = (
    "locality-connector-sidecar-harness-run-check-v1"
)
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
            "the artifacts produced after connect-check, connect-poll-check, and "
            "connect-sidecar-check pass."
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
        _check_run_required_artifacts(plan, resolved_workspace),
        _check_run_validation_statuses(plan, resolved_workspace),
        _check_run_sidecar_summary(plan, resolved_workspace),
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


def _write_plan_validation_report(
    report: ConnectorSidecarHarnessPlanValidationReport,
) -> None:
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


def _check_run_validation_statuses(
    plan: dict[str, Any],
    workspace_dir: Path,
) -> LiveConnectCheck:
    paths = _run_artifact_paths(plan, workspace_dir)
    connect_check = _load_json(paths["connect_check_json"])[0]
    poll_check = _load_json(paths["poll_check_json"])[0]
    sidecar_check = _load_json(paths["sidecar_check_json"])[0]
    failures = []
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
    failures = []
    if poll_summary.get("schema") != "locality-live-connector-poll-history-summary-v1":
        failures.append(f"poll_summary.schema={poll_summary.get('schema')!r}")
    if sidecar_summary.get("schema") != "locality-connector-sidecar-summary-v1":
        failures.append(f"sidecar_summary.schema={sidecar_summary.get('schema')!r}")
    if sidecar_summary.get("status") != "pass":
        failures.append(f"sidecar_summary.status={sidecar_summary.get('status')!r}")
    if sidecar_summary.get("mode") != "dry-run" and latest.get("mode") != "dry-run":
        failures.append("sidecar_mode!=dry-run")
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
        return path
    return workspace_dir / path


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
    steps = [item for item in _list_value(plan.get("command_steps")) if isinstance(item, dict)]
    command_by_name = {
        str(item.get("name") or ""): str(item.get("command") or "")
        for item in steps
    }
    failures = []
    required_steps = {
        "start_locality_connect": "locality connect ",
        "run_sanitized_probe": "locality-packet-probe",
        "connect_check": "locality connect-check",
        "connect_poll": "locality connect-poll",
        "connect_poll_check": "locality connect-poll-check",
        "connect_sidecar": "locality connect-sidecar",
        "connect_sidecar_check": "locality connect-sidecar-check",
        "connect_sidecar_run_check": "locality connect-sidecar-run-check",
    }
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
    if any("--execute" in command for command in command_by_name.values()):
        failures.append("connect-sidecar.--execute=present")
    if any("@" in command and "://" in command for command in command_by_name.values()):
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
