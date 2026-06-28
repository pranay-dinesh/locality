from __future__ import annotations

import csv
import io
import json
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from locality.live_connect import (
    LIVE_CONNECTOR_ACTION_PLAN_SCHEMA,
    LIVE_CONNECTOR_POLL_SNAPSHOT_SCHEMA,
    write_live_connector_poll_snapshot,
)
from locality.live_connect_check import (
    LiveConnectCheck,
    _raw_text_and_secret_findings,
    _rollup_status,
    _shareable_path_label,
    validate_live_connector_poll,
)

LIVE_CONNECTOR_SIDECAR_EVENT_SCHEMA = "locality-connector-sidecar-event-v1"
LIVE_CONNECTOR_SIDECAR_SUMMARY_SCHEMA = "locality-connector-sidecar-summary-v1"
LIVE_CONNECTOR_SIDECAR_CHECK_SCHEMA = "locality-connector-sidecar-check-v1"

SidecarStatus = Literal["pass", "warn", "fail"]

_SAFE_LOCALITY_ACTION_COMMANDS = {
    "connect-check",
    "connect-validate",
    "connect-archive",
    "connect-archive-check",
    "connect-sidecar-run-archive",
    "connect-sidecar-run-archive-check",
    "connect-poll",
    "connect-poll-check",
}
_PROCESSED_EVENT_STATUSES = {
    "dry_run_planned",
    "executed",
    "execution_failed",
    "operator_review_required",
    "blocked_runtime_mutation",
    "blocked_unsafe_action_plan",
}
_SIDECAR_EVENT_STATUSES = _PROCESSED_EVENT_STATUSES | {
    "blocked_poll_check_failed",
    "skipped_duplicate",
    "skipped_no_action",
}
_SIDECAR_COMMAND_STATUSES = {
    "dry_run_planned",
    "blocked_unsafe",
    "placeholder_required",
    "watch_requires_operator",
    "ready_to_execute",
    "executed",
    "execution_failed",
}
_SIDECAR_ACTION_PLAN_ACTIONS = {
    "collect_controlled_validation",
    "collect_followup_validation",
    "prepare_operator_review",
    "revert_external_candidate",
    "fix_connector_window",
    "none",
}
_REQUIRED_SIDECAR_ARTIFACTS = (
    "sidecar_events.jsonl",
    "sidecar_events.tsv",
    "sidecar_summary.json",
    "sidecar_summary.md",
)
_SIDECAR_SUMMARY_ARTIFACTS = {
    "sidecar_events_jsonl": "sidecar_events.jsonl",
    "sidecar_events_tsv": "sidecar_events.tsv",
    "sidecar_summary_json": "sidecar_summary.json",
    "sidecar_summary_markdown": "sidecar_summary.md",
    "poll_check_dir": "poll_check/",
}
_SIDECAR_EVENT_TSV_FIELDS = (
    "generated_at_utc",
    "mode",
    "decision_fingerprint",
    "status",
    "reason",
    "automation_trigger",
    "action_plan_action",
    "operator_review_required",
    "runtime_mutation_allowed",
    "provider_mutation_allowed",
    "command_count",
    "poll_check_status",
)
_SIDECAR_PRIVACY_FLAGS = (
    "stored_prompt_text",
    "stored_completion_text",
    "stored_tool_output",
    "stored_kv_tensors",
    "stored_provider_secret",
)
_DECISION_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class LiveConnectorSidecarReport:
    generated_at_utc: str
    status: str
    out_dir: Path
    event: dict[str, Any]
    summary: dict[str, Any]
    outputs: dict[str, Path]


@dataclass(frozen=True)
class LiveConnectorSidecarValidationReport:
    generated_at_utc: str
    status: SidecarStatus
    sidecar_dir: Path
    checks: tuple[LiveConnectCheck, ...]
    outputs: dict[str, Path]


def run_live_connector_sidecar(
    *,
    out_dir: Path,
    poll_dir: Path | None = None,
    connector_url: str | None = None,
    timeout_sec: float = 5.0,
    execute: bool = False,
) -> LiveConnectorSidecarReport:
    """Run one connector sidecar iteration over sanitized poll action plans."""

    if poll_dir is None and connector_url is None:
        raise ValueError("provide --poll-dir or --connector")
    out_dir.mkdir(parents=True, exist_ok=True)
    effective_poll_dir = poll_dir or out_dir
    if connector_url is not None:
        snapshot = write_live_connector_poll_snapshot(
            connector_url=connector_url,
            out_dir=effective_poll_dir,
            timeout_sec=timeout_sec,
        )
    else:
        snapshot = _load_snapshot(effective_poll_dir)

    poll_check_dir = out_dir / "poll_check"
    poll_check_error: str | None
    try:
        poll_validation = validate_live_connector_poll(
            poll_dir=effective_poll_dir,
            out_dir=poll_check_dir,
        )
        poll_check_status = poll_validation.status
    except Exception as exc:
        poll_check_status = "fail"
        poll_validation = None
        poll_check_error = str(exc)
    else:
        poll_check_error = None

    previous_events = _read_jsonl(out_dir / "sidecar_events.jsonl")
    processed_fingerprints = {
        str(event.get("decision_fingerprint"))
        for event in previous_events
        if event.get("status") in _PROCESSED_EVENT_STATUSES
        and isinstance(event.get("decision_fingerprint"), str)
    }
    event = _build_sidecar_event(
        snapshot=snapshot,
        poll_dir=effective_poll_dir,
        poll_check_status=poll_check_status,
        poll_check_error=poll_check_error,
        processed_fingerprints=processed_fingerprints,
        execute=execute,
    )
    rows = [*previous_events, event]
    _write_text_atomic(
        out_dir / "sidecar_events.jsonl",
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
    )
    _write_text_atomic(out_dir / "sidecar_events.tsv", _render_sidecar_events_tsv(rows))
    summary = _summarize_sidecar_events(rows)
    _write_json_atomic(out_dir / "sidecar_summary.json", summary)
    _write_text_atomic(
        out_dir / "sidecar_summary.md",
        render_live_connector_sidecar_summary_markdown(summary),
    )

    return LiveConnectorSidecarReport(
        generated_at_utc=event["generated_at_utc"],
        status=str(summary["status"]),
        out_dir=out_dir,
        event=event,
        summary=summary,
        outputs={
            "events_jsonl": out_dir / "sidecar_events.jsonl",
            "events_tsv": out_dir / "sidecar_events.tsv",
            "summary_json": out_dir / "sidecar_summary.json",
            "summary_markdown": out_dir / "sidecar_summary.md",
            "poll_check_json": (
                poll_validation.outputs["json"]
                if poll_validation is not None
                else poll_check_dir / "connector_poll_check.json"
            ),
            "poll_check_markdown": (
                poll_validation.outputs["markdown"]
                if poll_validation is not None
                else poll_check_dir / "connector_poll_check.md"
            ),
        },
    )


def validate_live_connector_sidecar(
    *,
    sidecar_dir: Path,
    out_dir: Path | None = None,
) -> LiveConnectorSidecarValidationReport:
    """Validate sidecar artifacts before sharing wrapper automation evidence."""

    if not sidecar_dir.exists() or not sidecar_dir.is_dir():
        raise ValueError(f"connector sidecar directory not found: {sidecar_dir}")
    output_dir = out_dir or sidecar_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    summary, summary_error = _load_json(sidecar_dir / "sidecar_summary.json")
    events, events_error = _read_jsonl_with_error(sidecar_dir / "sidecar_events.jsonl")
    tsv_events, tsv_error = _read_tsv_with_error(sidecar_dir / "sidecar_events.tsv")
    checks = (
        _check_sidecar_required_artifacts(sidecar_dir),
        _check_sidecar_schemas(summary, summary_error, events, events_error),
        _check_sidecar_summary_consistency(summary, events, events_error),
        _check_sidecar_tsv_consistency(events, events_error, tsv_events, tsv_error),
        _check_sidecar_control_boundary(summary, events),
        _check_sidecar_privacy(summary, events),
    )
    report = LiveConnectorSidecarValidationReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=_rollup_status(checks),
        sidecar_dir=sidecar_dir,
        checks=checks,
        outputs={
            "json": output_dir / "sidecar_check.json",
            "markdown": output_dir / "sidecar_check.md",
        },
    )
    _write_sidecar_validation_report(report)
    return report


def live_connector_sidecar_validation_report_to_dict(
    report: LiveConnectorSidecarValidationReport,
) -> dict[str, Any]:
    return {
        "schema": LIVE_CONNECTOR_SIDECAR_CHECK_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "sidecar_dir": _shareable_path_label(
            report.sidecar_dir,
            placeholder="<redacted-connector-sidecar-dir>",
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


def render_live_connector_sidecar_validation_markdown(
    report: LiveConnectorSidecarValidationReport,
) -> str:
    lines = [
        "# Locality Connector Sidecar Check",
        "",
        f"Status: `{report.status}`",
        "Sidecar directory: `"
        + _shareable_path_label(
            report.sidecar_dir,
            placeholder="<redacted-connector-sidecar-dir>",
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


def render_live_connector_sidecar_summary_markdown(summary: dict[str, Any]) -> str:
    latest = _dict_value(summary.get("latest_event"))
    lines = [
        "# Locality Connector Sidecar",
        "",
        f"Status: `{summary['status']}`",
        f"Mode: `{summary['mode']}`",
        f"Events: {summary['event_count']}",
        "",
        "## Latest Event",
        "",
        "| Field | Value |",
        "|---|---:|",
        f"| Decision fingerprint | {_format_optional_text(latest.get('decision_fingerprint'))} |",
        f"| Status | {_format_optional_text(latest.get('status'))} |",
        f"| Reason | {_format_optional_text(latest.get('reason'))} |",
        f"| Trigger | {_format_optional_text(latest.get('automation_trigger'))} |",
        f"| Action plan | {_format_optional_text(latest.get('action_plan_action'))} |",
        f"| Commands | {_format_optional_text(latest.get('command_count'))} |",
        f"| Poll check | {_format_optional_text(latest.get('poll_check_status'))} |",
        "",
        "## Counts",
        "",
        "| Signal | Count |",
        "|---|---:|",
        f"| Dry-run planned | {summary.get('dry_run_planned_count', 0)} |",
        f"| Executed | {summary.get('executed_count', 0)} |",
        f"| Duplicate skips | {summary.get('duplicate_skip_count', 0)} |",
        f"| Blocked | {summary.get('blocked_count', 0)} |",
        "",
        "## Boundary",
        "",
        str(summary["control_boundary"]),
        "",
    ]
    return "\n".join(lines)


def _build_sidecar_event(
    *,
    snapshot: dict[str, Any],
    poll_dir: Path,
    poll_check_status: str,
    poll_check_error: str | None,
    processed_fingerprints: set[str],
    execute: bool,
) -> dict[str, Any]:
    generated_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    fingerprint = _string_value(snapshot.get("decision_fingerprint")) or ""
    automation = _dict_value(snapshot.get("automation_hint"))
    action_plan = _dict_value(automation.get("action_plan"))
    commands = [
        command
        for command in _list_value(action_plan.get("command_templates"))
        if isinstance(command, str)
    ]
    base = {
        "schema": LIVE_CONNECTOR_SIDECAR_EVENT_SCHEMA,
        "generated_at_utc": generated_at,
        "mode": "execute" if execute else "dry-run",
        "decision_fingerprint": fingerprint,
        "snapshot_schema": snapshot.get("schema"),
        "poll_dir": _shareable_path_label(
            poll_dir,
            placeholder="<redacted-connector-poll-dir>",
        ),
        "poll_check_status": poll_check_status,
        "poll_check_error": poll_check_error,
        "automation_trigger": automation.get("trigger", "none"),
        "action_plan_schema": action_plan.get("schema"),
        "action_plan_action": action_plan.get("action"),
        "operator_review_required": action_plan.get("operator_review_required"),
        "runtime_mutation_allowed": action_plan.get("runtime_mutation_allowed"),
        "provider_mutation_allowed": False,
        "command_count": len(commands),
        "commands": [],
        "privacy": {
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
            "stored_kv_tensors": False,
            "stored_provider_secret": False,
        },
        "control_boundary": (
            "The sidecar may plan or run Locality evidence commands only. It never "
            "mutates provider runtimes, KV cache state, production routing, or "
            "external GPU allocation."
        ),
    }
    if poll_check_status == "fail":
        return {
            **base,
            "status": "blocked_poll_check_failed",
            "reason": "poll artifacts failed validation before sidecar action",
        }
    if fingerprint in processed_fingerprints:
        return {
            **base,
            "status": "skipped_duplicate",
            "reason": "decision_fingerprint already processed",
        }
    boundary_error = _action_plan_boundary_error(snapshot, action_plan, commands)
    if boundary_error is not None:
        return {
            **base,
            "status": boundary_error[0],
            "reason": boundary_error[1],
        }
    if automation.get("trigger") in {None, "none"} or not commands:
        return {
            **base,
            "status": "skipped_no_action",
            "reason": "automation trigger has no sidecar action commands",
        }
    command_plans = [
        _plan_sidecar_command(command, execute=execute)
        for command in commands
    ]
    if not execute:
        return {
            **base,
            "status": "dry_run_planned",
            "reason": "dry run recorded the safe Locality execution plan",
            "commands": command_plans,
        }
    if action_plan.get("operator_review_required") is True:
        return {
            **base,
            "status": "operator_review_required",
            "reason": "operator review is required before executing this action plan",
            "commands": command_plans,
        }
    executable = [plan for plan in command_plans if plan["status"] == "ready_to_execute"]
    if len(executable) != len(command_plans):
        return {
            **base,
            "status": "blocked_unsafe_action_plan",
            "reason": "one or more templates require placeholders or failed safety checks",
            "commands": command_plans,
        }
    executed_commands = [_execute_sidecar_command(plan) for plan in executable]
    failed = [plan for plan in executed_commands if plan["returncode"] != 0]
    return {
        **base,
        "status": "execution_failed" if failed else "executed",
        "reason": (
            "one or more Locality evidence commands failed"
            if failed
            else "executed concrete safe Locality evidence commands"
        ),
        "commands": executed_commands,
    }


def _action_plan_boundary_error(
    snapshot: dict[str, Any],
    action_plan: dict[str, Any],
    commands: list[str],
) -> tuple[str, str] | None:
    if snapshot.get("schema") != LIVE_CONNECTOR_POLL_SNAPSHOT_SCHEMA:
        return ("blocked_unsafe_action_plan", "snapshot schema is not a connector poll snapshot")
    automation = _dict_value(snapshot.get("automation_hint"))
    trigger = automation.get("trigger")
    if snapshot.get("dry_run_only") is not True:
        return ("blocked_runtime_mutation", "poll snapshot is not dry-run only")
    if snapshot.get("runtime_mutation_allowed") is not False:
        return ("blocked_runtime_mutation", "poll snapshot allows runtime mutation")
    if not _is_decision_fingerprint(snapshot.get("decision_fingerprint")):
        return ("blocked_unsafe_action_plan", "decision_fingerprint is invalid")
    if action_plan.get("schema") != LIVE_CONNECTOR_ACTION_PLAN_SCHEMA:
        return ("blocked_unsafe_action_plan", "action plan schema is missing or invalid")
    if trigger not in _SIDECAR_ACTION_PLAN_ACTIONS:
        return ("blocked_unsafe_action_plan", "automation trigger is invalid")
    if action_plan.get("action") not in _SIDECAR_ACTION_PLAN_ACTIONS:
        return ("blocked_unsafe_action_plan", "action plan action is invalid")
    if action_plan.get("action") != trigger:
        return ("blocked_unsafe_action_plan", "action plan is not trigger-aligned")
    if action_plan.get("runtime_mutation_allowed") is not False:
        return ("blocked_runtime_mutation", "action plan allows runtime mutation")
    if action_plan.get("provider_mutation_allowed", False) is not False:
        return ("blocked_runtime_mutation", "action plan allows provider mutation")
    if action_plan.get("operator_review_required") not in {False, True}:
        return (
            "blocked_unsafe_action_plan",
            "operator_review_required must be a boolean",
        )
    for command in commands:
        safety = _locality_command_safety(command)
        if safety["safe"] is not True:
            return ("blocked_unsafe_action_plan", str(safety["reason"]))
    return None


def _plan_sidecar_command(command: str, *, execute: bool) -> dict[str, Any]:
    safety = _locality_command_safety(command)
    status = "dry_run_planned"
    reason = "safe Locality command template recorded for operator or wrapper execution"
    if safety["safe"] is not True:
        status = "blocked_unsafe"
        reason = str(safety["reason"])
    elif _has_template_placeholder(command):
        status = "placeholder_required"
        reason = "template contains placeholders that require operator-supplied artifacts"
    elif " --watch" in f" {command} ":
        status = "watch_requires_operator"
        reason = "long-running watch templates are recorded, not launched by the sidecar"
    elif execute:
        status = "ready_to_execute"
        reason = "concrete safe Locality command is ready to execute"
    return {
        "command_template": command,
        "locality_subcommand": safety.get("subcommand"),
        "status": status,
        "reason": reason,
        "provider_mutation_allowed": False,
    }


def _execute_sidecar_command(plan: dict[str, Any]) -> dict[str, Any]:
    command = str(plan["command_template"])
    args = _split_command(command)
    if args and args[0] == "locality":
        args = [sys.executable, "-m", "locality.cli", *args[1:]]
    try:
        result = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            **plan,
            "status": "execution_failed",
            "returncode": 1,
            "reason": f"subprocess execution failed: {type(exc).__name__}",
        }
    stdout = result.stdout or ""
    stderr = result.stderr or ""
    return {
        **plan,
        "status": "executed" if result.returncode == 0 else "execution_failed",
        "returncode": result.returncode,
        "stdout_tail": _redacted_command_output_tail(stdout),
        "stderr_tail": _redacted_command_output_tail(stderr),
        "stdout_bytes": len(stdout.encode("utf-8", errors="replace")),
        "stderr_bytes": len(stderr.encode("utf-8", errors="replace")),
    }


def _locality_command_safety(command: str) -> dict[str, Any]:
    if not isinstance(command, str) or not command.strip():
        return {"safe": False, "reason": "empty command template"}
    if _contains_shell_control(command):
        return {"safe": False, "reason": "shell control operators are not allowed"}
    if _contains_credential_like_url(command):
        return {"safe": False, "reason": "credential-like URLs are not allowed"}
    try:
        parts = _split_command(command)
    except ValueError as exc:
        return {"safe": False, "reason": str(exc)}
    if len(parts) < 2 or parts[0] != "locality":
        return {"safe": False, "reason": "command must start with `locality`"}
    subcommand = parts[1]
    if subcommand not in _SAFE_LOCALITY_ACTION_COMMANDS:
        return {
            "safe": False,
            "reason": f"Locality subcommand is not sidecar-approved: {subcommand}",
            "subcommand": subcommand,
        }
    return {"safe": True, "reason": "safe Locality evidence command", "subcommand": subcommand}


def _summarize_sidecar_events(rows: list[dict[str, Any]]) -> dict[str, Any]:
    latest = rows[-1] if rows else {}
    statuses = [_string_value(row.get("status")) for row in rows]
    blocked_count = sum(1 for status in statuses if status and status.startswith("blocked"))
    execution_failed_count = statuses.count("execution_failed")
    return {
        "schema": LIVE_CONNECTOR_SIDECAR_SUMMARY_SCHEMA,
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "status": "fail" if blocked_count or execution_failed_count else "pass",
        "mode": latest.get("mode", "dry-run"),
        "event_count": len(rows),
        "dry_run_planned_count": statuses.count("dry_run_planned"),
        "executed_count": statuses.count("executed"),
        "execution_failed_count": execution_failed_count,
        "duplicate_skip_count": statuses.count("skipped_duplicate"),
        "blocked_count": blocked_count,
        "latest_event": {
            key: latest.get(key)
            for key in (
                "generated_at_utc",
                "mode",
                "decision_fingerprint",
                "status",
                "reason",
                "automation_trigger",
                "action_plan_action",
                "operator_review_required",
                "runtime_mutation_allowed",
                "provider_mutation_allowed",
                "command_count",
                "poll_check_status",
            )
        },
        "processed_decision_fingerprints": sorted(
            {
                str(row.get("decision_fingerprint"))
                for row in rows
                if row.get("status") in _PROCESSED_EVENT_STATUSES
                and isinstance(row.get("decision_fingerprint"), str)
            }
        ),
        "artifacts": dict(_SIDECAR_SUMMARY_ARTIFACTS),
        "privacy": {
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
            "stored_kv_tensors": False,
            "stored_provider_secret": False,
        },
        "control_boundary": (
            "Connector sidecar artifacts are evidence automation only. They may "
            "dedupe poll decisions, record safe Locality command plans, and run "
            "concrete Locality evidence commands when explicitly enabled; they do "
            "not mutate provider/runtime state or promote production policy."
        ),
        "evidence_boundary": (
            "Sidecar decisions are derived from sanitized connector poll artifacts "
            "and remain weaker than a validated/archive-checked evidence packet."
        ),
    }


def _render_sidecar_events_tsv(rows: list[dict[str, Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=_SIDECAR_EVENT_TSV_FIELDS,
        extrasaction="ignore",
        delimiter="\t",
    )
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def _check_sidecar_required_artifacts(sidecar_dir: Path) -> LiveConnectCheck:
    missing = [name for name in _REQUIRED_SIDECAR_ARTIFACTS if not (sidecar_dir / name).exists()]
    if missing:
        return LiveConnectCheck(
            "sidecar_artifacts_present",
            "fail",
            "missing: " + ", ".join(missing),
            "Run `locality connect-sidecar` before validating sidecar artifacts.",
        )
    return LiveConnectCheck(
        "sidecar_artifacts_present",
        "pass",
        f"{len(_REQUIRED_SIDECAR_ARTIFACTS)} sidecar artifacts present",
        "All connector sidecar artifacts are present.",
    )


def _check_sidecar_schemas(
    summary: Any,
    summary_error: str | None,
    events: list[dict[str, Any]],
    events_error: str | None,
) -> LiveConnectCheck:
    failures = []
    if summary_error is not None:
        failures.append(f"sidecar_summary: {summary_error}")
    elif _dict_value(summary).get("schema") != LIVE_CONNECTOR_SIDECAR_SUMMARY_SCHEMA:
        failures.append(f"sidecar_summary.schema={_dict_value(summary).get('schema')!r}")
    if events_error is not None:
        failures.append(f"sidecar_events: {events_error}")
    if not events:
        failures.append("sidecar_events.rows=0")
    for index, row in enumerate(events, 1):
        if row.get("schema") != LIVE_CONNECTOR_SIDECAR_EVENT_SCHEMA:
            failures.append(f"sidecar_events[{index}].schema={row.get('schema')!r}")
            break
    if failures:
        return LiveConnectCheck(
            "sidecar_artifact_schemas",
            "fail",
            "; ".join(failures),
            "Regenerate sidecar artifacts with the current Locality version.",
        )
    return LiveConnectCheck(
        "sidecar_artifact_schemas",
        "pass",
        f"summary and {len(events)} event schemas match",
        "Connector sidecar artifact schemas are valid.",
    )


def _check_sidecar_summary_consistency(
    summary: Any,
    events: list[dict[str, Any]],
    events_error: str | None,
) -> LiveConnectCheck:
    if events_error is not None:
        return LiveConnectCheck(
            "sidecar_summary_consistency",
            "fail",
            events_error,
            "Fix sidecar_events.jsonl.",
        )
    payload = _dict_value(summary)
    failures = []
    statuses = [_string_value(row.get("status")) for row in events]
    blocked_count = sum(
        1 for status in statuses if status and status.startswith("blocked")
    )
    execution_failed_count = statuses.count("execution_failed")
    expected = {
        "event_count": len(events),
        "dry_run_planned_count": statuses.count("dry_run_planned"),
        "executed_count": statuses.count("executed"),
        "execution_failed_count": execution_failed_count,
        "duplicate_skip_count": statuses.count("skipped_duplicate"),
        "blocked_count": blocked_count,
        "status": "fail" if blocked_count or execution_failed_count else "pass",
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            failures.append(f"{key}={payload.get(key)!r}, expected={value!r}")
            break
    latest = events[-1] if events else {}
    if payload.get("mode") != latest.get("mode", "dry-run"):
        failures.append("mode")
    latest_payload = _dict_value(payload.get("latest_event"))
    for key in (
        "generated_at_utc",
        "mode",
        "decision_fingerprint",
        "status",
        "reason",
        "automation_trigger",
        "action_plan_action",
        "operator_review_required",
        "runtime_mutation_allowed",
        "provider_mutation_allowed",
        "command_count",
        "poll_check_status",
    ):
        if latest_payload.get(key) != latest.get(key):
            failures.append(f"latest_event.{key}")
            break
    expected_fingerprints = sorted(
        {
            str(row.get("decision_fingerprint"))
            for row in events
            if row.get("status") in _PROCESSED_EVENT_STATUSES
            and isinstance(row.get("decision_fingerprint"), str)
        }
    )
    if payload.get("processed_decision_fingerprints") != expected_fingerprints:
        failures.append("processed_decision_fingerprints")
    if payload.get("artifacts") != _SIDECAR_SUMMARY_ARTIFACTS:
        failures.append("artifacts")
    if failures:
        return LiveConnectCheck(
            "sidecar_summary_consistency",
            "fail",
            ", ".join(failures),
            "Regenerate sidecar_summary.json from sidecar_events.jsonl.",
        )
    return LiveConnectCheck(
        "sidecar_summary_consistency",
        "pass",
        f"{len(events)} events summarized",
        "Sidecar summary matches the JSONL event log.",
    )


def _check_sidecar_tsv_consistency(
    events: list[dict[str, Any]],
    events_error: str | None,
    tsv_events: list[dict[str, str]],
    tsv_error: str | None,
) -> LiveConnectCheck:
    failures = []
    if events_error is not None:
        failures.append(f"sidecar_events.jsonl: {events_error}")
    if tsv_error is not None:
        failures.append(f"sidecar_events.tsv: {tsv_error}")
    if not failures and len(tsv_events) != len(events):
        failures.append(f"tsv_rows={len(tsv_events)}, expected={len(events)}")
    if not failures:
        for row_index, (event, tsv_event) in enumerate(zip(events, tsv_events), 1):
            for field in _SIDECAR_EVENT_TSV_FIELDS:
                expected = _tsv_value(event.get(field))
                if tsv_event.get(field, "") != expected:
                    failures.append(f"row[{row_index}].{field}")
                    break
            if failures:
                break
    if failures:
        return LiveConnectCheck(
            "sidecar_event_tsv_consistency",
            "fail",
            ", ".join(failures),
            "Regenerate sidecar_events.tsv from sidecar_events.jsonl.",
        )
    return LiveConnectCheck(
        "sidecar_event_tsv_consistency",
        "pass",
        f"{len(events)} TSV rows match JSONL events",
        "Sidecar TSV review artifact matches the JSONL event log.",
    )


def _check_sidecar_control_boundary(
    summary: Any,
    events: list[dict[str, Any]],
) -> LiveConnectCheck:
    failures = []
    if _dict_value(summary).get("control_boundary") in {None, ""}:
        failures.append("summary.control_boundary=missing")
    summary_privacy_failure = _privacy_flags_failure(
        _dict_value(_dict_value(summary).get("privacy")),
    )
    if summary_privacy_failure is not None:
        failures.append(f"summary.privacy.{summary_privacy_failure}")
    for index, row in enumerate(events, 1):
        if not _is_utc_timestamp(row.get("generated_at_utc")):
            failures.append(f"events[{index}].generated_at_utc")
            break
        if not _is_decision_fingerprint(row.get("decision_fingerprint")):
            failures.append(f"events[{index}].decision_fingerprint")
            break
        if row.get("automation_trigger") not in _SIDECAR_ACTION_PLAN_ACTIONS:
            failures.append(f"events[{index}].automation_trigger")
            break
        if row.get("action_plan_action") not in _SIDECAR_ACTION_PLAN_ACTIONS:
            failures.append(f"events[{index}].action_plan_action")
            break
        if row.get("action_plan_action") != row.get("automation_trigger"):
            failures.append(f"events[{index}].action_plan_action")
            break
        if row.get("status") not in _SIDECAR_EVENT_STATUSES:
            failures.append(f"events[{index}].status")
            break
        if row.get("status") in _PROCESSED_EVENT_STATUSES:
            if row.get("snapshot_schema") != LIVE_CONNECTOR_POLL_SNAPSHOT_SCHEMA:
                failures.append(f"events[{index}].snapshot_schema")
                break
            if row.get("action_plan_schema") != LIVE_CONNECTOR_ACTION_PLAN_SCHEMA:
                failures.append(f"events[{index}].action_plan_schema")
                break
        if row.get("provider_mutation_allowed") is not False:
            failures.append(f"events[{index}].provider_mutation_allowed")
            break
        if row.get("runtime_mutation_allowed") is not False:
            failures.append(f"events[{index}].runtime_mutation_allowed")
            break
        event_privacy_failure = _privacy_flags_failure(
            _dict_value(row.get("privacy")),
        )
        if event_privacy_failure is not None:
            failures.append(f"events[{index}].privacy.{event_privacy_failure}")
            break
        raw_commands = row.get("commands")
        if not isinstance(raw_commands, list):
            failures.append(f"events[{index}].commands")
            break
        command_count = row.get("command_count")
        if not isinstance(command_count, int) or isinstance(command_count, bool):
            failures.append(f"events[{index}].command_count")
            break
        if command_count < 0 or (raw_commands and command_count != len(raw_commands)):
            failures.append(f"events[{index}].command_count")
            break
        for command_index, command in enumerate(raw_commands):
            if not isinstance(command, dict):
                failures.append(f"events[{index}].commands[{command_index}]")
                break
            command_payload = command
            if command_payload.get("status") not in _SIDECAR_COMMAND_STATUSES:
                failures.append(f"events[{index}].commands[{command_index}].status")
                break
            reason = command_payload.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                failures.append(f"events[{index}].commands[{command_index}].reason")
                break
            execution_metadata_failure = _command_execution_metadata_failure(
                command_payload
            )
            if execution_metadata_failure is not None:
                failures.append(
                    f"events[{index}].commands[{command_index}]."
                    f"{execution_metadata_failure}"
                )
                break
            command_text = command_payload.get("command_template")
            if not isinstance(command_text, str):
                failures.append(
                    f"events[{index}].commands[{command_index}].command_template"
                )
                break
            safety = _locality_command_safety(command_text)
            if safety["safe"] is not True:
                failures.append(f"events[{index}].command={safety['reason']}")
                break
            if command_payload.get("locality_subcommand") != safety.get("subcommand"):
                failures.append(
                    f"events[{index}].commands[{command_index}].locality_subcommand"
                )
                break
            if command_payload.get("provider_mutation_allowed") is not False:
                failures.append(
                    f"events[{index}].commands[{command_index}].provider_mutation_allowed"
                )
                break
            for output_key in ("stdout_tail", "stderr_tail"):
                if not _command_output_tail_is_redacted(command_payload.get(output_key)):
                    failures.append(f"events[{index}].{output_key}=unredacted")
                    break
            if failures:
                break
        if failures:
            break
    if failures:
        return LiveConnectCheck(
            "sidecar_control_boundary",
            "fail",
            ", ".join(failures),
            "Sidecar artifacts must remain Locality-only and non-mutating.",
        )
    return LiveConnectCheck(
        "sidecar_control_boundary",
        "pass",
        "sidecar events are Locality-only with provider/runtime mutation disabled",
        "Connector sidecar boundary is explicit.",
    )


def _check_sidecar_privacy(summary: Any, events: list[dict[str, Any]]) -> LiveConnectCheck:
    findings: list[str] = []
    for label, payload in (
        ("sidecar_summary.json", summary),
        ("sidecar_events.jsonl", events),
    ):
        findings.extend(_raw_text_and_secret_findings(payload, path=label))
    if findings:
        return LiveConnectCheck(
            "sidecar_raw_text_and_secret_absent",
            "fail",
            "; ".join(findings[:5]),
            "Remove local paths, raw text fields, or secrets and regenerate sidecar artifacts.",
        )
    return LiveConnectCheck(
        "sidecar_raw_text_and_secret_absent",
        "pass",
        "checked sidecar summary and event log",
        "No raw text fields, local paths, or common secret patterns were found.",
    )


def _command_output_tail_is_redacted(value: Any) -> bool:
    return value in {None, "", "<redacted-command-output>"}


def _is_utc_timestamp(value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return False
    return parsed.utcoffset() == timedelta(0)


def _is_decision_fingerprint(value: Any) -> bool:
    return isinstance(value, str) and _DECISION_FINGERPRINT_RE.fullmatch(value) is not None


def _command_execution_metadata_failure(command: dict[str, Any]) -> str | None:
    status = command.get("status")
    if status not in {"executed", "execution_failed"}:
        return None
    returncode = command.get("returncode")
    if not isinstance(returncode, int) or isinstance(returncode, bool):
        return "returncode"
    if status == "executed" and returncode != 0:
        return "returncode"
    if status == "execution_failed" and returncode == 0:
        return "returncode"
    for key in ("stdout_bytes", "stderr_bytes"):
        value = command.get(key)
        if value is None and status == "execution_failed":
            continue
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            return key
    return None


def _privacy_flags_failure(privacy: dict[str, Any]) -> str | None:
    for key in _SIDECAR_PRIVACY_FLAGS:
        if privacy.get(key) is not False:
            return key
    return None


def _write_sidecar_validation_report(
    report: LiveConnectorSidecarValidationReport,
) -> None:
    _write_json_atomic(
        report.outputs["json"],
        live_connector_sidecar_validation_report_to_dict(report),
    )
    _write_text_atomic(
        report.outputs["markdown"],
        render_live_connector_sidecar_validation_markdown(report),
    )


def _load_snapshot(poll_dir: Path) -> dict[str, Any]:
    payload, error = _load_json(poll_dir / "connector_poll_snapshot.json")
    if error is not None:
        raise ValueError(error)
    return _dict_value(payload)


def _load_json(path: Path) -> tuple[Any, str | None]:
    if not path.exists():
        return None, f"missing {path.name}"
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, str(exc)
    if not isinstance(payload, dict):
        return payload, f"{path.name} must contain a JSON object"
    return payload, None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows, error = _read_jsonl_with_error(path)
    if error is not None:
        return []
    return rows


def _read_jsonl_with_error(path: Path) -> tuple[list[dict[str, Any]], str | None]:
    if not path.exists():
        return [], f"missing {path.name}"
    rows: list[dict[str, Any]] = []
    try:
        for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                return [], f"{path.name}:{line_number} must contain a JSON object"
            rows.append(payload)
    except (OSError, json.JSONDecodeError) as exc:
        return [], str(exc)
    return rows, None


def _read_tsv_with_error(path: Path) -> tuple[list[dict[str, str]], str | None]:
    if not path.exists():
        return [], f"missing {path.name}"
    try:
        text = path.read_text(encoding="utf-8-sig")
        reader = csv.DictReader(io.StringIO(text), delimiter="\t")
        if reader.fieldnames != list(_SIDECAR_EVENT_TSV_FIELDS):
            return [], f"{path.name}: unexpected header"
        rows = [
            {key: value or "" for key, value in row.items() if key is not None}
            for row in reader
        ]
    except OSError as exc:
        return [], str(exc)
    return rows, None


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    _write_text_atomic(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _split_command(command: str) -> list[str]:
    try:
        return shlex.split(command, posix=False)
    except ValueError as exc:
        raise ValueError(f"cannot parse command template: {exc}") from exc


def _contains_shell_control(command: str) -> bool:
    return any(token in command for token in (";", "&&", "||", "|", "`", "$("))


def _contains_credential_like_url(command: str) -> bool:
    return "@" in command and "://" in command


def _has_template_placeholder(command: str) -> bool:
    return bool(re.search(r"<[^>]+>", command))


def _dict_value(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list_value(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _string_value(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _tsv_value(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def _format_optional_text(value: Any) -> str:
    if value is None:
        return "n/a"
    return str(value).replace("|", "\\|")


def _escape_table(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def _truncate(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[: limit - 3] + "..."


def _redacted_command_output_tail(value: str) -> str:
    if not value.strip():
        return ""
    return "<redacted-command-output>"
