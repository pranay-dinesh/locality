from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from locality.live_connect import (
    CURRENT_RECOMMENDATION_SCHEMA,
    LIVE_CONNECTOR_ACTION_PLAN_SCHEMA,
    LIVE_CONNECTOR_CONTRACT_SCHEMA,
    LIVE_CONNECTOR_POLL_HISTORY_ROW_SCHEMA,
    LIVE_CONNECTOR_POLL_HISTORY_SUMMARY_SCHEMA,
    LIVE_CONNECTOR_POLL_SNAPSHOT_SCHEMA,
    LIVE_EXPERIMENT_PLAN_SCHEMA,
    LIVE_RUNTIME_CONTROL_STATE_SCHEMA,
    LIVE_VALIDATION_HANDOFF_SCHEMA,
    LIVE_WINDOW_HISTORY_SUMMARY_SCHEMA,
    LIVE_WINDOW_REPORT_SCHEMA,
    _connector_poll_decision_fingerprint,
)
from locality.trace_check import RAW_TEXT_KEYS, SECRET_PATTERNS

LIVE_CONNECT_CHECK_SCHEMA = "locality-live-connect-check-v1"
LIVE_CONNECTOR_POLL_CHECK_SCHEMA = "locality-live-connector-poll-check-v1"
Status = Literal["pass", "warn", "fail"]
LOCAL_PATH_PRIVACY_PATTERNS = (
    r"\b[A-Za-z]:[\\/][^\s`'\")]+",
    r"(?<![A-Za-z0-9_.-])\\\\[^\\/\s`'\"]+[\\/][^\s`'\"]+",
    r"(?<!:)\/(?:Users|home|tmp|private\/var|var\/folders)\/[^\s`'\")]+",
)

_REQUIRED_ARTIFACTS = (
    "live_window_report.json",
    "live_window_report.md",
    "current_recommendation.json",
    "experiment_plan.json",
    "experiment_plan.md",
    "runtime_control_state.json",
    "runtime_control_state.md",
    "connector_contract.json",
    "connector_contract.md",
    "validation_handoff.json",
    "validation_handoff.md",
    "window_history.jsonl",
    "window_history.tsv",
    "window_history_summary.json",
    "window_history_summary.md",
    "current_window/agent_trace.jsonl",
)
_POLL_REQUIRED_ARTIFACTS = (
    "connector_poll_snapshot.json",
    "connector_poll_snapshot.md",
    "connector_poll_history.jsonl",
    "connector_poll_history.tsv",
    "connector_poll_summary.json",
    "connector_poll_summary.md",
)
_POLL_APPROVED_LOCALITY_COMMANDS = {
    "connect-check",
    "connect-validate",
    "connect-archive",
    "connect-archive-check",
    "connect-sidecar-run-archive",
    "connect-sidecar-run-archive-check",
    "connect-poll",
    "connect-poll-check",
}


@dataclass(frozen=True)
class LiveConnectCheck:
    name: str
    status: Status
    evidence: str
    remediation: str


@dataclass(frozen=True)
class LiveConnectValidationReport:
    generated_at_utc: str
    status: Status
    run_dir: Path
    checks: tuple[LiveConnectCheck, ...]
    outputs: dict[str, Path]


@dataclass(frozen=True)
class LiveConnectorPollValidationReport:
    generated_at_utc: str
    status: Status
    poll_dir: Path
    checks: tuple[LiveConnectCheck, ...]
    outputs: dict[str, Path]


def validate_live_connect_run(
    *,
    run_dir: Path,
    out_dir: Path | None = None,
) -> LiveConnectValidationReport:
    """Validate a Locality Connect run before sharing or trusting policy claims."""

    if not run_dir.exists() or not run_dir.is_dir():
        raise ValueError(f"live connect run directory not found: {run_dir}")
    output_dir = out_dir or run_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    live_report, live_report_error = _load_json(run_dir / "live_window_report.json")
    recommendation, recommendation_error = _load_json(
        run_dir / "current_recommendation.json"
    )
    experiment_plan, experiment_plan_error = _load_json(run_dir / "experiment_plan.json")
    runtime_control_state, runtime_control_state_error = _load_json(
        run_dir / "runtime_control_state.json"
    )
    connector_contract, connector_contract_error = _load_json(
        run_dir / "connector_contract.json"
    )
    handoff, handoff_error = _load_json(run_dir / "validation_handoff.json")
    history, history_error = _load_json(run_dir / "window_history_summary.json")
    history_rows, history_rows_error = _read_jsonl(run_dir / "window_history.jsonl")

    checks = (
        _check_required_artifacts(run_dir),
        _check_artifact_schemas(
            live_report,
            live_report_error,
            recommendation,
            recommendation_error,
            experiment_plan,
            experiment_plan_error,
            runtime_control_state,
            runtime_control_state_error,
            connector_contract,
            connector_contract_error,
            handoff,
            handoff_error,
            history,
            history_error,
        ),
        _check_dry_run_boundary(
            live_report,
            recommendation,
            experiment_plan,
            runtime_control_state,
            connector_contract,
            handoff,
        ),
        _check_connector_control_boundary(
            recommendation,
            runtime_control_state,
            connector_contract,
        ),
        _check_optimization_hypothesis(recommendation),
        _check_experiment_plan(recommendation, experiment_plan, handoff),
        _check_privacy_boundary(
            live_report,
            experiment_plan,
            runtime_control_state,
            connector_contract,
            handoff,
        ),
        _check_raw_text_and_secret_absence(
            {
                "live_window_report.json": live_report,
                "current_recommendation.json": recommendation,
                "experiment_plan.json": experiment_plan,
                "runtime_control_state.json": runtime_control_state,
                "connector_contract.json": connector_contract,
                "validation_handoff.json": handoff,
                "window_history_summary.json": history,
            }
        ),
        _check_recommendation_consistency(live_report, recommendation),
        _check_readiness_consistency(live_report, recommendation, handoff),
        _check_provider_context_consistency(
            live_report,
            experiment_plan,
            runtime_control_state,
            connector_contract,
            handoff,
        ),
        _check_history_consistency(history, history_rows, history_rows_error),
        _check_handoff_commands(handoff),
        _check_claim_stability(handoff),
    )
    status = _rollup_status(checks)
    report = LiveConnectValidationReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=status,
        run_dir=run_dir,
        checks=checks,
        outputs={
            "json": output_dir / "live_connect_check.json",
            "markdown": output_dir / "live_connect_check.md",
        },
    )
    _write_live_connect_validation_report(report)
    return report


def validate_live_connector_poll(
    *,
    poll_dir: Path,
    out_dir: Path | None = None,
) -> LiveConnectorPollValidationReport:
    """Validate connector-poll artifacts before using wrapper automation hints."""

    if not poll_dir.exists() or not poll_dir.is_dir():
        raise ValueError(f"connector poll directory not found: {poll_dir}")
    output_dir = out_dir or poll_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    snapshot, snapshot_error = _load_json(poll_dir / "connector_poll_snapshot.json")
    summary, summary_error = _load_json(poll_dir / "connector_poll_summary.json")
    history_rows, history_rows_error = _read_jsonl(
        poll_dir / "connector_poll_history.jsonl"
    )
    checks = (
        _check_poll_required_artifacts(poll_dir),
        _check_poll_artifact_schemas(
            snapshot=snapshot,
            snapshot_error=snapshot_error,
            summary=summary,
            summary_error=summary_error,
            history_rows=history_rows,
            history_rows_error=history_rows_error,
        ),
        _check_poll_dry_run_boundary(snapshot),
        _check_poll_action_plan_boundary(snapshot),
        _check_poll_fingerprint_consistency(snapshot, history_rows, history_rows_error),
        _check_poll_history_consistency(summary, history_rows, history_rows_error),
        _check_poll_privacy(snapshot, summary, history_rows),
    )
    report = LiveConnectorPollValidationReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=_rollup_status(checks),
        poll_dir=poll_dir,
        checks=checks,
        outputs={
            "json": output_dir / "connector_poll_check.json",
            "markdown": output_dir / "connector_poll_check.md",
        },
    )
    _write_connector_poll_validation_report(report)
    return report


def live_connect_validation_report_to_dict(
    report: LiveConnectValidationReport,
) -> dict[str, Any]:
    return {
        "schema": LIVE_CONNECT_CHECK_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "run_dir": _shareable_path_label(
            report.run_dir,
            placeholder="<redacted-live-connect-run>",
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


def live_connector_poll_validation_report_to_dict(
    report: LiveConnectorPollValidationReport,
) -> dict[str, Any]:
    return {
        "schema": LIVE_CONNECTOR_POLL_CHECK_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "poll_dir": _shareable_path_label(
            report.poll_dir,
            placeholder="<redacted-connector-poll-dir>",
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


def render_live_connect_validation_markdown(
    report: LiveConnectValidationReport,
) -> str:
    lines = [
        "# Locality Connect Check",
        "",
        f"Status: `{report.status}`",
        "Run directory: `"
        + _shareable_path_label(
            report.run_dir,
            placeholder="<redacted-live-connect-run>",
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


def render_live_connector_poll_validation_markdown(
    report: LiveConnectorPollValidationReport,
) -> str:
    lines = [
        "# Locality Connector Poll Check",
        "",
        f"Status: `{report.status}`",
        "Poll directory: `"
        + _shareable_path_label(
            report.poll_dir,
            placeholder="<redacted-connector-poll-dir>",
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


def _check_required_artifacts(run_dir: Path) -> LiveConnectCheck:
    missing = [name for name in _REQUIRED_ARTIFACTS if not (run_dir / name).exists()]
    if missing:
        return _check(
            "required_artifacts_present",
            "fail",
            "missing: " + ", ".join(missing),
            "Run `locality connect` until the current live-window artifacts are written.",
        )
    return _check(
        "required_artifacts_present",
        "pass",
        f"{len(_REQUIRED_ARTIFACTS)} artifacts present",
        "All required live connector artifacts are present.",
    )


def _check_poll_required_artifacts(poll_dir: Path) -> LiveConnectCheck:
    missing = [name for name in _POLL_REQUIRED_ARTIFACTS if not (poll_dir / name).exists()]
    if missing:
        return _check(
            "poll_artifacts_present",
            "fail",
            "missing: " + ", ".join(missing),
            "Run `locality connect-poll --watch` or regenerate the poll directory.",
        )
    return _check(
        "poll_artifacts_present",
        "pass",
        f"{len(_POLL_REQUIRED_ARTIFACTS)} poll artifacts present",
        "All connector poll artifacts are present.",
    )


def _check_artifact_schemas(
    live_report: Any,
    live_report_error: str | None,
    recommendation: Any,
    recommendation_error: str | None,
    experiment_plan: Any,
    experiment_plan_error: str | None,
    runtime_control_state: Any,
    runtime_control_state_error: str | None,
    connector_contract: Any,
    connector_contract_error: str | None,
    handoff: Any,
    handoff_error: str | None,
    history: Any,
    history_error: str | None,
) -> LiveConnectCheck:
    failures = []
    for label, payload, error, schema in (
        ("live_window_report", live_report, live_report_error, LIVE_WINDOW_REPORT_SCHEMA),
        (
            "current_recommendation",
            recommendation,
            recommendation_error,
            CURRENT_RECOMMENDATION_SCHEMA,
        ),
        (
            "experiment_plan",
            experiment_plan,
            experiment_plan_error,
            LIVE_EXPERIMENT_PLAN_SCHEMA,
        ),
        (
            "runtime_control_state",
            runtime_control_state,
            runtime_control_state_error,
            LIVE_RUNTIME_CONTROL_STATE_SCHEMA,
        ),
        (
            "connector_contract",
            connector_contract,
            connector_contract_error,
            LIVE_CONNECTOR_CONTRACT_SCHEMA,
        ),
        (
            "validation_handoff",
            handoff,
            handoff_error,
            LIVE_VALIDATION_HANDOFF_SCHEMA,
        ),
        (
            "window_history_summary",
            history,
            history_error,
            LIVE_WINDOW_HISTORY_SUMMARY_SCHEMA,
        ),
    ):
        if error is not None:
            failures.append(f"{label}: {error}")
            continue
        if _dict_value(payload).get("schema") != schema:
            failures.append(f"{label}.schema={_dict_value(payload).get('schema')!r}")
    if failures:
        return _check(
            "artifact_schemas",
            "fail",
            "; ".join(failures),
            "Regenerate the run with the current Locality connector.",
        )
    return _check(
        "artifact_schemas",
        "pass",
        (
            "live report, recommendation, experiment plan, runtime control, "
            "connector contract, handoff, and history schemas match"
        ),
        "Artifact schemas are valid.",
    )


def _check_poll_artifact_schemas(
    *,
    snapshot: Any,
    snapshot_error: str | None,
    summary: Any,
    summary_error: str | None,
    history_rows: list[dict[str, Any]],
    history_rows_error: str | None,
) -> LiveConnectCheck:
    failures = []
    for label, payload, error, schema in (
        ("connector_poll_snapshot", snapshot, snapshot_error, LIVE_CONNECTOR_POLL_SNAPSHOT_SCHEMA),
        (
            "connector_poll_summary",
            summary,
            summary_error,
            LIVE_CONNECTOR_POLL_HISTORY_SUMMARY_SCHEMA,
        ),
    ):
        if error is not None:
            failures.append(f"{label}: {error}")
            continue
        if _dict_value(payload).get("schema") != schema:
            failures.append(f"{label}.schema={_dict_value(payload).get('schema')!r}")
    if history_rows_error is not None:
        failures.append(f"connector_poll_history: {history_rows_error}")
    if not history_rows:
        failures.append("connector_poll_history.rows=0")
    for index, row in enumerate(history_rows, 1):
        if row.get("schema") != LIVE_CONNECTOR_POLL_HISTORY_ROW_SCHEMA:
            failures.append(f"connector_poll_history[{index}].schema={row.get('schema')!r}")
            break
    if failures:
        return _check(
            "poll_artifact_schemas",
            "fail",
            "; ".join(failures),
            "Regenerate connector poll artifacts with the current Locality version.",
        )
    return _check(
        "poll_artifact_schemas",
        "pass",
        f"snapshot, summary, and {len(history_rows)} history row schemas match",
        "Connector poll artifact schemas are valid.",
    )


def _check_dry_run_boundary(
    live_report: Any,
    recommendation: Any,
    experiment_plan: Any,
    runtime_control_state: Any,
    connector_contract: Any,
    handoff: Any,
) -> LiveConnectCheck:
    failures = []
    for label, payload in (
        ("live_window_report", live_report),
        ("current_recommendation", recommendation),
        ("experiment_plan", experiment_plan),
        ("runtime_control_state", runtime_control_state),
        ("connector_contract", connector_contract),
        ("validation_handoff", handoff),
    ):
        if _dict_value(payload).get("dry_run_only") is not True:
            failures.append(label)
    if failures:
        return _check(
            "dry_run_boundary",
            "fail",
            "dry_run_only missing/false: " + ", ".join(failures),
            "Live connector artifacts must remain advisory unless a future mutating mode is explicit.",
        )
    return _check(
        "dry_run_boundary",
        "pass",
        "all live connector artifacts are dry-run advisory",
        "Dry-run boundary is explicit.",
    )


def _check_poll_dry_run_boundary(snapshot: Any) -> LiveConnectCheck:
    payload = _dict_value(snapshot)
    privacy = _dict_value(payload.get("privacy"))
    failures = []
    if payload.get("dry_run_only") is not True:
        failures.append(f"dry_run_only={payload.get('dry_run_only')!r}")
    if payload.get("runtime_mutation_allowed") is not False:
        failures.append(
            f"runtime_mutation_allowed={payload.get('runtime_mutation_allowed')!r}"
        )
    for key in (
        "stored_prompt_text",
        "stored_completion_text",
        "stored_tool_output",
        "stored_kv_tensors",
    ):
        if privacy.get(key) is not False:
            failures.append(f"privacy.{key}={privacy.get(key)!r}")
    if failures:
        return _check(
            "poll_control_boundary",
            "fail",
            ", ".join(failures),
            "Regenerate poll artifacts; poll snapshots must remain non-mutating.",
        )
    return _check(
        "poll_control_boundary",
        "pass",
        "dry-run snapshot with no runtime mutation or raw artifact storage flags",
        "Poll control boundary is explicit.",
    )


def _check_poll_action_plan_boundary(snapshot: Any) -> LiveConnectCheck:
    payload = _dict_value(snapshot)
    automation = _dict_value(payload.get("automation_hint"))
    action_plan = _dict_value(automation.get("action_plan"))
    failures = []
    if not action_plan:
        failures.append("automation_hint.action_plan=missing")
    else:
        if action_plan.get("schema") != LIVE_CONNECTOR_ACTION_PLAN_SCHEMA:
            failures.append(f"schema={action_plan.get('schema')!r}")
        if action_plan.get("runtime_mutation_allowed") is not False:
            failures.append(
                "runtime_mutation_allowed="
                f"{action_plan.get('runtime_mutation_allowed')!r}"
            )
        if action_plan.get("provider_mutation_allowed", False) is not False:
            failures.append(
                "provider_mutation_allowed="
                f"{action_plan.get('provider_mutation_allowed')!r}"
            )
        if action_plan.get("operator_review_required") not in {False, True}:
            failures.append(
                "operator_review_required="
                f"{action_plan.get('operator_review_required')!r}"
            )
        if action_plan.get("action") != automation.get("trigger"):
            failures.append("action!=automation_hint.trigger")
        if action_plan.get("allowed_next_action") != automation.get(
            "allowed_next_action"
        ):
            failures.append("allowed_next_action")
        for index, command in enumerate(_list_value(action_plan.get("command_templates"))):
            safety_error = _poll_action_command_error(command)
            if safety_error is not None:
                failures.append(f"command_templates[{index}].{safety_error}")
    if failures:
        return _check(
            "poll_action_plan_boundary",
            "fail",
            ", ".join(failures),
            "Regenerate poll artifacts; action plans must remain Locality-only advice.",
        )
    return _check(
        "poll_action_plan_boundary",
        "pass",
        "action plan is advisory, Locality-only, and trigger-aligned",
        "Poll action plan boundary is explicit.",
    )


def _poll_action_command_error(command: Any) -> str | None:
    if not isinstance(command, str) or not command.strip():
        return "empty"
    if _contains_shell_control(command):
        return "shell_control"
    if _contains_credential_like_url(command):
        return "credential_like_url"
    try:
        parts = shlex.split(command, posix=False)
    except ValueError:
        return "parse_error"
    if len(parts) < 2 or parts[0] != "locality":
        return "non_locality_command"
    subcommand = parts[1]
    if subcommand not in _POLL_APPROVED_LOCALITY_COMMANDS:
        return f"unapproved_subcommand={subcommand}"
    return None


def _contains_shell_control(command: str) -> bool:
    return any(token in command for token in (";", "&&", "||", "|", "`", "$("))


def _contains_credential_like_url(command: str) -> bool:
    return "@" in command and "://" in command


def _check_poll_fingerprint_consistency(
    snapshot: Any,
    history_rows: list[dict[str, Any]],
    history_rows_error: str | None,
) -> LiveConnectCheck:
    if history_rows_error is not None:
        return _check(
            "poll_decision_fingerprints",
            "fail",
            history_rows_error,
            "Fix connector_poll_history.jsonl before trusting automation hints.",
        )
    payload = _dict_value(snapshot)
    expected = _connector_poll_decision_fingerprint(
        provider_context=_dict_value(payload.get("provider_context")),
        current_state=_dict_value(payload.get("current_state")),
        wrapper_behavior=_dict_value(payload.get("wrapper_behavior")),
    )
    failures = []
    actual = payload.get("decision_fingerprint")
    if actual != expected:
        failures.append("snapshot.decision_fingerprint_mismatch")
    previous_fingerprint: str | None = None
    for index, row in enumerate(history_rows, 1):
        fingerprint = row.get("decision_fingerprint")
        if not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
            failures.append(f"history[{index}].decision_fingerprint")
            break
        expected_changed = previous_fingerprint is not None and fingerprint != previous_fingerprint
        if row.get("previous_decision_fingerprint") != previous_fingerprint:
            failures.append(f"history[{index}].previous_decision_fingerprint")
            break
        if row.get("decision_changed") is not expected_changed:
            failures.append(f"history[{index}].decision_changed")
            break
        expected_event = "decision_changed" if expected_changed else "sample"
        if row.get("event") != expected_event:
            failures.append(f"history[{index}].event={row.get('event')!r}")
            break
        trigger = row.get("automation_trigger")
        expected_automation_event = trigger != "none" and (
            previous_fingerprint is None or expected_changed
        )
        if row.get("automation_event") is not expected_automation_event:
            failures.append(f"history[{index}].automation_event")
            break
        previous_fingerprint = fingerprint
    if history_rows and history_rows[-1].get("decision_fingerprint") != actual:
        failures.append("latest_history_snapshot_fingerprint_mismatch")
    if failures:
        return _check(
            "poll_decision_fingerprints",
            "fail",
            ", ".join(failures),
            "Regenerate poll artifacts; decision fingerprints or change events are inconsistent.",
        )
    return _check(
        "poll_decision_fingerprints",
        "pass",
        f"{len(history_rows)} fingerprint rows verified",
        "Decision fingerprints and change events are consistent.",
    )


def _check_poll_history_consistency(
    summary: Any,
    history_rows: list[dict[str, Any]],
    history_rows_error: str | None,
) -> LiveConnectCheck:
    if history_rows_error is not None:
        return _check(
            "poll_history_consistency",
            "fail",
            history_rows_error,
            "Fix connector_poll_history.jsonl.",
        )
    payload = _dict_value(summary)
    failures = []
    if _optional_int(payload.get("poll_count")) != len(history_rows):
        failures.append(
            f"poll_count={payload.get('poll_count')!r}, rows={len(history_rows)}"
        )
    state_counts = _count_values(row.get("state") for row in history_rows)
    action_counts = _count_values(row.get("allowed_next_action") for row in history_rows)
    if _dict_value(payload.get("state_counts")) != state_counts:
        failures.append("state_counts")
    if _dict_value(payload.get("allowed_next_action_counts")) != action_counts:
        failures.append("allowed_next_action_counts")
    decision_change_count = sum(
        1 for row in history_rows if row.get("decision_changed") is True
    )
    automation_event_count = sum(
        1 for row in history_rows if row.get("automation_event") is True
    )
    if _optional_int(payload.get("decision_change_count")) != decision_change_count:
        failures.append("decision_change_count")
    if _optional_int(payload.get("automation_event_count")) != automation_event_count:
        failures.append("automation_event_count")
    latest = history_rows[-1] if history_rows else {}
    latest_payload = _dict_value(payload.get("latest_poll"))
    for key in (
        "decision_fingerprint",
        "event",
        "state",
        "allowed_next_action",
        "primary_action",
        "automation_trigger",
        "automation_event",
        "action_plan_action",
        "action_plan_command_count",
        "action_plan_runtime_mutation_allowed",
        "candidate_replay_policy",
        "selected_label",
        "selected_replay_policy",
    ):
        if latest_payload.get(key) != latest.get(key):
            failures.append(f"latest_poll.{key}")
            break
    latest_automation = _dict_value(payload.get("latest_automation"))
    if latest_automation.get("trigger") != latest.get("automation_trigger"):
        failures.append("latest_automation.trigger")
    if failures:
        return _check(
            "poll_history_consistency",
            "fail",
            ", ".join(failures),
            "Regenerate connector poll summary from the JSONL history.",
        )
    return _check(
        "poll_history_consistency",
        "pass",
        f"{len(history_rows)} rows, {decision_change_count} decision changes",
        "Poll summary matches connector_poll_history.jsonl.",
    )


def _check_poll_privacy(
    snapshot: Any,
    summary: Any,
    history_rows: list[dict[str, Any]],
) -> LiveConnectCheck:
    findings: list[str] = []
    for label, payload in (
        ("connector_poll_snapshot.json", snapshot),
        ("connector_poll_summary.json", summary),
        ("connector_poll_history.jsonl", history_rows),
    ):
        findings.extend(_raw_text_and_secret_findings(payload, path=label))
    if findings:
        return _check(
            "poll_raw_text_and_secret_absent",
            "fail",
            "; ".join(findings[:5]),
            "Remove raw text, local paths, or secrets and regenerate poll artifacts.",
        )
    return _check(
        "poll_raw_text_and_secret_absent",
        "pass",
        "checked poll snapshot, summary, and history rows",
        "No raw text fields, local paths, or common secret patterns were found.",
    )


def _check_connector_control_boundary(
    recommendation: Any,
    runtime_control_state: Any,
    connector_contract: Any,
) -> LiveConnectCheck:
    control = _dict_value(_dict_value(recommendation).get("connector_control"))
    runtime_state = _dict_value(runtime_control_state)
    contract = _dict_value(connector_contract)
    contract_state = _dict_value(contract.get("current_state"))
    contract_behavior = _dict_value(contract.get("wrapper_behavior"))
    failures = []
    if control.get("runtime_mutation_allowed") is not False:
        failures.append(
            f"runtime_mutation_allowed={control.get('runtime_mutation_allowed')!r}"
        )
    if runtime_state.get("runtime_mutation_allowed") is not False:
        failures.append(
            "runtime_control_state.runtime_mutation_allowed="
            f"{runtime_state.get('runtime_mutation_allowed')!r}"
        )
    if contract.get("runtime_mutation_allowed") is not False:
        failures.append(
            "connector_contract.runtime_mutation_allowed="
            f"{contract.get('runtime_mutation_allowed')!r}"
        )
    allowed_next_action = control.get("allowed_next_action")
    if allowed_next_action not in {
        "continue_observing",
        "collect_controlled_validation",
        "fix_window",
    }:
        failures.append(f"allowed_next_action={allowed_next_action!r}")
    runtime_allowed_next_action = runtime_state.get("allowed_next_action")
    if runtime_allowed_next_action not in {
        "continue_observing",
        "continue_observing_until_stable",
        "collect_controlled_validation",
        "collect_followup_validation",
        "prepare_operator_review",
        "revert_external_candidate",
        "fix_window",
    }:
        failures.append(
            f"runtime_control_state.allowed_next_action={runtime_allowed_next_action!r}"
        )
    if runtime_state.get("state") not in {
        "observing",
        "stabilizing",
        "validation-ready",
        "hold",
        "validated",
        "rollback-required",
        "blocked",
    }:
        failures.append(f"runtime_control_state.state={runtime_state.get('state')!r}")
    if contract_state.get("state") != runtime_state.get("state"):
        failures.append(
            "connector_contract.current_state="
            f"{contract_state.get('state')!r}, runtime_state={runtime_state.get('state')!r}"
        )
    if contract_state.get("allowed_next_action") != runtime_state.get(
        "allowed_next_action"
    ):
        failures.append("connector_contract.allowed_next_action_mismatch")
    for field_name in (
        "candidate",
        "plan_candidate",
        "selected_candidate",
        "validation_history",
    ):
        if _dict_value(contract_state.get(field_name)) != _dict_value(
            runtime_state.get(field_name)
        ):
            failures.append(f"connector_contract.{field_name}_mismatch")
    selected_candidate = _dict_value(runtime_state.get("selected_candidate"))
    validation_history = _dict_value(runtime_state.get("validation_history"))
    if selected_candidate:
        if selected_candidate.get("label") != validation_history.get("selected_label"):
            failures.append("runtime_control_state.selected_candidate_label_mismatch")
        if selected_candidate.get("replay_policy") != validation_history.get(
            "selected_replay_policy"
        ):
            failures.append("runtime_control_state.selected_candidate_policy_mismatch")
    if not isinstance(contract_behavior.get("primary_action"), str):
        failures.append("connector_contract.wrapper_behavior.primary_action=missing")
    if not isinstance(control.get("control_boundary"), str) or not control.get(
        "control_boundary"
    ):
        failures.append("control_boundary=missing")
    if not isinstance(runtime_state.get("control_boundary"), str) or not runtime_state.get(
        "control_boundary"
    ):
        failures.append("runtime_control_state.control_boundary=missing")
    if not isinstance(contract.get("control_boundary"), str) or not contract.get(
        "control_boundary"
    ):
        failures.append("connector_contract.control_boundary=missing")
    if failures:
        return _check(
            "connector_control_boundary",
            "fail",
            ", ".join(failures),
            "Regenerate the recommendation; live connector artifacts must stay observe/report/validate only.",
        )
    return _check(
        "connector_control_boundary",
        "pass",
        (
            f"allowed_next_action={allowed_next_action}, "
            f"runtime_state={runtime_state.get('state')}, "
            f"contract={contract_behavior.get('primary_action')}"
        ),
        "Connector control boundary is explicit and non-mutating.",
    )


def _check_optimization_hypothesis(recommendation: Any) -> LiveConnectCheck:
    recommendation_payload = _dict_value(recommendation)
    recommendation_status = recommendation_payload.get("status")
    hypothesis = _dict_value(recommendation_payload.get("optimization_hypothesis"))
    hypothesis_status = hypothesis.get("status")
    if not hypothesis:
        return _check(
            "optimization_hypothesis_present",
            "fail",
            "missing optimization_hypothesis",
            "Regenerate current_recommendation.json with the current connector.",
        )
    if recommendation_status == "ready":
        primary_signals = _dict_value(hypothesis.get("primary_signals"))
        deltas = _dict_value(hypothesis.get("predicted_deltas_vs_best_baseline"))
        failures = []
        if hypothesis_status != "present":
            failures.append(f"status={hypothesis_status!r}")
        if not primary_signals:
            failures.append("primary_signals=missing")
        if not deltas:
            failures.append("predicted_deltas_vs_best_baseline=missing")
        if failures:
            return _check(
                "optimization_hypothesis_present",
                "fail",
                ", ".join(failures),
                "Regenerate the ready recommendation so it carries its phase/waste rationale.",
            )
        return _check(
            "optimization_hypothesis_present",
            "pass",
            f"status={hypothesis_status}, signals={len(primary_signals)}",
            "Ready recommendation carries a compact optimization hypothesis.",
        )
    if hypothesis_status != "unavailable":
        return _check(
            "optimization_hypothesis_present",
            "fail",
            f"recommendation={recommendation_status!r}, hypothesis={hypothesis_status!r}",
            "Non-ready recommendations should mark optimization_hypothesis unavailable.",
        )
    return _check(
        "optimization_hypothesis_present",
        "pass",
        f"status={hypothesis_status}",
        "Non-ready recommendation correctly withholds optimization claims.",
    )


def _check_experiment_plan(
    recommendation: Any,
    experiment_plan: Any,
    handoff: Any,
) -> LiveConnectCheck:
    recommendation_payload = _dict_value(recommendation)
    recommendation_status = recommendation_payload.get("status")
    plan = _dict_value(experiment_plan)
    recommendation_plan = _dict_value(recommendation_payload.get("experiment_plan"))
    handoff_plan = _dict_value(_dict_value(handoff).get("experiment_plan"))
    failures = []
    if not plan:
        failures.append("experiment_plan=missing")
    if recommendation_plan != plan:
        failures.append("current_recommendation.experiment_plan_mismatch")
    if handoff_plan != plan:
        failures.append("validation_handoff.experiment_plan_mismatch")
    if plan.get("dry_run_only") is not True:
        failures.append(f"dry_run_only={plan.get('dry_run_only')!r}")
    if plan.get("plan_type") != "controlled_live_policy_comparison":
        failures.append(f"plan_type={plan.get('plan_type')!r}")
    if recommendation_status == "ready":
        baseline_labels = {
            item.get("label")
            for item in _list_value(plan.get("trial_arms"))
            if isinstance(item, dict) and item.get("role") == "baseline"
        }
        success_metrics = [
            item for item in _list_value(plan.get("success_metrics")) if isinstance(item, dict)
        ]
        guardrails = [
            item for item in _list_value(plan.get("guardrails")) if isinstance(item, dict)
        ]
        if plan.get("status") != "ready":
            failures.append(f"status={plan.get('status')!r}")
        if not _dict_value(plan.get("candidate")):
            failures.append("candidate=missing")
        if not {"round-robin", "session-affinity"}.issubset(baseline_labels):
            failures.append("baseline_arms=missing")
        if not any(item.get("primary") is True for item in success_metrics):
            failures.append("primary_success_metrics=missing")
        if not guardrails:
            failures.append("guardrails=missing")
        promotion_gate = _dict_value(plan.get("promotion_gate"))
        if promotion_gate.get("human_review_required") is not True:
            failures.append("human_review_required=missing")
    elif plan.get("status") not in {"collecting", "blocked"}:
        failures.append(f"status={plan.get('status')!r}")
    if failures:
        return _check(
            "experiment_plan_boundary",
            "fail",
            ", ".join(failures),
            "Regenerate experiment_plan.json with the current connector refresh.",
        )
    return _check(
        "experiment_plan_boundary",
        "pass",
        f"status={plan.get('status')}, arms={len(_list_value(plan.get('trial_arms')))}",
        "Experiment plan is dry-run, controlled, and consistent across artifacts.",
    )


def _check_privacy_boundary(
    live_report: Any,
    experiment_plan: Any,
    runtime_control_state: Any,
    connector_contract: Any,
    handoff: Any,
) -> LiveConnectCheck:
    failures = []
    for label, payload in (
        ("live_window_report", live_report),
        ("experiment_plan", experiment_plan),
        ("runtime_control_state", runtime_control_state),
        ("connector_contract", connector_contract),
        ("validation_handoff", handoff),
    ):
        privacy = _dict_value(_dict_value(payload).get("privacy"))
        for key in (
            "stored_prompt_text",
            "stored_completion_text",
            "stored_tool_output",
        ):
            if privacy.get(key) is not False:
                failures.append(f"{label}.{key}={privacy.get(key)!r}")
    if failures:
        return _check(
            "privacy_boundary",
            "fail",
            ", ".join(failures),
            "Do not share live connector artifacts until privacy flags are false.",
        )
    return _check(
        "privacy_boundary",
        "pass",
        "prompt/completion/tool-output storage flags are false",
        "Privacy boundary is explicit.",
    )


def _check_raw_text_and_secret_absence(
    artifacts: dict[str, Any],
) -> LiveConnectCheck:
    findings: list[str] = []
    for artifact_name, payload in artifacts.items():
        findings.extend(
            _raw_text_and_secret_findings(
                payload,
                path=artifact_name,
            )
        )
    if findings:
        return _check(
            "raw_text_and_secret_absent",
            "fail",
            "; ".join(findings[:5]),
            "Remove raw text fields or secrets and regenerate the connector artifacts.",
        )
    return _check(
        "raw_text_and_secret_absent",
        "pass",
        (
            "checked live report, recommendation, experiment plan, runtime control, "
            "connector contract, handoff, and history summary"
        ),
        "No raw text fields, local paths, or common secret patterns were found.",
    )


def _check_recommendation_consistency(
    live_report: Any,
    recommendation: Any,
) -> LiveConnectCheck:
    current = _dict_value(_dict_value(live_report).get("current_recommendation"))
    recommendation_status = _dict_value(recommendation).get("status")
    report_status = current.get("status")
    if recommendation_status != report_status:
        return _check(
            "recommendation_consistency",
            "fail",
            f"report={report_status!r}, current_recommendation={recommendation_status!r}",
            "Regenerate live connector artifacts so report and recommendation match.",
        )
    policy = _dict_value(recommendation).get("policy")
    policy_label = _dict_value(policy).get("label") if isinstance(policy, dict) else None
    return _check(
        "recommendation_consistency",
        "pass",
        f"status={recommendation_status}, policy={policy_label or 'none'}",
        "Recommendation and report agree.",
    )


def _check_readiness_consistency(
    live_report: Any,
    recommendation: Any,
    handoff: Any,
) -> LiveConnectCheck:
    report_readiness = _dict_value(_dict_value(live_report).get("validation_readiness"))
    recommendation_readiness = _dict_value(
        _dict_value(recommendation).get("validation_readiness")
    )
    handoff_payload = _dict_value(handoff)
    values = {
        "report": report_readiness.get("claim_readiness"),
        "recommendation": recommendation_readiness.get("claim_readiness"),
        "handoff": handoff_payload.get("claim_readiness"),
    }
    if len(set(values.values())) != 1:
        return _check(
            "readiness_consistency",
            "fail",
            ", ".join(f"{key}={value!r}" for key, value in values.items()),
            "Regenerate artifacts from one connector refresh.",
        )
    return _check(
        "readiness_consistency",
        "pass",
        f"claim_readiness={values['report']}",
        "Readiness is consistent across live artifacts.",
    )


def _check_provider_context_consistency(
    live_report: Any,
    experiment_plan: Any,
    runtime_control_state: Any,
    connector_contract: Any,
    handoff: Any,
) -> LiveConnectCheck:
    report_context = _dict_value(_dict_value(live_report).get("provider_context"))
    plan_context = _dict_value(_dict_value(experiment_plan).get("provider_context"))
    control_context = _dict_value(
        _dict_value(runtime_control_state).get("provider_context")
    )
    contract_context = _dict_value(_dict_value(connector_contract).get("provider_context"))
    handoff_context = _dict_value(_dict_value(handoff).get("provider_context"))
    if (
        report_context != plan_context
        or report_context != control_context
        or report_context != contract_context
        or report_context != handoff_context
    ):
        return _check(
            "provider_context_consistency",
            "fail",
            (
                "live_report.provider_context does not match experiment_plan "
                "runtime_control_state, connector_contract, and "
                "validation_handoff provider_context"
            ),
            "Regenerate live connector artifacts from one refresh.",
        )
    label = report_context.get("provider_label") or "n/a"
    accelerator = report_context.get("accelerator_label") or "n/a"
    return _check(
        "provider_context_consistency",
        "pass",
        f"provider={label}, accelerator={accelerator}",
        "Provider context labels are consistent across live artifacts.",
    )


def _check_history_consistency(
    history: Any,
    history_rows: list[dict[str, Any]],
    history_rows_error: str | None,
) -> LiveConnectCheck:
    if history_rows_error is not None:
        return _check(
            "history_consistency",
            "fail",
            history_rows_error,
            "Fix or regenerate window_history.jsonl.",
        )
    window_count = _optional_int(_dict_value(history).get("window_count"))
    if window_count != len(history_rows):
        return _check(
            "history_consistency",
            "fail",
            f"summary={window_count}, jsonl_rows={len(history_rows)}",
            "Regenerate the history summary from connector refresh artifacts.",
        )
    return _check(
        "history_consistency",
        "pass",
        f"{len(history_rows)} history rows",
        "History summary matches window_history.jsonl.",
    )


def _check_handoff_commands(handoff: Any) -> LiveConnectCheck:
    handoff_payload = _dict_value(handoff)
    if handoff_payload.get("status") != "ready":
        return _check(
            "handoff_commands",
            "warn",
            f"handoff status={handoff_payload.get('status')}",
            "Wait for a ready handoff before running validation probes.",
        )
    commands = _dict_value(handoff_payload.get("commands"))
    collect = [item for item in _list_value(commands.get("collect")) if isinstance(item, dict)]
    plan = _dict_value(handoff_payload.get("experiment_plan"))
    live_probe = _dict_value(handoff_payload.get("live_probe"))
    expected_policy_set = [
        str(policy)
        for policy in _list_value(live_probe.get("recommended_policy_set"))
        if isinstance(policy, str)
    ]
    expected_collect_count = len(expected_policy_set) or len(
        _list_value(plan.get("trial_arms"))
    )
    if expected_collect_count == 0:
        expected_collect_count = 3
    failures = []
    if len(collect) != expected_collect_count:
        failures.append(f"collect_count={len(collect)}, expected={expected_collect_count}")
    collect_policies = [
        str(item.get("policy"))
        for item in collect
        if isinstance(item.get("policy"), str)
    ]
    if expected_policy_set and collect_policies != expected_policy_set:
        failures.append("collect_policies_mismatch")
    for key in ("compare", "ledger"):
        if not isinstance(commands.get(key), str) or not commands.get(key):
            failures.append(f"{key}=missing")
    if failures:
        return _check(
            "handoff_commands",
            "fail",
            ", ".join(failures),
            "Regenerate the validation handoff with current Locality.",
        )
    return _check(
        "handoff_commands",
        "pass",
        f"{len(collect)} collect commands plus compare and ledger commands",
        "Validation handoff commands are present.",
    )


def _check_claim_stability(handoff: Any) -> LiveConnectCheck:
    stability = _dict_value(_dict_value(handoff).get("history_stability"))
    if stability.get("stable_enough_for_claim") is True:
        return _check(
            "claim_stability",
            "pass",
            (
                f"status={stability.get('status')}, "
                f"readiness_streak={stability.get('latest_claim_readiness_streak')}"
            ),
            "History is stable enough for stronger validation claims.",
        )
    return _check(
        "claim_stability",
        "warn",
        (
            f"status={stability.get('status')}, "
            f"readiness_streak={stability.get('latest_claim_readiness_streak')}"
        ),
        "Collect another matching validation-ready window before making stronger claims.",
    )


def _raw_text_and_secret_findings(value: Any, *, path: str) -> list[str]:
    findings: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            key_path = f"{path}.{key}"
            if key in RAW_TEXT_KEYS and not _allowed_structural_text_key(key, item):
                findings.append(f"{key_path}: raw-text field")
            findings.extend(_raw_text_and_secret_findings(item, path=key_path))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            findings.extend(_raw_text_and_secret_findings(item, path=f"{path}[{index}]"))
    elif isinstance(value, str):
        for pattern in LOCAL_PATH_PRIVACY_PATTERNS:
            if re.search(pattern, value):
                findings.append(f"{path}: local-path-like string")
                return findings
        for pattern in SECRET_PATTERNS:
            if re.search(pattern, value):
                findings.append(f"{path}: secret-like string")
                break
    return findings


def _write_live_connect_validation_report(
    report: LiveConnectValidationReport,
) -> None:
    report.outputs["json"].write_text(
        json.dumps(live_connect_validation_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_live_connect_validation_markdown(report),
        encoding="utf-8",
    )


def _write_connector_poll_validation_report(
    report: LiveConnectorPollValidationReport,
) -> None:
    report.outputs["json"].write_text(
        json.dumps(
            live_connector_poll_validation_report_to_dict(report),
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_live_connector_poll_validation_markdown(report),
        encoding="utf-8",
    )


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


def _read_jsonl(path: Path) -> tuple[list[dict[str, Any]], str | None]:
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


def _check(
    name: str,
    status: Status,
    evidence: str,
    remediation: str,
) -> LiveConnectCheck:
    return LiveConnectCheck(
        name=name,
        status=status,
        evidence=evidence,
        remediation=remediation,
    )


def _rollup_status(checks: tuple[LiveConnectCheck, ...]) -> Status:
    if any(check.status == "fail" for check in checks):
        return "fail"
    if any(check.status == "warn" for check in checks):
        return "warn"
    return "pass"


def _count_values(values: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        if isinstance(value, str) and value:
            counts[value] = counts.get(value, 0) + 1
    return counts


def _dict_value(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list_value(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _optional_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def _escape_table(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def _allowed_structural_text_key(key: str, value: Any) -> bool:
    return key == "outputs" and isinstance(value, dict)


def _shareable_path_label(path: Path, *, placeholder: str) -> str:
    if path.is_absolute() or ".." in path.parts:
        return placeholder
    return path.as_posix()
