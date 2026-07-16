from __future__ import annotations

import hashlib
import json
import re
import stat
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any, Literal

from locality.live_connect_check import (
    LiveConnectValidationReport,
    validate_live_connect_run,
)
from locality.trace_check import (
    RAW_TEXT_KEYS,
    SECRET_PATTERNS,
    TraceValidationReport,
    validate_agent_trace,
)

LIVE_CONNECT_VALIDATION_PACKET_MANIFEST_SCHEMA = (
    "locality-live-connect-validation-packet-manifest-v1"
)
LIVE_CONNECT_VALIDATION_ARCHIVE_CHECK_SCHEMA = (
    "locality-live-connect-validation-archive-check-v1"
)
LIVE_CONNECT_VALIDATION_SUMMARY_SCHEMA = "locality-live-connect-validation-summary-v1"
POLICY_VALIDATION_LEDGER_SCHEMA = "locality-policy-validation-ledger-v1"
MAX_LIVE_CONNECT_VALIDATION_ARCHIVE_BYTES = 50 * 1024 * 1024

_REQUIRED_CONNECT_ARTIFACTS = (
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
    "autolocality/best_policy.json",
)
_OPTIONAL_CONNECT_ARTIFACTS = (
    "trace_check/agent_trace_check.json",
    "trace_check/agent_trace_check.md",
    "autolocality/policy_autotune_report.json",
    "autolocality/policy_autotune_report.md",
    "autolocality/results.tsv",
    "autolocality/progress.json",
    "validation_history.jsonl",
    "validation_history.tsv",
    "validation_history_summary.json",
    "validation_history_summary.md",
)
_REQUIRED_VALIDATION_ARTIFACTS = (
    "connect_check/live_connect_check.json",
    "connect_check/live_connect_check.md",
    "trace_check/agent_trace_check.json",
    "trace_check/agent_trace_check.md",
    "policy_validation_ledger.json",
    "policy_validation_ledger.md",
    "live_connect_validation_summary.json",
    "live_connect_validation_summary.md",
)
_LOCAL_PATH_PATTERNS = (
    r"[A-Za-z]:\\Users\\",
    r"/Users/[^/\s]+/",
    r"/home/[^/\s]+/",
)

Status = Literal["pass", "warn", "fail"]


@dataclass(frozen=True)
class LiveConnectValidationArchiveResult:
    run_dir: Path
    validation_dir: Path
    archive_path: Path
    connect_validation: LiveConnectValidationReport
    trace_validation: TraceValidationReport
    artifact_count: int


@dataclass(frozen=True)
class LiveConnectArchiveCheck:
    name: str
    status: Status
    evidence: str
    remediation: str


@dataclass(frozen=True)
class LiveConnectArchiveValidationReport:
    generated_at_utc: str
    status: Status
    archive_path: Path
    checks: tuple[LiveConnectArchiveCheck, ...]
    outputs: dict[str, Path]


@dataclass(frozen=True)
class _ArchiveMember:
    archive_path: str
    source_path: Path
    source: Literal["connect_run", "validation"]


def create_live_connect_validation_archive(
    *,
    run_dir: Path,
    validation_dir: Path,
    archive_path: Path,
    strict: bool = True,
) -> LiveConnectValidationArchiveResult:
    """Write a shareable zip for a checked Locality Connect validation run."""

    if not run_dir.exists() or not run_dir.is_dir():
        raise ValueError(f"live connect run directory not found: {run_dir}")
    if not validation_dir.exists() or not validation_dir.is_dir():
        raise ValueError(f"live validation directory not found: {validation_dir}")

    connect_validation = validate_live_connect_run(
        run_dir=run_dir,
        out_dir=validation_dir / "connect_check",
    )
    if connect_validation.status == "fail" or (
        strict and connect_validation.status == "warn"
    ):
        rejected = ", ".join(
            check.name
            for check in connect_validation.checks
            if check.status == "fail" or (strict and check.status == "warn")
        )
        reason = "strict validation" if strict else "validation"
        raise ValueError(f"live connect run failed {reason}: {rejected}")

    trace_validation = validate_agent_trace(
        trace_path=run_dir / "current_window",
        out_dir=validation_dir / "trace_check",
    )
    if trace_validation.status == "fail" or (strict and trace_validation.status == "warn"):
        rejected = ", ".join(
            check.name
            for check in trace_validation.checks
            if check.status == "fail" or (strict and check.status == "warn")
        )
        reason = "strict trace validation" if strict else "trace validation"
        raise ValueError(f"live connect trace failed {reason}: {rejected}")

    summary = _load_json(validation_dir / "live_connect_validation_summary.json")
    ledger = _load_json(validation_dir / "policy_validation_ledger.json")
    best_policy = _load_json(run_dir / "autolocality" / "best_policy.json")
    live_report = _load_json(run_dir / "live_window_report.json")
    experiment_plan = _load_json(run_dir / "experiment_plan.json")
    _check_validation_summary(
        summary=summary,
        ledger=ledger,
        best_policy=best_policy,
        experiment_plan=experiment_plan,
    )

    members = _collect_archive_members(
        run_dir=run_dir,
        validation_dir=validation_dir,
    )
    _raise_for_unsafe_archive_members(members)
    manifest = _archive_manifest(
        run_dir=run_dir,
        validation_dir=validation_dir,
        summary=summary,
        ledger=ledger,
        live_report=live_report,
        experiment_plan=experiment_plan,
        connect_validation=connect_validation,
        trace_validation=trace_validation,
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
        for member in members:
            _write_archive_bytes(
                archive,
                member.archive_path,
                member.source_path.read_bytes(),
            )

    return LiveConnectValidationArchiveResult(
        run_dir=run_dir,
        validation_dir=validation_dir,
        archive_path=archive_path,
        connect_validation=connect_validation,
        trace_validation=trace_validation,
        artifact_count=len(members),
    )


def validate_live_connect_validation_archive(
    *,
    archive_path: Path,
    out_dir: Path | None = None,
    max_uncompressed_bytes: int = MAX_LIVE_CONNECT_VALIDATION_ARCHIVE_BYTES,
) -> LiveConnectArchiveValidationReport:
    """Validate a zipped Locality Connect validation packet without extraction."""

    output_dir = out_dir or archive_path.parent / f"{archive_path.stem}_connect_archive_check"
    output_dir.mkdir(parents=True, exist_ok=True)
    checks: list[LiveConnectArchiveCheck] = []
    archive_members: dict[str, bytes] = {}
    archive_error: str | None = None

    if not archive_path.exists() or not archive_path.is_file():
        checks.append(
            _check(
                "archive_present",
                "fail",
                _shareable_path_label(
                    archive_path,
                    placeholder="<redacted-live-validation-archive>",
                ),
                "Provide a live validation packet produced by `locality connect-archive`.",
            )
        )
    elif not zipfile.is_zipfile(archive_path):
        checks.append(
            _check(
                "archive_present",
                "fail",
                "archive is not a zip file",
                "Use the .zip written by `locality connect-archive`.",
            )
        )
    else:
        try:
            archive_members = _read_archive_members(
                archive_path=archive_path,
                max_uncompressed_bytes=max_uncompressed_bytes,
            )
        except ValueError as exc:
            archive_error = str(exc)
        checks.append(
            _check(
                "archive_structure",
                "fail" if archive_error else "pass",
                archive_error or f"{len(archive_members)} files with safe member paths",
                "Regenerate the packet with `locality connect-archive`.",
            )
        )

    manifest = _archive_manifest_payload(archive_members)
    checks.extend(
        [
            _check_manifest_payload(manifest),
            _check_required_archive_members(archive_members),
            _check_archive_manifest_integrity(
                manifest=manifest,
                archive_members=archive_members,
            ),
            _check_archive_privacy(archive_members),
            _check_archive_payload_consistency(archive_members),
            _check_archive_validator_replay(archive_members),
        ]
    )
    report = LiveConnectArchiveValidationReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=_rollup_status(tuple(checks)),
        archive_path=archive_path,
        checks=tuple(checks),
        outputs={
            "json": output_dir / "live_connect_archive_check.json",
            "markdown": output_dir / "live_connect_archive_check.md",
        },
    )
    _write_archive_validation_report(report)
    return report


def live_connect_archive_validation_report_to_dict(
    report: LiveConnectArchiveValidationReport,
) -> dict[str, Any]:
    return {
        "schema": LIVE_CONNECT_VALIDATION_ARCHIVE_CHECK_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "archive_path": _shareable_path_label(
            report.archive_path,
            placeholder="<redacted-live-validation-archive>",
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


def render_live_connect_archive_validation_markdown(
    report: LiveConnectArchiveValidationReport,
) -> str:
    lines = [
        "# Locality Connect Validation Archive Check",
        "",
        f"Status: `{report.status}`",
        "Archive: `"
        + _shareable_path_label(
            report.archive_path,
            placeholder="<redacted-live-validation-archive>",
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


def _check_validation_summary(
    *,
    summary: dict[str, Any],
    ledger: dict[str, Any],
    best_policy: dict[str, Any],
    experiment_plan: dict[str, Any],
) -> None:
    if summary.get("schema") != LIVE_CONNECT_VALIDATION_SUMMARY_SCHEMA:
        raise ValueError("live validation summary has an unsupported schema")
    if ledger.get("schema") != POLICY_VALIDATION_LEDGER_SCHEMA:
        raise ValueError("policy validation ledger has an unsupported schema")

    summary_prediction = _dict_value(summary.get("prediction"))
    ledger_prediction = _dict_value(ledger.get("prediction"))
    best_policy_prediction = _best_policy_prediction(best_policy)
    expected = (
        str(summary_prediction.get("policy")),
        _optional_int(summary_prediction.get("lease_ms")),
    )
    if expected != (
        str(ledger_prediction.get("policy")),
        _optional_int(ledger_prediction.get("lease_ms")),
    ):
        raise ValueError("live validation summary does not match the validation ledger")
    if expected != best_policy_prediction:
        raise ValueError("live validation summary does not match the current best policy")
    if summary.get("verdict") != ledger.get("verdict"):
        raise ValueError("live validation summary verdict does not match the ledger")
    if _dict_value(summary.get("planned_refinement")) != _dict_value(
        ledger.get("planned_refinement")
    ):
        raise ValueError(
            "live validation summary planned refinement does not match the ledger"
        )
    if _dict_value(summary.get("observed_winner")) != _dict_value(
        ledger.get("observed_winner")
    ):
        raise ValueError("live validation summary observed winner does not match the ledger")
    if _dict_value(summary.get("validation_metrics")) != _dict_value(
        ledger.get("validation_metrics")
    ):
        raise ValueError("live validation summary metrics do not match the ledger")
    best_phase = _shareable_context_phase_signals(
        best_policy.get("context_phase_signals")
    )
    ledger_phase = _shareable_context_phase_signals(
        ledger.get("prediction_context_phase_signals")
    )
    summary_phase = _shareable_context_phase_signals(
        summary_prediction.get("context_phase_signals")
    )
    if any(item is not None for item in (best_phase, ledger_phase, summary_phase)):
        if ledger_phase != best_phase:
            raise ValueError(
                "policy validation ledger phase evidence does not match best policy"
            )
        if summary_phase != ledger_phase:
            raise ValueError(
                "live validation summary phase evidence does not match the ledger"
            )
    summary_plan = _dict_value(summary.get("experiment_plan"))
    expected_plan = _summary_experiment_plan(experiment_plan)
    if summary_plan != expected_plan:
        raise ValueError("live validation summary experiment plan does not match run plan")
    if summary_plan.get("status") != "ready":
        raise ValueError("live validation summary experiment plan is not ready")
    if not _dict_value(summary_plan.get("candidate")):
        raise ValueError("live validation summary experiment plan has no candidate")
    expected_evaluation = _summary_plan_evaluation(
        experiment_plan=summary_plan,
        validation_metrics=_dict_value(summary.get("validation_metrics")),
        ledger_verdict=str(summary.get("verdict") or summary.get("status") or ""),
    )
    if _dict_value(summary.get("plan_evaluation")) != expected_evaluation:
        raise ValueError("live validation summary plan evaluation is inconsistent")


def _best_policy_prediction(best_policy: dict[str, Any]) -> tuple[str, int | None]:
    if best_policy.get("schema") != "locality-autolocality-best-policy-v1":
        raise ValueError("current best policy has an unsupported schema")
    policy = _dict_value(best_policy.get("policy"))
    raw_policy = policy.get("replay_policy") or policy.get("policy_name")
    return str(raw_policy), _optional_int(policy.get("lease_ms"))


def _shareable_context_phase_signals(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    allowed_keys = (
        "phase_key_source",
        "phase_count",
        "phase_shift_count",
        "phase_shift_session_count",
        "phase_entry_prefix_tokens",
        "cache_hot_followup_row_count",
        "cache_hot_followup_prefix_tokens",
        "prefill_bound_proxy_row_count",
        "decode_bound_proxy_row_count",
        "response_cache_saved_tokens_proxy",
        "response_cache_missed_duplicate_tokens_proxy",
        "compaction_opportunity_tokens",
        "policy_opportunities",
        "signal_boundary",
    )
    return {key: value.get(key) for key in allowed_keys if key in value}


def _collect_archive_members(
    *,
    run_dir: Path,
    validation_dir: Path,
) -> tuple[_ArchiveMember, ...]:
    members: list[_ArchiveMember] = []
    for relative_path in _REQUIRED_CONNECT_ARTIFACTS:
        members.append(
            _required_member(
                root=run_dir,
                relative_path=relative_path,
                archive_prefix="connect",
                source="connect_run",
            )
        )
    for relative_path in _OPTIONAL_CONNECT_ARTIFACTS:
        member = _optional_member(
            root=run_dir,
            relative_path=relative_path,
            archive_prefix="connect",
            source="connect_run",
        )
        if member is not None:
            members.append(member)
    for relative_path in _REQUIRED_VALIDATION_ARTIFACTS:
        members.append(
            _required_member(
                root=validation_dir,
                relative_path=relative_path,
                archive_prefix="validation",
                source="validation",
            )
        )
    return tuple(sorted(members, key=lambda member: member.archive_path))


def _required_member(
    *,
    root: Path,
    relative_path: str,
    archive_prefix: str,
    source: Literal["connect_run", "validation"],
) -> _ArchiveMember:
    member = _optional_member(
        root=root,
        relative_path=relative_path,
        archive_prefix=archive_prefix,
        source=source,
    )
    if member is None:
        raise ValueError(f"missing archive artifact: {relative_path}")
    return member


def _optional_member(
    *,
    root: Path,
    relative_path: str,
    archive_prefix: str,
    source: Literal["connect_run", "validation"],
) -> _ArchiveMember | None:
    path = _resolve_child(root=root, relative_path=relative_path)
    if path is None or not path.exists():
        return None
    if not path.is_file():
        raise ValueError(f"archive artifact is not a file: {relative_path}")
    return _ArchiveMember(
        archive_path=f"{archive_prefix}/{relative_path}",
        source_path=path,
        source=source,
    )


def _raise_for_unsafe_archive_members(members: tuple[_ArchiveMember, ...]) -> None:
    findings: list[str] = []
    for member in members:
        findings.extend(_text_findings(member))
        if member.archive_path.endswith(".json"):
            findings.extend(
                _raw_text_and_secret_findings(
                    _load_json(member.source_path),
                    path=member.archive_path,
                )
            )
        elif member.archive_path.endswith(".jsonl"):
            findings.extend(_jsonl_findings(member))
    if findings:
        raise ValueError(
            "live validation archive contains unsafe fields or strings: "
            + "; ".join(findings[:5])
        )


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


def _archive_manifest_payload(archive_members: dict[str, bytes]) -> dict[str, Any] | None:
    raw_manifest = archive_members.get("manifest.json")
    if raw_manifest is None:
        return None
    try:
        payload = json.loads(raw_manifest.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _check_manifest_payload(
    manifest: dict[str, Any] | None,
) -> LiveConnectArchiveCheck:
    if manifest is None:
        return _check(
            "manifest_present",
            "fail",
            "missing or unreadable manifest.json",
            "Regenerate the packet with `locality connect-archive`.",
        )
    if manifest.get("schema") != LIVE_CONNECT_VALIDATION_PACKET_MANIFEST_SCHEMA:
        return _check(
            "manifest_present",
            "fail",
            f"schema={manifest.get('schema')!r}",
            "Regenerate the packet with the current Locality archive writer.",
        )
    return _check(
        "manifest_present",
        "pass",
        "manifest schema matches live validation packet v1",
        "Manifest is readable.",
    )


def _check_required_archive_members(
    archive_members: dict[str, bytes],
) -> LiveConnectArchiveCheck:
    required = {
        "manifest.json",
        *{f"connect/{path}" for path in _REQUIRED_CONNECT_ARTIFACTS},
        *{f"validation/{path}" for path in _REQUIRED_VALIDATION_ARTIFACTS},
    }
    missing = sorted(required - set(archive_members))
    if missing:
        return _check(
            "required_members_present",
            "fail",
            "missing: " + ", ".join(missing[:8]),
            "Regenerate the packet after `connect-validate` completes.",
        )
    return _check(
        "required_members_present",
        "pass",
        f"{len(required)} required files present",
        "All required review artifacts are bundled.",
    )


def _check_archive_manifest_integrity(
    *,
    manifest: dict[str, Any] | None,
    archive_members: dict[str, bytes],
) -> LiveConnectArchiveCheck:
    if manifest is None:
        return _check(
            "manifest_integrity",
            "fail",
            "manifest unavailable",
            "Regenerate the packet with `locality connect-archive`.",
        )
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list):
        return _check(
            "manifest_integrity",
            "fail",
            "manifest artifacts are missing",
            "Regenerate the packet with `locality connect-archive`.",
        )
    failures: list[str] = []
    seen: set[str] = set()
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            failures.append("artifact:not-object")
            continue
        path = artifact.get("path")
        if not isinstance(path, str):
            failures.append("artifact:path-missing")
            continue
        seen.add(path)
        data = archive_members.get(path)
        if data is None:
            failures.append(f"{path}:missing")
            continue
        if artifact.get("size_bytes") != len(data):
            failures.append(f"{path}:size")
        if artifact.get("sha256") != _sha256_bytes(data):
            failures.append(f"{path}:sha256")
    expected_members = set(archive_members) - {"manifest.json"}
    if seen != expected_members:
        failures.extend(f"{path}:not-in-manifest" for path in sorted(expected_members - seen))
        failures.extend(f"{path}:not-in-archive" for path in sorted(seen - expected_members))
    if manifest.get("artifact_count") != len(artifacts):
        failures.append("artifact_count")
    if failures:
        return _check(
            "manifest_integrity",
            "fail",
            "; ".join(failures[:8]),
            "Do not trust edited packets; regenerate from the source validation run.",
        )
    return _check(
        "manifest_integrity",
        "pass",
        f"{len(artifacts)} manifest hashes match",
        "Archive contents match manifest hashes.",
    )


def _check_archive_privacy(
    archive_members: dict[str, bytes],
) -> LiveConnectArchiveCheck:
    findings = _unsafe_archive_member_findings(archive_members)
    if findings:
        return _check(
            "privacy_scan",
            "fail",
            "; ".join(findings[:5]),
            "Remove raw text fields, local paths, or secrets and regenerate the packet.",
        )
    return _check(
        "privacy_scan",
        "pass",
        "checked archive members for raw-text keys, local paths, and common secret patterns",
        "No unsafe fields or strings were found.",
    )


def _check_archive_payload_consistency(
    archive_members: dict[str, bytes],
) -> LiveConnectArchiveCheck:
    try:
        summary = _load_json_bytes(
            archive_members["validation/live_connect_validation_summary.json"]
        )
        ledger = _load_json_bytes(archive_members["validation/policy_validation_ledger.json"])
        best_policy = _load_json_bytes(archive_members["connect/autolocality/best_policy.json"])
        live_report = _load_json_bytes(archive_members["connect/live_window_report.json"])
        recommendation = _load_json_bytes(
            archive_members["connect/current_recommendation.json"]
        )
        experiment_plan = _load_json_bytes(archive_members["connect/experiment_plan.json"])
        runtime_control_state = _load_json_bytes(
            archive_members["connect/runtime_control_state.json"]
        )
        connector_contract = _load_json_bytes(
            archive_members["connect/connector_contract.json"]
        )
        handoff = _load_json_bytes(archive_members["connect/validation_handoff.json"])
        manifest = _load_json_bytes(archive_members["manifest.json"])
        connect_check = _load_json_bytes(
            archive_members["validation/connect_check/live_connect_check.json"]
        )
        trace_check = _load_json_bytes(
            archive_members["validation/trace_check/agent_trace_check.json"]
        )
        _check_validation_summary(
            summary=summary,
            ledger=ledger,
            best_policy=best_policy,
            experiment_plan=experiment_plan,
        )
    except (KeyError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        return _check(
            "payload_consistency",
            "fail",
            str(exc),
            "Regenerate the packet from a completed `connect-validate` output directory.",
        )
    failures = []
    if connect_check.get("schema") != "locality-live-connect-check-v1":
        failures.append("connect_check.schema")
    if trace_check.get("schema") != "locality-agent-trace-check-v1":
        failures.append("trace_check.schema")
    if connect_check.get("status") == "fail":
        failures.append("connect_check.status=fail")
    if trace_check.get("status") == "fail":
        failures.append("trace_check.status=fail")
    failures.extend(
        _recommendation_payload_failures(
            summary=summary,
            live_report=live_report,
            recommendation=recommendation,
            experiment_plan=experiment_plan,
            runtime_control_state=runtime_control_state,
            connector_contract=connector_contract,
            handoff=handoff,
            manifest=manifest,
        )
    )
    if failures:
        return _check(
            "payload_consistency",
            "fail",
            ", ".join(failures),
            "Regenerate the connector and trace checks before sharing the packet.",
        )
    if connect_check.get("status") == "warn" or trace_check.get("status") == "warn":
        return _check(
            "payload_consistency",
            "warn",
            (
                f"connect_check={connect_check.get('status')}, "
                f"trace_check={trace_check.get('status')}"
            ),
            "Treat warning packets as smoke evidence until checks pass.",
        )
    return _check(
        "payload_consistency",
        "pass",
        (
            "summary, ledger, best policy, connector check, trace check, "
            "recommendation, experiment plan, runtime control, connector contract, "
            "and provider context agree"
        ),
        "Packet payloads are internally consistent.",
    )


def _check_archive_validator_replay(
    archive_members: dict[str, bytes],
) -> LiveConnectArchiveCheck:
    required = {f"connect/{path}" for path in _REQUIRED_CONNECT_ARTIFACTS}
    missing = sorted(required - set(archive_members))
    if missing:
        return _check(
            "validator_replay",
            "fail",
            "missing: " + ", ".join(missing[:8]),
            "Regenerate the packet before replaying embedded validators.",
        )
    try:
        embedded_connect = _load_json_bytes(
            archive_members["validation/connect_check/live_connect_check.json"]
        )
        embedded_trace = _load_json_bytes(
            archive_members["validation/trace_check/agent_trace_check.json"]
        )
        with TemporaryDirectory(prefix="locality-connect-archive-check-") as temp_dir:
            temp_root = Path(temp_dir)
            run_dir = temp_root / "connect"
            _write_replay_run_dir(
                run_dir=run_dir,
                archive_members=archive_members,
            )
            replay_connect = validate_live_connect_run(
                run_dir=run_dir,
                out_dir=temp_root / "replay_connect_check",
            )
            replay_trace = validate_agent_trace(
                trace_path=run_dir / "current_window",
                out_dir=temp_root / "replay_trace_check",
            )
    except (KeyError, OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        return _check(
            "validator_replay",
            "fail",
            str(exc),
            "Regenerate the packet from complete connector and trace artifacts.",
        )

    failures = []
    failures.extend(
        _embedded_validator_mismatches(
            label="connect_check",
            embedded=embedded_connect,
            replay_status=replay_connect.status,
            replay_checks={check.name: check.status for check in replay_connect.checks},
        )
    )
    failures.extend(
        _embedded_validator_mismatches(
            label="trace_check",
            embedded=embedded_trace,
            replay_status=replay_trace.status,
            replay_checks={check.name: check.status for check in replay_trace.checks},
        )
    )
    if failures:
        return _check(
            "validator_replay",
            "fail",
            "; ".join(failures[:8]),
            "Regenerate embedded check reports from the archived artifacts.",
        )
    if replay_connect.status == "warn" or replay_trace.status == "warn":
        return _check(
            "validator_replay",
            "warn",
            f"connect_replay={replay_connect.status}, trace_replay={replay_trace.status}",
            "Treat replay warnings as smoke evidence until checks pass.",
        )
    return _check(
        "validator_replay",
        "pass",
        "connect and trace validators replayed from archived artifacts",
        "Embedded validator reports match replayed results.",
    )


def _write_replay_run_dir(
    *,
    run_dir: Path,
    archive_members: dict[str, bytes],
) -> None:
    for archive_path, data in archive_members.items():
        if not archive_path.startswith("connect/"):
            continue
        relative_path = archive_path.removeprefix("connect/")
        output_path = run_dir / Path(*PurePosixPath(relative_path).parts)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(data)


def _embedded_validator_mismatches(
    *,
    label: str,
    embedded: dict[str, Any],
    replay_status: Status,
    replay_checks: dict[str, Status],
) -> list[str]:
    failures: list[str] = []
    embedded_status = embedded.get("status")
    if embedded_status != replay_status:
        failures.append(f"{label}.status={embedded_status!r}, replay={replay_status!r}")
    embedded_checks = _embedded_check_statuses(embedded)
    if not embedded_checks:
        failures.append(f"{label}.checks=missing")
        return failures
    missing = sorted(set(replay_checks) - set(embedded_checks))
    extra = sorted(set(embedded_checks) - set(replay_checks))
    changed = sorted(
        name
        for name, status in replay_checks.items()
        if embedded_checks.get(name) != status
    )
    if missing:
        failures.append(f"{label}.checks_missing=" + ",".join(missing[:5]))
    if extra:
        failures.append(f"{label}.checks_extra=" + ",".join(extra[:5]))
    if changed:
        failures.append(f"{label}.checks_changed=" + ",".join(changed[:5]))
    return failures


def _embedded_check_statuses(payload: dict[str, Any]) -> dict[str, Status]:
    statuses: dict[str, Status] = {}
    for check in _list_value(payload.get("checks")):
        item = _dict_value(check)
        name = item.get("name")
        status = item.get("status")
        if isinstance(name, str) and status in {"pass", "warn", "fail"}:
            statuses[name] = status
    return statuses


def _recommendation_payload_failures(
    *,
    summary: dict[str, Any],
    live_report: dict[str, Any],
    recommendation: dict[str, Any],
    experiment_plan: dict[str, Any],
    runtime_control_state: dict[str, Any],
    connector_contract: dict[str, Any],
    handoff: dict[str, Any],
    manifest: dict[str, Any],
) -> list[str]:
    failures: list[str] = []
    report_recommendation = _dict_value(live_report.get("current_recommendation"))
    if report_recommendation != recommendation:
        failures.append("current_recommendation_mismatch")
    recommendation_plan = _dict_value(recommendation.get("experiment_plan"))
    if recommendation_plan != experiment_plan:
        failures.append("experiment_plan_mismatch")
    if _dict_value(handoff.get("experiment_plan")) != experiment_plan:
        failures.append("validation_handoff.experiment_plan_mismatch")
    state_plan = _dict_value(runtime_control_state.get("experiment_plan"))
    if state_plan.get("plan_id") != experiment_plan.get("plan_id"):
        failures.append("runtime_control_state.experiment_plan_mismatch")
    contract_state = _dict_value(connector_contract.get("current_state"))
    if contract_state.get("state") != runtime_control_state.get("state"):
        failures.append("connector_contract.current_state_mismatch")
    if contract_state.get("allowed_next_action") != runtime_control_state.get(
        "allowed_next_action"
    ):
        failures.append("connector_contract.allowed_next_action_mismatch")
    if _dict_value(summary.get("experiment_plan")) != _summary_experiment_plan(
        experiment_plan
    ):
        failures.append("validation_summary.experiment_plan_mismatch")
    if _dict_value(manifest.get("experiment_plan")) != _summary_experiment_plan(
        experiment_plan
    ):
        failures.append("manifest.experiment_plan_mismatch")
    if _dict_value(manifest.get("plan_evaluation")) != _dict_value(
        summary.get("plan_evaluation")
    ):
        failures.append("manifest.plan_evaluation_mismatch")
    if _dict_value(manifest.get("planned_refinement")) != _dict_value(
        summary.get("planned_refinement")
    ):
        failures.append("manifest.planned_refinement_mismatch")
    if _dict_value(manifest.get("observed_winner")) != _dict_value(
        summary.get("observed_winner")
    ):
        failures.append("manifest.observed_winner_mismatch")
    selected_observation = _dict_value(
        _dict_value(summary.get("validation_metrics")).get("selected_observation")
    )
    if _dict_value(manifest.get("selected_validation_subject")) != selected_observation:
        failures.append("manifest.selected_validation_subject_mismatch")
    if experiment_plan.get("dry_run_only") is not True:
        failures.append(f"experiment_plan.dry_run_only={experiment_plan.get('dry_run_only')!r}")
    if runtime_control_state.get("dry_run_only") is not True:
        failures.append(
            "runtime_control_state.dry_run_only="
            f"{runtime_control_state.get('dry_run_only')!r}"
        )
    if connector_contract.get("dry_run_only") is not True:
        failures.append(
            "connector_contract.dry_run_only="
            f"{connector_contract.get('dry_run_only')!r}"
        )
    if recommendation.get("status") == "ready":
        if experiment_plan.get("status") != "ready":
            failures.append(f"experiment_plan.status={experiment_plan.get('status')!r}")
        if not _dict_value(experiment_plan.get("candidate")):
            failures.append("experiment_plan.candidate=missing")
    report_plan = _dict_value(
        _dict_value(live_report.get("current_recommendation")).get("experiment_plan")
    )
    if report_plan and report_plan != experiment_plan:
        failures.append("live_report.experiment_plan_mismatch")
    control = _dict_value(recommendation.get("connector_control"))
    if control.get("runtime_mutation_allowed") is not False:
        failures.append(
            f"runtime_mutation_allowed={control.get('runtime_mutation_allowed')!r}"
        )
    if runtime_control_state.get("runtime_mutation_allowed") is not False:
        failures.append(
            "runtime_control_state.runtime_mutation_allowed="
            f"{runtime_control_state.get('runtime_mutation_allowed')!r}"
        )
    if connector_contract.get("runtime_mutation_allowed") is not False:
        failures.append(
            "connector_contract.runtime_mutation_allowed="
            f"{connector_contract.get('runtime_mutation_allowed')!r}"
        )
    if control.get("allowed_next_action") not in {
        "continue_observing",
        "collect_controlled_validation",
        "fix_window",
    }:
        failures.append(f"allowed_next_action={control.get('allowed_next_action')!r}")
    if runtime_control_state.get("allowed_next_action") not in {
        "continue_observing",
        "continue_observing_until_stable",
        "collect_controlled_validation",
        "collect_followup_validation",
        "prepare_operator_review",
        "revert_external_candidate",
        "fix_window",
    }:
        failures.append(
            "runtime_control_state.allowed_next_action="
            f"{runtime_control_state.get('allowed_next_action')!r}"
        )
    if contract_state.get("allowed_next_action") not in {
        "continue_observing",
        "continue_observing_until_stable",
        "collect_controlled_validation",
        "collect_followup_validation",
        "prepare_operator_review",
        "revert_external_candidate",
        "fix_window",
    }:
        failures.append(
            "connector_contract.allowed_next_action="
            f"{contract_state.get('allowed_next_action')!r}"
        )
    hypothesis = _dict_value(recommendation.get("optimization_hypothesis"))
    if not hypothesis:
        failures.append("optimization_hypothesis=missing")
    elif recommendation.get("status") == "ready":
        if hypothesis.get("status") != "present":
            failures.append(f"optimization_hypothesis.status={hypothesis.get('status')!r}")
        if not _dict_value(hypothesis.get("primary_signals")):
            failures.append("optimization_hypothesis.primary_signals=missing")
    elif hypothesis.get("status") != "unavailable":
        failures.append(f"optimization_hypothesis.status={hypothesis.get('status')!r}")
    live_provider = _dict_value(live_report.get("provider_context"))
    if _dict_value(experiment_plan.get("provider_context")) != live_provider:
        failures.append("experiment_plan.provider_context_mismatch")
    if _dict_value(handoff.get("provider_context")) != live_provider:
        failures.append("validation_handoff.provider_context_mismatch")
    if _dict_value(runtime_control_state.get("provider_context")) != live_provider:
        failures.append("runtime_control_state.provider_context_mismatch")
    if _dict_value(connector_contract.get("provider_context")) != live_provider:
        failures.append("connector_contract.provider_context_mismatch")
    if _dict_value(manifest.get("provider_context")) != live_provider:
        failures.append("manifest.provider_context_mismatch")
    return failures


def _summary_experiment_plan(plan: dict[str, Any]) -> dict[str, Any]:
    candidate = _dict_value(plan.get("candidate"))
    return {
        "schema": plan.get("schema"),
        "status": plan.get("status", "missing"),
        "plan_id": plan.get("plan_id"),
        "plan_type": plan.get("plan_type"),
        "dry_run_only": plan.get("dry_run_only"),
        "candidate": {
            "label": candidate.get("label"),
            "replay_policy": candidate.get("replay_policy"),
            "lease_ms": candidate.get("lease_ms"),
            "min_prefix_tokens": candidate.get("min_prefix_tokens"),
        }
        if candidate
        else None,
        "trial_arms": [
            {
                "label": item.get("label"),
                "role": item.get("role"),
                "replay_policy": item.get("replay_policy"),
                "lease_ms": item.get("lease_ms"),
                "min_prefix_tokens": item.get("min_prefix_tokens"),
            }
            for item in _list_value(plan.get("trial_arms"))
            if isinstance(item, dict)
        ],
        "primary_success_metrics": [
            {
                "name": item.get("name"),
                "direction": item.get("direction"),
                "source": item.get("source"),
            }
            for item in _list_value(plan.get("success_metrics"))
            if isinstance(item, dict) and item.get("primary") is True
        ],
        "promotion_gate": _dict_value(plan.get("promotion_gate")),
        "guardrails": [
            {
                "name": item.get("name"),
                "status": item.get("status"),
                "requirement": item.get("requirement"),
            }
            for item in _list_value(plan.get("guardrails"))
            if isinstance(item, dict)
        ],
        "blockers": [
            {
                "name": item.get("name"),
                "reason": item.get("reason"),
            }
            for item in _list_value(plan.get("blockers"))
            if isinstance(item, dict)
        ],
    }


def _summary_plan_evaluation(
    *,
    experiment_plan: dict[str, Any],
    validation_metrics: dict[str, Any],
    ledger_verdict: str,
) -> dict[str, Any]:
    metric_results = [
        _summary_plan_metric_result(
            metric=metric,
            baseline_deltas=[
                item
                for item in _list_value(validation_metrics.get("baseline_deltas"))
                if isinstance(item, dict)
            ],
        )
        for metric in _list_value(experiment_plan.get("primary_success_metrics"))
        if isinstance(metric, dict)
    ]
    comparison_statuses = [
        baseline["status"]
        for metric in metric_results
        for baseline in _list_value(metric.get("baseline_results"))
        if isinstance(baseline, dict)
    ]
    pass_count = comparison_statuses.count("pass")
    tie_count = comparison_statuses.count("tie")
    fail_count = comparison_statuses.count("fail")
    unknown_count = comparison_statuses.count("unknown")
    return {
        "status": _summary_plan_evaluation_status(
            pass_count=pass_count,
            tie_count=tie_count,
            fail_count=fail_count,
            unknown_count=unknown_count,
            comparison_count=len(comparison_statuses),
        ),
        "ledger_verdict": ledger_verdict,
        "delta_direction": validation_metrics.get("delta_direction"),
        "primary_metric_count": len(metric_results),
        "comparison_count": len(comparison_statuses),
        "passed_comparison_count": pass_count,
        "tied_comparison_count": tie_count,
        "failed_comparison_count": fail_count,
        "unknown_comparison_count": unknown_count,
        "metric_results": metric_results,
        "evidence_boundary": (
            "Plan evaluation checks primary planned metrics against each validation "
            "baseline using the validation metric delta direction. For planned "
            "refinements this may be selected-minus-baseline rather than the "
            "original prediction-minus-baseline. Ties and missing metrics are not "
            "treated as wins."
        ),
    }


def _summary_plan_metric_result(
    *,
    metric: dict[str, Any],
    baseline_deltas: list[dict[str, Any]],
) -> dict[str, Any]:
    name = str(metric.get("name") or "")
    direction = str(metric.get("direction") or "")
    baseline_results = [
        {
            "baseline_label": item.get("baseline_label"),
            "delta": item.get(name),
            "status": _summary_plan_metric_delta_status(
                delta=item.get(name),
                direction=direction,
            ),
        }
        for item in baseline_deltas
    ]
    statuses = [
        str(item["status"]) for item in baseline_results if item.get("status") is not None
    ]
    return {
        "name": name,
        "direction": direction,
        "status": _summary_plan_metric_status(statuses),
        "baseline_results": baseline_results,
    }


def _summary_plan_metric_delta_status(*, delta: Any, direction: str) -> str:
    number = _number_value(delta)
    if number is None or direction not in {"increase", "decrease"}:
        return "unknown"
    if number == 0:
        return "tie"
    if direction == "increase":
        return "pass" if number > 0 else "fail"
    return "pass" if number < 0 else "fail"


def _summary_plan_metric_status(statuses: list[str]) -> str:
    if not statuses or all(status == "unknown" for status in statuses):
        return "unknown"
    if all(status == "pass" for status in statuses):
        return "pass"
    if any(status == "fail" for status in statuses):
        return "fail" if not any(status == "pass" for status in statuses) else "mixed"
    return "mixed"


def _summary_plan_evaluation_status(
    *,
    pass_count: int,
    tie_count: int,
    fail_count: int,
    unknown_count: int,
    comparison_count: int,
) -> str:
    if comparison_count == 0 or unknown_count == comparison_count:
        return "unknown"
    if fail_count > 0:
        return "fail" if pass_count == 0 and tie_count == 0 else "mixed"
    if tie_count > 0 or unknown_count > 0:
        return "mixed"
    return "pass"


def _unsafe_archive_member_findings(archive_members: dict[str, bytes]) -> list[str]:
    findings: list[str] = []
    for path, data in archive_members.items():
        findings.extend(_text_data_findings(path=path, data=data))
        if path.endswith(".json"):
            try:
                payload = _load_json_bytes(data)
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                findings.append(f"{path}: {exc}")
                continue
            findings.extend(_raw_text_and_secret_findings(payload, path=path))
        elif path.endswith(".jsonl"):
            findings.extend(_jsonl_data_findings(path=path, data=data))
    return findings


def _text_data_findings(*, path: str, data: bytes) -> list[str]:
    text = data.decode("utf-8", errors="replace")
    findings = []
    for pattern in (*SECRET_PATTERNS, *_LOCAL_PATH_PATTERNS):
        if re.search(pattern, text):
            findings.append(f"{path}: unsafe string")
            break
    return findings


def _jsonl_data_findings(*, path: str, data: bytes) -> list[str]:
    findings: list[str] = []
    for line_number, line in enumerate(data.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            findings.append(f"{path}:{line_number}: {exc}")
            continue
        findings.extend(
            _raw_text_and_secret_findings(
                payload,
                path=f"{path}:{line_number}",
            )
        )
    return findings


def _load_json_bytes(data: bytes) -> dict[str, Any]:
    payload = json.loads(data.decode("utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError("JSON artifact must contain an object")
    return payload


def _write_archive_validation_report(
    report: LiveConnectArchiveValidationReport,
) -> None:
    report.outputs["json"].write_text(
        json.dumps(
            live_connect_archive_validation_report_to_dict(report),
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_live_connect_archive_validation_markdown(report),
        encoding="utf-8",
    )


def _text_findings(member: _ArchiveMember) -> list[str]:
    text = member.source_path.read_text(encoding="utf-8", errors="replace")
    findings = []
    for pattern in (*SECRET_PATTERNS, *_LOCAL_PATH_PATTERNS):
        if re.search(pattern, text):
            findings.append(f"{member.archive_path}: unsafe string")
            break
    return findings


def _jsonl_findings(member: _ArchiveMember) -> list[str]:
    findings: list[str] = []
    for line_number, line in enumerate(
        member.source_path.read_text(encoding="utf-8-sig").splitlines(),
        1,
    ):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            findings.append(f"{member.archive_path}:{line_number}: {exc}")
            continue
        findings.extend(
            _raw_text_and_secret_findings(
                payload,
                path=f"{member.archive_path}:{line_number}",
            )
        )
    return findings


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
        for pattern in SECRET_PATTERNS:
            if re.search(pattern, value):
                findings.append(f"{path}: secret-like string")
                break
    return findings


def _archive_manifest(
    *,
    run_dir: Path,
    validation_dir: Path,
    summary: dict[str, Any],
    ledger: dict[str, Any],
    live_report: dict[str, Any],
    experiment_plan: dict[str, Any],
    connect_validation: LiveConnectValidationReport,
    trace_validation: TraceValidationReport,
    members: tuple[_ArchiveMember, ...],
) -> dict[str, Any]:
    selected_observation = _dict_value(
        _dict_value(summary.get("validation_metrics")).get("selected_observation")
    )
    return {
        "schema": LIVE_CONNECT_VALIDATION_PACKET_MANIFEST_SCHEMA,
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "mode": "live-connect-validation-packet",
        "connect_run": _shareable_path_label(
            run_dir,
            placeholder="<redacted-live-connect-run>",
        ),
        "validation_dir": _shareable_path_label(
            validation_dir,
            placeholder="<redacted-live-validation-dir>",
        ),
        "status": summary.get("status"),
        "verdict": ledger.get("verdict"),
        "provider_context": _dict_value(live_report.get("provider_context")),
        "experiment_plan": _summary_experiment_plan(experiment_plan),
        "plan_evaluation": _dict_value(summary.get("plan_evaluation")),
        "planned_refinement": _dict_value(summary.get("planned_refinement")),
        "observed_winner": _dict_value(summary.get("observed_winner")),
        "selected_validation_subject": selected_observation,
        "connect_check_status": connect_validation.status,
        "trace_check_status": trace_validation.status,
        "artifact_count": len(members),
        "artifacts": [
            {
                "path": member.archive_path,
                "source": member.source,
                "size_bytes": member.source_path.stat().st_size,
                "sha256": _sha256_file(member.source_path),
            }
            for member in members
        ],
        "privacy": {
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
            "archive_members": (
                "allowlisted live connector artifacts, sanitized current-window trace, "
                "trace/connect checks, validation ledger, and validation summary"
            ),
        },
        "evidence_boundary": (
            "This packet preserves the dry-run connector recommendation and a joined "
            "validation ledger. Treat it as reproducible evidence for review, not as "
            "automatic production routing or a provider-side mutation."
        ),
    }


def _write_archive_bytes(
    archive: zipfile.ZipFile,
    archive_path: str,
    data: bytes,
) -> None:
    info = zipfile.ZipInfo(archive_path)
    info.date_time = (1980, 1, 1, 0, 0, 0)
    info.compress_type = zipfile.ZIP_DEFLATED
    archive.writestr(info, data)


def _check(
    name: str,
    status: Status,
    evidence: str,
    remediation: str,
) -> LiveConnectArchiveCheck:
    return LiveConnectArchiveCheck(
        name=name,
        status=status,
        evidence=evidence,
        remediation=remediation,
    )


def _rollup_status(checks: tuple[LiveConnectArchiveCheck, ...]) -> Status:
    if any(check.status == "fail" for check in checks):
        return "fail"
    if any(check.status == "warn" for check in checks):
        return "warn"
    return "pass"


def _escape_table(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ValueError(f"missing JSON artifact: {path.name}")
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON artifact must contain an object: {path.name}")
    return payload


def _resolve_child(*, root: Path, relative_path: str) -> Path | None:
    raw_path = Path(relative_path)
    if raw_path.is_absolute() or ".." in raw_path.parts:
        return None
    path = root / raw_path
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return None
    return path


def _shareable_path_label(path: Path, *, placeholder: str) -> str:
    if path.is_absolute() or ".." in path.parts:
        return placeholder
    return path.as_posix()


def _allowed_structural_text_key(key: str, value: Any) -> bool:
    return key == "outputs" and isinstance(value, dict)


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


def _number_value(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    return None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
