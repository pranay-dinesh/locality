from __future__ import annotations

import io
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
from locality.live_connect_harness_plan import (
    CONNECTOR_SIDECAR_HARNESS_RUN_ARCHIVE_CHECK_SCHEMA,
    CONNECTOR_SIDECAR_HARNESS_RUN_CHECK_SCHEMA,
    validate_connector_sidecar_harness_plan,
    validate_connector_sidecar_harness_run,
    validate_connector_sidecar_harness_run_archive,
)
from locality.live_connect_sidecar import LIVE_CONNECTOR_SIDECAR_CHECK_SCHEMA

MODAL_CONNECTOR_SIDECAR_HARNESS_MANIFEST_SCHEMA = (
    "locality-modal-connector-sidecar-harness-manifest-v1"
)
MODAL_CONNECTOR_SIDECAR_HARNESS_CHECK_SCHEMA = (
    "locality-modal-connector-sidecar-harness-check-v1"
)
Status = Literal["pass", "warn", "fail"]
MAX_MODAL_HARNESS_EVIDENCE_BYTES = 80 * 1024 * 1024
_MODAL_HARNESS_PRIVACY_FLAGS = (
    "stored_prompt_text",
    "stored_completion_text",
    "stored_tool_output",
    "stored_kv_tensors",
    "stored_provider_secret",
)


@dataclass(frozen=True)
class ModalConnectorSidecarHarnessValidationReport:
    generated_at_utc: str
    status: Status
    evidence_path: Path
    checks: tuple[LiveConnectCheck, ...]
    outputs: dict[str, Path]


def build_modal_connector_sidecar_harness_manifest(
    *,
    run_label: str,
    model: str,
    calls: int,
    max_tokens: int,
    static_context_repetitions: int,
    poll_samples: int,
    sidecar_iterations: int,
    command_steps: list[dict[str, str]],
    artifacts: dict[str, str],
) -> dict[str, Any]:
    """Build the evidence manifest for the Modal connector-sidecar harness."""

    return {
        "schema": MODAL_CONNECTOR_SIDECAR_HARNESS_MANIFEST_SCHEMA,
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "run_label": run_label,
        "mode": "modal-vllm-connect-sidecar-harness",
        "dry_run_only": True,
        "runtime_mutation_allowed": False,
        "provider_mutation_allowed": False,
        "sidecar_execute_mode": "dry-run",
        "provider_context": {
            "provider_label": "modal",
            "accelerator_label": "l4",
            "deployment_label": "modal-vllm-connect-sidecar",
        },
        "workload": {
            "model": model,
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
        "command_steps": command_steps,
        "artifacts": artifacts,
        "privacy": {
            "stored_prompt_text": False,
            "stored_completion_text": False,
            "stored_tool_output": False,
            "stored_kv_tensors": False,
            "stored_provider_secret": False,
        },
        "control_boundary": (
            "This Modal harness starts a temporary vLLM sandbox, routes sanitized "
            "probe traffic through Locality Connect, polls Locality advisory "
            "artifacts, and runs the connector sidecar in dry-run mode. It does "
            "not mutate provider runtime state, KV cache state, production "
            "routing, GPU allocation, or any external deployment policy."
        ),
        "evidence_boundary": (
            "Harness output is external sandbox evidence for the Locality connector "
            "loop. It is not an automatic production optimizer and does not prove "
            "a policy claim without the connector checks, sidecar checks, sidecar "
            "run archive checks, and any separate validation packet required by "
            "the action plan."
        ),
    }


def render_modal_connector_sidecar_harness_markdown(manifest: dict[str, Any]) -> str:
    provider = _dict_value(manifest.get("provider_context"))
    workload = _dict_value(manifest.get("workload"))
    polling = _dict_value(manifest.get("polling"))
    lines = [
        "# Modal Connector Sidecar Harness",
        "",
        f"Run: `{manifest['run_label']}`",
        f"Mode: `{manifest['mode']}`",
        f"Dry-run only: `{manifest['dry_run_only']}`",
        f"Runtime mutation allowed: `{manifest['runtime_mutation_allowed']}`",
        f"Provider mutation allowed: `{manifest['provider_mutation_allowed']}`",
        "",
        "## Provider",
        "",
        f"Provider: `{_format_text(provider.get('provider_label'))}`",
        f"Accelerator: `{_format_text(provider.get('accelerator_label'))}`",
        f"Deployment: `{_format_text(provider.get('deployment_label'))}`",
        "",
        "## Workload",
        "",
        f"Model: `{_format_text(workload.get('model'))}`",
        f"Calls: `{_format_text(workload.get('calls'))}`",
        f"Max tokens: `{_format_text(workload.get('max_tokens'))}`",
        (
            "Static context repetitions: `"
            + _format_text(workload.get("static_context_repetitions"))
            + "`"
        ),
        "",
        "## Poll And Sidecar",
        "",
        f"Poll samples: `{_format_text(polling.get('poll_samples'))}`",
        f"Sidecar iterations: `{_format_text(polling.get('sidecar_iterations'))}`",
        f"Dedupe key: `{_format_text(polling.get('dedupe_key'))}`",
        "",
        "## Commands",
        "",
    ]
    for step in _list_value(manifest.get("command_steps")):
        if isinstance(step, dict):
            lines.append(f"- `{_format_text(step.get('name'))}`: `{_format_text(step.get('command'))}`")
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            str(manifest["control_boundary"]),
            "",
            str(manifest["evidence_boundary"]),
            "",
        ]
    )
    return "\n".join(lines)


def write_modal_connector_sidecar_harness_manifest(
    *,
    out_dir: Path,
    manifest: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "modal_connector_sidecar_harness_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (out_dir / "modal_connector_sidecar_harness_manifest.md").write_text(
        render_modal_connector_sidecar_harness_markdown(manifest),
        encoding="utf-8",
    )


def validate_modal_connector_sidecar_harness_evidence(
    *,
    evidence_path: Path,
    out_dir: Path | None = None,
    max_uncompressed_bytes: int = MAX_MODAL_HARNESS_EVIDENCE_BYTES,
) -> ModalConnectorSidecarHarnessValidationReport:
    """Validate Modal connector-sidecar harness evidence from a zip or directory."""

    output_dir = out_dir or evidence_path.parent / f"{evidence_path.stem}_harness_check"
    output_dir.mkdir(parents=True, exist_ok=True)
    checks: list[LiveConnectCheck] = []
    members: dict[str, bytes] = {}
    evidence_error: str | None = None
    if not evidence_path.exists():
        evidence_error = "evidence path is missing"
    elif evidence_path.is_dir():
        try:
            members = _read_directory_members(evidence_path)
        except OSError as exc:
            evidence_error = str(exc)
    elif evidence_path.suffix.lower() == ".zip":
        if not zipfile.is_zipfile(evidence_path):
            evidence_error = "evidence path is not a zip file"
        else:
            try:
                members = _read_zip_members(
                    evidence_path,
                    max_uncompressed_bytes=max_uncompressed_bytes,
                )
            except (OSError, zipfile.BadZipFile, ValueError) as exc:
                evidence_error = str(exc)
    else:
        evidence_error = "evidence path must be a directory or .zip file"

    checks.append(_check_evidence_present(evidence_path, evidence_error, members))
    manifest_member = _find_unique_member(
        members,
        "modal_connector_sidecar_harness_manifest.json",
    )
    manifest = _load_member_json(members, manifest_member)
    connect_check = _load_member_json(
        members,
        _find_suffix_member(members, "_connect_check/live_connect_check.json"),
    )
    poll_check = _load_member_json(
        members,
        _find_suffix_member(members, "_poll/connector_poll_check.json"),
    )
    sidecar_check = _load_member_json(
        members,
        _find_suffix_member(members, "_sidecar/sidecar_check.json"),
    )
    poll_summary = _load_member_json(
        members,
        _find_suffix_member(members, "_poll/connector_poll_summary.json"),
    )
    sidecar_summary = _load_member_json(
        members,
        _find_suffix_member(members, "_sidecar/sidecar_summary.json"),
    )
    sidecar_run_check = _load_member_json(
        members,
        _find_suffix_member(
            members,
            "_sidecar_run_check/connector_sidecar_harness_run_check.json",
        ),
    )
    sidecar_run_archive_check = _load_member_json(
        members,
        _find_suffix_member(
            members,
            "_sidecar_run_archive_check/connector_sidecar_harness_run_archive_check.json",
        ),
    )
    sidecar_plan = _load_member_json(
        members,
        _find_suffix_member(
            members,
            "_sidecar_plan/connector_sidecar_harness_plan.json",
        ),
    )
    sidecar_run_archive_member = _find_suffix_member(members, "_sidecar_run.zip")
    sidecar_plan_member = _find_suffix_member(
        members,
        "_sidecar_plan/connector_sidecar_harness_plan.json",
    )
    checks.extend(
        [
            _check_manifest(manifest_member, manifest),
            _check_required_harness_artifacts(members),
            _check_harness_member_surface(manifest, members),
            _check_manifest_artifact_labels(manifest, members),
            _check_manifest_sidecar_plan_context(manifest, sidecar_plan),
            _check_embedded_sidecar_plan(
                members=members,
                plan_member=sidecar_plan_member,
                output_dir=output_dir,
            ),
            _check_embedded_sidecar_run(
                members=members,
                plan_member=sidecar_plan_member,
                output_dir=output_dir,
            ),
            _check_nested_sidecar_run_archive(
                members=members,
                archive_member=sidecar_run_archive_member,
                output_dir=output_dir,
            ),
            _check_nested_sidecar_run_archive_context(
                manifest=manifest,
                members=members,
                archive_member=sidecar_run_archive_member,
            ),
            _check_harness_command_boundary(manifest),
            _check_harness_validation_statuses(
                connect_check=connect_check,
                poll_check=poll_check,
                sidecar_check=sidecar_check,
                sidecar_run_check=sidecar_run_check,
                sidecar_run_archive_check=sidecar_run_archive_check,
            ),
            _check_harness_loop_counts(
                manifest=manifest,
                poll_summary=poll_summary,
                sidecar_summary=sidecar_summary,
            ),
            _check_harness_privacy(
                manifest=manifest,
                connect_check=connect_check,
                poll_check=poll_check,
                sidecar_check=sidecar_check,
                poll_summary=poll_summary,
                sidecar_summary=sidecar_summary,
                sidecar_run_check=sidecar_run_check,
                sidecar_run_archive_check=sidecar_run_archive_check,
                members=members,
            ),
        ]
    )
    report = ModalConnectorSidecarHarnessValidationReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=_rollup_status(tuple(checks)),
        evidence_path=evidence_path,
        checks=tuple(checks),
        outputs={
            "json": output_dir / "modal_connector_sidecar_harness_check.json",
            "markdown": output_dir / "modal_connector_sidecar_harness_check.md",
        },
    )
    _write_harness_validation_report(report)
    return report


def modal_connector_sidecar_harness_validation_report_to_dict(
    report: ModalConnectorSidecarHarnessValidationReport,
) -> dict[str, Any]:
    return {
        "schema": MODAL_CONNECTOR_SIDECAR_HARNESS_CHECK_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "evidence_path": _shareable_path_label(
            report.evidence_path,
            placeholder="<redacted-modal-harness-evidence>",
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


def render_modal_connector_sidecar_harness_validation_markdown(
    report: ModalConnectorSidecarHarnessValidationReport,
) -> str:
    lines = [
        "# Modal Connector Sidecar Harness Check",
        "",
        f"Status: `{report.status}`",
        "Evidence: `"
        + _shareable_path_label(
            report.evidence_path,
            placeholder="<redacted-modal-harness-evidence>",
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


def _write_harness_validation_report(
    report: ModalConnectorSidecarHarnessValidationReport,
) -> None:
    report.outputs["json"].write_text(
        json.dumps(
            modal_connector_sidecar_harness_validation_report_to_dict(report),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_modal_connector_sidecar_harness_validation_markdown(report),
        encoding="utf-8",
    )


def _read_directory_members(root: Path) -> dict[str, bytes]:
    members: dict[str, bytes] = {}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.is_symlink():
            raise ValueError(f"evidence member must not be a symlink: {path.name}")
        member_name = _safe_directory_member_name(root=root, path=path)
        if member_name in members:
            raise ValueError(f"evidence has duplicate file: {member_name}")
        members[member_name] = path.read_bytes()
    return members


def _read_zip_members(
    archive_path: Path,
    *,
    max_uncompressed_bytes: int,
) -> dict[str, bytes]:
    members: dict[str, bytes] = {}
    total_size = 0
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            member_name = _safe_zip_member_name(info)
            if info.is_dir():
                continue
            total_size += info.file_size
            if total_size > max_uncompressed_bytes:
                raise ValueError("archive is too large to validate")
            if member_name in members:
                raise ValueError(f"archive has duplicate file: {member_name}")
            members[member_name] = archive.read(info)
    return members


def _safe_directory_member_name(*, root: Path, path: Path) -> str:
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"evidence member escapes root: {path}") from exc
    member_name = relative.as_posix()
    return _safe_posix_member_name(member_name)


def _safe_zip_member_name(info: zipfile.ZipInfo) -> str:
    if stat.S_IFMT(info.external_attr >> 16) == stat.S_IFLNK:
        raise ValueError(f"archive member must not be a symlink: {info.filename}")
    return _safe_posix_member_name(info.filename)


def _safe_posix_member_name(name: str) -> str:
    if "\\" in name:
        raise ValueError(f"archive member must use POSIX paths: {name}")
    raw_path = PurePosixPath(name)
    if raw_path.is_absolute():
        raise ValueError(f"archive member must be relative: {name}")
    parts = raw_path.parts
    if not parts or any(part in {"", ".", ".."} or ":" in part for part in parts):
        raise ValueError(f"archive member has unsafe path: {name}")
    return raw_path.as_posix()


def _check_evidence_present(
    evidence_path: Path,
    evidence_error: str | None,
    members: dict[str, bytes],
) -> LiveConnectCheck:
    if evidence_error is not None:
        return LiveConnectCheck(
            "modal_harness_evidence_present",
            "fail",
            evidence_error,
            "Provide the zip or extracted directory from the Modal connector-sidecar harness.",
        )
    if not members:
        return LiveConnectCheck(
            "modal_harness_evidence_present",
            "fail",
            "no files found",
            "Provide a non-empty Modal connector-sidecar harness packet.",
        )
    return LiveConnectCheck(
        "modal_harness_evidence_present",
        "pass",
        f"{len(members)} files found for "
        + _shareable_path_label(
            evidence_path,
            placeholder="<redacted-modal-harness-evidence>",
        ),
        "Evidence packet is present.",
    )


def _check_manifest(
    manifest_member: str | None,
    manifest: dict[str, Any],
) -> LiveConnectCheck:
    failures = []
    if manifest_member is None:
        failures.append("manifest=missing")
    if manifest.get("schema") != MODAL_CONNECTOR_SIDECAR_HARNESS_MANIFEST_SCHEMA:
        failures.append(f"schema={manifest.get('schema')!r}")
    if manifest.get("mode") != "modal-vllm-connect-sidecar-harness":
        failures.append(f"mode={manifest.get('mode')!r}")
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
    if manifest.get("sidecar_execute_mode") != "dry-run":
        failures.append(f"sidecar_execute_mode={manifest.get('sidecar_execute_mode')!r}")
    privacy_failure = _privacy_flags_failure(
        _dict_value(manifest.get("privacy")),
        _MODAL_HARNESS_PRIVACY_FLAGS,
    )
    if privacy_failure is not None:
        failures.append(f"privacy.{privacy_failure}")
    provider = _dict_value(manifest.get("provider_context"))
    if provider.get("provider_label") != "modal":
        failures.append(f"provider_label={provider.get('provider_label')!r}")
    if provider.get("accelerator_label") != "l4":
        failures.append(f"accelerator_label={provider.get('accelerator_label')!r}")
    if provider.get("deployment_label") != "modal-vllm-connect-sidecar":
        failures.append(f"deployment_label={provider.get('deployment_label')!r}")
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
            "modal_harness_manifest",
            "fail",
            ", ".join(failures),
            "Regenerate the harness packet with the current Modal connector-sidecar harness.",
        )
    return LiveConnectCheck(
        "modal_harness_manifest",
        "pass",
        f"manifest={manifest_member}",
        "Harness manifest is present and non-mutating.",
    )


def _check_required_harness_artifacts(members: dict[str, bytes]) -> LiveConnectCheck:
    required_suffixes = (
        "modal_connector_sidecar_harness_manifest.json",
        "modal_connector_sidecar_harness_manifest.md",
        "_connect_check/live_connect_check.json",
        "_poll/connector_poll_check.json",
        "_poll/connector_poll_summary.json",
        "_sidecar/sidecar_check.json",
        "_sidecar/sidecar_summary.json",
        "_sidecar_plan/connector_sidecar_harness_plan.json",
        "_sidecar_plan/connector_sidecar_harness_plan_check.json",
        "_sidecar_run_check/connector_sidecar_harness_run_check.json",
        "_sidecar_run.zip",
        "_sidecar_run_archive_check/connector_sidecar_harness_run_archive_check.json",
    )
    missing = [suffix for suffix in required_suffixes if _find_suffix_member(members, suffix) is None]
    if missing:
        return LiveConnectCheck(
            "modal_harness_required_artifacts",
            "fail",
            "missing: " + ", ".join(missing),
            "Regenerate the harness packet after all connect, poll, and sidecar checks complete.",
        )
    return LiveConnectCheck(
        "modal_harness_required_artifacts",
        "pass",
        f"{len(required_suffixes)} required artifacts found",
        "Required harness artifacts are present.",
    )


def _check_harness_member_surface(
    manifest: dict[str, Any],
    members: dict[str, bytes],
) -> LiveConnectCheck:
    allowed_text_suffixes = (".json", ".jsonl", ".md", ".tsv", ".txt", ".log", ".csv")
    unexpected = sorted(
        name
        for name in members
        if not PurePosixPath(name).name.endswith((*allowed_text_suffixes, ".zip"))
    )
    zip_members = sorted(name for name in members if PurePosixPath(name).name.endswith(".zip"))
    invalid_zip_members = [
        name for name in zip_members if not PurePosixPath(name).name.endswith("_sidecar_run.zip")
    ]
    if len(zip_members) > 1:
        unexpected.append("zip_count=" + str(len(zip_members)))
    unexpected.extend(invalid_zip_members)
    expected_labels, run_label_error = _expected_modal_harness_artifact_labels(manifest)
    if run_label_error is not None:
        unexpected.append(run_label_error)
    else:
        uncovered = [
            name
            for name in sorted(members)
            if not _modal_harness_member_is_expected(name, expected_labels)
        ]
        unexpected.extend(f"uncovered: {name}" for name in uncovered[:5])
    if unexpected:
        return LiveConnectCheck(
            "modal_harness_member_surface",
            "fail",
            "unexpected member type: " + ", ".join(unexpected[:5]),
            "Regenerate the Modal harness packet with text evidence and the nested sidecar zip only.",
        )
    return LiveConnectCheck(
        "modal_harness_member_surface",
        "pass",
        f"{len(members)} members use text or nested-zip evidence suffixes",
        "Harness packet member surface is bounded.",
    )


def _modal_harness_member_is_expected(
    member_name: str,
    expected_labels: dict[str, str],
) -> bool:
    run_root = expected_labels["run_root"]
    allowed_files = {
        f"{run_root}/modal_connector_sidecar_harness_manifest.json",
        f"{run_root}/modal_connector_sidecar_harness_manifest.md",
        expected_labels["vllm_log"],
        expected_labels["connect_log"],
        expected_labels["sidecar_run_archive"],
    }
    if member_name in allowed_files:
        return True
    allowed_dir_keys = (
        "connect_dir",
        "packet_probe_dir",
        "connect_check_dir",
        "poll_dir",
        "sidecar_dir",
        "sidecar_plan_dir",
        "sidecar_run_check_dir",
        "sidecar_run_archive_check_dir",
    )
    return any(
        member_name.startswith(expected_labels[key] + "/") for key in allowed_dir_keys
    )


def _check_manifest_artifact_labels(
    manifest: dict[str, Any],
    members: dict[str, bytes],
) -> LiveConnectCheck:
    artifacts = _dict_value(manifest.get("artifacts"))
    expected_labels, run_label_error = _expected_modal_harness_artifact_labels(manifest)
    required_keys = set(expected_labels)
    missing_keys = sorted(required_keys - set(artifacts))
    failures = [f"missing artifact label: {key}" for key in missing_keys]
    unknown_keys = sorted(set(artifacts) - required_keys)
    failures.extend(f"unknown artifact label: {key}" for key in unknown_keys)
    if run_label_error is not None:
        failures.append(run_label_error)
    for key, raw_label in sorted(artifacts.items()):
        if not isinstance(raw_label, str) or not raw_label.strip():
            failures.append(f"{key}=empty")
            continue
        try:
            label = _safe_posix_member_name(raw_label.strip().rstrip("/"))
        except ValueError as exc:
            failures.append(f"{key}: {exc}")
            continue
        expected_label = expected_labels.get(key)
        if expected_label is not None and label != expected_label:
            failures.append(f"{key}=unexpected label {label}; expected {expected_label}")
            continue
        if _artifact_label_is_file(label):
            if label not in members:
                failures.append(f"{key}=missing file {label}")
            continue
        prefix = label + "/"
        if not any(name.startswith(prefix) for name in members):
            failures.append(f"{key}=missing directory {label}")
    if failures:
        return LiveConnectCheck(
            "modal_harness_manifest_artifacts",
            "fail",
            "; ".join(failures[:5]),
            "Regenerate the Modal harness packet so manifest artifact labels match packet members.",
        )
    return LiveConnectCheck(
        "modal_harness_manifest_artifacts",
        "pass",
        f"{len(artifacts)} manifest artifact labels matched packet members",
        "Manifest artifact labels are consistent with packet contents.",
    )


def _expected_modal_harness_artifact_labels(
    manifest: dict[str, Any],
) -> tuple[dict[str, str], str | None]:
    run_label = manifest.get("run_label")
    if not isinstance(run_label, str) or not run_label.strip():
        return {}, "run_label=missing"
    run_label = run_label.strip()
    if PurePosixPath(run_label).name != run_label:
        return {}, f"run_label=unsafe {run_label!r}"
    try:
        _safe_posix_member_name(run_label)
    except ValueError as exc:
        return {}, f"run_label: {exc}"
    return (
        {
            "run_root": f"runs/{run_label}",
            "connect_dir": f"runs/{run_label}/connect",
            "packet_probe_dir": f"runs/{run_label}/packet_probe",
            "vllm_log": f"runs/{run_label}/vllm_server.log",
            "connect_log": f"runs/{run_label}/locality_connect.log",
            "connect_check_dir": f"reports/{run_label}_connect_check",
            "poll_dir": f"reports/{run_label}_poll",
            "sidecar_dir": f"reports/{run_label}_sidecar",
            "sidecar_plan_dir": f"reports/{run_label}_sidecar_plan",
            "sidecar_run_check_dir": f"reports/{run_label}_sidecar_run_check",
            "sidecar_run_archive": f"reports/{run_label}_sidecar_run.zip",
            "sidecar_run_archive_check_dir": (
                f"reports/{run_label}_sidecar_run_archive_check"
            ),
        },
        None,
    )


def _artifact_label_is_file(label: str) -> bool:
    suffix = PurePosixPath(label).suffix
    return bool(suffix)


def _privacy_flags_failure(
    privacy: dict[str, Any],
    privacy_flags: tuple[str, ...],
) -> str | None:
    for key in privacy_flags:
        if privacy.get(key) is not False:
            return key
    return None


def _is_non_bool_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_manifest_sidecar_plan_context(
    manifest: dict[str, Any],
    sidecar_plan: dict[str, Any],
) -> LiveConnectCheck:
    manifest_context = _dict_value(manifest.get("provider_context"))
    plan_context = _dict_value(sidecar_plan.get("provider_context"))
    target = _dict_value(sidecar_plan.get("target"))
    manifest_workload = _dict_value(manifest.get("workload"))
    plan_workload = _dict_value(sidecar_plan.get("workload"))
    manifest_polling = _dict_value(manifest.get("polling"))
    plan_polling = _dict_value(sidecar_plan.get("polling"))
    failures = []
    for key in ("provider_label", "accelerator_label", "deployment_label"):
        if manifest_context.get(key) != plan_context.get(key):
            failures.append(
                f"{key}: manifest={manifest_context.get(key)!r} "
                f"plan={plan_context.get(key)!r}"
            )
    if target.get("model") != manifest_workload.get("model"):
        failures.append(
            "model: manifest="
            f"{manifest_workload.get('model')!r} "
            f"plan={target.get('model')!r}"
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
            "modal_harness_sidecar_plan_context",
            "fail",
            "; ".join(failures[:5]),
            "Regenerate the Modal harness packet so manifest and sidecar plan context agree.",
        )
    return LiveConnectCheck(
        "modal_harness_sidecar_plan_context",
        "pass",
        "provider, workload, and polling context match embedded sidecar plan",
        "Manifest and embedded sidecar plan context agree.",
    )


def _check_embedded_sidecar_plan(
    *,
    members: dict[str, bytes],
    plan_member: str | None,
    output_dir: Path,
) -> LiveConnectCheck:
    if plan_member is None:
        return LiveConnectCheck(
            "modal_harness_sidecar_plan",
            "fail",
            "sidecar harness plan is missing",
            "Regenerate the Modal harness packet with connect-sidecar-plan.",
        )
    with tempfile.TemporaryDirectory(prefix="locality-sidecar-plan-") as temp_dir:
        plan_path = Path(temp_dir) / "connector_sidecar_harness_plan.json"
        plan_path.write_bytes(members[plan_member])
        try:
            report = validate_connector_sidecar_harness_plan(
                plan_path=plan_path,
                out_dir=output_dir / "nested_sidecar_plan_check",
            )
        except Exception as exc:
            return LiveConnectCheck(
                "modal_harness_sidecar_plan",
                "fail",
                str(exc),
                "Regenerate the embedded sidecar plan and Modal harness packet.",
            )
    if report.status != "pass":
        failed = ", ".join(
            check.name for check in report.checks if check.status == "fail"
        )
        evidence = failed or f"status={report.status}"
        return LiveConnectCheck(
            "modal_harness_sidecar_plan",
            "fail" if report.status == "fail" else "warn",
            evidence,
            "Fix the embedded sidecar plan before sharing the Modal harness packet.",
        )
    return LiveConnectCheck(
        "modal_harness_sidecar_plan",
        "pass",
        plan_member,
        "Embedded sidecar harness plan validates independently.",
    )


def _check_nested_sidecar_run_archive(
    *,
    members: dict[str, bytes],
    archive_member: str | None,
    output_dir: Path,
) -> LiveConnectCheck:
    if archive_member is None:
        return LiveConnectCheck(
            "modal_harness_sidecar_run_archive",
            "fail",
            "sidecar run archive is missing",
            "Regenerate the Modal harness packet with connect-sidecar-run-archive.",
        )
    with tempfile.TemporaryDirectory(prefix="locality-sidecar-run-archive-") as temp_dir:
        archive_path = Path(temp_dir) / "sidecar_run.zip"
        archive_path.write_bytes(members[archive_member])
        try:
            report = validate_connector_sidecar_harness_run_archive(
                archive_path=archive_path,
                out_dir=output_dir / "nested_sidecar_run_archive_check",
            )
        except Exception as exc:
            return LiveConnectCheck(
                "modal_harness_sidecar_run_archive",
                "fail",
                str(exc),
                "Regenerate the nested sidecar run archive and Modal harness packet.",
            )
    if report.status != "pass":
        failed = ", ".join(
            check.name for check in report.checks if check.status == "fail"
        )
        evidence = failed or f"status={report.status}"
        return LiveConnectCheck(
            "modal_harness_sidecar_run_archive",
            "fail" if report.status == "fail" else "warn",
            evidence,
            "Fix the nested sidecar run archive before sharing the Modal harness packet.",
        )
    return LiveConnectCheck(
        "modal_harness_sidecar_run_archive",
        "pass",
        archive_member,
        "Nested sidecar run archive validates independently.",
    )


def _check_nested_sidecar_run_archive_context(
    *,
    manifest: dict[str, Any],
    members: dict[str, bytes],
    archive_member: str | None,
) -> LiveConnectCheck:
    archive_manifest, error = _nested_sidecar_run_archive_manifest(
        members=members,
        archive_member=archive_member,
    )
    if error is not None:
        return LiveConnectCheck(
            "modal_harness_sidecar_run_archive_context",
            "fail",
            error,
            "Regenerate the nested sidecar run archive from the same Modal harness run.",
        )
    modal_context = _dict_value(manifest.get("provider_context"))
    archive_context = _dict_value(archive_manifest.get("provider_context"))
    modal_workload = _dict_value(manifest.get("workload"))
    archive_target = _dict_value(archive_manifest.get("target"))
    archive_workload = _dict_value(archive_manifest.get("workload"))
    modal_polling = _dict_value(manifest.get("polling"))
    archive_polling = _dict_value(archive_manifest.get("polling"))
    failures = []
    for key in ("provider_label", "accelerator_label", "deployment_label"):
        if modal_context.get(key) != archive_context.get(key):
            failures.append(
                f"{key}: manifest={modal_context.get(key)!r} "
                f"archive={archive_context.get(key)!r}"
            )
    if modal_workload.get("model") != archive_target.get("model"):
        failures.append(
            "model: manifest="
            f"{modal_workload.get('model')!r} "
            f"archive={archive_target.get('model')!r}"
        )
    for key in ("calls", "max_tokens", "static_context_repetitions"):
        if modal_workload.get(key) != archive_workload.get(key):
            failures.append(
                f"workload.{key}: manifest={modal_workload.get(key)!r} "
                f"archive={archive_workload.get(key)!r}"
            )
    for key in ("poll_samples", "sidecar_iterations", "dedupe_key"):
        if modal_polling.get(key) != archive_polling.get(key):
            failures.append(
                f"polling.{key}: manifest={modal_polling.get(key)!r} "
                f"archive={archive_polling.get(key)!r}"
            )
    if failures:
        return LiveConnectCheck(
            "modal_harness_sidecar_run_archive_context",
            "fail",
            "; ".join(failures[:5]),
            "Regenerate the nested sidecar run archive from the same Modal harness run.",
        )
    return LiveConnectCheck(
        "modal_harness_sidecar_run_archive_context",
        "pass",
        "nested archive provider, workload, and polling context match Modal manifest",
        "Nested sidecar run archive context agrees with the Modal harness.",
    )


def _nested_sidecar_run_archive_manifest(
    *,
    members: dict[str, bytes],
    archive_member: str | None,
) -> tuple[dict[str, Any], str | None]:
    if archive_member is None:
        return {}, "sidecar run archive is missing"
    try:
        with zipfile.ZipFile(io.BytesIO(members[archive_member])) as archive:
            payload = json.loads(archive.read("manifest.json").decode("utf-8-sig"))
    except (
        KeyError,
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        zipfile.BadZipFile,
    ) as exc:
        return {}, f"nested archive manifest unreadable: {exc}"
    if not isinstance(payload, dict):
        return {}, "nested archive manifest is not an object"
    return payload, None


def _check_embedded_sidecar_run(
    *,
    members: dict[str, bytes],
    plan_member: str | None,
    output_dir: Path,
) -> LiveConnectCheck:
    if plan_member is None:
        return LiveConnectCheck(
            "modal_harness_sidecar_run",
            "fail",
            "sidecar harness plan is missing",
            "Regenerate the Modal harness packet with connect-sidecar-plan.",
        )
    with tempfile.TemporaryDirectory(prefix="locality-sidecar-run-") as temp_dir:
        workspace_dir = Path(temp_dir)
        try:
            _write_members_to_workspace(members=members, workspace_dir=workspace_dir)
            report = validate_connector_sidecar_harness_run(
                plan_path=workspace_dir / plan_member,
                workspace_dir=workspace_dir,
                out_dir=output_dir / "nested_sidecar_run_check",
            )
        except Exception as exc:
            return LiveConnectCheck(
                "modal_harness_sidecar_run",
                "fail",
                str(exc),
                "Regenerate the embedded sidecar run evidence and Modal harness packet.",
            )
    if report.status != "pass":
        failed = ", ".join(
            check.name for check in report.checks if check.status == "fail"
        )
        evidence = failed or f"status={report.status}"
        return LiveConnectCheck(
            "modal_harness_sidecar_run",
            "fail" if report.status == "fail" else "warn",
            evidence,
            "Fix the embedded sidecar run artifacts before sharing the Modal harness packet.",
        )
    return LiveConnectCheck(
        "modal_harness_sidecar_run",
        "pass",
        plan_member,
        "Embedded sidecar run artifacts validate independently.",
    )


def _write_members_to_workspace(
    *,
    members: dict[str, bytes],
    workspace_dir: Path,
) -> None:
    for member_name, payload in members.items():
        safe_name = _safe_posix_member_name(member_name)
        member_path = workspace_dir.joinpath(*PurePosixPath(safe_name).parts)
        member_path.parent.mkdir(parents=True, exist_ok=True)
        member_path.write_bytes(payload)


def _check_harness_command_boundary(manifest: dict[str, Any]) -> LiveConnectCheck:
    raw_command_steps = manifest.get("command_steps")
    command_steps: list[dict[str, Any]] = []
    command_shape_failures: list[str] = []
    if not isinstance(raw_command_steps, list):
        command_shape_failures.append("command_steps=list required")
    else:
        for index, item in enumerate(raw_command_steps):
            if not isinstance(item, dict):
                command_shape_failures.append(f"command_steps[{index}]=object required")
                continue
            name = item.get("name")
            command = item.get("command")
            if not isinstance(name, str) or not name.strip():
                command_shape_failures.append(f"command_steps[{index}].name=string required")
            if not isinstance(command, str) or not command.strip():
                command_shape_failures.append(
                    f"command_steps[{index}].command=string required"
                )
            command_steps.append(item)
    required_steps = {
        "start_vllm": "vllm serve ",
        "start_locality_connect": "locality.cli connect ",
        "run_sanitized_probe": "run_agent_packet_probe.py",
        "connect_check": "locality.cli connect-check",
        "connect_poll": "locality.cli connect-poll",
        "connect_poll_check": "locality.cli connect-poll-check",
        "connect_sidecar": "locality.cli connect-sidecar",
        "connect_sidecar_check": "locality.cli connect-sidecar-check",
        "connect_sidecar_plan_check": "locality.cli connect-sidecar-plan-check",
        "connect_sidecar_run_check": "locality.cli connect-sidecar-run-check",
        "connect_sidecar_run_archive": "locality.cli connect-sidecar-run-archive",
        "connect_sidecar_run_archive_check": (
            "locality.cli connect-sidecar-run-archive-check"
        ),
    }
    step_names = [str(item.get("name") or "") for item in command_steps]
    command_by_name = {
        str(item.get("name") or ""): str(item.get("command") or "")
        for item in command_steps
    }
    commands = [str(item.get("command") or "") for item in command_steps]
    failures = command_shape_failures[:]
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
    if manifest.get("sidecar_execute_mode") != "dry-run":
        failures.append(f"sidecar_execute_mode={manifest.get('sidecar_execute_mode')!r}")
    if failures:
        return LiveConnectCheck(
            "modal_harness_command_boundary",
            "fail",
            ", ".join(failures),
            "Harness command manifest must run the connector sidecar in dry-run mode only.",
        )
    return LiveConnectCheck(
        "modal_harness_command_boundary",
        "pass",
        f"{len(commands)} command steps recorded with dry-run sidecar",
        "Harness command boundary is explicit.",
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


def _check_harness_validation_statuses(
    *,
    connect_check: dict[str, Any],
    poll_check: dict[str, Any],
    sidecar_check: dict[str, Any],
    sidecar_run_check: dict[str, Any],
    sidecar_run_archive_check: dict[str, Any],
) -> LiveConnectCheck:
    failures = []
    expected_schemas = (
        ("connect_check", connect_check, LIVE_CONNECT_CHECK_SCHEMA),
        ("poll_check", poll_check, LIVE_CONNECTOR_POLL_CHECK_SCHEMA),
        ("sidecar_check", sidecar_check, LIVE_CONNECTOR_SIDECAR_CHECK_SCHEMA),
        (
            "sidecar_run_check",
            sidecar_run_check,
            CONNECTOR_SIDECAR_HARNESS_RUN_CHECK_SCHEMA,
        ),
        (
            "sidecar_run_archive_check",
            sidecar_run_archive_check,
            CONNECTOR_SIDECAR_HARNESS_RUN_ARCHIVE_CHECK_SCHEMA,
        ),
    )
    for label, payload, expected_schema in expected_schemas:
        if payload.get("schema") != expected_schema:
            failures.append(f"{label}.schema={payload.get('schema')!r}")
    if connect_check.get("status") == "fail":
        failures.append("connect_check.status=fail")
    if not connect_check:
        failures.append("connect_check=missing")
    if poll_check.get("status") != "pass":
        failures.append(f"poll_check.status={poll_check.get('status')!r}")
    if sidecar_check.get("status") != "pass":
        failures.append(f"sidecar_check.status={sidecar_check.get('status')!r}")
    if sidecar_run_check.get("status") != "pass":
        failures.append(f"sidecar_run_check.status={sidecar_run_check.get('status')!r}")
    if sidecar_run_archive_check.get("status") != "pass":
        failures.append(
            "sidecar_run_archive_check.status="
            f"{sidecar_run_archive_check.get('status')!r}"
        )
    if failures:
        return LiveConnectCheck(
            "modal_harness_validation_statuses",
            "fail",
            ", ".join(failures),
            "Rerun the harness after fixing failed connector, poll, or sidecar checks.",
        )
    return LiveConnectCheck(
        "modal_harness_validation_statuses",
        "pass",
        (
            f"connect={connect_check.get('status')}, "
            f"poll={poll_check.get('status')}, "
            f"sidecar={sidecar_check.get('status')}, "
            f"run={sidecar_run_check.get('status')}, "
            f"archive={sidecar_run_archive_check.get('status')}"
        ),
        "Harness validation checks passed.",
    )


def _check_harness_loop_counts(
    *,
    manifest: dict[str, Any],
    poll_summary: dict[str, Any],
    sidecar_summary: dict[str, Any],
) -> LiveConnectCheck:
    polling = _dict_value(manifest.get("polling"))
    failures = []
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
            "modal_harness_loop_counts",
            "fail",
            "; ".join(failures),
            "Regenerate the Modal harness packet so declared loop counts match evidence summaries.",
        )
    return LiveConnectCheck(
        "modal_harness_loop_counts",
        "pass",
        (
            f"polls={poll_summary.get('poll_count', 'n/a')}, "
            f"sidecar_events={sidecar_summary.get('event_count', 'n/a')}"
        ),
        "Modal harness loop counts match poll and sidecar summaries.",
    )


def _check_harness_privacy(
    *,
    manifest: dict[str, Any],
    connect_check: dict[str, Any],
    poll_check: dict[str, Any],
    sidecar_check: dict[str, Any],
    poll_summary: dict[str, Any],
    sidecar_summary: dict[str, Any],
    sidecar_run_check: dict[str, Any],
    sidecar_run_archive_check: dict[str, Any],
    members: dict[str, bytes],
) -> LiveConnectCheck:
    findings: list[str] = []
    for label, payload in (
        ("modal_connector_sidecar_harness_manifest.json", manifest),
        ("live_connect_check.json", connect_check),
        ("connector_poll_check.json", poll_check),
        ("sidecar_check.json", sidecar_check),
        ("connector_poll_summary.json", poll_summary),
        ("sidecar_summary.json", sidecar_summary),
        ("connector_sidecar_harness_run_check.json", sidecar_run_check),
        (
            "connector_sidecar_harness_run_archive_check.json",
            sidecar_run_archive_check,
        ),
    ):
        findings.extend(_raw_text_and_secret_findings(payload, path=label))
    findings.extend(_text_member_privacy_findings(members))
    if findings:
        return LiveConnectCheck(
            "modal_harness_raw_text_and_secret_absent",
            "fail",
            "; ".join(findings[:5]),
            "Remove raw text fields, local paths, logs, or secrets and regenerate the harness packet.",
        )
    return LiveConnectCheck(
        "modal_harness_raw_text_and_secret_absent",
        "pass",
        "checked manifest, JSON summaries, and text/log packet members",
        "No raw text fields, local paths, logs, or common secret patterns were found.",
    )


def _text_member_privacy_findings(members: dict[str, bytes]) -> list[str]:
    findings: list[str] = []
    text_suffixes = (".json", ".jsonl", ".md", ".tsv", ".txt", ".log", ".csv")
    for name, raw in members.items():
        if not name.endswith(text_suffixes):
            continue
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("utf-8", errors="replace")
        findings.extend(_raw_text_and_secret_findings(text, path=name))
    return findings


def _find_unique_member(members: dict[str, bytes], suffix: str) -> str | None:
    matches = [name for name in members if name.endswith(suffix)]
    if len(matches) != 1:
        return None
    return matches[0]


def _find_suffix_member(members: dict[str, bytes], suffix: str) -> str | None:
    matches = [name for name in members if name.endswith(suffix)]
    return matches[0] if len(matches) == 1 else None


def _load_member_json(
    members: dict[str, bytes],
    member: str | None,
) -> dict[str, Any]:
    if member is None:
        return {}
    try:
        payload = json.loads(members[member].decode("utf-8-sig"))
    except (KeyError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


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
