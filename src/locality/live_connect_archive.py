from __future__ import annotations

import hashlib
import json
import re
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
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
LIVE_CONNECT_VALIDATION_SUMMARY_SCHEMA = "locality-live-connect-validation-summary-v1"
POLICY_VALIDATION_LEDGER_SCHEMA = "locality-policy-validation-ledger-v1"

_REQUIRED_CONNECT_ARTIFACTS = (
    "live_window_report.json",
    "live_window_report.md",
    "current_recommendation.json",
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
    _check_validation_summary(summary=summary, ledger=ledger, best_policy=best_policy)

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


def _check_validation_summary(
    *,
    summary: dict[str, Any],
    ledger: dict[str, Any],
    best_policy: dict[str, Any],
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


def _best_policy_prediction(best_policy: dict[str, Any]) -> tuple[str, int | None]:
    if best_policy.get("schema") != "locality-autolocality-best-policy-v1":
        raise ValueError("current best policy has an unsupported schema")
    policy = _dict_value(best_policy.get("policy"))
    raw_policy = policy.get("replay_policy") or policy.get("policy_name")
    return str(raw_policy), _optional_int(policy.get("lease_ms"))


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
    connect_validation: LiveConnectValidationReport,
    trace_validation: TraceValidationReport,
    members: tuple[_ArchiveMember, ...],
) -> dict[str, Any]:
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


def _optional_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
