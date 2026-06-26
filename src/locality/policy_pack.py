from __future__ import annotations

import csv
import hashlib
import json
import re
import stat
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal, TypeGuard
from zipfile import ZipInfo

import yaml

from locality.policy_replay import REPLAY_POLICIES

POLICY_PACK_SCHEMA = "locality-runtime-policy-pack-v1"
PROFILE_SCHEMA = "locality-agent-performance-profile-v1"
POLICY_PACK_CHECK_SCHEMA = "locality-policy-pack-check-v1"
POLICY_PACK_MANIFEST_SCHEMA = "locality-policy-pack-manifest-v1"
MAX_POLICY_PACK_ARCHIVE_BYTES = 100 * 1024 * 1024
NO_ROUTING_CHANGE_POLICY = "no-routing-change"
ALLOWED_POLICY_NAMES = frozenset(
    (*REPLAY_POLICIES, "phase-locality-lease", NO_ROUTING_CHANGE_POLICY)
)
REQUIRED_EVIDENCE_KEYS = (
    "profile",
    "trace_check_json",
    "trace_check_report",
    "replay_results",
    "report",
    "policy_replay_report",
    "policy_autotune_report",
)
REQUIRED_SAFE_OPTIMIZATIONS = (
    "deterministic_response_dedup",
    "canonicalize_prompt_layout",
    "context_compaction",
)
REQUIRED_REPORT_PHRASES = (
    "offline evidence",
    "report-only",
    "not an automatic production config change",
)
FORBIDDEN_CLAIM_PATTERNS = (
    r"\bbeats\s+(vllm|sglang|dynamo)\b",
    r"\bproduction\s+autopilot\b",
    r"\bproven\s+(cost|latency|performance)\s+wins?\b",
    r"\bautomatically\s+routes?\b",
    r"\bautomatically\s+changes?\s+power\s+caps?\b",
)
LOCAL_PATH_PRIVACY_PATTERNS = (
    ("windows_drive_path", re.compile(r"\b[A-Za-z]:[\\/][^\s`'\")]+")),
    ("windows_unc_path", re.compile(r"(?<![A-Za-z0-9_.-])\\\\[^\\/\s`'\"]+[\\/][^\s`'\"]+")),
    (
        "unix_home_or_tmp_path",
        re.compile(r"(?<!:)\/(?:Users|home|tmp|private\/var|var\/folders)\/[^\s`'\")]+"),
    ),
)

Status = Literal["pass", "warn", "fail"]


@dataclass(frozen=True)
class PolicyPackCheck:
    name: str
    status: Status
    evidence: str
    remediation: str


@dataclass(frozen=True)
class PolicyPackValidationReport:
    generated_at_utc: str
    status: Status
    pack_dir: Path
    checks: tuple[PolicyPackCheck, ...]
    outputs: dict[str, Path]


@dataclass(frozen=True)
class PolicyPackArchiveResult:
    pack_dir: Path
    archive_path: Path
    validation: PolicyPackValidationReport
    artifact_count: int


def validate_policy_pack(
    *,
    pack_dir: Path,
    out_dir: Path | None = None,
) -> PolicyPackValidationReport:
    """Validate a report-only runtime policy pack and write check artifacts."""

    output_dir = _default_output_dir(pack_dir=pack_dir, out_dir=out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    profile_path = pack_dir / "profile.json"
    policy_path = pack_dir / "policy.yaml"
    profile, profile_error = _load_json(profile_path)
    policy, policy_error = _load_yaml(policy_path)

    checks = [
        _check_pack_directory(pack_dir),
        _check_profile(profile_path, profile, profile_error),
        _check_policy_schema(policy_path, policy, policy_error),
        _check_routing_policy(policy),
        _check_safe_optimizations(policy),
        _check_evidence_artifacts(pack_dir, policy),
        _check_manifest_integrity(pack_dir),
    ]
    if packet_summary_check := _check_packet_summary_privacy(pack_dir, policy):
        checks.append(packet_summary_check)
    checks.extend(
        [
            _check_source_trace_check(pack_dir, policy),
            _check_source_context_phase_evidence(pack_dir, policy),
            _check_replay_csv(pack_dir, policy),
            _check_report_claim_boundaries(pack_dir, policy),
            _check_local_path_privacy(pack_dir, policy),
            _check_profile_policy_consistency(profile, policy),
        ]
    )
    status = _rollup_status(checks)
    report = PolicyPackValidationReport(
        generated_at_utc=datetime.now(UTC).replace(microsecond=0).isoformat(),
        status=status,
        pack_dir=pack_dir,
        checks=tuple(checks),
        outputs={
            "json": output_dir / "policy_pack_check.json",
            "markdown": output_dir / "policy_pack_check.md",
        },
    )
    _write_validation_report(report)
    return report


def validate_policy_pack_archive(
    *,
    archive_path: Path,
    out_dir: Path | None = None,
    max_uncompressed_bytes: int = MAX_POLICY_PACK_ARCHIVE_BYTES,
) -> PolicyPackValidationReport:
    """Safely extract and validate a zipped policy pack."""

    if not archive_path.exists() or not archive_path.is_file():
        raise ValueError(f"policy pack archive not found: {archive_path}")
    if not zipfile.is_zipfile(archive_path):
        raise ValueError(f"policy pack archive is not a zip file: {archive_path}")

    if out_dir is not None:
        pack_dir = _archive_extraction_dir(archive_path=archive_path, out_dir=out_dir)
        _safe_extract_policy_pack_archive(
            archive_path=archive_path,
            pack_dir=pack_dir,
            max_uncompressed_bytes=max_uncompressed_bytes,
        )
        return validate_policy_pack(pack_dir=pack_dir, out_dir=out_dir)

    with tempfile.TemporaryDirectory(prefix="locality-policy-pack-") as raw_tmp_dir:
        pack_dir = Path(raw_tmp_dir) / "pack"
        pack_dir.mkdir()
        _safe_extract_policy_pack_archive(
            archive_path=archive_path,
            pack_dir=pack_dir,
            max_uncompressed_bytes=max_uncompressed_bytes,
        )
        return validate_policy_pack(pack_dir=pack_dir, out_dir=out_dir)


def create_policy_pack_archive(
    *,
    pack_dir: Path,
    archive_path: Path,
    strict: bool = False,
) -> PolicyPackArchiveResult:
    """Validate a policy pack and write a shareable zip archive."""

    validation = validate_policy_pack(pack_dir=pack_dir)
    if validation.status == "fail" or (strict and validation.status == "warn"):
        rejected = ", ".join(
            check.name
            for check in validation.checks
            if check.status == "fail" or (strict and check.status == "warn")
        )
        reason = "strict validation" if strict and validation.status == "warn" else "validation"
        raise ValueError(f"policy pack failed {reason}: {rejected}")
    manifest, error = _load_json(pack_dir / "manifest.json")
    if error is not None or not isinstance(manifest, dict):
        raise ValueError("policy pack manifest is missing or unreadable")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list):
        raise ValueError("policy pack manifest has no artifacts list")
    archive_members = _archive_member_paths(pack_dir=pack_dir, artifacts=artifacts)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        archive_path,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as archive:
        for relative_path, path in archive_members:
            info = zipfile.ZipInfo(relative_path)
            info.date_time = (1980, 1, 1, 0, 0, 0)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())
    return PolicyPackArchiveResult(
        pack_dir=pack_dir,
        archive_path=archive_path,
        validation=validation,
        artifact_count=len(archive_members),
    )


def write_policy_pack_manifest(*, pack_dir: Path) -> dict[str, Any]:
    """Write a self-contained manifest for a generated policy pack."""

    policy, _ = _load_yaml(pack_dir / "policy.yaml")
    artifact_paths = _manifest_artifact_paths(pack_dir=pack_dir, policy=policy)
    manifest = {
        "schema": POLICY_PACK_MANIFEST_SCHEMA,
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "pack_dir": ".",
        "artifact_count": len(artifact_paths),
        "artifacts": [
            _manifest_artifact_entry(pack_dir=pack_dir, path=path)
            for path in artifact_paths
        ],
    }
    (pack_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return manifest


def policy_pack_validation_report_to_dict(
    report: PolicyPackValidationReport,
) -> dict[str, Any]:
    return {
        "schema": POLICY_PACK_CHECK_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "pack_dir": str(report.pack_dir),
        "checks": [
            {
                "name": check.name,
                "status": check.status,
                "evidence": check.evidence,
                "remediation": check.remediation,
            }
            for check in report.checks
        ],
        "outputs": {key: str(path) for key, path in report.outputs.items()},
    }


def render_policy_pack_validation_markdown(report: PolicyPackValidationReport) -> str:
    lines = [
        "# Locality Policy Pack Check",
        "",
        f"Status: `{report.status}`",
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


def _check_pack_directory(pack_dir: Path) -> PolicyPackCheck:
    if not pack_dir.exists():
        return _check(
            "pack_directory_present",
            "fail",
            _standalone_path_label(pack_dir),
            "Generate a policy pack with `locality policy-pack`.",
        )
    if not pack_dir.is_dir():
        return _check(
            "pack_directory_present",
            "fail",
            _standalone_path_label(pack_dir),
            "Policy pack path must be a directory.",
        )
    return _check(
        "pack_directory_present",
        "pass",
        ".",
        "Policy pack directory exists.",
    )


def _check_profile(path: Path, profile: Any, error: str | None) -> PolicyPackCheck:
    if error is not None:
        return _check("profile_readable", "fail", str(path), error)
    if not isinstance(profile, dict):
        return _check("profile_readable", "fail", str(path), "profile.json must be a JSON object.")
    workload = _mapping(profile.get("workload"))
    signals = _mapping(profile.get("signals"))
    failures: list[str] = []
    if profile.get("schema") != PROFILE_SCHEMA:
        failures.append(f"schema={profile.get('schema')!r}")
    for key in ("request_count", "routed_request_count", "session_count"):
        value = workload.get(key)
        if not _is_nonnegative_int(value) or int(value) <= 0:
            failures.append(f"workload.{key}={value!r}")
    worker_count = signals.get("worker_count")
    if not _is_nonnegative_int(worker_count) or int(worker_count) <= 0:
        failures.append(f"signals.worker_count={worker_count!r}")
    if not isinstance(signals.get("recommended_policy"), str):
        failures.append("signals.recommended_policy missing")
    if failures:
        return _check(
            "profile_readable",
            "fail",
            ", ".join(failures),
            "Regenerate the pack from a sanitized trace with routed LLM requests.",
        )
    return _check(
        "profile_readable",
        "pass",
        f"{workload['request_count']} requests / {workload['session_count']} sessions",
        "Profile schema and workload counters are valid.",
    )


def _check_policy_schema(path: Path, policy: Any, error: str | None) -> PolicyPackCheck:
    if error is not None:
        return _check("policy_schema", "fail", str(path), error)
    if not isinstance(policy, dict):
        return _check("policy_schema", "fail", str(path), "policy.yaml must be a YAML object.")
    failures: list[str] = []
    if policy.get("schema") != POLICY_PACK_SCHEMA:
        failures.append(f"schema={policy.get('schema')!r}")
    if policy.get("mode") != "report-only":
        failures.append(f"mode={policy.get('mode')!r}")
    if failures:
        return _check(
            "policy_schema",
            "fail",
            ", ".join(failures),
            "Policy packs must remain schema v1 and report-only until live validation exists.",
        )
    return _check(
        "policy_schema",
        "pass",
        POLICY_PACK_SCHEMA,
        "Policy schema and report-only mode are valid.",
    )


def _check_routing_policy(policy: Any) -> PolicyPackCheck:
    if not isinstance(policy, dict):
        return _check("routing_policy_bounded", "fail", "policy unreadable", "Fix policy.yaml.")
    routing = _mapping(policy.get("routing"))
    policy_name = routing.get("policy")
    lease_ms = routing.get("lease_ms")
    min_prefix_tokens = routing.get("min_prefix_tokens")
    failures: list[str] = []
    if policy_name not in ALLOWED_POLICY_NAMES:
        failures.append(f"policy={policy_name!r}")
    if not _is_nonnegative_int(lease_ms) or int(lease_ms) > 600_000:
        failures.append(f"lease_ms={lease_ms!r}")
    if not _is_nonnegative_int(min_prefix_tokens) or int(min_prefix_tokens) > 1_000_000:
        failures.append(f"min_prefix_tokens={min_prefix_tokens!r}")
    if failures:
        return _check(
            "routing_policy_bounded",
            "fail",
            ", ".join(failures),
            "Use a known routing policy with bounded nonnegative lease/prefix values.",
        )
    return _check(
        "routing_policy_bounded",
        "pass",
        f"{policy_name}@{lease_ms}ms/min_prefix={min_prefix_tokens}",
        "Routing policy is known and bounded.",
    )


def _check_safe_optimizations(policy: Any) -> PolicyPackCheck:
    if not isinstance(policy, dict):
        return _check("safe_optimizations_report_only", "fail", "policy unreadable", "Fix policy.yaml.")
    safe_optimizations = _mapping(policy.get("safe_optimizations"))
    failures = [
        f"{key}={safe_optimizations.get(key)!r}"
        for key in REQUIRED_SAFE_OPTIMIZATIONS
        if safe_optimizations.get(key) != "report-only"
    ]
    if failures:
        return _check(
            "safe_optimizations_report_only",
            "fail",
            ", ".join(failures),
            "Keep optimizations as report-only suggestions until live validation confirms them.",
        )
    return _check(
        "safe_optimizations_report_only",
        "pass",
        ", ".join(REQUIRED_SAFE_OPTIMIZATIONS),
        "All optimization hints are report-only.",
    )


def _check_evidence_artifacts(pack_dir: Path, policy: Any) -> PolicyPackCheck:
    if not isinstance(policy, dict):
        return _check("evidence_artifacts_present", "fail", "policy unreadable", "Fix policy.yaml.")
    evidence = _mapping(policy.get("evidence"))
    failures: list[str] = []
    for key in REQUIRED_EVIDENCE_KEYS:
        path = _resolve_pack_artifact(pack_dir, evidence.get(key))
        if path is None:
            failures.append(f"{key}:missing-reference")
        elif not path.exists():
            failures.append(f"{key}:missing-file")
        elif not path.is_file():
            failures.append(f"{key}:not-file")
        elif path.stat().st_size <= 0:
            failures.append(f"{key}:empty")
    for key, raw in evidence.items():
        if key in REQUIRED_EVIDENCE_KEYS or raw in (None, ""):
            continue
        path = _resolve_pack_artifact(pack_dir, raw)
        if path is not None and not path.exists():
            failures.append(f"{key}:missing-file")
    if failures:
        return _check(
            "evidence_artifacts_present",
            "fail",
            ", ".join(failures),
            "Regenerate the pack or repair policy.yaml evidence paths.",
        )
    return _check(
        "evidence_artifacts_present",
        "pass",
        str(len(evidence)),
        "Referenced evidence artifacts exist and are nonempty.",
    )


def _check_packet_summary_privacy(pack_dir: Path, policy: Any) -> PolicyPackCheck | None:
    if not isinstance(policy, dict):
        return None
    evidence = _mapping(policy.get("evidence"))
    if not evidence.get("packet_summary"):
        return None
    summary_path = _resolve_pack_artifact(pack_dir, evidence.get("packet_summary"))
    if summary_path is None:
        return _check(
            "packet_summary_privacy",
            "fail",
            "packet_summary:unsafe-reference",
            "Regenerate the pack so packet_summary.json is inside the policy pack.",
        )
    summary, error = _load_json(summary_path)
    if error is not None or not isinstance(summary, dict):
        return _check(
            "packet_summary_privacy",
            "fail",
            "packet_summary:unreadable",
            "Regenerate packet_summary.json from locality-packet-probe.",
        )
    failures: list[str] = []
    if summary.get("schema") != "locality-agent-packet-summary-v1":
        failures.append(f"schema={summary.get('schema')!r}")
    privacy = _mapping(summary.get("privacy"))
    for key in ("stored_prompt_text", "stored_completion_text", "stored_tool_outputs"):
        if privacy.get(key) is not False:
            failures.append(f"privacy.{key}={privacy.get(key)!r}")
    if failures:
        return _check(
            "packet_summary_privacy",
            "fail",
            ", ".join(failures),
            "Packet summaries must use the current schema and explicit false privacy flags.",
        )
    return _check(
        "packet_summary_privacy",
        "pass",
        "packet_summary.json",
        "Packet summary schema and privacy flags are safe.",
    )


def _check_manifest_integrity(pack_dir: Path) -> PolicyPackCheck:
    manifest_path = pack_dir / "manifest.json"
    manifest, error = _load_json(manifest_path)
    if error is not None:
        return _check(
            "manifest_integrity",
            "fail",
            _shareable_pack_path_label(pack_dir=pack_dir, path=manifest_path),
            "Regenerate the pack so manifest.json is present and readable.",
        )
    if not isinstance(manifest, dict):
        return _check(
            "manifest_integrity",
            "fail",
            _shareable_pack_path_label(pack_dir=pack_dir, path=manifest_path),
            "manifest.json must be a JSON object.",
        )
    if manifest.get("schema") != POLICY_PACK_MANIFEST_SCHEMA:
        return _check(
            "manifest_integrity",
            "fail",
            f"schema={manifest.get('schema')!r}",
            "Regenerate manifest.json with the current Locality policy-pack writer.",
        )
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list):
        return _check(
            "manifest_integrity",
            "fail",
            "artifacts missing",
            "Regenerate manifest.json with artifact hashes.",
        )

    policy, _ = _load_yaml(pack_dir / "policy.yaml")
    expected_paths = {
        _relative_pack_path(pack_dir=pack_dir, path=path)
        for path in _manifest_artifact_paths(pack_dir=pack_dir, policy=policy)
    }
    failures: list[str] = []
    seen_paths: set[str] = set()
    for index, raw_entry in enumerate(artifacts):
        if not isinstance(raw_entry, dict):
            failures.append(f"entry-{index}:not-object")
            continue
        relative_path = raw_entry.get("path")
        expected_sha256 = raw_entry.get("sha256")
        expected_size = raw_entry.get("size_bytes")
        if not isinstance(relative_path, str) or not relative_path:
            failures.append(f"entry-{index}:missing-path")
            continue
        if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
            failures.append(f"{relative_path}:bad-sha256")
            continue
        if not _is_nonnegative_int(expected_size):
            failures.append(f"{relative_path}:bad-size")
            continue
        seen_paths.add(relative_path)
        path = _resolve_manifest_path(pack_dir=pack_dir, relative_path=relative_path)
        if path is None:
            failures.append(f"{relative_path}:unsafe-path")
            continue
        if not path.exists() or not path.is_file():
            failures.append(f"{relative_path}:missing-file")
            continue
        actual_size = path.stat().st_size
        actual_sha256 = _sha256_file(path)
        if actual_size != expected_size:
            failures.append(f"{relative_path}:size-mismatch")
        if actual_sha256 != expected_sha256:
            failures.append(f"{relative_path}:sha256-mismatch")
    missing_from_manifest = sorted(expected_paths - seen_paths)
    extra_in_manifest = sorted(seen_paths - expected_paths)
    failures.extend(f"{path}:missing-from-manifest" for path in missing_from_manifest)
    failures.extend(f"{path}:unexpected-manifest-entry" for path in extra_in_manifest)
    if failures:
        return _check(
            "manifest_integrity",
            "fail",
            ", ".join(failures),
            "Regenerate the policy pack or investigate post-generation artifact edits.",
        )
    return _check(
        "manifest_integrity",
        "pass",
        f"{len(artifacts)} artifacts",
        "manifest.json hashes match the generated policy-pack artifacts.",
    )


def _check_source_trace_check(pack_dir: Path, policy: Any) -> PolicyPackCheck:
    if not isinstance(policy, dict):
        return _check("source_trace_check", "fail", "policy unreadable", "Fix policy.yaml.")
    evidence = _mapping(policy.get("evidence"))
    trace_check_path = _resolve_pack_artifact(pack_dir, evidence.get("trace_check_json"))
    if trace_check_path is None:
        return _check(
            "source_trace_check",
            "fail",
            "missing trace_check_json reference",
            "Regenerate the pack with `locality policy-pack`.",
        )
    trace_check, error = _load_json(trace_check_path)
    if error is not None:
        return _check(
            "source_trace_check",
            "fail",
            _shareable_pack_path_label(pack_dir=pack_dir, path=trace_check_path),
            error,
        )
    if not isinstance(trace_check, dict):
        return _check(
            "source_trace_check",
            "fail",
            _shareable_pack_path_label(pack_dir=pack_dir, path=trace_check_path),
            "Trace check artifact must be a JSON object.",
        )
    status = str(trace_check.get("status"))
    if status == "fail":
        return _check(
            "source_trace_check",
            "fail",
            _shareable_pack_path_label(pack_dir=pack_dir, path=trace_check_path),
            "Fix the source trace before trusting or sharing this policy pack.",
        )
    if status == "warn":
        warnings = [
            str(check.get("name"))
            for check in trace_check.get("checks", [])
            if isinstance(check, dict) and check.get("status") == "warn"
        ]
        evidence_text = (
            ", ".join(warnings)
            if warnings
            else _shareable_pack_path_label(pack_dir=pack_dir, path=trace_check_path)
        )
        return _check(
            "source_trace_check",
            "warn",
            evidence_text,
            "Treat the pack as report-only and gather stronger routing evidence before live changes.",
        )
    if status != "pass":
        return _check(
            "source_trace_check",
            "fail",
            f"status={status!r}",
            "Regenerate the trace check artifact.",
        )
    return _check(
        "source_trace_check",
        "pass",
        _shareable_pack_path_label(pack_dir=pack_dir, path=trace_check_path),
        "Source trace preflight passed.",
    )


def _check_source_context_phase_evidence(pack_dir: Path, policy: Any) -> PolicyPackCheck:
    if not isinstance(policy, dict):
        return _check("source_context_phase_evidence", "fail", "policy unreadable", "Fix policy.yaml.")
    evidence = _mapping(policy.get("evidence"))
    trace_check_path = _resolve_pack_artifact(pack_dir, evidence.get("trace_check_json"))
    if trace_check_path is None:
        return _check(
            "source_context_phase_evidence",
            "fail",
            "missing trace_check_json reference",
            "Regenerate the pack with `locality policy-pack`.",
        )
    trace_check, error = _load_json(trace_check_path)
    if error is not None:
        return _check(
            "source_context_phase_evidence",
            "fail",
            _shareable_pack_path_label(pack_dir=pack_dir, path=trace_check_path),
            error,
        )
    if not isinstance(trace_check, dict):
        return _check(
            "source_context_phase_evidence",
            "fail",
            _shareable_pack_path_label(pack_dir=pack_dir, path=trace_check_path),
            "Trace check artifact must be a JSON object.",
        )
    phase_check = _trace_check_by_name(trace_check, "context_phase_evidence")
    if phase_check is None:
        return _check(
            "source_context_phase_evidence",
            "warn",
            _shareable_pack_path_label(pack_dir=pack_dir, path=trace_check_path),
            "Regenerate the pack to include context-phase preflight evidence.",
        )
    status = str(phase_check.get("status"))
    evidence_text = str(phase_check.get("evidence") or "no context-phase evidence")
    if status == "pass":
        return _check(
            "source_context_phase_evidence",
            "pass",
            evidence_text,
            "Pack includes source trace phase/prefix waste evidence.",
        )
    if status == "warn":
        return _check(
            "source_context_phase_evidence",
            "warn",
            evidence_text,
            "Gather stronger phase, prefix-cache, prefill/decode, or compaction evidence.",
        )
    if status == "fail":
        return _check(
            "source_context_phase_evidence",
            "fail",
            evidence_text,
            "Fix source trace parsing before trusting context-phase evidence.",
        )
    return _check(
        "source_context_phase_evidence",
        "fail",
        f"status={status!r}",
        "Regenerate the trace check artifact.",
    )


def _trace_check_by_name(trace_check: dict[str, Any], name: str) -> dict[str, Any] | None:
    checks = trace_check.get("checks")
    if not isinstance(checks, list):
        return None
    for check in checks:
        if isinstance(check, dict) and check.get("name") == name:
            return check
    return None


def _check_replay_csv(pack_dir: Path, policy: Any) -> PolicyPackCheck:
    if not isinstance(policy, dict):
        return _check("replay_csv_complete", "fail", "policy unreadable", "Fix policy.yaml.")
    evidence = _mapping(policy.get("evidence"))
    replay_path = _resolve_pack_artifact(pack_dir, evidence.get("replay_results"))
    if replay_path is None or not replay_path.exists():
        return _check(
            "replay_csv_complete",
            "fail",
            "replay_results missing",
            "Regenerate the policy pack.",
        )
    try:
        with replay_path.open("r", encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
    except (OSError, csv.Error) as exc:
        return _check(
            "replay_csv_complete",
            "fail",
            str(exc),
            "Rewrite replay_results.csv with the generated pack writer.",
        )
    if not rows:
        return _check(
            "replay_csv_complete",
            "fail",
            _shareable_pack_path_label(pack_dir=pack_dir, path=replay_path),
            "Replay CSV has no rows.",
        )
    policies = {str(row.get("policy")) for row in rows}
    routing = _mapping(policy.get("routing"))
    selected_policy = str(routing.get("policy"))
    if selected_policy == NO_ROUTING_CHANGE_POLICY:
        required_policies = {"round-robin", "session-affinity"}
    else:
        selected_replay_policy = (
            "agent-locality-lease" if selected_policy == "phase-locality-lease" else selected_policy
        )
        required_policies = {"round-robin", "session-affinity", selected_replay_policy}
    missing = sorted(required_policies - policies)
    required_columns = {
        "policy",
        "worker_counts",
        "session_worker_switch_count",
        "worker_imbalance",
        "estimated_locality_cache_value_tokens",
        "estimated_missed_locality_cache_value_tokens",
    }
    columns = set(rows[0].keys())
    missing_columns = sorted(required_columns - columns)
    if missing or missing_columns:
        evidence_parts = []
        if missing:
            evidence_parts.append("missing policies: " + ", ".join(missing))
        if missing_columns:
            evidence_parts.append("missing columns: " + ", ".join(missing_columns))
        return _check(
            "replay_csv_complete",
            "fail",
            "; ".join(evidence_parts),
            "Regenerate replay_results.csv from Locality's replay lab.",
        )
    return _check(
        "replay_csv_complete",
        "pass",
        ", ".join(sorted(policies)),
        "Replay CSV includes required baselines and selected policy evidence.",
    )


def _check_report_claim_boundaries(pack_dir: Path, policy: Any) -> PolicyPackCheck:
    if not isinstance(policy, dict):
        return _check("report_claim_boundaries", "fail", "policy unreadable", "Fix policy.yaml.")
    evidence = _mapping(policy.get("evidence"))
    report_path = _resolve_pack_artifact(pack_dir, evidence.get("report"))
    if report_path is None or not report_path.exists():
        return _check(
            "report_claim_boundaries",
            "fail",
            "report missing",
            "Regenerate the policy pack report.",
        )
    text = report_path.read_text(encoding="utf-8")
    lowered = text.lower()
    missing_phrases = [phrase for phrase in REQUIRED_REPORT_PHRASES if phrase not in lowered]
    forbidden = [
        pattern
        for pattern in FORBIDDEN_CLAIM_PATTERNS
        if re.search(pattern, lowered)
    ]
    if missing_phrases or forbidden:
        evidence_parts = []
        if missing_phrases:
            evidence_parts.append("missing: " + ", ".join(missing_phrases))
        if forbidden:
            evidence_parts.append("forbidden: " + ", ".join(forbidden))
        return _check(
            "report_claim_boundaries",
            "fail",
            "; ".join(evidence_parts),
            "Keep the report framed as offline, report-only evidence.",
        )
    return _check(
        "report_claim_boundaries",
        "pass",
        _shareable_pack_path_label(pack_dir=pack_dir, path=report_path),
        "Report includes offline/report-only guardrails and no forbidden claims.",
    )


def _check_local_path_privacy(pack_dir: Path, policy: Any) -> PolicyPackCheck:
    scan_paths = _local_path_privacy_scan_paths(pack_dir=pack_dir, policy=policy)
    findings: list[str] = []
    for path in scan_paths:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            findings.append(
                f"{_relative_pack_path(pack_dir=pack_dir, path=path)}:read-error:{exc}"
            )
            continue
        for pattern_name, pattern in LOCAL_PATH_PRIVACY_PATTERNS:
            if pattern.search(text):
                findings.append(
                    f"{_relative_pack_path(pack_dir=pack_dir, path=path)}:{pattern_name}"
                )
                break
    if findings:
        return _check(
            "local_path_privacy",
            "fail",
            ", ".join(findings[:8]),
            "Regenerate the pack with current Locality or remove local filesystem paths.",
        )
    return _check(
        "local_path_privacy",
        "pass",
        f"{len(scan_paths)} artifacts scanned",
        "Shareable pack artifacts do not expose common local filesystem paths.",
    )


def _check_profile_policy_consistency(profile: Any, policy: Any) -> PolicyPackCheck:
    if not isinstance(profile, dict) or not isinstance(policy, dict):
        return _check(
            "profile_policy_consistent",
            "fail",
            "profile or policy unreadable",
            "Regenerate the pack.",
        )
    signals = _mapping(profile.get("signals"))
    routing = _mapping(policy.get("routing"))
    comparisons = (
        ("recommended_policy", "policy"),
        ("lease_ms", "lease_ms"),
        ("min_prefix_tokens", "min_prefix_tokens"),
    )
    failures = [
        f"signals.{left}={signals.get(left)!r} routing.{right}={routing.get(right)!r}"
        for left, right in comparisons
        if signals.get(left) != routing.get(right)
    ]
    if failures:
        return _check(
            "profile_policy_consistent",
            "fail",
            ", ".join(failures),
            "Regenerate profile.json and policy.yaml from the same policy-pack run.",
        )
    return _check(
        "profile_policy_consistent",
        "pass",
        str(routing.get("policy")),
        "Profile signals match policy routing values.",
    )


def _write_validation_report(report: PolicyPackValidationReport) -> None:
    report.outputs["json"].write_text(
        json.dumps(policy_pack_validation_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_policy_pack_validation_markdown(report),
        encoding="utf-8",
    )


def _load_json(path: Path) -> tuple[Any, str | None]:
    if not path.exists():
        return None, "File is missing."
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"Could not read JSON: {exc}"


def _load_yaml(path: Path) -> tuple[Any, str | None]:
    if not path.exists():
        return None, "File is missing."
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")), None
    except (OSError, yaml.YAMLError) as exc:
        return None, f"Could not read YAML: {exc}"


def _default_output_dir(*, pack_dir: Path, out_dir: Path | None) -> Path:
    if out_dir is not None:
        return out_dir
    if pack_dir.exists():
        return pack_dir
    return pack_dir.parent if pack_dir.parent != Path("") else Path(".")


def _rollup_status(checks: list[PolicyPackCheck]) -> Status:
    if any(check.status == "fail" for check in checks):
        return "fail"
    if any(check.status == "warn" for check in checks):
        return "warn"
    return "pass"


def _resolve_pack_artifact(pack_dir: Path, raw: Any) -> Path | None:
    if not isinstance(raw, str) or not raw:
        return None
    path = Path(raw)
    if path.is_absolute():
        return path
    return pack_dir / path


def _manifest_artifact_paths(*, pack_dir: Path, policy: Any) -> tuple[Path, ...]:
    paths: list[Path] = [pack_dir / "profile.json", pack_dir / "policy.yaml"]
    if isinstance(policy, dict):
        for raw in _mapping(policy.get("evidence")).values():
            path = _resolve_pack_artifact(pack_dir, raw)
            if path is not None and _is_safe_pack_child(pack_dir=pack_dir, path=path) and path.exists():
                paths.append(path)
    deduped: dict[str, Path] = {}
    for path in paths:
        if path.exists() and path.is_file() and _is_safe_pack_child(pack_dir=pack_dir, path=path):
            deduped[_relative_pack_path(pack_dir=pack_dir, path=path)] = path
    return tuple(path for _, path in sorted(deduped.items()))


def _local_path_privacy_scan_paths(*, pack_dir: Path, policy: Any) -> tuple[Path, ...]:
    candidates = [
        pack_dir / "manifest.json",
        *_manifest_artifact_paths(pack_dir=pack_dir, policy=policy),
        pack_dir / "policy_replay_lab" / "policy_replay_report.json",
        pack_dir / "policy_autotune" / "policy_autotune_report.json",
    ]
    deduped: dict[str, Path] = {}
    for path in candidates:
        if (
            path.exists()
            and path.is_file()
            and _is_safe_pack_child(pack_dir=pack_dir, path=path)
        ):
            deduped[_relative_pack_path(pack_dir=pack_dir, path=path)] = path
    return tuple(path for _, path in sorted(deduped.items()))


def _archive_member_paths(
    *,
    pack_dir: Path,
    artifacts: list[Any],
) -> tuple[tuple[str, Path], ...]:
    members: dict[str, Path] = {
        "manifest.json": pack_dir / "manifest.json",
    }
    for raw_entry in artifacts:
        if not isinstance(raw_entry, dict):
            raise ValueError("manifest artifact entries must be objects")
        relative_path = raw_entry.get("path")
        if not isinstance(relative_path, str):
            raise ValueError("manifest artifact entries must include string paths")
        path = _resolve_manifest_path(pack_dir=pack_dir, relative_path=relative_path)
        if path is None or not path.exists() or not path.is_file():
            raise ValueError(f"manifest artifact is not archiveable: {relative_path}")
        members[relative_path] = path
    return tuple((relative_path, members[relative_path]) for relative_path in sorted(members))


def _archive_extraction_dir(*, archive_path: Path, out_dir: Path) -> Path:
    archive_digest = _sha256_file(archive_path)[:12]
    return out_dir / f"extracted_policy_pack_{archive_digest}"


def _safe_extract_policy_pack_archive(
    *,
    archive_path: Path,
    pack_dir: Path,
    max_uncompressed_bytes: int,
) -> None:
    total_size = 0
    seen_files: set[str] = set()
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            member_name = _safe_archive_member_name(info)
            if info.is_dir():
                continue
            total_size += info.file_size
            if total_size > max_uncompressed_bytes:
                raise ValueError(
                    "policy pack archive exceeds "
                    f"{max_uncompressed_bytes} uncompressed bytes"
                )
            if member_name in seen_files:
                raise ValueError(f"policy pack archive has duplicate file: {member_name}")
            seen_files.add(member_name)
            target = pack_dir / member_name
            if not _is_safe_pack_child(pack_dir=pack_dir, path=target):
                raise ValueError(f"policy pack archive member escapes pack directory: {member_name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, target.open("wb") as destination:
                destination.write(source.read())
    if "manifest.json" not in seen_files:
        raise ValueError("policy pack archive is missing manifest.json")


def _safe_archive_member_name(info: ZipInfo) -> str:
    name = info.filename
    if "\\" in name:
        raise ValueError(f"policy pack archive member must use POSIX paths: {name}")
    raw_path = PurePosixPath(name)
    if raw_path.is_absolute():
        raise ValueError(f"policy pack archive member must be relative: {name}")
    parts = raw_path.parts
    if not parts or any(part in {"", ".", ".."} or ":" in part for part in parts):
        raise ValueError(f"policy pack archive member has unsafe path: {name}")
    if stat.S_IFMT(info.external_attr >> 16) == stat.S_IFLNK:
        raise ValueError(f"policy pack archive member must not be a symlink: {name}")
    return raw_path.as_posix()


def _manifest_artifact_entry(*, pack_dir: Path, path: Path) -> dict[str, Any]:
    return {
        "path": _relative_pack_path(pack_dir=pack_dir, path=path),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
    }


def _relative_pack_path(*, pack_dir: Path, path: Path) -> str:
    return path.resolve().relative_to(pack_dir.resolve()).as_posix()


def _shareable_pack_path_label(*, pack_dir: Path, path: Path) -> str:
    if _is_safe_pack_child(pack_dir=pack_dir, path=path):
        return _relative_pack_path(pack_dir=pack_dir, path=path)
    return _standalone_path_label(path)


def _standalone_path_label(path: Path) -> str:
    if path.is_absolute() or ".." in path.parts:
        return path.name
    return path.as_posix()


def _resolve_manifest_path(*, pack_dir: Path, relative_path: str) -> Path | None:
    raw_path = Path(relative_path)
    if raw_path.is_absolute() or ".." in raw_path.parts:
        return None
    path = pack_dir / raw_path
    if not _is_safe_pack_child(pack_dir=pack_dir, path=path):
        return None
    return path


def _is_safe_pack_child(*, pack_dir: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(pack_dir.resolve())
    except ValueError:
        return False
    return True


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _is_nonnegative_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _check(name: str, status: Status, evidence: str, remediation: str) -> PolicyPackCheck:
    return PolicyPackCheck(
        name=name,
        status=status,
        evidence=evidence,
        remediation=remediation,
    )


def _escape_table(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")
