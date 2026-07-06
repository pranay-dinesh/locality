from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from matplotlib import image as mpimg


REQUIRED_READINESS_CHECKS = (
    "agent_trace_rows_present",
    "agent_trace_import_diagnostics_present",
    "serving_context_rows_present",
    "agent_serving_join_present",
    "serving_time_overlap_present",
    "serving_cache_evidence_present",
)

REQUIRED_PACKET_OUTPUTS = (
    "packet_markdown",
    "linkedin_draft",
    "import_readiness_csv",
    "agent_trace_import_diagnostics_csv",
    "workflow_signals_csv",
    "01_import_readiness",
    "02_trace_import_diagnostics",
    "03_workflow_signals",
)

REQUIRED_DRAFT_PHRASES = (
    "context profiler",
    "wasted context",
    "cache, compact, clear, keep sticky, or prewarm",
    "not an autopilot",
    "not a new inference engine",
)

FORBIDDEN_POSITIVE_CLAIMS = (
    r"\bbeats\s+(vllm|sglang|dynamo)\b",
    r"\bproduction\s+autopilot\b",
    r"\bproven\s+(cost|latency|performance)\s+wins?\b",
    r"\bautomatically\s+routes?\b",
    r"\bautomatically\s+changes?\s+power\s+caps?\b",
)

REQUIRED_OPEN_SOURCE_FILES = (
    "LICENSE",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "CODE_OF_CONDUCT.md",
    ".github/workflows/ci.yml",
    ".github/ISSUE_TEMPLATE/bug_report.yml",
    ".github/ISSUE_TEMPLATE/policy_pack_evidence.yml",
    "docs/architecture.md",
    "docs/repository_settings.md",
)

REQUIRED_PUBLIC_CLI_COMMANDS = (
    "demo",
    "scan",
    "report",
    "stale-kv-bench",
    "stale-kv-suite",
    "stale-kv-evidence",
    "stale-kv-contract",
    "stale-kv-workflow",
    "stale-kv-probe",
    "stale-kv-native-merge",
    "stale-kv-guard-sim",
    "stale-kv-namespace-audit",
    "stale-kv-capability-check",
    "stale-kv-capability-cache-check",
    "stale-kv-capability-revocation-check",
    "stale-kv-capability-contract",
    "stale-kv-capability-runtime-check",
    "stale-kv-capability-proof",
    "stale-kv-capability-adversary-suite",
    "stale-kv-capability-native-bridge",
    "stale-kv-capability-patch-kit",
    "stale-kv-capability-patch-acceptance",
    "stale-kv-lmcache-shim-check",
    "stale-kv-lmcache-persistence-check",
    "stale-kv-lmcache-proof-dossier",
    "stale-kv-oracle",
    "stale-kv-adapter-replay",
    "stale-kv-adapter-client-check",
    "stale-kv-runtime-hook-check",
    "stale-kv-runtime-trace-check",
    "stale-kv-runtime-adjustment-check",
    "stale-kv-runtime-proof",
    "stale-kv-runtime-bridge-check",
    "stale-kv-runtime-executor-check",
    "stale-kv-adapter-server",
    "stale-kv-adapter-conformance",
    "stale-kv-adapter-contract",
    "stale-kv-oracle-replay",
    "stale-kv-oracle-enforce",
    "stale-kv-oracle-stress",
    "stale-kv-oracle-faults",
    "stale-kv-oracle-server",
    "trace-check",
    "policy-pack",
    "policy-pack-check",
    "policy-pack-archive",
    "doctor",
    "gateway",
    "agent-gateway",
    "connect",
    "connect-check",
    "connect-validate",
    "connect-archive",
    "connect-archive-check",
    "policy-replay-lab",
    "pause-resume-lab",
    "policy-sweep",
    "policy-discovery-suite",
    "policy-validation-ledger",
    "policy-autotune",
    "agent-locality-proof",
    "agent-locality-repeat-summary",
    "agent-locality-compare",
)

ARCHIVED_CLI_COMMANDS = (
    "advisor",
    "workload",
    "experiment",
    "collect",
    "analyze",
    "calibrate-mpc",
    "replay-control",
    "compare-runs",
    "summarize-comparisons",
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check whether the Locality public demo packet is ready to share.",
    )
    parser.add_argument(
        "--packet-dir",
        type=Path,
        default=Path("reports/public_demo_packet"),
        help="Directory containing public_demo_packet.json and generated assets.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path("."),
        help="Repository root, used for pyproject metadata checks.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory for readiness JSON/Markdown. Defaults to packet dir.",
    )
    args = parser.parse_args()

    report = check_public_readiness(
        packet_dir=args.packet_dir,
        repo_root=args.repo_root,
        out_dir=args.out,
    )
    print(f"Public readiness: {report['status']}")
    print(f"Readiness report: {report['outputs']['markdown']}")
    if report["status"] != "pass":
        raise SystemExit(2)


def check_public_readiness(
    *,
    packet_dir: Path,
    repo_root: Path = Path("."),
    out_dir: Path | None = None,
) -> dict[str, Any]:
    output_dir = out_dir or packet_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = packet_dir / "public_demo_packet.json"
    manifest = _load_json(manifest_path)
    outputs = manifest.get("outputs") if isinstance(manifest, dict) else {}
    outputs = outputs if isinstance(outputs, dict) else {}
    bundle_path = _resolve_path(packet_dir, manifest.get("bundle")) if isinstance(manifest, dict) else None
    bundle = _load_json(bundle_path) if bundle_path is not None else None

    checks = [
        _check_manifest(manifest_path, manifest),
        _check_packet_outputs(packet_dir, outputs),
        _check_bundle(bundle_path, bundle),
        _check_readiness_checks(bundle),
        _check_linkedin_draft(packet_dir, outputs),
        _check_visual_assets(packet_dir, outputs),
        _check_project_metadata(repo_root),
        _check_open_source_hygiene(repo_root),
        _check_public_cli_surface(repo_root),
    ]
    status = "pass" if all(check["status"] == "pass" for check in checks) else "fail"
    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "status": status,
        "packet_dir": str(packet_dir),
        "checks": checks,
    }
    json_path = output_dir / "public_readiness_check.json"
    markdown_path = output_dir / "public_readiness_check.md"
    report["outputs"] = {
        "json": str(json_path),
        "markdown": str(markdown_path),
    }
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    markdown_path.write_text(_readiness_markdown(report), encoding="utf-8")
    _update_packet_manifest(packet_dir, json_path, markdown_path)
    return report


def _check_manifest(path: Path, manifest: Any) -> dict[str, str]:
    if not path.exists():
        return _check("packet_manifest_present", "fail", str(path), "Generate the public packet.")
    if not isinstance(manifest, dict):
        return _check("packet_manifest_present", "fail", str(path), "Manifest is not a JSON object.")
    return _check("packet_manifest_present", "pass", str(path), "Public packet manifest exists.")


def _check_packet_outputs(packet_dir: Path, outputs: dict[str, Any]) -> dict[str, str]:
    missing: list[str] = []
    for key in REQUIRED_PACKET_OUTPUTS:
        path = _resolve_path(packet_dir, outputs.get(key))
        if path is None or not path.exists() or path.stat().st_size <= 0:
            missing.append(key)
    if missing:
        return _check(
            "packet_outputs_present",
            "fail",
            ", ".join(missing),
            "Run scripts/create_public_demo_packet.ps1 again.",
        )
    return _check(
        "packet_outputs_present",
        "pass",
        str(len(REQUIRED_PACKET_OUTPUTS)),
        "Markdown, draft, CSV tables, and PNG assets are present.",
    )


def _check_bundle(path: Path | None, bundle: Any) -> dict[str, str]:
    if path is None:
        return _check("evidence_bundle_present", "fail", "", "Manifest does not reference a bundle.")
    if not path.exists():
        return _check("evidence_bundle_present", "fail", str(path), "Regenerate the evidence bundle.")
    if not isinstance(bundle, dict):
        return _check("evidence_bundle_present", "fail", str(path), "Bundle is not a JSON object.")
    return _check("evidence_bundle_present", "pass", str(path), "Evidence bundle is readable.")


def _check_readiness_checks(bundle: Any) -> dict[str, str]:
    if not isinstance(bundle, dict):
        return _check("import_readiness_passed", "fail", "", "Evidence bundle is missing.")
    checks = bundle.get("validation_checks")
    checks = checks if isinstance(checks, list) else []
    by_name = {
        str(check.get("name")): check
        for check in checks
        if isinstance(check, dict)
    }
    failures = [
        name
        for name in REQUIRED_READINESS_CHECKS
        if str(by_name.get(name, {}).get("status")) != "pass"
    ]
    if failures:
        return _check(
            "import_readiness_passed",
            "fail",
            ", ".join(failures),
            "Run import-check with strict readiness and fix the missing evidence.",
        )
    return _check(
        "import_readiness_passed",
        "pass",
        str(len(REQUIRED_READINESS_CHECKS)),
        "All public import-readiness checks pass.",
    )


def _check_linkedin_draft(packet_dir: Path, outputs: dict[str, Any]) -> dict[str, str]:
    path = _resolve_path(packet_dir, outputs.get("linkedin_draft"))
    if path is None or not path.exists():
        return _check("linkedin_draft_claim_safe", "fail", "", "LinkedIn draft is missing.")
    text = path.read_text(encoding="utf-8")
    lowered = text.lower()
    missing_phrases = [phrase for phrase in REQUIRED_DRAFT_PHRASES if phrase not in lowered]
    forbidden = [
        pattern
        for pattern in FORBIDDEN_POSITIVE_CLAIMS
        if re.search(pattern, lowered)
    ]
    if missing_phrases or forbidden:
        evidence = []
        if missing_phrases:
            evidence.append("missing: " + ", ".join(missing_phrases))
        if forbidden:
            evidence.append("forbidden: " + ", ".join(forbidden))
        return _check(
            "linkedin_draft_claim_safe",
            "fail",
            "; ".join(evidence),
            "Restore the read-only/advisor guardrails before posting.",
        )
    return _check(
        "linkedin_draft_claim_safe",
        "pass",
        f"{len(text)} chars",
        "Draft includes locality-lease and non-autopilot guardrails.",
    )


def _check_visual_assets(packet_dir: Path, outputs: dict[str, Any]) -> dict[str, str]:
    failures: list[str] = []
    for key in ("01_import_readiness", "02_trace_import_diagnostics", "03_workflow_signals"):
        path = _resolve_path(packet_dir, outputs.get(key))
        if path is None or not path.exists():
            failures.append(f"{key}:missing")
            continue
        image = mpimg.imread(path)
        if image.shape[0] < 700 or image.shape[1] < 900:
            failures.append(f"{key}:small")
        if float(image.max()) <= float(image.min()):
            failures.append(f"{key}:blank")
    if failures:
        return _check(
            "visual_assets_postable",
            "fail",
            ", ".join(failures),
            "Regenerate visual assets and inspect the PNG cards.",
        )
    return _check(
        "visual_assets_postable",
        "pass",
        "3 PNG cards",
        "Visual assets exist, are nonblank, and have postable dimensions.",
    )


def _check_project_metadata(repo_root: Path) -> dict[str, str]:
    pyproject = repo_root / "pyproject.toml"
    if not pyproject.exists():
        return _check("project_metadata_pivoted", "fail", str(pyproject), "pyproject.toml is missing.")
    metadata = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    project = metadata.get("project") if isinstance(metadata, dict) else {}
    project = project if isinstance(project, dict) else {}
    name = str(project.get("name", ""))
    description = str(project.get("description", ""))
    scripts = project.get("scripts") if isinstance(project.get("scripts"), dict) else {}
    license_metadata = project.get("license")
    license_text = ""
    if isinstance(license_metadata, dict):
        license_text = str(license_metadata.get("text") or license_metadata.get("file") or "")
    elif license_metadata is not None:
        license_text = str(license_metadata)
    classifiers = project.get("classifiers") if isinstance(project.get("classifiers"), list) else []
    classifier_text = " ".join(str(item) for item in classifiers)
    if (
        name != "locality"
        or "context profiler" not in description.lower()
        or "locality" not in scripts
        or "locality-packet-probe" not in scripts
        or "MIT" not in license_text
        or "MIT License" not in classifier_text
    ):
        return _check(
            "project_metadata_pivoted",
            "fail",
            f"name={name}, description={description}, license={license_text}",
            "Keep package metadata aligned with the Locality context-profiler pivot and license.",
        )
    return _check(
        "project_metadata_pivoted",
        "pass",
        "locality / MIT",
        "Project metadata matches the context-profiler product framing and license.",
    )


def _check_open_source_hygiene(repo_root: Path) -> dict[str, str]:
    missing = [
        item
        for item in REQUIRED_OPEN_SOURCE_FILES
        if not _nonempty_file(repo_root / item)
    ]
    if missing:
        return _check(
            "open_source_hygiene_present",
            "fail",
            ", ".join(missing),
            "Add license, governance, CI, and architecture files before publishing.",
        )
    readme = repo_root / "README.md"
    readme_text = readme.read_text(encoding="utf-8").lower() if readme.exists() else ""
    missing_links = [
        link
        for link in ("docs/architecture.md", "contributing.md", "security.md", "license")
        if link not in readme_text
    ]
    if missing_links:
        return _check(
            "open_source_hygiene_present",
            "fail",
            ", ".join(missing_links),
            "Link architecture, contribution, security, and license docs from README.md.",
        )
    return _check(
        "open_source_hygiene_present",
        "pass",
        str(len(REQUIRED_OPEN_SOURCE_FILES)),
        "License, governance, CI, and architecture files are present.",
    )


def _check_public_cli_surface(repo_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    src_path = str((repo_root / "src").resolve())
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        src_path if not existing_pythonpath else os.pathsep.join((src_path, existing_pythonpath))
    )
    try:
        result = subprocess.run(
            [sys.executable, "-m", "locality.cli", "--help"],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return _check(
            "public_cli_surface_focused",
            "fail",
            str(exc),
            "Make `python -m locality.cli --help` runnable from the repository root.",
        )
    help_text = f"{result.stdout}\n{result.stderr}".lower()
    if result.returncode != 0:
        return _check(
            "public_cli_surface_focused",
            "fail",
            f"exit={result.returncode}",
            "Fix the CLI before publishing the public demo packet.",
        )
    missing = [command for command in REQUIRED_PUBLIC_CLI_COMMANDS if command not in help_text]
    exposed = [command for command in ARCHIVED_CLI_COMMANDS if command in help_text]
    if missing or exposed:
        evidence: list[str] = []
        if missing:
            evidence.append("missing: " + ", ".join(missing))
        if exposed:
            evidence.append("archived exposed: " + ", ".join(exposed))
        return _check(
            "public_cli_surface_focused",
            "fail",
            "; ".join(evidence),
            "Keep default `locality --help` focused on scan/report, gateway, trace checks, and policy packs.",
        )
    return _check(
        "public_cli_surface_focused",
        "pass",
        f"{len(REQUIRED_PUBLIC_CLI_COMMANDS)} public commands",
        "Default CLI help stays focused on scan/report, gateway, trace checks, and policy packs.",
    )


def _nonempty_file(path: Path) -> bool:
    return path.exists() and path.is_file() and path.stat().st_size > 0


def _check(name: str, status: str, evidence: str, remediation: str) -> dict[str, str]:
    return {
        "name": name,
        "status": status,
        "evidence": evidence,
        "remediation": remediation,
    }


def _load_json(path: Path | None) -> Any:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_path(packet_dir: Path, raw: Any) -> Path | None:
    if not isinstance(raw, str) or not raw:
        return None
    path = Path(raw)
    if path.is_absolute():
        return path
    if path.exists():
        return path
    candidate = packet_dir / path
    if candidate.exists():
        return candidate
    return path


def _readiness_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Locality Public Readiness Check",
        "",
        f"Status: `{report['status']}`",
        "",
        "| Check | Status | Evidence | Remediation |",
        "|---|---:|---|---|",
    ]
    for check in report["checks"]:
        lines.append(
            "| {name} | {status} | {evidence} | {remediation} |".format(
                name=check["name"],
                status=check["status"],
                evidence=_escape_table(check["evidence"]),
                remediation=_escape_table(check["remediation"]),
            )
        )
    return "\n".join(lines) + "\n"


def _escape_table(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def _update_packet_manifest(packet_dir: Path, json_path: Path, markdown_path: Path) -> None:
    manifest_path = packet_dir / "public_demo_packet.json"
    if not manifest_path.exists():
        return
    manifest = _load_json(manifest_path)
    if not isinstance(manifest, dict):
        return
    outputs = manifest.setdefault("outputs", {})
    if not isinstance(outputs, dict):
        outputs = {}
        manifest["outputs"] = outputs
    outputs["public_readiness_json"] = str(json_path)
    outputs["public_readiness_md"] = str(markdown_path)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
