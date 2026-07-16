from __future__ import annotations

import json
import warnings
import zipfile
from pathlib import Path

from typer.testing import CliRunner

from locality.cli import app
from locality.live_connect import LIVE_CONNECTOR_ACTION_PLAN_SCHEMA
from locality.live_connect_modal_harness import (
    MODAL_CONNECTOR_SIDECAR_HARNESS_CHECK_SCHEMA,
    MODAL_CONNECTOR_SIDECAR_HARNESS_MANIFEST_SCHEMA,
    build_modal_connector_sidecar_harness_manifest,
    render_modal_connector_sidecar_harness_markdown,
    validate_modal_connector_sidecar_harness_evidence,
)
from locality.live_connect_sidecar import LIVE_CONNECTOR_POLL_SNAPSHOT_SCHEMA
from locality.live_connect_harness_plan import (
    build_connector_sidecar_harness_plan,
    create_connector_sidecar_harness_run_archive,
    validate_connector_sidecar_harness_plan,
    validate_connector_sidecar_harness_run,
    validate_connector_sidecar_harness_run_archive,
    write_connector_sidecar_harness_plan,
)


def test_modal_connector_sidecar_harness_manifest_is_evidence_only() -> None:
    manifest = build_modal_connector_sidecar_harness_manifest(
        run_label="modal_vllm_connect_sidecar_20260101T000000Z",
        model="Qwen/Qwen2.5-1.5B-Instruct",
        calls=12,
        max_tokens=96,
        static_context_repetitions=48,
        poll_samples=2,
        sidecar_iterations=2,
        command_steps=[
            {
                "name": "connect_sidecar",
                "command": (
                    "python -m locality.cli connect-sidecar --poll-dir "
                    "reports/example_poll --out reports/example_sidecar --dry-run"
                ),
            }
        ],
        artifacts={
            "connect_dir": "runs/example/connect",
            "poll_dir": "reports/example_poll",
            "sidecar_dir": "reports/example_sidecar",
        },
    )

    assert manifest["schema"] == MODAL_CONNECTOR_SIDECAR_HARNESS_MANIFEST_SCHEMA
    assert manifest["dry_run_only"] is True
    assert manifest["runtime_mutation_allowed"] is False
    assert manifest["provider_mutation_allowed"] is False
    assert manifest["sidecar_execute_mode"] == "dry-run"
    assert manifest["provider_context"] == {
        "provider_label": "modal",
        "accelerator_label": "l4",
        "deployment_label": "modal-vllm-connect-sidecar",
    }
    assert manifest["privacy"]["stored_prompt_text"] is False
    assert "does not mutate provider runtime state" in manifest["control_boundary"]
    assert "automatic production optimizer" in manifest["evidence_boundary"]

    markdown = render_modal_connector_sidecar_harness_markdown(manifest)
    assert "Modal Connector Sidecar Harness" in markdown
    assert "Runtime mutation allowed: `False`" in markdown
    assert "connect-sidecar" in markdown


def test_modal_connect_sidecar_script_uses_dry_run_sidecar_loop() -> None:
    script_path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "modal_vllm_connect_sidecar_harness.py"
    )
    script = script_path.read_text(encoding="utf-8")

    assert "APP_NAME = \"locality-vllm-connect-sidecar-harness\"" in script
    assert "\"start_vllm\"" in script
    assert "\"run_sanitized_probe\"" in script
    assert "\"connect\"" in script
    assert "\"connect-poll\"" in script
    assert "\"connect-poll-check\"" in script
    assert "\"connect-sidecar\"" in script
    assert "\"connect-sidecar-check\"" in script
    assert "\"connect-sidecar-run-check\"" in script
    assert "\"connect-sidecar-run-archive\"" in script
    assert "\"connect-sidecar-run-archive-check\"" in script
    assert "\"--dry-run\"" in script
    assert "\"--execute\"" not in script
    assert "\"--provider-label\",\n            \"modal\"" in script
    assert "build_modal_connector_sidecar_harness_manifest" in script


def test_modal_connector_sidecar_harness_check_accepts_directory_and_zip(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    write_harness_evidence(evidence_dir)

    report = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "dir-check",
    )

    assert report.status == "pass"
    payload = json.loads(
        (tmp_path / "dir-check" / "modal_connector_sidecar_harness_check.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["schema"] == MODAL_CONNECTOR_SIDECAR_HARNESS_CHECK_SCHEMA
    assert payload["evidence_path"] == "<redacted-modal-harness-evidence>"
    assert {
        check["name"] for check in payload["checks"] if check["status"] == "pass"
    } >= {
        "modal_harness_evidence_present",
        "modal_harness_manifest",
        "modal_harness_required_artifacts",
        "modal_harness_member_surface",
        "modal_harness_manifest_artifacts",
        "modal_harness_sidecar_plan_context",
        "modal_harness_sidecar_plan",
        "modal_harness_sidecar_run",
        "modal_harness_sidecar_run_archive",
        "modal_harness_sidecar_run_archive_context",
        "modal_harness_command_boundary",
        "modal_harness_validation_statuses",
        "modal_harness_loop_counts",
        "modal_harness_raw_text_and_secret_absent",
    }

    zip_path = tmp_path / "evidence.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        for path in evidence_dir.rglob("*"):
            if path.is_file():
                archive.write(path, arcname=path.relative_to(evidence_dir))

    cli_result = CliRunner().invoke(
        app,
        [
            "connect-sidecar-harness-check",
            "--evidence",
            str(zip_path),
            "--out",
            str(tmp_path / "zip-check"),
            "--strict",
        ],
    )

    assert cli_result.exit_code == 0, cli_result.output
    assert "Modal Connector Sidecar Harness Check" in cli_result.output


def test_modal_connector_sidecar_harness_check_rejects_execute_mode(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    manifest = write_harness_evidence(evidence_dir)
    manifest["sidecar_execute_mode"] = "execute"
    manifest["command_steps"][-2]["command"] = manifest["command_steps"][-2][
        "command"
    ].replace("--dry-run", "--execute")
    (
        evidence_dir
        / "runs"
        / "modal_sidecar_unit"
        / "modal_connector_sidecar_harness_manifest.json"
    ).write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    result = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "check",
    )

    assert result.status == "fail"
    failed = {check.name for check in result.checks if check.status == "fail"}
    assert "modal_harness_command_boundary" in failed


def test_modal_connector_sidecar_harness_check_rejects_manifest_privacy_flag(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    manifest = write_harness_evidence(evidence_dir)
    manifest["privacy"]["stored_provider_secret"] = True
    (
        evidence_dir
        / "runs"
        / "modal_sidecar_unit"
        / "modal_connector_sidecar_harness_manifest.json"
    ).write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    report = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    manifest_check = next(
        check for check in report.checks if check.name == "modal_harness_manifest"
    )
    assert manifest_check.status == "fail"
    assert "privacy.stored_provider_secret" in manifest_check.evidence


def test_modal_connector_sidecar_harness_check_rejects_wrong_manifest_context(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    manifest = write_harness_evidence(evidence_dir)
    manifest["mode"] = "local-connect-sidecar-harness"
    manifest["provider_context"]["accelerator_label"] = "h100"
    manifest["provider_context"]["deployment_label"] = "other-modal-probe"
    (
        evidence_dir
        / "runs"
        / "modal_sidecar_unit"
        / "modal_connector_sidecar_harness_manifest.json"
    ).write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    report = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    manifest_check = next(
        check for check in report.checks if check.name == "modal_harness_manifest"
    )
    assert manifest_check.status == "fail"
    assert "mode='local-connect-sidecar-harness'" in manifest_check.evidence
    assert "accelerator_label='h100'" in manifest_check.evidence
    assert "deployment_label='other-modal-probe'" in manifest_check.evidence


def test_modal_connector_sidecar_harness_check_rejects_malformed_manifest_run_shape(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    manifest = write_harness_evidence(evidence_dir)
    manifest["workload"]["calls"] = "12"
    manifest["polling"]["poll_samples"] = True
    manifest["polling"]["dedupe_key"] = "poll_index"
    (
        evidence_dir
        / "runs"
        / "modal_sidecar_unit"
        / "modal_connector_sidecar_harness_manifest.json"
    ).write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    report = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    manifest_check = next(
        check for check in report.checks if check.name == "modal_harness_manifest"
    )
    assert manifest_check.status == "fail"
    assert "workload.calls='12'" in manifest_check.evidence
    assert "polling.poll_samples=True" in manifest_check.evidence
    assert "polling.dedupe_key='poll_index'" in manifest_check.evidence


def test_modal_connector_sidecar_harness_check_rejects_loop_count_mismatch(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    write_harness_evidence(evidence_dir)
    poll_summary_path = (
        evidence_dir
        / "reports"
        / "modal_sidecar_unit_poll"
        / "connector_poll_summary.json"
    )
    poll_summary = json.loads(poll_summary_path.read_text(encoding="utf-8"))
    poll_summary["poll_count"] = 1
    poll_summary_path.write_text(
        json.dumps(poll_summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    sidecar_summary_path = (
        evidence_dir
        / "reports"
        / "modal_sidecar_unit_sidecar"
        / "sidecar_summary.json"
    )
    sidecar_summary = json.loads(sidecar_summary_path.read_text(encoding="utf-8"))
    sidecar_summary["event_count"] = 1
    sidecar_summary_path.write_text(
        json.dumps(sidecar_summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    report = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    loop_counts = next(
        check for check in report.checks if check.name == "modal_harness_loop_counts"
    )
    assert loop_counts.status == "fail"
    assert "poll_count=1, expected=2" in loop_counts.evidence
    assert "sidecar_events=1, expected=2" in loop_counts.evidence


def test_modal_connector_sidecar_harness_check_requires_connect_step(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    manifest = write_harness_evidence(evidence_dir)
    manifest["command_steps"] = [
        step
        for step in manifest["command_steps"]
        if step["name"] != "start_locality_connect"
    ]
    (
        evidence_dir
        / "runs"
        / "modal_sidecar_unit"
        / "modal_connector_sidecar_harness_manifest.json"
    ).write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    result = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "check",
    )

    assert result.status == "fail"
    boundary = next(
        check for check in result.checks if check.name == "modal_harness_command_boundary"
    )
    assert boundary.status == "fail"
    assert "missing step: start_locality_connect" in boundary.evidence


def test_modal_connector_sidecar_harness_check_rejects_shell_control_command(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    manifest = write_harness_evidence(evidence_dir)
    manifest["command_steps"][0]["command"] += " && curl http://example.invalid"
    (
        evidence_dir
        / "runs"
        / "modal_sidecar_unit"
        / "modal_connector_sidecar_harness_manifest.json"
    ).write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    result = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "check",
    )

    assert result.status == "fail"
    boundary = next(
        check for check in result.checks if check.name == "modal_harness_command_boundary"
    )
    assert boundary.status == "fail"
    assert "start_vllm.shell_control=present" in boundary.evidence


def test_modal_connector_sidecar_harness_check_rejects_duplicate_or_unknown_steps(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    manifest = write_harness_evidence(evidence_dir)
    manifest["command_steps"].extend(
        [
            {
                "name": "start_locality_connect",
                "command": (
                    "python -m locality.cli connect --provider-label modal "
                    "--out runs/example/connect"
                ),
            },
            {
                "name": "extra_operator_step",
                "command": (
                    "python -m locality.cli connect-check --run runs/example/connect"
                ),
            },
        ]
    )
    (
        evidence_dir
        / "runs"
        / "modal_sidecar_unit"
        / "modal_connector_sidecar_harness_manifest.json"
    ).write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    result = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "check",
    )

    assert result.status == "fail"
    boundary = next(
        check for check in result.checks if check.name == "modal_harness_command_boundary"
    )
    assert boundary.status == "fail"
    assert "duplicate step: start_locality_connect" in boundary.evidence
    assert "unknown step: extra_operator_step" in boundary.evidence


def test_modal_connector_sidecar_harness_check_rejects_malformed_command_steps(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    manifest = write_harness_evidence(evidence_dir)
    manifest["command_steps"][0] = "python -m locality.cli connect-check"
    (
        evidence_dir
        / "runs"
        / "modal_sidecar_unit"
        / "modal_connector_sidecar_harness_manifest.json"
    ).write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    result = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "check",
    )

    assert result.status == "fail"
    boundary = next(
        check for check in result.checks if check.name == "modal_harness_command_boundary"
    )
    assert boundary.status == "fail"
    assert "command_steps[0]=object required" in boundary.evidence


def test_modal_connector_sidecar_harness_check_requires_command_step_list(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    manifest = write_harness_evidence(evidence_dir)
    manifest["command_steps"] = {
        "name": "connect_sidecar",
        "command": "python -m locality.cli connect-sidecar --dry-run",
    }
    (
        evidence_dir
        / "runs"
        / "modal_sidecar_unit"
        / "modal_connector_sidecar_harness_manifest.json"
    ).write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    result = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "check",
    )

    assert result.status == "fail"
    boundary = next(
        check for check in result.checks if check.name == "modal_harness_command_boundary"
    )
    assert boundary.status == "fail"
    assert "command_steps=list required" in boundary.evidence


def test_modal_connector_sidecar_harness_check_rejects_stale_manifest_artifact_label(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    manifest = write_harness_evidence(evidence_dir)
    manifest["artifacts"]["sidecar_run_archive"] = "reports/stale_sidecar_run.zip"
    (
        evidence_dir
        / "runs"
        / "modal_sidecar_unit"
        / "modal_connector_sidecar_harness_manifest.json"
    ).write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    report = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    failed = {check.name for check in report.checks if check.status == "fail"}
    assert "modal_harness_manifest_artifacts" in failed


def test_modal_connector_sidecar_harness_check_requires_real_run_artifact_labels(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    manifest = write_harness_evidence(evidence_dir)
    del manifest["artifacts"]["connect_log"]
    (
        evidence_dir
        / "runs"
        / "modal_sidecar_unit"
        / "modal_connector_sidecar_harness_manifest.json"
    ).write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    report = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    artifact_check = next(
        check for check in report.checks if check.name == "modal_harness_manifest_artifacts"
    )
    assert artifact_check.status == "fail"
    assert "missing artifact label: connect_log" in artifact_check.evidence


def test_modal_connector_sidecar_harness_check_rejects_unknown_artifact_label(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    manifest = write_harness_evidence(evidence_dir)
    manifest["artifacts"]["operator_notes"] = "runs/modal_sidecar_unit/operator_notes.txt"
    notes_path = evidence_dir / "runs" / "modal_sidecar_unit" / "operator_notes.txt"
    notes_path.write_text("checked dry-run evidence packet\n", encoding="utf-8")
    (
        evidence_dir
        / "runs"
        / "modal_sidecar_unit"
        / "modal_connector_sidecar_harness_manifest.json"
    ).write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    report = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    artifact_check = next(
        check for check in report.checks if check.name == "modal_harness_manifest_artifacts"
    )
    assert artifact_check.status == "fail"
    assert "unknown artifact label: operator_notes" in artifact_check.evidence


def test_modal_connector_sidecar_harness_check_rejects_swapped_run_artifact_label(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    manifest = write_harness_evidence(evidence_dir)
    manifest["artifacts"]["connect_dir"] = "runs/modal_sidecar_unit/packet_probe"
    (
        evidence_dir
        / "runs"
        / "modal_sidecar_unit"
        / "modal_connector_sidecar_harness_manifest.json"
    ).write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    report = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    artifact_check = next(
        check for check in report.checks if check.name == "modal_harness_manifest_artifacts"
    )
    assert artifact_check.status == "fail"
    assert "connect_dir=unexpected label runs/modal_sidecar_unit/packet_probe" in (
        artifact_check.evidence
    )


def test_modal_connector_sidecar_harness_check_revalidates_embedded_plan(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    write_harness_evidence(evidence_dir)
    plan_path = (
        evidence_dir
        / "reports"
        / "modal_sidecar_unit_sidecar_plan"
        / "connector_sidecar_harness_plan.json"
    )
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan["sidecar_execute_mode"] = "execute"
    for step in plan["command_steps"]:
        if step["name"] == "connect_sidecar":
            step["command"] = step["command"].replace("--dry-run", "--execute")
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf-8")

    report = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    failed = {check.name for check in report.checks if check.status == "fail"}
    assert "modal_harness_sidecar_plan" in failed


def test_modal_connector_sidecar_harness_check_rejects_plan_context_mismatch(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    write_harness_evidence(evidence_dir)
    plan_path = (
        evidence_dir
        / "reports"
        / "modal_sidecar_unit_sidecar_plan"
        / "connector_sidecar_harness_plan.json"
    )
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan["provider_context"]["provider_label"] = "local"
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf-8")

    report = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    failed = {check.name for check in report.checks if check.status == "fail"}
    assert "modal_harness_sidecar_plan_context" in failed


def test_modal_connector_sidecar_harness_check_rejects_plan_workload_mismatch(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    write_harness_evidence(evidence_dir)
    plan_path = (
        evidence_dir
        / "reports"
        / "modal_sidecar_unit_sidecar_plan"
        / "connector_sidecar_harness_plan.json"
    )
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan["workload"]["static_context_repetitions"] = 1
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf-8")

    report = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    context = next(
        check for check in report.checks if check.name == "modal_harness_sidecar_plan_context"
    )
    assert context.status == "fail"
    assert "workload.static_context_repetitions" in context.evidence


def test_modal_connector_sidecar_harness_check_rejects_plan_polling_mismatch(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    write_harness_evidence(evidence_dir)
    plan_path = (
        evidence_dir
        / "reports"
        / "modal_sidecar_unit_sidecar_plan"
        / "connector_sidecar_harness_plan.json"
    )
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan["polling"]["sidecar_iterations"] = 1
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf-8")

    report = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    context = next(
        check for check in report.checks if check.name == "modal_harness_sidecar_plan_context"
    )
    assert context.status == "fail"
    assert "polling.sidecar_iterations" in context.evidence


def test_modal_connector_sidecar_harness_check_rejects_wrong_check_schema(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    write_harness_evidence(evidence_dir)
    poll_check_path = (
        evidence_dir
        / "reports"
        / "modal_sidecar_unit_poll"
        / "connector_poll_check.json"
    )
    poll_check = json.loads(poll_check_path.read_text(encoding="utf-8"))
    poll_check["schema"] = "locality-live-connect-check-v1"
    poll_check_path.write_text(
        json.dumps(poll_check, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    report = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    statuses = next(
        check for check in report.checks if check.name == "modal_harness_validation_statuses"
    )
    assert statuses.status == "fail"
    assert "poll_check.schema='locality-live-connect-check-v1'" in statuses.evidence


def test_modal_connector_sidecar_harness_check_revalidates_embedded_run(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    write_harness_evidence(evidence_dir)
    sidecar_summary_path = (
        evidence_dir
        / "reports"
        / "modal_sidecar_unit_sidecar"
        / "sidecar_summary.json"
    )
    summary = json.loads(sidecar_summary_path.read_text(encoding="utf-8"))
    summary["status"] = "fail"
    sidecar_summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    report = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    failed = {check.name for check in report.checks if check.status == "fail"}
    assert "modal_harness_sidecar_run" in failed


def test_modal_connector_sidecar_harness_check_revalidates_nested_archive(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    write_harness_evidence(evidence_dir)
    nested_archive = evidence_dir / "reports" / "modal_sidecar_unit_sidecar_run.zip"
    _rewrite_zip_member(
        source=nested_archive,
        target=tmp_path / "tampered_sidecar_run.zip",
        member_name="sidecar/sidecar_summary.json",
        replacement=json.dumps(
            {
                "schema": "locality-connector-sidecar-summary-v1",
                "status": "fail",
                "mode": "dry-run",
                "event_count": 2,
                "latest_event": {"mode": "dry-run"},
            },
            sort_keys=True,
        ).encode("utf-8"),
    )
    nested_archive.write_bytes((tmp_path / "tampered_sidecar_run.zip").read_bytes())

    report = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    failed = {check.name for check in report.checks if check.status == "fail"}
    assert "modal_harness_sidecar_run_archive" in failed


def test_modal_connector_sidecar_harness_check_rejects_nested_archive_context_mismatch(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    write_harness_evidence(evidence_dir)
    nested_archive = evidence_dir / "reports" / "modal_sidecar_unit_sidecar_run.zip"
    with zipfile.ZipFile(nested_archive) as archive:
        archive_manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
    archive_manifest["provider_context"]["deployment_label"] = "stale-modal-run"
    _rewrite_zip_member(
        source=nested_archive,
        target=tmp_path / "stale_context_sidecar_run.zip",
        member_name="manifest.json",
        replacement=json.dumps(archive_manifest, indent=2, sort_keys=True).encode(
            "utf-8"
        ),
    )
    nested_archive.write_bytes(
        (tmp_path / "stale_context_sidecar_run.zip").read_bytes()
    )

    report = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    context = next(
        check
        for check in report.checks
        if check.name == "modal_harness_sidecar_run_archive_context"
    )
    assert context.status == "fail"
    assert "deployment_label" in context.evidence


def test_modal_connector_sidecar_harness_check_rejects_nested_archive_polling_mismatch(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    write_harness_evidence(evidence_dir)
    nested_archive = evidence_dir / "reports" / "modal_sidecar_unit_sidecar_run.zip"
    with zipfile.ZipFile(nested_archive) as archive:
        archive_manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
    archive_manifest["polling"]["sidecar_iterations"] = 1
    _rewrite_zip_member(
        source=nested_archive,
        target=tmp_path / "stale_polling_sidecar_run.zip",
        member_name="manifest.json",
        replacement=json.dumps(archive_manifest, indent=2, sort_keys=True).encode(
            "utf-8"
        ),
    )
    nested_archive.write_bytes(
        (tmp_path / "stale_polling_sidecar_run.zip").read_bytes()
    )

    report = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    context = next(
        check
        for check in report.checks
        if check.name == "modal_harness_sidecar_run_archive_context"
    )
    assert context.status == "fail"
    assert "polling.sidecar_iterations" in context.evidence


def test_modal_connector_sidecar_harness_check_rejects_duplicate_zip_member(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    write_harness_evidence(evidence_dir)
    zip_path = tmp_path / "duplicate.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        for path in evidence_dir.rglob("*"):
            if path.is_file():
                archive.write(path, arcname=path.relative_to(evidence_dir))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            archive.writestr(
                "runs/modal_sidecar_unit/modal_connector_sidecar_harness_manifest.json",
                "{}",
            )

    report = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=zip_path,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    present = next(check for check in report.checks if check.name == "modal_harness_evidence_present")
    assert present.status == "fail"
    assert "duplicate file" in present.evidence


def test_modal_connector_sidecar_harness_check_rejects_unsafe_zip_path(
    tmp_path: Path,
) -> None:
    zip_path = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("../modal_connector_sidecar_harness_manifest.json", "{}")

    report = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=zip_path,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    present = next(check for check in report.checks if check.name == "modal_harness_evidence_present")
    assert present.status == "fail"
    assert "unsafe path" in present.evidence


def test_modal_connector_sidecar_harness_check_scans_text_logs(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    write_harness_evidence(evidence_dir)
    log_path = evidence_dir / "runs" / "modal_sidecar_unit" / "vllm_server.log"
    log_path.write_text(
        "startup ok\nprovider token sk-test1234567890abcdef leaked\n",
        encoding="utf-8",
    )

    report = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    privacy = next(
        check
        for check in report.checks
        if check.name == "modal_harness_raw_text_and_secret_absent"
    )
    assert privacy.status == "fail"
    assert "vllm_server.log" in privacy.evidence


def test_modal_connector_sidecar_harness_check_rejects_binary_extra_member(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    write_harness_evidence(evidence_dir)
    debug_path = evidence_dir / "runs" / "modal_sidecar_unit" / "provider_debug.bin"
    debug_path.write_bytes(b"opaque-provider-debug")

    report = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    member_surface = next(
        check for check in report.checks if check.name == "modal_harness_member_surface"
    )
    assert member_surface.status == "fail"
    assert "provider_debug.bin" in member_surface.evidence


def test_modal_connector_sidecar_harness_check_rejects_uncovered_text_member(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    write_harness_evidence(evidence_dir)
    notes_path = evidence_dir / "runs" / "modal_sidecar_unit" / "operator_notes.txt"
    notes_path.write_text("reviewed dry-run packet\n", encoding="utf-8")

    report = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    member_surface = next(
        check for check in report.checks if check.name == "modal_harness_member_surface"
    )
    assert member_surface.status == "fail"
    assert "uncovered: runs/modal_sidecar_unit/operator_notes.txt" in (
        member_surface.evidence
    )


def test_modal_connector_sidecar_harness_check_rejects_extra_zip_member(
    tmp_path: Path,
) -> None:
    evidence_dir = tmp_path / "evidence"
    write_harness_evidence(evidence_dir)
    debug_zip = evidence_dir / "runs" / "modal_sidecar_unit" / "debug_bundle.zip"
    with zipfile.ZipFile(debug_zip, "w") as archive:
        archive.writestr("debug.txt", "opaque provider debug")

    report = validate_modal_connector_sidecar_harness_evidence(
        evidence_path=evidence_dir,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    member_surface = next(
        check for check in report.checks if check.name == "modal_harness_member_surface"
    )
    assert member_surface.status == "fail"
    assert "debug_bundle.zip" in member_surface.evidence


def write_harness_evidence(root: Path) -> dict[str, object]:
    run_label = "modal_sidecar_unit"
    run_root = root / "runs" / run_label
    connect_dir = run_root / "connect"
    probe_dir = run_root / "packet_probe"
    vllm_log = run_root / "vllm_server.log"
    connect_log = run_root / "locality_connect.log"
    connect_check_dir = root / "reports" / f"{run_label}_connect_check"
    poll_dir = root / "reports" / f"{run_label}_poll"
    sidecar_dir = root / "reports" / f"{run_label}_sidecar"
    sidecar_plan_dir = root / "reports" / f"{run_label}_sidecar_plan"
    sidecar_run_check_dir = root / "reports" / f"{run_label}_sidecar_run_check"
    sidecar_run_archive_path = root / "reports" / f"{run_label}_sidecar_run.zip"
    sidecar_run_archive_check_dir = (
        root / "reports" / f"{run_label}_sidecar_run_archive_check"
    )
    command_steps = [
        {
            "name": "start_vllm",
            "command": (
                "vllm serve Qwen/Qwen2.5-1.5B-Instruct --host 0.0.0.0 "
                "--port 8000 --enable-prefix-caching"
            ),
        },
        {
            "name": "start_locality_connect",
            "command": (
                "python -m locality.cli connect --provider-label modal "
                "--out runs/example/connect"
            ),
        },
        {
            "name": "run_sanitized_probe",
            "command": (
                "python scripts/run_agent_packet_probe.py --engine vllm "
                "--base-url http://127.0.0.1:8088/v1 --out-dir runs/example/packet_probe"
            ),
        },
        {
            "name": "connect_check",
            "command": (
                "python -m locality.cli connect-check --run runs/example/connect "
                "--out reports/example_connect_check"
            ),
        },
        {
            "name": "connect_poll",
            "command": (
                "python -m locality.cli connect-poll --connector http://127.0.0.1:8088 "
                "--out reports/example_poll --watch --max-samples 2"
            ),
        },
        {
            "name": "connect_poll_check",
            "command": (
                "python -m locality.cli connect-poll-check --poll-dir "
                "reports/example_poll --strict"
            ),
        },
        {
            "name": "connect_sidecar",
            "command": (
                "python -m locality.cli connect-sidecar --poll-dir reports/example_poll "
                "--out reports/example_sidecar --dry-run --watch --max-samples 2"
            ),
        },
        {
            "name": "connect_sidecar_check",
            "command": (
                "python -m locality.cli connect-sidecar-check --sidecar-dir "
                "reports/example_sidecar --strict"
            ),
        },
        {
            "name": "connect_sidecar_plan_check",
            "command": (
                "python -m locality.cli connect-sidecar-plan-check --plan "
                f"reports/{run_label}_sidecar_plan --strict"
            ),
        },
        {
            "name": "connect_sidecar_run_check",
            "command": (
                "python -m locality.cli connect-sidecar-run-check --plan "
                f"reports/{run_label}_sidecar_plan --workspace . --out "
                f"reports/{run_label}_sidecar_run_check --strict"
            ),
        },
        {
            "name": "connect_sidecar_run_archive",
            "command": (
                "python -m locality.cli connect-sidecar-run-archive --plan "
                f"reports/{run_label}_sidecar_plan --workspace . --out "
                f"reports/{run_label}_sidecar_run.zip --strict"
            ),
        },
        {
            "name": "connect_sidecar_run_archive_check",
            "command": (
                "python -m locality.cli connect-sidecar-run-archive-check --archive "
                f"reports/{run_label}_sidecar_run.zip --out "
                f"reports/{run_label}_sidecar_run_archive_check --strict"
            ),
        },
    ]
    manifest = build_modal_connector_sidecar_harness_manifest(
        run_label=run_label,
        model="Qwen/Qwen2.5-1.5B-Instruct",
        calls=12,
        max_tokens=96,
        static_context_repetitions=48,
        poll_samples=2,
        sidecar_iterations=2,
        command_steps=command_steps,
        artifacts={
            "run_root": f"runs/{run_label}",
            "connect_dir": f"runs/{run_label}/connect",
            "packet_probe_dir": f"runs/{run_label}/packet_probe",
            "connect_check_dir": f"reports/{run_label}_connect_check",
            "poll_dir": f"reports/{run_label}_poll",
            "sidecar_dir": f"reports/{run_label}_sidecar",
            "sidecar_plan_dir": f"reports/{run_label}_sidecar_plan",
            "sidecar_run_check_dir": f"reports/{run_label}_sidecar_run_check",
            "sidecar_run_archive": f"reports/{run_label}_sidecar_run.zip",
            "sidecar_run_archive_check_dir": (
                f"reports/{run_label}_sidecar_run_archive_check"
            ),
            "vllm_log": f"runs/{run_label}/vllm_server.log",
            "connect_log": f"runs/{run_label}/locality_connect.log",
        },
    )
    run_root.mkdir(parents=True, exist_ok=True)
    connect_dir.mkdir(parents=True, exist_ok=True)
    probe_dir.mkdir(parents=True, exist_ok=True)
    connect_check_dir.mkdir(parents=True, exist_ok=True)
    poll_dir.mkdir(parents=True, exist_ok=True)
    sidecar_dir.mkdir(parents=True, exist_ok=True)
    (connect_dir / "live_connect_summary.json").write_text(
        json.dumps({"schema": "locality-live-connect-summary-v1", "status": "warn"}),
        encoding="utf-8",
    )
    (probe_dir / "packet_summary.json").write_text(
        json.dumps({"schema": "locality-agent-packet-summary-v1", "status": "pass"}),
        encoding="utf-8",
    )
    vllm_log.write_text("vllm server started\n", encoding="utf-8")
    connect_log.write_text("locality connect started\n", encoding="utf-8")
    (run_root / "modal_connector_sidecar_harness_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (run_root / "modal_connector_sidecar_harness_manifest.md").write_text(
        render_modal_connector_sidecar_harness_markdown(manifest),
        encoding="utf-8",
    )
    (connect_check_dir / "live_connect_check.json").write_text(
        json.dumps({"schema": "locality-live-connect-check-v1", "status": "warn"}),
        encoding="utf-8",
    )
    (poll_dir / "connector_poll_check.json").write_text(
        json.dumps({"schema": "locality-live-connector-poll-check-v1", "status": "pass"}),
        encoding="utf-8",
    )
    (poll_dir / "connector_poll_summary.json").write_text(
        json.dumps(
            {
                "schema": "locality-live-connector-poll-history-summary-v1",
                "poll_count": 2,
            }
        ),
        encoding="utf-8",
    )
    (sidecar_dir / "sidecar_check.json").write_text(
        json.dumps({"schema": "locality-connector-sidecar-check-v1", "status": "pass"}),
        encoding="utf-8",
    )
    fingerprint = "a" * 64
    sidecar_events = [
        {
            "schema": "locality-connector-sidecar-event-v1",
            "generated_at_utc": "2026-01-01T00:00:00+00:00",
            "mode": "dry-run",
            "decision_fingerprint": fingerprint,
            "status": "dry_run_planned",
            "reason": "dry run recorded the safe Locality execution plan",
            "automation_trigger": "collect_followup_validation",
            "action_plan_action": "collect_followup_validation",
            "operator_review_required": False,
            "runtime_mutation_allowed": False,
            "provider_mutation_allowed": False,
            "command_count": 1,
            "poll_check_status": "pass",
            "snapshot_schema": LIVE_CONNECTOR_POLL_SNAPSHOT_SCHEMA,
            "action_plan_schema": LIVE_CONNECTOR_ACTION_PLAN_SCHEMA,
            "privacy": {
                "stored_prompt_text": False,
                "stored_completion_text": False,
                "stored_tool_output": False,
                "stored_kv_tensors": False,
                "stored_provider_secret": False,
            },
            "commands": [
                {
                    "command_template": (
                        f"locality connect-poll-check --poll-dir reports/{run_label}_poll --strict"
                    ),
                    "locality_subcommand": "connect-poll-check",
                    "status": "dry_run_planned",
                    "reason": "safe Locality command template recorded",
                    "provider_mutation_allowed": False,
                }
            ],
            "control_boundary": "The sidecar may plan or run Locality evidence commands only.",
        },
        {
            "schema": "locality-connector-sidecar-event-v1",
            "generated_at_utc": "2026-01-01T00:00:01+00:00",
            "mode": "dry-run",
            "decision_fingerprint": fingerprint,
            "status": "skipped_duplicate",
            "reason": "decision_fingerprint already processed",
            "automation_trigger": "collect_followup_validation",
            "action_plan_action": "collect_followup_validation",
            "operator_review_required": False,
            "runtime_mutation_allowed": False,
            "provider_mutation_allowed": False,
            "command_count": 1,
            "poll_check_status": "pass",
            "snapshot_schema": LIVE_CONNECTOR_POLL_SNAPSHOT_SCHEMA,
            "action_plan_schema": LIVE_CONNECTOR_ACTION_PLAN_SCHEMA,
            "privacy": {
                "stored_prompt_text": False,
                "stored_completion_text": False,
                "stored_tool_output": False,
                "stored_kv_tensors": False,
                "stored_provider_secret": False,
            },
            "commands": [],
            "control_boundary": "The sidecar may plan or run Locality evidence commands only.",
        },
    ]
    (sidecar_dir / "sidecar_events.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in sidecar_events),
        encoding="utf-8",
    )
    (sidecar_dir / "sidecar_events.tsv").write_text(
        "\n".join(
            [
                (
                    "generated_at_utc\tmode\tdecision_fingerprint\tstatus\treason\t"
                    "automation_trigger\taction_plan_action\toperator_review_required\t"
                    "runtime_mutation_allowed\tprovider_mutation_allowed\tcommand_count\t"
                    "poll_check_status"
                ),
                (
                    "2026-01-01T00:00:00+00:00\tdry-run\t"
                    f"{fingerprint}\tdry_run_planned\t"
                    "dry run recorded the safe Locality execution plan\t"
                    "collect_followup_validation\tcollect_followup_validation\tFalse\tFalse\tFalse\t1\tpass"
                ),
                (
                    "2026-01-01T00:00:01+00:00\tdry-run\t"
                    f"{fingerprint}\tskipped_duplicate\t"
                    "decision_fingerprint already processed\t"
                    "collect_followup_validation\tcollect_followup_validation\tFalse\tFalse\tFalse\t1\tpass"
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (sidecar_dir / "sidecar_summary.json").write_text(
        json.dumps(
            {
                "schema": "locality-connector-sidecar-summary-v1",
                "generated_at_utc": "2026-01-01T00:00:02+00:00",
                "status": "pass",
                "mode": "dry-run",
                "event_count": 2,
                "dry_run_planned_count": 1,
                "executed_count": 0,
                "execution_failed_count": 0,
                "duplicate_skip_count": 1,
                "blocked_count": 0,
                "latest_event": {
                    "generated_at_utc": "2026-01-01T00:00:01+00:00",
                    "mode": "dry-run",
                    "decision_fingerprint": fingerprint,
                    "status": "skipped_duplicate",
                    "reason": "decision_fingerprint already processed",
                    "automation_trigger": "collect_followup_validation",
                    "action_plan_action": "collect_followup_validation",
                    "operator_review_required": False,
                    "runtime_mutation_allowed": False,
                    "provider_mutation_allowed": False,
                    "command_count": 1,
                    "poll_check_status": "pass",
                },
                "processed_decision_fingerprints": [fingerprint],
                "artifacts": {
                    "sidecar_events_jsonl": "sidecar_events.jsonl",
                    "sidecar_events_tsv": "sidecar_events.tsv",
                    "sidecar_summary_json": "sidecar_summary.json",
                    "sidecar_summary_markdown": "sidecar_summary.md",
                    "poll_check_dir": "poll_check/",
                },
                "privacy": {
                    "stored_prompt_text": False,
                    "stored_completion_text": False,
                    "stored_tool_output": False,
                    "stored_kv_tensors": False,
                    "stored_provider_secret": False,
                },
                "control_boundary": (
                    "Connector sidecar artifacts are evidence automation only. They do not "
                    "mutate provider/runtime state or promote production policy."
                ),
                "evidence_boundary": (
                    "Sidecar decisions are derived from sanitized connector poll artifacts."
                ),
            }
        ),
        encoding="utf-8",
    )
    (sidecar_dir / "sidecar_summary.md").write_text(
        "# Locality Connector Sidecar\n\nStatus: `pass`\n",
        encoding="utf-8",
    )
    sidecar_plan = build_connector_sidecar_harness_plan(
        target_url="http://127.0.0.1:8000/v1",
        model="Qwen/Qwen2.5-1.5B-Instruct",
        provider_label="modal",
        accelerator_label="l4",
        deployment_label="modal-vllm-connect-sidecar",
        plan_dir=Path("reports") / f"{run_label}_sidecar_plan",
        out_root=Path("runs") / run_label,
        calls=12,
        max_tokens=96,
        static_context_repetitions=48,
        min_requests=4,
        lease_ms=250,
        min_prefix_tokens=1600,
        poll_samples=2,
        sidecar_iterations=2,
        connect_port=8088,
    )
    sidecar_plan["artifacts"].update(
        {
            "connect_dir": f"runs/{run_label}/connect",
            "packet_probe_dir": f"runs/{run_label}/packet_probe",
            "connect_check_dir": f"reports/{run_label}_connect_check",
            "poll_dir": f"reports/{run_label}_poll",
            "sidecar_dir": f"reports/{run_label}_sidecar",
            "run_archive": f"reports/{run_label}_sidecar_run.zip",
        }
    )
    write_connector_sidecar_harness_plan(
        out_dir=sidecar_plan_dir,
        plan=sidecar_plan,
    )
    validate_connector_sidecar_harness_plan(
        plan_path=sidecar_plan_dir,
        out_dir=sidecar_plan_dir,
    )
    validate_connector_sidecar_harness_run(
        plan_path=sidecar_plan_dir,
        workspace_dir=root,
        out_dir=sidecar_run_check_dir,
    )
    create_connector_sidecar_harness_run_archive(
        plan_path=sidecar_plan_dir,
        workspace_dir=root,
        archive_path=sidecar_run_archive_path,
    )
    validate_connector_sidecar_harness_run_archive(
        archive_path=sidecar_run_archive_path,
        out_dir=sidecar_run_archive_check_dir,
    )
    return manifest


def _rewrite_zip_member(
    *,
    source: Path,
    target: Path,
    member_name: str,
    replacement: bytes,
) -> None:
    with zipfile.ZipFile(source) as source_zip:
        payloads = {
            name: source_zip.read(name)
            for name in source_zip.namelist()
            if not name.endswith("/")
        }
    payloads[member_name] = replacement
    with zipfile.ZipFile(
        target,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as target_zip:
        for name, payload in sorted(payloads.items()):
            target_zip.writestr(name, payload)
