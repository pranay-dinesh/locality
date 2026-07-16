from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

from typer.testing import CliRunner

from locality.cli import app
from locality.live_connect import LIVE_CONNECTOR_ACTION_PLAN_SCHEMA
from locality.live_connect_harness_plan import (
    CONNECTOR_SIDECAR_HARNESS_PLAN_CHECK_SCHEMA,
    CONNECTOR_SIDECAR_HARNESS_PLAN_SCHEMA,
    CONNECTOR_SIDECAR_HARNESS_RUN_ARCHIVE_CHECK_SCHEMA,
    CONNECTOR_SIDECAR_HARNESS_RUN_ARCHIVE_MANIFEST_SCHEMA,
    CONNECTOR_SIDECAR_HARNESS_RUN_CHECK_SCHEMA,
    build_connector_sidecar_harness_plan,
    create_connector_sidecar_harness_run_archive,
    validate_connector_sidecar_harness_run_archive,
    write_connector_sidecar_harness_plan,
    validate_connector_sidecar_harness_plan,
    validate_connector_sidecar_harness_run,
)
from locality.live_connect_sidecar import LIVE_CONNECTOR_POLL_SNAPSHOT_SCHEMA


def test_connector_sidecar_harness_plan_is_non_mutating() -> None:
    plan = build_connector_sidecar_harness_plan(
        target_url="http://127.0.0.1:8000/v1",
        model="Qwen/Qwen2.5-1.5B-Instruct",
        provider_label="ollama",
        accelerator_label="m2",
        deployment_label="local-smoke",
        plan_dir=Path("reports") / "sidecar_harness_plan",
        out_root=Path("runs") / "sidecar_harness",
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

    assert plan["schema"] == CONNECTOR_SIDECAR_HARNESS_PLAN_SCHEMA
    assert plan["dry_run_only"] is True
    assert plan["runtime_mutation_allowed"] is False
    assert plan["provider_mutation_allowed"] is False
    assert plan["sidecar_execute_mode"] == "dry-run"
    assert plan["provider_context"] == {
        "provider_label": "ollama",
        "accelerator_label": "m2",
        "deployment_label": "local-smoke",
    }
    commands = {step["name"]: step["command"] for step in plan["command_steps"]}
    assert set(commands) == {
        "start_locality_connect",
        "run_sanitized_probe",
        "connect_check",
        "connect_poll",
        "connect_poll_check",
        "connect_sidecar",
        "connect_sidecar_check",
        "connect_sidecar_run_check",
        "connect_sidecar_run_archive",
        "connect_sidecar_run_archive_check",
    }
    assert "locality connect " in commands["start_locality_connect"]
    assert "locality-packet-probe" in commands["run_sanitized_probe"]
    assert "--dry-run" in commands["connect_sidecar"]
    assert "connect-sidecar-run-check" in commands["connect_sidecar_run_check"]
    assert "connect-sidecar-run-archive" in commands["connect_sidecar_run_archive"]
    assert (
        "connect-sidecar-run-archive-check"
        in commands["connect_sidecar_run_archive_check"]
    )
    assert "--execute" not in json.dumps(plan)
    assert "does not mutate provider/runtime state" in plan["control_boundary"]
    assert "runs/sidecar_harness/connect" in plan["artifacts"]["connect_dir"]
    assert "runs/sidecar_harness/connector_sidecar_harness_run.zip" in plan[
        "artifacts"
    ]["run_archive"]


def test_connector_sidecar_harness_plan_rejects_embedded_credentials() -> None:
    try:
        build_connector_sidecar_harness_plan(
            target_url="https://token@example.com/v1",
            model="unit",
            provider_label="local",
            accelerator_label=None,
            deployment_label=None,
            plan_dir=Path("reports") / "sidecar_harness_plan",
            out_root=Path("runs") / "sidecar_harness",
            calls=1,
            max_tokens=1,
            static_context_repetitions=0,
            min_requests=1,
            lease_ms=0,
            min_prefix_tokens=0,
            poll_samples=1,
            sidecar_iterations=1,
            connect_port=8088,
        )
    except ValueError as exc:
        assert "credentials" in str(exc)
    else:
        raise AssertionError("credential-bearing target URL was accepted")


def test_connect_sidecar_plan_cli_writes_artifacts(tmp_path: Path) -> None:
    out_dir = tmp_path / "plan"

    result = CliRunner().invoke(
        app,
        [
            "connect-sidecar-plan",
            "--target",
            "http://127.0.0.1:11434/v1",
            "--model",
            "qwen2.5:latest",
            "--provider-label",
            "ollama",
            "--accelerator-label",
            "local",
            "--deployment-label",
            "unit",
            "--out",
            str(out_dir),
            "--run-root",
            "runs/unit_sidecar_harness",
            "--calls",
            "3",
            "--poll-samples",
            "2",
            "--sidecar-iterations",
            "2",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Connector Sidecar Harness Plan" in result.output
    payload = json.loads(
        (out_dir / "connector_sidecar_harness_plan.json").read_text(encoding="utf-8")
    )
    assert payload["schema"] == CONNECTOR_SIDECAR_HARNESS_PLAN_SCHEMA
    assert payload["provider_context"]["provider_label"] == "ollama"
    assert payload["target"]["base_url"] == "http://127.0.0.1:11434/v1"
    assert payload["runtime_mutation_allowed"] is False
    markdown = (out_dir / "connector_sidecar_harness_plan.md").read_text(
        encoding="utf-8"
    )
    assert "connect-sidecar --poll-dir" in markdown
    assert "Provider mutation allowed: `False`" in markdown

    checked = CliRunner().invoke(
        app,
        [
            "connect-sidecar-plan-check",
            "--plan",
            str(out_dir),
            "--strict",
        ],
    )

    assert checked.exit_code == 0, checked.output
    check_payload = json.loads(
        (out_dir / "connector_sidecar_harness_plan_check.json").read_text(
            encoding="utf-8"
        )
    )
    assert check_payload["schema"] == CONNECTOR_SIDECAR_HARNESS_PLAN_CHECK_SCHEMA
    assert check_payload["status"] == "pass"
    assert {
        check["name"] for check in check_payload["checks"] if check["status"] == "pass"
    } >= {
        "connector_sidecar_plan_present",
        "connector_sidecar_plan_boundary",
        "connector_sidecar_plan_commands",
        "connector_sidecar_plan_raw_text_and_secret_absent",
    }


def test_connect_sidecar_plan_cli_rejects_secret_url(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "connect-sidecar-plan",
            "--target",
            "https://token@example.com/v1",
            "--out",
            str(tmp_path / "plan"),
        ],
    )

    assert result.exit_code == 2
    assert "must not include credentials" in result.output


def test_connector_sidecar_plan_check_rejects_execute_mode(tmp_path: Path) -> None:
    out_dir = tmp_path / "plan"
    plan = build_connector_sidecar_harness_plan(
        target_url="http://127.0.0.1:8000/v1",
        model="unit",
        provider_label="local",
        accelerator_label=None,
        deployment_label=None,
        plan_dir=Path("reports") / "sidecar_harness_plan",
        out_root=Path("runs") / "sidecar_harness",
        calls=1,
        max_tokens=1,
        static_context_repetitions=0,
        min_requests=1,
        lease_ms=0,
        min_prefix_tokens=0,
        poll_samples=1,
        sidecar_iterations=1,
        connect_port=8088,
    )
    plan["sidecar_execute_mode"] = "execute"
    for step in plan["command_steps"]:
        if step["name"] == "connect_sidecar":
            step["command"] = step["command"].replace("--dry-run", "--execute")
    out_dir.mkdir()
    plan_path = out_dir / "connector_sidecar_harness_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf-8")

    report = validate_connector_sidecar_harness_plan(plan_path=out_dir)

    assert report.status == "fail"
    failed = {check.name for check in report.checks if check.status == "fail"}
    assert "connector_sidecar_plan_boundary" in failed
    assert "connector_sidecar_plan_commands" in failed


def test_connector_sidecar_plan_check_rejects_malformed_run_shape(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "plan"
    plan = build_connector_sidecar_harness_plan(
        target_url="http://127.0.0.1:8000/v1",
        model="unit",
        provider_label="local",
        accelerator_label=None,
        deployment_label=None,
        plan_dir=Path("reports") / "sidecar_harness_plan",
        out_root=Path("runs") / "sidecar_harness",
        calls=1,
        max_tokens=1,
        static_context_repetitions=0,
        min_requests=1,
        lease_ms=0,
        min_prefix_tokens=0,
        poll_samples=1,
        sidecar_iterations=1,
        connect_port=8088,
    )
    plan["workload"]["calls"] = "1"
    plan["polling"]["sidecar_iterations"] = True
    plan["polling"]["dedupe_key"] = "poll_index"
    out_dir.mkdir()
    plan_path = out_dir / "connector_sidecar_harness_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf-8")

    report = validate_connector_sidecar_harness_plan(plan_path=out_dir)

    assert report.status == "fail"
    boundary = next(
        check
        for check in report.checks
        if check.name == "connector_sidecar_plan_boundary"
    )
    assert boundary.status == "fail"
    assert "workload.calls='1'" in boundary.evidence
    assert "polling.sidecar_iterations=True" in boundary.evidence
    assert "polling.dedupe_key='poll_index'" in boundary.evidence


def test_connector_sidecar_plan_check_rejects_shell_control_command(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "plan"
    plan = build_connector_sidecar_harness_plan(
        target_url="http://127.0.0.1:8000/v1",
        model="unit",
        provider_label="local",
        accelerator_label=None,
        deployment_label=None,
        plan_dir=Path("reports") / "sidecar_harness_plan",
        out_root=Path("runs") / "sidecar_harness",
        calls=1,
        max_tokens=1,
        static_context_repetitions=0,
        min_requests=1,
        lease_ms=0,
        min_prefix_tokens=0,
        poll_samples=1,
        sidecar_iterations=1,
        connect_port=8088,
    )
    plan["command_steps"][0]["command"] += " && curl http://example.invalid"
    out_dir.mkdir()
    plan_path = out_dir / "connector_sidecar_harness_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf-8")

    report = validate_connector_sidecar_harness_plan(plan_path=out_dir)

    assert report.status == "fail"
    commands = next(
        check for check in report.checks if check.name == "connector_sidecar_plan_commands"
    )
    assert commands.status == "fail"
    assert "start_locality_connect.shell_control=present" in commands.evidence


def test_connector_sidecar_plan_check_rejects_duplicate_or_unknown_steps(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "plan"
    plan = build_connector_sidecar_harness_plan(
        target_url="http://127.0.0.1:8000/v1",
        model="unit",
        provider_label="local",
        accelerator_label=None,
        deployment_label=None,
        plan_dir=Path("reports") / "sidecar_harness_plan",
        out_root=Path("runs") / "sidecar_harness",
        calls=1,
        max_tokens=1,
        static_context_repetitions=0,
        min_requests=1,
        lease_ms=0,
        min_prefix_tokens=0,
        poll_samples=1,
        sidecar_iterations=1,
        connect_port=8088,
    )
    plan["command_steps"].extend(
        [
            {
                "name": "start_locality_connect",
                "command": "locality connect --provider-label local --out runs/unit",
            },
            {
                "name": "extra_operator_step",
                "command": "locality connect-check --run runs/unit",
            },
        ]
    )
    out_dir.mkdir()
    plan_path = out_dir / "connector_sidecar_harness_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf-8")

    report = validate_connector_sidecar_harness_plan(plan_path=out_dir)

    assert report.status == "fail"
    commands = next(
        check for check in report.checks if check.name == "connector_sidecar_plan_commands"
    )
    assert commands.status == "fail"
    assert "duplicate step: start_locality_connect" in commands.evidence
    assert "unknown step: extra_operator_step" in commands.evidence


def test_connector_sidecar_plan_check_rejects_malformed_command_steps(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "plan"
    plan = build_connector_sidecar_harness_plan(
        target_url="http://127.0.0.1:8000/v1",
        model="unit",
        provider_label="local",
        accelerator_label=None,
        deployment_label=None,
        plan_dir=Path("reports") / "sidecar_harness_plan",
        out_root=Path("runs") / "sidecar_harness",
        calls=1,
        max_tokens=1,
        static_context_repetitions=0,
        min_requests=1,
        lease_ms=0,
        min_prefix_tokens=0,
        poll_samples=1,
        sidecar_iterations=1,
        connect_port=8088,
    )
    plan["command_steps"][0] = "locality connect-check --run runs/unit"
    out_dir.mkdir()
    plan_path = out_dir / "connector_sidecar_harness_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf-8")

    report = validate_connector_sidecar_harness_plan(plan_path=out_dir)

    assert report.status == "fail"
    commands = next(
        check for check in report.checks if check.name == "connector_sidecar_plan_commands"
    )
    assert commands.status == "fail"
    assert "command_steps[0]=object required" in commands.evidence


def test_connector_sidecar_plan_check_requires_command_step_list(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "plan"
    plan = build_connector_sidecar_harness_plan(
        target_url="http://127.0.0.1:8000/v1",
        model="unit",
        provider_label="local",
        accelerator_label=None,
        deployment_label=None,
        plan_dir=Path("reports") / "sidecar_harness_plan",
        out_root=Path("runs") / "sidecar_harness",
        calls=1,
        max_tokens=1,
        static_context_repetitions=0,
        min_requests=1,
        lease_ms=0,
        min_prefix_tokens=0,
        poll_samples=1,
        sidecar_iterations=1,
        connect_port=8088,
    )
    plan["command_steps"] = {
        "name": "connect_sidecar",
        "command": "locality connect-sidecar --dry-run",
    }
    out_dir.mkdir()
    plan_path = out_dir / "connector_sidecar_harness_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf-8")

    report = validate_connector_sidecar_harness_plan(plan_path=out_dir)

    assert report.status == "fail"
    commands = next(
        check for check in report.checks if check.name == "connector_sidecar_plan_commands"
    )
    assert commands.status == "fail"
    assert "command_steps=list required" in commands.evidence


def test_connector_sidecar_run_check_accepts_completed_dry_run(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    plan_dir = workspace / "reports" / "plan"
    write_completed_sidecar_run(workspace=workspace, plan_dir=plan_dir)

    result = CliRunner().invoke(
        app,
        [
            "connect-sidecar-run-check",
            "--plan",
            str(plan_dir),
            "--workspace",
            str(workspace),
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(
        (
            plan_dir
            / "connector_sidecar_harness_run_check"
            / "connector_sidecar_harness_run_check.json"
        ).read_text(encoding="utf-8")
    )
    assert payload["schema"] == CONNECTOR_SIDECAR_HARNESS_RUN_CHECK_SCHEMA
    assert payload["status"] == "pass"
    assert {
        check["name"] for check in payload["checks"] if check["status"] == "pass"
    } >= {
        "connector_sidecar_run_plan_check",
        "connector_sidecar_run_plan_loaded",
        "connector_sidecar_run_artifact_labels",
        "connector_sidecar_run_required_artifacts",
        "connector_sidecar_run_validation_statuses",
        "connector_sidecar_run_summary_boundary",
        "connector_sidecar_run_sidecar_replay",
        "connector_sidecar_run_raw_text_and_secret_absent",
    }


def test_connector_sidecar_run_check_rejects_failed_sidecar_summary(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    plan_dir = workspace / "reports" / "plan"
    write_completed_sidecar_run(workspace=workspace, plan_dir=plan_dir)
    sidecar_summary = (
        workspace
        / "runs"
        / "unit_sidecar_harness"
        / "sidecar"
        / "sidecar_summary.json"
    )
    payload = json.loads(sidecar_summary.read_text(encoding="utf-8"))
    payload["status"] = "fail"
    sidecar_summary.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    report = validate_connector_sidecar_harness_run(
        plan_path=plan_dir,
        workspace_dir=workspace,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    failed = {check.name for check in report.checks if check.status == "fail"}
    assert "connector_sidecar_run_summary_boundary" in failed


def test_connector_sidecar_run_check_rejects_summary_count_mismatch(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    plan_dir = workspace / "reports" / "plan"
    write_completed_sidecar_run(workspace=workspace, plan_dir=plan_dir)
    poll_summary = (
        workspace
        / "runs"
        / "unit_sidecar_harness"
        / "poll"
        / "connector_poll_summary.json"
    )
    payload = json.loads(poll_summary.read_text(encoding="utf-8"))
    payload["poll_count"] = 1
    poll_summary.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    report = validate_connector_sidecar_harness_run(
        plan_path=plan_dir,
        workspace_dir=workspace,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    boundary = next(
        check
        for check in report.checks
        if check.name == "connector_sidecar_run_summary_boundary"
    )
    assert boundary.status == "fail"
    assert "poll_count=1, expected=2" in boundary.evidence


def test_connector_sidecar_run_check_rejects_wrong_check_schema(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    plan_dir = workspace / "reports" / "plan"
    write_completed_sidecar_run(workspace=workspace, plan_dir=plan_dir)
    sidecar_check = (
        workspace
        / "runs"
        / "unit_sidecar_harness"
        / "sidecar"
        / "sidecar_check.json"
    )
    payload = json.loads(sidecar_check.read_text(encoding="utf-8"))
    payload["schema"] = "locality-live-connect-check-v1"
    sidecar_check.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    report = validate_connector_sidecar_harness_run(
        plan_path=plan_dir,
        workspace_dir=workspace,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    statuses = next(
        check
        for check in report.checks
        if check.name == "connector_sidecar_run_validation_statuses"
    )
    assert statuses.status == "fail"
    assert "sidecar_check.schema='locality-live-connect-check-v1'" in statuses.evidence


def test_connector_sidecar_run_check_replays_sidecar_artifacts(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    plan_dir = workspace / "reports" / "plan"
    write_completed_sidecar_run(workspace=workspace, plan_dir=plan_dir)
    sidecar_events_tsv = (
        workspace
        / "runs"
        / "unit_sidecar_harness"
        / "sidecar"
        / "sidecar_events.tsv"
    )
    sidecar_events_tsv.write_text(
        sidecar_events_tsv.read_text(encoding="utf-8").replace(
            "skipped_duplicate",
            "stale_duplicate",
            1,
        ),
        encoding="utf-8",
    )

    report = validate_connector_sidecar_harness_run(
        plan_path=plan_dir,
        workspace_dir=workspace,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    failed = {check.name for check in report.checks if check.status == "fail"}
    assert "connector_sidecar_run_sidecar_replay" in failed


def test_connector_sidecar_run_check_rejects_absolute_artifact_label(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    plan_dir = workspace / "reports" / "plan"
    write_completed_sidecar_run(workspace=workspace, plan_dir=plan_dir)
    plan_path = plan_dir / "connector_sidecar_harness_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan["artifacts"]["poll_dir"] = str((tmp_path / "outside_poll").resolve())
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf-8")

    report = validate_connector_sidecar_harness_run(
        plan_path=plan_dir,
        workspace_dir=workspace,
        out_dir=tmp_path / "check",
    )

    assert report.status == "fail"
    label_check = next(
        check
        for check in report.checks
        if check.name == "connector_sidecar_run_artifact_labels"
    )
    assert label_check.status == "fail"
    assert "poll_dir=absolute" in label_check.evidence
    assert str(tmp_path) not in label_check.evidence


def test_connector_sidecar_run_archive_round_trip(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    plan_dir = workspace / "reports" / "plan"
    write_completed_sidecar_run(workspace=workspace, plan_dir=plan_dir)
    archive_path = tmp_path / "sidecar_run.zip"

    result = create_connector_sidecar_harness_run_archive(
        plan_path=plan_dir,
        workspace_dir=workspace,
        archive_path=archive_path,
    )

    assert result.artifact_count >= 7
    assert archive_path.exists()
    with zipfile.ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
    assert manifest["schema"] == CONNECTOR_SIDECAR_HARNESS_RUN_ARCHIVE_MANIFEST_SCHEMA
    assert manifest["dry_run_only"] is True
    assert manifest["provider_mutation_allowed"] is False
    assert manifest["workload"] == {
        "calls": 3,
        "max_tokens": 32,
        "static_context_repetitions": 4,
    }
    assert manifest["polling"] == {
        "poll_samples": 2,
        "sidecar_iterations": 2,
        "dedupe_key": "decision_fingerprint",
    }
    assert {
        "manifest.json",
        "plan/connector_sidecar_harness_plan.json",
        "run_check/connector_sidecar_harness_run_check.json",
        "connect_check/live_connect_check.json",
        "poll/connector_poll_check.json",
        "poll/connector_poll_summary.json",
        "sidecar/sidecar_check.json",
        "sidecar/sidecar_summary.json",
    } <= names

    validation = validate_connector_sidecar_harness_run_archive(
        archive_path=archive_path,
        out_dir=tmp_path / "archive_check",
    )

    assert validation.status == "pass"
    check_payload = json.loads(
        (tmp_path / "archive_check" / "connector_sidecar_harness_run_archive_check.json")
        .read_text(encoding="utf-8")
    )
    assert check_payload["schema"] == CONNECTOR_SIDECAR_HARNESS_RUN_ARCHIVE_CHECK_SCHEMA
    assert {
        check["name"] for check in check_payload["checks"] if check["status"] == "pass"
    } >= {
        "connector_sidecar_run_archive_present",
        "connector_sidecar_run_archive_manifest",
        "connector_sidecar_run_archive_context",
        "connector_sidecar_run_archive_members",
        "connector_sidecar_run_archive_hashes",
        "connector_sidecar_run_archive_payloads",
        "connector_sidecar_run_archive_sidecar_replay",
        "connector_sidecar_run_archive_replay",
    }


def test_connect_sidecar_run_archive_cli_round_trip(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    plan_dir = workspace / "reports" / "plan"
    write_completed_sidecar_run(workspace=workspace, plan_dir=plan_dir)
    archive_path = tmp_path / "sidecar_run.zip"
    runner = CliRunner()

    archived = runner.invoke(
        app,
        [
            "connect-sidecar-run-archive",
            "--plan",
            str(plan_dir),
            "--workspace",
            str(workspace),
            "--out",
            str(archive_path),
        ],
    )

    assert archived.exit_code == 0, archived.output
    assert archive_path.exists()
    assert "Provider mutation" in archived.output

    checked = runner.invoke(
        app,
        [
            "connect-sidecar-run-archive-check",
            "--archive",
            str(archive_path),
            "--out",
            str(tmp_path / "archive_check"),
            "--strict",
        ],
    )

    assert checked.exit_code == 0, checked.output
    assert "Connector Sidecar Harness Run Archive Check" in checked.output


def test_connector_sidecar_run_archive_check_rejects_manifest_privacy_flag(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    plan_dir = workspace / "reports" / "plan"
    write_completed_sidecar_run(workspace=workspace, plan_dir=plan_dir)
    archive_path = tmp_path / "sidecar_run.zip"
    tampered_path = tmp_path / "sidecar_run_privacy.zip"
    create_connector_sidecar_harness_run_archive(
        plan_path=plan_dir,
        workspace_dir=workspace,
        archive_path=archive_path,
    )
    with zipfile.ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
    manifest["privacy"]["stored_provider_secret"] = True
    _rewrite_zip_member(
        source=archive_path,
        target=tampered_path,
        member_name="manifest.json",
        replacement=json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"),
    )

    report = validate_connector_sidecar_harness_run_archive(
        archive_path=tampered_path,
        out_dir=tmp_path / "privacy_check",
    )

    assert report.status == "fail"
    manifest_check = next(
        check
        for check in report.checks
        if check.name == "connector_sidecar_run_archive_manifest"
    )
    assert manifest_check.status == "fail"
    assert "privacy.stored_provider_secret" in manifest_check.evidence


def test_connector_sidecar_run_archive_check_rejects_non_dry_run_manifest(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    plan_dir = workspace / "reports" / "plan"
    write_completed_sidecar_run(workspace=workspace, plan_dir=plan_dir)
    archive_path = tmp_path / "sidecar_run.zip"
    tampered_path = tmp_path / "sidecar_run_not_dry_run.zip"
    create_connector_sidecar_harness_run_archive(
        plan_path=plan_dir,
        workspace_dir=workspace,
        archive_path=archive_path,
    )
    with zipfile.ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
    manifest["dry_run_only"] = False
    _rewrite_zip_member(
        source=archive_path,
        target=tampered_path,
        member_name="manifest.json",
        replacement=json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"),
    )

    report = validate_connector_sidecar_harness_run_archive(
        archive_path=tampered_path,
        out_dir=tmp_path / "dry_run_check",
    )

    assert report.status == "fail"
    manifest_check = next(
        check
        for check in report.checks
        if check.name == "connector_sidecar_run_archive_manifest"
    )
    assert manifest_check.status == "fail"
    assert "dry_run_only=False" in manifest_check.evidence


def test_connector_sidecar_run_archive_check_rejects_malformed_run_shape_manifest(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    plan_dir = workspace / "reports" / "plan"
    write_completed_sidecar_run(workspace=workspace, plan_dir=plan_dir)
    archive_path = tmp_path / "sidecar_run.zip"
    tampered_path = tmp_path / "sidecar_run_bad_shape.zip"
    create_connector_sidecar_harness_run_archive(
        plan_path=plan_dir,
        workspace_dir=workspace,
        archive_path=archive_path,
    )
    with zipfile.ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
    manifest["workload"]["calls"] = "3"
    manifest["polling"]["poll_samples"] = True
    manifest["polling"]["dedupe_key"] = "poll_index"
    _rewrite_zip_member(
        source=archive_path,
        target=tampered_path,
        member_name="manifest.json",
        replacement=json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"),
    )

    report = validate_connector_sidecar_harness_run_archive(
        archive_path=tampered_path,
        out_dir=tmp_path / "run_shape_check",
    )

    assert report.status == "fail"
    manifest_check = next(
        check
        for check in report.checks
        if check.name == "connector_sidecar_run_archive_manifest"
    )
    assert manifest_check.status == "fail"
    assert "workload.calls='3'" in manifest_check.evidence
    assert "polling.poll_samples=True" in manifest_check.evidence
    assert "polling.dedupe_key='poll_index'" in manifest_check.evidence


def test_connector_sidecar_run_archive_check_rejects_plan_context_mismatch(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    plan_dir = workspace / "reports" / "plan"
    write_completed_sidecar_run(workspace=workspace, plan_dir=plan_dir)
    archive_path = tmp_path / "sidecar_run.zip"
    tampered_path = tmp_path / "sidecar_run_stale_context.zip"
    create_connector_sidecar_harness_run_archive(
        plan_path=plan_dir,
        workspace_dir=workspace,
        archive_path=archive_path,
    )
    with zipfile.ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
    manifest["workload"]["calls"] = 4
    manifest["polling"]["sidecar_iterations"] = 3
    _rewrite_zip_member(
        source=archive_path,
        target=tampered_path,
        member_name="manifest.json",
        replacement=json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"),
    )

    report = validate_connector_sidecar_harness_run_archive(
        archive_path=tampered_path,
        out_dir=tmp_path / "context_check",
    )

    assert report.status == "fail"
    statuses = {check.name: check.status for check in report.checks}
    assert statuses["connector_sidecar_run_archive_manifest"] == "pass"
    assert statuses["connector_sidecar_run_archive_hashes"] == "pass"
    context = next(
        check
        for check in report.checks
        if check.name == "connector_sidecar_run_archive_context"
    )
    assert context.status == "fail"
    assert "workload.calls: manifest=4 plan=3" in context.evidence
    assert "polling.sidecar_iterations: manifest=3 plan=2" in context.evidence


def test_connector_sidecar_run_archive_check_rejects_tampering(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    plan_dir = workspace / "reports" / "plan"
    write_completed_sidecar_run(workspace=workspace, plan_dir=plan_dir)
    archive_path = tmp_path / "sidecar_run.zip"
    tampered_path = tmp_path / "sidecar_run_tampered.zip"
    create_connector_sidecar_harness_run_archive(
        plan_path=plan_dir,
        workspace_dir=workspace,
        archive_path=archive_path,
    )

    _rewrite_zip_member(
        source=archive_path,
        target=tampered_path,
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

    report = validate_connector_sidecar_harness_run_archive(
        archive_path=tampered_path,
        out_dir=tmp_path / "tampered_check",
    )

    assert report.status == "fail"
    failed = {check.name for check in report.checks if check.status == "fail"}
    assert "connector_sidecar_run_archive_hashes" in failed
    assert "connector_sidecar_run_archive_payloads" in failed


def test_connector_sidecar_run_archive_check_rejects_manifest_byte_mismatch(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    plan_dir = workspace / "reports" / "plan"
    write_completed_sidecar_run(workspace=workspace, plan_dir=plan_dir)
    archive_path = tmp_path / "sidecar_run.zip"
    tampered_path = tmp_path / "sidecar_run_bad_bytes.zip"
    create_connector_sidecar_harness_run_archive(
        plan_path=plan_dir,
        workspace_dir=workspace,
        archive_path=archive_path,
    )
    with zipfile.ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
    artifact = manifest["artifacts"]["sidecar/sidecar_summary.json"]
    artifact["bytes"] += 1
    _rewrite_zip_member(
        source=archive_path,
        target=tampered_path,
        member_name="manifest.json",
        replacement=json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"),
    )

    report = validate_connector_sidecar_harness_run_archive(
        archive_path=tampered_path,
        out_dir=tmp_path / "bad_bytes_check",
    )

    assert report.status == "fail"
    hashes = next(
        check
        for check in report.checks
        if check.name == "connector_sidecar_run_archive_hashes"
    )
    assert hashes.status == "fail"
    assert "sidecar/sidecar_summary.json=bytes" in hashes.evidence


def test_connector_sidecar_run_archive_check_rejects_wrong_payload_schema(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    plan_dir = workspace / "reports" / "plan"
    write_completed_sidecar_run(workspace=workspace, plan_dir=plan_dir)
    archive_path = tmp_path / "sidecar_run.zip"
    run_schema_path = tmp_path / "sidecar_run_bad_run_schema.zip"
    summary_schema_path = tmp_path / "sidecar_run_bad_summary_schema.zip"
    create_connector_sidecar_harness_run_archive(
        plan_path=plan_dir,
        workspace_dir=workspace,
        archive_path=archive_path,
    )
    with zipfile.ZipFile(archive_path) as archive:
        run_check = json.loads(
            archive.read("run_check/connector_sidecar_harness_run_check.json").decode(
                "utf-8"
            )
        )
    run_check["schema"] = "locality-live-connect-check-v1"
    _rewrite_zip_member_and_manifest_hash(
        source=archive_path,
        target=run_schema_path,
        member_name="run_check/connector_sidecar_harness_run_check.json",
        replacement=json.dumps(run_check, indent=2, sort_keys=True).encode("utf-8"),
    )
    with zipfile.ZipFile(run_schema_path) as archive:
        sidecar_summary = json.loads(
            archive.read("sidecar/sidecar_summary.json").decode("utf-8")
        )
    sidecar_summary["schema"] = "locality-live-window-report-v1"
    _rewrite_zip_member_and_manifest_hash(
        source=run_schema_path,
        target=summary_schema_path,
        member_name="sidecar/sidecar_summary.json",
        replacement=json.dumps(sidecar_summary, indent=2, sort_keys=True).encode(
            "utf-8"
        ),
    )

    report = validate_connector_sidecar_harness_run_archive(
        archive_path=summary_schema_path,
        out_dir=tmp_path / "payload_schema_check",
    )

    assert report.status == "fail"
    statuses = {check.name: check.status for check in report.checks}
    assert statuses["connector_sidecar_run_archive_hashes"] == "pass"
    payloads = next(
        check
        for check in report.checks
        if check.name == "connector_sidecar_run_archive_payloads"
    )
    assert payloads.status == "fail"
    assert "run_check.schema='locality-live-connect-check-v1'" in payloads.evidence
    assert "sidecar_summary.schema='locality-live-window-report-v1'" in (
        payloads.evidence
    )


def test_connector_sidecar_run_archive_check_rejects_bad_manifest_hash_metadata(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    plan_dir = workspace / "reports" / "plan"
    write_completed_sidecar_run(workspace=workspace, plan_dir=plan_dir)
    archive_path = tmp_path / "sidecar_run.zip"
    tampered_path = tmp_path / "sidecar_run_bad_hash_metadata.zip"
    create_connector_sidecar_harness_run_archive(
        plan_path=plan_dir,
        workspace_dir=workspace,
        archive_path=archive_path,
    )
    with zipfile.ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
    manifest["artifacts"]["sidecar/sidecar_summary.json"]["sha256"] = "not-a-digest"
    manifest["artifacts"]["sidecar/sidecar_events.jsonl"]["bytes"] = "0"
    manifest["artifacts"]["sidecar/sidecar_events.tsv"] = "not metadata"
    _rewrite_zip_member(
        source=archive_path,
        target=tampered_path,
        member_name="manifest.json",
        replacement=json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"),
    )

    report = validate_connector_sidecar_harness_run_archive(
        archive_path=tampered_path,
        out_dir=tmp_path / "bad_hash_metadata_check",
    )

    assert report.status == "fail"
    hashes = next(
        check
        for check in report.checks
        if check.name == "connector_sidecar_run_archive_hashes"
    )
    assert hashes.status == "fail"
    assert "sidecar/sidecar_summary.json=sha256_metadata" in hashes.evidence
    assert "sidecar/sidecar_events.jsonl=bytes_metadata" in hashes.evidence
    assert "sidecar/sidecar_events.tsv=metadata" in hashes.evidence


def test_connector_sidecar_run_archive_check_rejects_manifest_covered_extra_member(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    plan_dir = workspace / "reports" / "plan"
    write_completed_sidecar_run(workspace=workspace, plan_dir=plan_dir)
    archive_path = tmp_path / "sidecar_run.zip"
    extra_path = tmp_path / "sidecar_run_extra.zip"
    create_connector_sidecar_harness_run_archive(
        plan_path=plan_dir,
        workspace_dir=workspace,
        archive_path=archive_path,
    )

    _add_zip_member_and_manifest_hash(
        source=archive_path,
        target=extra_path,
        member_name="sidecar/provider_debug.bin",
        payload=b"opaque-provider-debug-payload",
    )

    report = validate_connector_sidecar_harness_run_archive(
        archive_path=extra_path,
        out_dir=tmp_path / "extra_check",
    )

    assert report.status == "fail"
    members = next(
        check
        for check in report.checks
        if check.name == "connector_sidecar_run_archive_members"
    )
    assert members.status == "fail"
    assert "unexpected: sidecar/provider_debug.bin" in members.evidence


def test_connector_sidecar_run_archive_check_rejects_manifest_only_artifact(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    plan_dir = workspace / "reports" / "plan"
    write_completed_sidecar_run(workspace=workspace, plan_dir=plan_dir)
    archive_path = tmp_path / "sidecar_run.zip"
    padded_path = tmp_path / "sidecar_run_manifest_extra.zip"
    create_connector_sidecar_harness_run_archive(
        plan_path=plan_dir,
        workspace_dir=workspace,
        archive_path=archive_path,
    )
    with zipfile.ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
    manifest["artifacts"]["sidecar/operator_notes.txt"] = {
        "sha256": "0" * 64,
        "bytes": 0,
    }
    _rewrite_zip_member(
        source=archive_path,
        target=padded_path,
        member_name="manifest.json",
        replacement=json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"),
    )

    report = validate_connector_sidecar_harness_run_archive(
        archive_path=padded_path,
        out_dir=tmp_path / "manifest_extra_check",
    )

    assert report.status == "fail"
    members = next(
        check
        for check in report.checks
        if check.name == "connector_sidecar_run_archive_members"
    )
    assert members.status == "fail"
    assert "manifest extra: sidecar/operator_notes.txt" in members.evidence


def test_connector_sidecar_run_archive_check_replays_embedded_artifacts(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    plan_dir = workspace / "reports" / "plan"
    write_completed_sidecar_run(workspace=workspace, plan_dir=plan_dir)
    archive_path = tmp_path / "sidecar_run.zip"
    stale_path = tmp_path / "sidecar_run_stale.zip"
    create_connector_sidecar_harness_run_archive(
        plan_path=plan_dir,
        workspace_dir=workspace,
        archive_path=archive_path,
    )

    _rewrite_zip_member_and_manifest_hash(
        source=archive_path,
        target=stale_path,
        member_name="poll/connector_poll_check.json",
        replacement=json.dumps(
            {
                "schema": "locality-live-connector-poll-check-v1",
                "status": "warn",
            },
            sort_keys=True,
        ).encode("utf-8"),
    )

    report = validate_connector_sidecar_harness_run_archive(
        archive_path=stale_path,
        out_dir=tmp_path / "stale_check",
    )

    assert report.status == "fail"
    statuses = {check.name: check.status for check in report.checks}
    assert statuses["connector_sidecar_run_archive_hashes"] == "pass"
    assert statuses["connector_sidecar_run_archive_payloads"] == "pass"
    assert statuses["connector_sidecar_run_archive_replay"] == "fail"


def test_connector_sidecar_run_archive_check_replays_sidecar_artifacts(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    plan_dir = workspace / "reports" / "plan"
    write_completed_sidecar_run(workspace=workspace, plan_dir=plan_dir)
    archive_path = tmp_path / "sidecar_run.zip"
    stale_path = tmp_path / "sidecar_run_stale_sidecar.zip"
    create_connector_sidecar_harness_run_archive(
        plan_path=plan_dir,
        workspace_dir=workspace,
        archive_path=archive_path,
    )
    with zipfile.ZipFile(archive_path) as archive:
        tsv_payload = archive.read("sidecar/sidecar_events.tsv")

    _rewrite_zip_member_and_manifest_hash(
        source=archive_path,
        target=stale_path,
        member_name="sidecar/sidecar_events.tsv",
        replacement=tsv_payload.replace(b"skipped_duplicate", b"stale_duplicate", 1),
    )

    report = validate_connector_sidecar_harness_run_archive(
        archive_path=stale_path,
        out_dir=tmp_path / "stale_sidecar_check",
    )

    assert report.status == "fail"
    statuses = {check.name: check.status for check in report.checks}
    assert statuses["connector_sidecar_run_archive_hashes"] == "pass"
    assert statuses["connector_sidecar_run_archive_payloads"] == "pass"
    assert statuses["connector_sidecar_run_archive_sidecar_replay"] == "fail"
    assert statuses["connector_sidecar_run_archive_replay"] == "fail"


def write_completed_sidecar_run(*, workspace: Path, plan_dir: Path) -> None:
    plan = build_connector_sidecar_harness_plan(
        target_url="http://127.0.0.1:8000/v1",
        model="unit",
        provider_label="local",
        accelerator_label=None,
        deployment_label="unit",
        plan_dir=plan_dir,
        out_root=Path("runs") / "unit_sidecar_harness",
        calls=3,
        max_tokens=32,
        static_context_repetitions=4,
        min_requests=1,
        lease_ms=250,
        min_prefix_tokens=0,
        poll_samples=2,
        sidecar_iterations=2,
        connect_port=8088,
    )
    write_connector_sidecar_harness_plan(out_dir=plan_dir, plan=plan)
    run_root = workspace / "runs" / "unit_sidecar_harness"
    connect_check_dir = run_root / "connect_check"
    poll_dir = run_root / "poll"
    sidecar_dir = run_root / "sidecar"
    connect_check_dir.mkdir(parents=True, exist_ok=True)
    poll_dir.mkdir(parents=True, exist_ok=True)
    sidecar_dir.mkdir(parents=True, exist_ok=True)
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
    fingerprint = "f" * 64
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
                        "locality connect-poll-check --poll-dir runs/unit_sidecar_harness/poll --strict"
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
    sidecar_summary = {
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
        "evidence_boundary": "Sidecar decisions are derived from sanitized connector poll artifacts.",
    }
    (sidecar_dir / "sidecar_summary.json").write_text(
        json.dumps(sidecar_summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (sidecar_dir / "sidecar_summary.md").write_text(
        "# Locality Connector Sidecar\n\nStatus: `pass`\n",
        encoding="utf-8",
    )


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


def _rewrite_zip_member_and_manifest_hash(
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
    manifest = json.loads(payloads["manifest.json"].decode("utf-8"))
    manifest["artifacts"][member_name]["sha256"] = hashlib.sha256(
        replacement
    ).hexdigest()
    manifest["artifacts"][member_name]["bytes"] = len(replacement)
    payloads["manifest.json"] = json.dumps(
        manifest,
        indent=2,
        sort_keys=True,
    ).encode("utf-8")
    with zipfile.ZipFile(
        target,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as target_zip:
        for name, payload in sorted(payloads.items()):
            target_zip.writestr(name, payload)


def _add_zip_member_and_manifest_hash(
    *,
    source: Path,
    target: Path,
    member_name: str,
    payload: bytes,
) -> None:
    with zipfile.ZipFile(source) as source_zip:
        payloads = {
            name: source_zip.read(name)
            for name in source_zip.namelist()
            if not name.endswith("/")
        }
    payloads[member_name] = payload
    manifest = json.loads(payloads["manifest.json"].decode("utf-8"))
    manifest["artifacts"][member_name] = {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
    }
    payloads["manifest.json"] = json.dumps(
        manifest,
        indent=2,
        sort_keys=True,
    ).encode("utf-8")
    with zipfile.ZipFile(
        target,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as target_zip:
        for name, member_payload in sorted(payloads.items()):
            target_zip.writestr(name, member_payload)
