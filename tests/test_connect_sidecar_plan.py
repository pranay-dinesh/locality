from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from locality.cli import app
from locality.live_connect_harness_plan import (
    CONNECTOR_SIDECAR_HARNESS_PLAN_CHECK_SCHEMA,
    CONNECTOR_SIDECAR_HARNESS_RUN_CHECK_SCHEMA,
    CONNECTOR_SIDECAR_HARNESS_PLAN_SCHEMA,
    build_connector_sidecar_harness_plan,
    write_connector_sidecar_harness_plan,
    validate_connector_sidecar_harness_plan,
    validate_connector_sidecar_harness_run,
)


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
    }
    assert "locality connect " in commands["start_locality_connect"]
    assert "locality-packet-probe" in commands["run_sanitized_probe"]
    assert "--dry-run" in commands["connect_sidecar"]
    assert "connect-sidecar-run-check" in commands["connect_sidecar_run_check"]
    assert "--execute" not in json.dumps(plan)
    assert "does not mutate provider/runtime state" in plan["control_boundary"]
    assert "runs/sidecar_harness/connect" in plan["artifacts"]["connect_dir"]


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
        "connector_sidecar_run_required_artifacts",
        "connector_sidecar_run_validation_statuses",
        "connector_sidecar_run_summary_boundary",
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
    (sidecar_dir / "sidecar_summary.json").write_text(
        json.dumps(
            {
                "schema": "locality-connector-sidecar-summary-v1",
                "status": "pass",
                "mode": "dry-run",
                "event_count": 2,
                "latest_event": {"mode": "dry-run"},
            }
        ),
        encoding="utf-8",
    )
