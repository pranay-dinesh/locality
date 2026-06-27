from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from locality.cli import app
from locality.live_connect_harness_plan import (
    CONNECTOR_SIDECAR_HARNESS_PLAN_CHECK_SCHEMA,
    CONNECTOR_SIDECAR_HARNESS_PLAN_SCHEMA,
    build_connector_sidecar_harness_plan,
    validate_connector_sidecar_harness_plan,
)


def test_connector_sidecar_harness_plan_is_non_mutating() -> None:
    plan = build_connector_sidecar_harness_plan(
        target_url="http://127.0.0.1:8000/v1",
        model="Qwen/Qwen2.5-1.5B-Instruct",
        provider_label="ollama",
        accelerator_label="m2",
        deployment_label="local-smoke",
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
    }
    assert "locality connect " in commands["start_locality_connect"]
    assert "locality-packet-probe" in commands["run_sanitized_probe"]
    assert "--dry-run" in commands["connect_sidecar"]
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
