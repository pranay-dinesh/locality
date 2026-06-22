from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from typer.testing import CliRunner

from locality.cli import app


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_stable44_chunked_matrix.py"


def _load_runner_module():
    spec = importlib.util.spec_from_file_location("stable44_chunked_matrix", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _options(runner, tmp_path, *, tag: str = "unit_exact44"):
    return runner.MatrixRunOptions(
        tag=tag,
        python=r".\.venv\Scripts\python.exe",
        plan=Path("configs/plan.yaml"),
        run_root=tmp_path / "runs",
        report_root=tmp_path / "reports",
        start_temp_target_c=44.0,
        start_temp_tolerance_c=0.0,
        start_temp_stable_samples=1,
        start_temp_max_cycles=240,
        outer_timeout_sec=300.0,
        per_phase_timeout_sec=20.0,
        max_temp_abort_c=62.0,
        debt_threshold_c=54.0,
        interval_sec=0.1,
        decode_window_prefill_wait_sec=1.0,
    )


def test_stable44_runner_builds_mpc_command_with_policy_config(tmp_path) -> None:
    runner = _load_runner_module()
    options = _options(runner, tmp_path)
    leg = next(
        leg for leg in runner.LEGS if leg.label == "chunked_decodewindow_mpc_recent"
    )

    command = runner.build_serving_command(options, leg)

    assert command[command.index("--policy") + 1] == "thermal-headroom-mpc"
    assert command[command.index("--policy-config") + 1].endswith(
        "controller.thermal_headroom_mpc_54_serving_chunked_mlp.yaml"
    )
    assert command[command.index("--scheduler") + 1] == "decode-window"
    assert command[command.index("--start-temp-tolerance-c") + 1] == "0.0"
    assert command[command.index("--db") + 1].endswith(
        r"unit_exact44_chunked_decodewindow_mpc_recent.sqlite"
    )


def test_stable44_runner_builds_compare_command_includes_all_legs(tmp_path) -> None:
    runner = _load_runner_module()
    options = _options(runner, tmp_path)

    command = runner.build_compare_command(options, list(runner.LEGS))
    command_text = runner.command_text(command)

    assert command[:4] == [r".\.venv\Scripts\python.exe", "-m", "locality.cli", "compare-runs"]
    for leg in runner.LEGS:
        assert f"{leg.label}=" in command_text
    assert "unit_exact44_comparison" in command_text


def test_stable44_runner_can_append_latency_guard_leg(tmp_path) -> None:
    runner = _load_runner_module()
    options = _options(runner, tmp_path)
    legs = runner.matrix_legs(include_latency_guard=True)
    latency_guard = legs[-1]

    serving_command = runner.build_serving_command(options, latency_guard)
    compare_command_text = runner.command_text(runner.build_compare_command(options, legs))

    assert latency_guard.label == "chunked_decodewindow_mpc_latency_guard"
    assert serving_command[serving_command.index("--policy") + 1] == "thermal-headroom-mpc"
    assert serving_command[serving_command.index("--policy-config") + 1].endswith(
        "controller.thermal_headroom_mpc_54_serving_chunked_mlp_latency_guard.yaml"
    )
    assert "chunked_decodewindow_mpc_latency_guard=" in compare_command_text


def test_stable44_runner_can_append_balanced_guard_leg(tmp_path) -> None:
    runner = _load_runner_module()
    options = _options(runner, tmp_path)
    legs = runner.matrix_legs(include_balanced_guard=True)
    balanced_guard = legs[-1]

    serving_command = runner.build_serving_command(options, balanced_guard)
    compare_command_text = runner.command_text(runner.build_compare_command(options, legs))

    assert balanced_guard.label == "chunked_decodewindow_mpc_balanced_guard"
    assert serving_command[serving_command.index("--policy") + 1] == "thermal-headroom-mpc"
    assert serving_command[serving_command.index("--policy-config") + 1].endswith(
        "controller.thermal_headroom_mpc_54_serving_chunked_mlp_balanced_guard.yaml"
    )
    assert "chunked_decodewindow_mpc_balanced_guard=" in compare_command_text


def test_stable44_runner_can_append_soft_guard_leg(tmp_path) -> None:
    runner = _load_runner_module()
    options = _options(runner, tmp_path)
    legs = runner.matrix_legs(include_soft_guard=True)
    soft_guard = legs[-1]

    serving_command = runner.build_serving_command(options, soft_guard)
    compare_command_text = runner.command_text(runner.build_compare_command(options, legs))

    assert soft_guard.label == "chunked_decodewindow_mpc_soft_guard"
    assert serving_command[serving_command.index("--policy") + 1] == "thermal-headroom-mpc"
    assert serving_command[serving_command.index("--policy-config") + 1].endswith(
        "controller.thermal_headroom_mpc_54_serving_chunked_mlp_soft_guard.yaml"
    )
    assert "chunked_decodewindow_mpc_soft_guard=" in compare_command_text


def test_stable44_runner_can_append_work_conserving_guard_leg(tmp_path) -> None:
    runner = _load_runner_module()
    options = _options(runner, tmp_path)
    legs = runner.matrix_legs(include_work_conserving_guard=True)
    work_conserving_guard = legs[-1]

    serving_command = runner.build_serving_command(options, work_conserving_guard)
    compare_command_text = runner.command_text(runner.build_compare_command(options, legs))

    assert (
        work_conserving_guard.label
        == "chunked_decodewindow_mpc_work_conserving_guard"
    )
    assert serving_command[serving_command.index("--policy") + 1] == (
        "thermal-headroom-mpc"
    )
    assert serving_command[serving_command.index("--policy-config") + 1].endswith(
        "controller.thermal_headroom_mpc_54_serving_chunked_mlp_latency_guard.yaml"
    )
    assert "--work-conserving-admission" in serving_command
    assert "chunked_decodewindow_mpc_work_conserving_guard=" in compare_command_text


def test_stable44_runner_can_append_safe_work_conserving_guard_leg(tmp_path) -> None:
    runner = _load_runner_module()
    options = _options(runner, tmp_path)
    legs = runner.matrix_legs(include_safe_work_conserving_guard=True)
    safe_guard = legs[-1]

    serving_command = runner.build_serving_command(options, safe_guard)
    compare_command_text = runner.command_text(runner.build_compare_command(options, legs))

    assert safe_guard.label == "chunked_decodewindow_mpc_soft_work_conserving_guard"
    assert serving_command[serving_command.index("--policy") + 1] == (
        "thermal-headroom-mpc"
    )
    assert serving_command[serving_command.index("--policy-config") + 1].endswith(
        "controller.thermal_headroom_mpc_54_serving_chunked_mlp_latency_guard.yaml"
    )
    assert "--work-conserving-admission" in serving_command
    assert "--work-conserving-admission-mode" in serving_command
    assert serving_command[serving_command.index("--work-conserving-admission-mode") + 1] == (
        "soft-delay"
    )
    assert "chunked_decodewindow_mpc_soft_work_conserving_guard=" in (
        compare_command_text
    )


def test_stable44_runner_can_filter_to_named_legs(tmp_path) -> None:
    runner = _load_runner_module()
    options = _options(runner, tmp_path, tag="unit_focused")

    legs = runner.matrix_legs(
        include_latency_guard=True,
        only_labels=["chunked_fifo_noop", "chunked_reactive54_fifo"],
    )
    command_text = runner.command_text(runner.build_compare_command(options, legs))

    assert [leg.label for leg in legs] == [
        "chunked_fifo_noop",
        "chunked_reactive54_fifo",
    ]
    assert "chunked_fifo_noop=" in command_text
    assert "chunked_reactive54_fifo=" in command_text
    assert "chunked_decodewindow_mpc_latency_guard=" not in command_text


def test_stable44_runner_rejects_unknown_only_leg(tmp_path) -> None:
    runner = _load_runner_module()

    try:
        runner.matrix_legs(only_labels=["missing-leg"])
    except ValueError as exc:
        assert "unknown --only-leg" in str(exc)
    else:
        raise AssertionError("expected unknown --only-leg value to fail")


def test_stable44_runner_compare_completed_subset_without_fifo(tmp_path) -> None:
    runner = _load_runner_module()
    options = _options(runner, tmp_path, tag="unit_partial")
    completed_labels = {"chunked_decodewindow_tc54", "chunked_decodewindow_mpc_recent"}
    completed = [
        leg for leg in runner.LEGS if leg.label in completed_labels
    ]

    command = runner.build_compare_command(options, completed)
    command_text = runner.command_text(command)

    assert "--reference-label chunked_decodewindow_tc54" in command_text
    assert "chunked_fifo_noop=" not in command_text
    assert "chunked_decodewindow_tc54=" in command_text
    assert "chunked_decodewindow_mpc_recent=" in command_text


def test_stable44_runner_write_failures(tmp_path) -> None:
    runner = _load_runner_module()
    options = _options(runner, tmp_path, tag="unit_partial")

    runner.write_failures(
        options=options,
        failures=[{"label": "chunked_reactive54_fifo", "error": "gate timeout"}],
    )

    failures_path = tmp_path / "reports" / "unit_partial_comparison" / "matrix_failures.json"
    assert failures_path.exists()
    assert "gate timeout" in failures_path.read_text(encoding="utf-8")


def test_stable44_chunked_matrix_cli_dry_run_prints_protocol(tmp_path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "experiment",
            "stable44-chunked-matrix",
            "--tag",
            "cli_unit",
            "--python",
            r".\.venv\Scripts\python.exe",
            "--run-root",
            str(tmp_path / "runs"),
            "--report-root",
            str(tmp_path / "reports"),
            "--dry-run",
            "--seed",
            "3",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "controlled-external-serving" in result.output
    assert "chunked_decodewindow_mpc_recent" in result.output
    assert "cli_unit_comparison" in result.output
    assert "Stable44 chunked matrix dry run complete" in result.output


def test_stable44_chunked_matrix_cli_dry_run_can_filter_to_named_legs(
    tmp_path,
) -> None:
    result = CliRunner().invoke(
        app,
        [
            "experiment",
            "stable44-chunked-matrix",
            "--tag",
            "cli_focused",
            "--python",
            r".\.venv\Scripts\python.exe",
            "--run-root",
            str(tmp_path / "runs"),
            "--report-root",
            str(tmp_path / "reports"),
            "--dry-run",
            "--only-leg",
            "chunked_fifo_noop",
            "--only-leg",
            "chunked_reactive54_fifo",
        ],
    )

    assert result.exit_code == 0, result.output
    assert result.output.count("controlled-external-serving") == 2
    assert "chunked_fifo_noop" in result.output
    assert "chunked_reactive54_fifo" in result.output
    assert "cli_focused_chunked_decodewindow_tc54.sqlite" not in result.output


def test_stable44_chunked_repeats_cli_dry_run_defaults_to_fifo_reactive(
    tmp_path,
) -> None:
    result = CliRunner().invoke(
        app,
        [
            "experiment",
            "stable44-chunked-repeats",
            "--tag",
            "cli_repeats",
            "--python",
            r".\.venv\Scripts\python.exe",
            "--run-root",
            str(tmp_path / "runs"),
            "--report-root",
            str(tmp_path / "reports"),
            "--repeat-count",
            "2",
            "--seed-start",
            "50",
            "--dry-run",
        ],
    )

    assert result.exit_code == 0, result.output
    compact_output = "".join(result.output.split())
    assert result.output.count("run_stable44_chunked_matrix.py") == 2
    assert "--tagcli_repeats_rep01" in compact_output
    assert "--tagcli_repeats_rep02" in compact_output
    assert "--seed50" in compact_output
    assert "--seed51" in compact_output
    assert compact_output.count("--only-legchunked_fifo_noop") == 2
    assert compact_output.count("--only-legchunked_reactive54_fifo") == 2
    assert "summarize-comparisons" in result.output
    assert "cli_repeats_robustness" in result.output


def test_stable44_chunked_matrix_cli_dry_run_can_include_latency_guard(tmp_path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "experiment",
            "stable44-chunked-matrix",
            "--tag",
            "cli_latency_guard",
            "--python",
            r".\.venv\Scripts\python.exe",
            "--run-root",
            str(tmp_path / "runs"),
            "--report-root",
            str(tmp_path / "reports"),
            "--dry-run",
            "--include-latency-guard",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "chunked_decodewindow_mpc_latency_guard" in result.output
    compact_output = "".join(result.output.split())
    assert (
        "controller.thermal_headroom_mpc_54_serving_chunked_mlp_latency_guard.yaml"
        in compact_output
    )


def test_stable44_chunked_matrix_cli_dry_run_can_include_balanced_guard(tmp_path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "experiment",
            "stable44-chunked-matrix",
            "--tag",
            "cli_balanced_guard",
            "--python",
            r".\.venv\Scripts\python.exe",
            "--run-root",
            str(tmp_path / "runs"),
            "--report-root",
            str(tmp_path / "reports"),
            "--dry-run",
            "--include-balanced-guard",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "chunked_decodewindow_mpc_balanced_guard" in result.output
    compact_output = "".join(result.output.split())
    assert (
        "controller.thermal_headroom_mpc_54_serving_chunked_mlp_balanced_guard.yaml"
        in compact_output
    )


def test_stable44_chunked_matrix_cli_dry_run_can_include_soft_guard(tmp_path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "experiment",
            "stable44-chunked-matrix",
            "--tag",
            "cli_soft_guard",
            "--python",
            r".\.venv\Scripts\python.exe",
            "--run-root",
            str(tmp_path / "runs"),
            "--report-root",
            str(tmp_path / "reports"),
            "--dry-run",
            "--include-soft-guard",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "chunked_decodewindow_mpc_soft_guard" in result.output
    compact_output = "".join(result.output.split())
    assert (
        "controller.thermal_headroom_mpc_54_serving_chunked_mlp_soft_guard.yaml"
        in compact_output
    )


def test_stable44_chunked_matrix_cli_dry_run_can_include_work_conserving_guard(
    tmp_path,
) -> None:
    result = CliRunner().invoke(
        app,
        [
            "experiment",
            "stable44-chunked-matrix",
            "--tag",
            "cli_work_conserving_guard",
            "--python",
            r".\.venv\Scripts\python.exe",
            "--run-root",
            str(tmp_path / "runs"),
            "--report-root",
            str(tmp_path / "reports"),
            "--dry-run",
            "--include-work-conserving-guard",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "chunked_decodewindow_mpc_work_conserving_guard" in result.output
    assert "--work-conserving-admission" in result.output
    compact_output = "".join(result.output.split())
    assert (
        "controller.thermal_headroom_mpc_54_serving_chunked_mlp_latency_guard.yaml"
        in compact_output
    )


def test_stable44_chunked_matrix_cli_dry_run_can_include_safe_work_conserving_guard(
    tmp_path,
) -> None:
    result = CliRunner().invoke(
        app,
        [
            "experiment",
            "stable44-chunked-matrix",
            "--tag",
            "cli_safe_work_conserving_guard",
            "--python",
            r".\.venv\Scripts\python.exe",
            "--run-root",
            str(tmp_path / "runs"),
            "--report-root",
            str(tmp_path / "reports"),
            "--dry-run",
            "--include-safe-work-conserving-guard",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "chunked_decodewindow_mpc_soft_work_conserving_guard" in result.output
    assert "--work-conserving-admission" in result.output
    assert "--work-conserving-admission-mode soft-delay" in result.output
    compact_output = "".join(result.output.split())
    assert (
        "controller.thermal_headroom_mpc_54_serving_chunked_mlp_latency_guard.yaml"
        in compact_output
    )
