from __future__ import annotations

import json

import yaml
from typer.testing import CliRunner

from locality.analysis.mpc_calibration import (
    MpcCalibrationConfig,
    calibrate_thermal_headroom_mpc,
    write_thermal_headroom_mpc_calibration,
)
from locality.cli import app


def _summary(path):
    path.write_text(
        json.dumps(
            {
                "phase_fingerprints": [
                    {
                        "phase_key": "req0-prefill-attention",
                        "workload_class": "prefill",
                        "job_count": 1,
                        "max_peak_temp_rise_c": 4.0,
                        "avg_power_w": 45.0,
                        "p95_latency_ms": 3600.0,
                    },
                    {
                        "phase_key": "req1-prefill-mlp",
                        "workload_class": "prefill",
                        "job_count": 1,
                        "max_peak_temp_rise_c": 12.0,
                        "avg_power_w": 65.0,
                        "p95_latency_ms": 3700.0,
                    },
                    {
                        "phase_key": "req1-decode-norm-0",
                        "workload_class": "decode",
                        "job_count": 2,
                        "max_peak_temp_rise_c": 2.0,
                        "avg_power_w": 30.0,
                        "p95_latency_ms": 1200.0,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    return path


def test_calibrate_thermal_headroom_mpc_uses_phase_peak_rises(tmp_path) -> None:
    summary = _summary(tmp_path / "summary.json")

    result = calibrate_thermal_headroom_mpc(
        summary_paths=[summary],
        config=MpcCalibrationConfig(peak_margin_c=0.25, safe_temp_limit_c=58.0),
    )

    section = result["config"]["thermal_headroom_mpc"]
    assert section["safe_temp_limit_c"] == 58.0
    assert section["action_temp_rise_by_phase_key_c"]["req1-prefill-mlp"] == 12.25
    assert section["action_temp_rise_by_class_c"]["prefill"] == 12.25
    assert section["action_temp_rise_by_class_c"]["decode"] == 2.25
    assert section["decode_classes"] == ["decode"]
    assert section["soft_debt_guard_classes"] == ["prefill"]
    assert section["soft_debt_guard_debt_source"] == "recent"
    assert section["unlock_prefill_phase_keys"] == [
        "req0-prefill-attention",
        "req1-prefill-mlp",
    ]
    assert result["calibration"]["phase_count"] == 3


def test_write_thermal_headroom_mpc_calibration_writes_yaml_and_notes(tmp_path) -> None:
    summary = _summary(tmp_path / "summary.json")
    out = tmp_path / "calibration"

    write_thermal_headroom_mpc_calibration(summary_paths=[summary], out_dir=out)

    config = yaml.safe_load(
        (out / "thermal_headroom_mpc_calibrated.yaml").read_text(encoding="utf-8")
    )
    assert config["policy"] == "thermal-headroom-mpc"
    assert "req1-prefill-mlp" in config["thermal_headroom_mpc"][
        "action_temp_rise_by_phase_key_c"
    ]
    assert (out / "calibration.json").exists()
    assert "Phase Action Rises" in (out / "calibration.md").read_text(
        encoding="utf-8"
    )


def test_calibrate_thermal_headroom_mpc_allows_decode_soft_debt_guard(
    tmp_path,
) -> None:
    summary = _summary(tmp_path / "summary.json")

    result = calibrate_thermal_headroom_mpc(
        summary_paths=[summary],
        config=MpcCalibrationConfig(soft_debt_guard_classes=("decode", "prefill")),
    )

    section = result["config"]["thermal_headroom_mpc"]
    assert section["soft_debt_guard_classes"] == ["decode", "prefill"]
    assert result["calibration"]["soft_debt_guard_classes"] == ["decode", "prefill"]
    assert result["calibration"]["soft_debt_guard_debt_source"] == "recent"


def test_calibrate_thermal_headroom_mpc_can_keep_prefills_schedulable(
    tmp_path,
) -> None:
    summary = _summary(tmp_path / "summary.json")

    result = calibrate_thermal_headroom_mpc(
        summary_paths=[summary],
        config=MpcCalibrationConfig(unlock_prefill_mode="none"),
    )

    section = result["config"]["thermal_headroom_mpc"]
    assert section["unlock_prefill_phase_keys"] == []
    assert result["calibration"]["unlock_prefill_mode"] == "none"


def test_calibrate_thermal_headroom_mpc_rejects_unknown_unlock_mode(
    tmp_path,
) -> None:
    summary = _summary(tmp_path / "summary.json")

    try:
        calibrate_thermal_headroom_mpc(
            summary_paths=[summary],
            config=MpcCalibrationConfig(unlock_prefill_mode="sometimes"),
        )
    except ValueError as exc:
        assert "unlock_prefill_mode" in str(exc)
    else:
        raise AssertionError("expected unknown unlock mode to fail")


def test_calibrate_thermal_headroom_mpc_rejects_unknown_soft_debt_source(
    tmp_path,
) -> None:
    summary = _summary(tmp_path / "summary.json")

    try:
        calibrate_thermal_headroom_mpc(
            summary_paths=[summary],
            config=MpcCalibrationConfig(soft_debt_guard_debt_source="forever"),
        )
    except ValueError as exc:
        assert "soft_debt_guard_debt_source" in str(exc)
    else:
        raise AssertionError("expected unknown soft debt source to fail")


def test_calibrate_mpc_cli_writes_config(tmp_path) -> None:
    summary = _summary(tmp_path / "summary.json")
    out = tmp_path / "cli-calibration"
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "calibrate-mpc",
            "--summary",
            str(summary),
            "--out",
            str(out),
            "--safe-temp-limit-c",
            "58",
            "--peak-margin-c",
            "0.25",
            "--unlock-prefill-mode",
            "none",
        ],
    )

    assert result.exit_code == 0, result.output
    config = yaml.safe_load(
        (out / "thermal_headroom_mpc_calibrated.yaml").read_text(encoding="utf-8")
    )
    assert config["thermal_headroom_mpc"]["safe_temp_limit_c"] == 58.0
    assert config["thermal_headroom_mpc"]["action_temp_rise_by_phase_key_c"][
        "req0-prefill-attention"
    ] == 4.25
    assert config["thermal_headroom_mpc"]["soft_debt_guard_classes"] == ["prefill"]
    assert config["thermal_headroom_mpc"]["soft_debt_guard_debt_source"] == "recent"
    assert config["thermal_headroom_mpc"]["unlock_prefill_phase_keys"] == []
