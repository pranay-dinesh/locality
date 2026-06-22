from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True, slots=True)
class MpcCalibrationConfig:
    safe_temp_limit_c: float = 57.0
    debt_threshold_c: float = 54.0
    peak_margin_c: float = 0.5
    min_action_temp_rise_c: float = 0.1
    max_action_temp_rise_c: float | None = None
    default_action_temp_rise_c: float = 1.0
    default_job_cost_c: float = 0.15
    prefill_job_cost_c: float = 0.40
    decode_job_cost_c: float = 0.08
    debt_penalty_coeff: float = 0.050
    min_delay_ms: int = 150
    max_delay_ms: int = 400
    decode_value_c: float = 0.25
    unlock_prefill_value_c: float = 0.90
    nonfinal_prefill_value_c: float = 0.10
    debt_soft_cap_c_s: float = 5.0
    soft_debt_guard_classes: tuple[str, ...] = ("prefill",)
    soft_debt_guard_debt_source: str = "recent"
    unlock_prefill_mode: str = "all"


def calibrate_thermal_headroom_mpc(
    *,
    summary_paths: list[Path],
    config: MpcCalibrationConfig | None = None,
) -> dict[str, Any]:
    calibration = config or MpcCalibrationConfig()
    if not summary_paths:
        raise ValueError("at least one summary path is required")
    unlock_prefill_mode = calibration.unlock_prefill_mode.lower().strip()
    if unlock_prefill_mode not in {"all", "none"}:
        raise ValueError("unlock_prefill_mode must be 'all' or 'none'")
    soft_debt_guard_debt_source = calibration.soft_debt_guard_debt_source.lower().strip()
    if soft_debt_guard_debt_source not in {"total", "recent"}:
        raise ValueError("soft_debt_guard_debt_source must be 'total' or 'recent'")

    phase_rises: dict[str, float] = {}
    class_rises: dict[str, float] = {}
    decode_classes: set[str] = set()
    unlock_prefill_phase_keys: set[str] = set()
    observations: list[dict[str, Any]] = []

    for path in summary_paths:
        fingerprints = _load_phase_fingerprints(path)
        used_count = 0
        for fingerprint in fingerprints:
            phase_key = _string_value(fingerprint.get("phase_key"))
            workload_class = _string_value(fingerprint.get("workload_class"))
            raw_rise_c = _phase_peak_rise_c(fingerprint)
            if phase_key is None or workload_class is None or raw_rise_c is None:
                continue

            action_rise_c = _calibrated_action_rise_c(raw_rise_c, calibration)
            phase_rises[phase_key] = max(action_rise_c, phase_rises.get(phase_key, 0.0))
            class_rises[workload_class] = max(
                action_rise_c,
                class_rises.get(workload_class, 0.0),
            )
            if _is_decode(workload_class=workload_class, phase_key=phase_key):
                decode_classes.add(workload_class)
            if (
                unlock_prefill_mode == "all"
                and _is_prefill(workload_class=workload_class, phase_key=phase_key)
            ):
                unlock_prefill_phase_keys.add(phase_key)
            observations.append(
                {
                    "source": str(path),
                    "phase_key": phase_key,
                    "workload_class": workload_class,
                    "job_count": int(fingerprint.get("job_count") or 0),
                    "raw_peak_rise_c": raw_rise_c,
                    "calibrated_action_temp_rise_c": action_rise_c,
                    "avg_power_w": fingerprint.get("avg_power_w"),
                    "p95_latency_ms": fingerprint.get("p95_latency_ms"),
                }
            )
            used_count += 1
        if used_count == 0:
            raise ValueError(f"no usable phase fingerprints found in {path}")

    policy_config = {
        "policy": "thermal-headroom-mpc",
        "predictor": "slope",
        "thermal_headroom_mpc": {
            "safe_temp_limit_c": calibration.safe_temp_limit_c,
            "horizon_sec": 3,
            "history_sec": 8,
            "min_history_samples": 2,
            "min_history_sec": 1,
            "max_warming_slope_c_per_sec": 0.12,
            "uncertainty_margin_c": 0.2,
            "debt_threshold_c": calibration.debt_threshold_c,
            "debt_window_sec": 12,
            "response_guard_window_sec": 4,
            "default_action_temp_rise_c": calibration.default_action_temp_rise_c,
            "action_temp_rise_by_class_c": dict(sorted(class_rises.items())),
            "action_temp_rise_by_phase_key_c": dict(sorted(phase_rises.items())),
            "default_job_cost_c": calibration.default_job_cost_c,
            "job_costs": {
                "prefill": calibration.prefill_job_cost_c,
                "decode": calibration.decode_job_cost_c,
            },
            "debt_penalty_coeff": calibration.debt_penalty_coeff,
            "min_delay_ms": calibration.min_delay_ms,
            "max_delay_ms": calibration.max_delay_ms,
            "decode_value_c": calibration.decode_value_c,
            "unlock_prefill_value_c": calibration.unlock_prefill_value_c,
            "nonfinal_prefill_value_c": calibration.nonfinal_prefill_value_c,
            "debt_soft_cap_c_s": calibration.debt_soft_cap_c_s,
            "soft_debt_guard_classes": sorted(calibration.soft_debt_guard_classes),
            "soft_debt_guard_debt_source": soft_debt_guard_debt_source,
            "decode_classes": sorted(decode_classes or {"decode"}),
            "unlock_prefill_phase_keys": sorted(unlock_prefill_phase_keys),
        },
        "safety": {
            "max_telemetry_age_sec": 5,
            "min_power_limit_w": 100,
            "max_actions_per_minute": 12,
            "require_enable_actuation": True,
        },
        "actuation": {
            "enabled": False,
            "restore_on_exit": True,
            "allow_raise_above_initial": False,
        },
    }
    return {
        "config": policy_config,
        "calibration": {
            "source_count": len(summary_paths),
            "phase_count": len(phase_rises),
            "class_count": len(class_rises),
            "metric": "max_peak_temp_rise_c",
            "peak_margin_c": calibration.peak_margin_c,
            "min_action_temp_rise_c": calibration.min_action_temp_rise_c,
            "max_action_temp_rise_c": calibration.max_action_temp_rise_c,
            "soft_debt_guard_classes": sorted(calibration.soft_debt_guard_classes),
            "soft_debt_guard_debt_source": soft_debt_guard_debt_source,
            "unlock_prefill_mode": unlock_prefill_mode,
            "observations": sorted(
                observations,
                key=lambda row: (str(row["workload_class"]), str(row["phase_key"])),
            ),
        },
    }


def write_thermal_headroom_mpc_calibration(
    *,
    summary_paths: list[Path],
    out_dir: Path,
    config: MpcCalibrationConfig | None = None,
) -> dict[str, Any]:
    result = calibrate_thermal_headroom_mpc(
        summary_paths=summary_paths,
        config=config,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    policy_config = result["config"]
    (out_dir / "thermal_headroom_mpc_calibrated.yaml").write_text(
        yaml.safe_dump(policy_config, sort_keys=False),
        encoding="utf-8",
    )
    (out_dir / "calibration.json").write_text(
        json.dumps(result["calibration"], indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (out_dir / "calibration.md").write_text(
        _calibration_markdown(result),
        encoding="utf-8",
    )
    return result


def _load_phase_fingerprints(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    raw_fingerprints = data.get("phase_fingerprints")
    if isinstance(raw_fingerprints, dict):
        raw_fingerprints = raw_fingerprints.get("phase_fingerprints")
    if not isinstance(raw_fingerprints, list):
        raise ValueError(f"{path} does not contain a phase_fingerprints list")
    return [
        fingerprint
        for fingerprint in raw_fingerprints
        if isinstance(fingerprint, dict)
    ]


def _phase_peak_rise_c(fingerprint: dict[str, Any]) -> float | None:
    value = fingerprint.get("max_peak_temp_rise_c")
    if value is None:
        value = fingerprint.get("max_temp_rise_c")
    if value is None:
        value = fingerprint.get("avg_peak_temp_rise_c")
    if value is None:
        return None
    return float(value)


def _calibrated_action_rise_c(
    raw_rise_c: float,
    config: MpcCalibrationConfig,
) -> float:
    action_rise_c = max(config.min_action_temp_rise_c, raw_rise_c + config.peak_margin_c)
    if config.max_action_temp_rise_c is not None:
        action_rise_c = min(config.max_action_temp_rise_c, action_rise_c)
    return round(action_rise_c, 3)


def _string_value(value: Any) -> str | None:
    if isinstance(value, str) and value:
        return value
    return None


def _is_decode(*, workload_class: str, phase_key: str) -> bool:
    return workload_class == "decode" or "decode" in phase_key


def _is_prefill(*, workload_class: str, phase_key: str) -> bool:
    return workload_class == "prefill" or "prefill" in phase_key


def _calibration_markdown(result: dict[str, Any]) -> str:
    calibration = result["calibration"]
    config = result["config"]["thermal_headroom_mpc"]
    lines = [
        "# Thermal Headroom MPC Calibration",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Sources | {calibration['source_count']} |",
        f"| Calibrated phase keys | {calibration['phase_count']} |",
        f"| Calibrated classes | {calibration['class_count']} |",
        f"| Peak margin C | {calibration['peak_margin_c']:.3f} |",
        f"| Safe temp limit C | {config['safe_temp_limit_c']:.3f} |",
        f"| Debt threshold C | {config['debt_threshold_c']:.3f} |",
        f"| Soft debt guard classes | {', '.join(config['soft_debt_guard_classes']) or 'none'} |",
        f"| Soft debt guard debt source | {config['soft_debt_guard_debt_source']} |",
        f"| Unlock prefill mode | {calibration['unlock_prefill_mode']} |",
        "",
        "## Phase Action Rises",
        "",
        "| Phase key | Class | Raw peak rise C | Calibrated action rise C | Jobs |",
        "|---|---|---:|---:|---:|",
    ]
    for row in calibration["observations"]:
        lines.append(
            "| {phase_key} | {workload_class} | {raw_peak_rise_c:.3f} | "
            "{calibrated_action_temp_rise_c:.3f} | {job_count} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Use",
            "",
            "Use `thermal_headroom_mpc_calibrated.yaml` as the policy config for a matched "
            "external serving run. Treat this as a calibrated candidate, not evidence by itself.",
        ]
    )
    return "\n".join(lines) + "\n"
