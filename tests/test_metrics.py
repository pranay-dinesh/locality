from __future__ import annotations

import pytest

from locality.analysis.metrics import (
    recent_temperature_change_c,
    recent_thermal_debt_c_s,
    thermal_debt_c_s,
)


def test_thermal_debt_uses_trapezoids_above_threshold() -> None:
    samples = [
        {"ts_ns": 0, "temperature_gpu_c": 70.0},
        {"ts_ns": 1_000_000_000, "temperature_gpu_c": 80.0},
        {"ts_ns": 2_000_000_000, "temperature_gpu_c": 85.0},
    ]

    debt = thermal_debt_c_s(samples, threshold_c=75.0)

    assert debt == 10.0


def test_recent_thermal_debt_uses_window_boundary_interpolation() -> None:
    samples = [
        {"ts_ns": 0, "temperature_gpu_c": 75.0},
        {"ts_ns": 1_000_000_000, "temperature_gpu_c": 85.0},
        {"ts_ns": 2_000_000_000, "temperature_gpu_c": 85.0},
    ]

    debt = recent_thermal_debt_c_s(
        samples,
        threshold_c=75.0,
        window_sec=0.5,
    )

    assert debt == 5.0


def test_recent_thermal_debt_can_end_after_last_sample() -> None:
    samples = [
        {"ts_ns": 0, "temperature_gpu_c": 80.0},
        {"ts_ns": 1_000_000_000, "temperature_gpu_c": 80.0},
    ]

    debt = thermal_debt_c_s(
        samples,
        threshold_c=75.0,
        window_sec=1.0,
        end_ts_ns=2_000_000_000,
    )

    assert debt == 5.0


def test_recent_thermal_debt_rejects_negative_window() -> None:
    with pytest.raises(ValueError, match="window_sec"):
        recent_thermal_debt_c_s([], threshold_c=75.0, window_sec=-1.0)


def test_recent_temperature_change_uses_window_boundary_interpolation() -> None:
    samples = [
        {"ts_ns": 0, "temperature_gpu_c": 50.0},
        {"ts_ns": 1_000_000_000, "temperature_gpu_c": 54.0},
        {"ts_ns": 2_000_000_000, "temperature_gpu_c": 56.0},
    ]

    change_c = recent_temperature_change_c(samples, window_sec=0.5)

    assert change_c == 1.0


def test_recent_temperature_change_can_be_negative_during_recovery() -> None:
    samples = [
        {"ts_ns": 0, "temperature_gpu_c": 60.0},
        {"ts_ns": 1_000_000_000, "temperature_gpu_c": 58.0},
    ]

    change_c = recent_temperature_change_c(samples, window_sec=1.0)

    assert change_c == -2.0


def test_recent_temperature_change_rejects_negative_window() -> None:
    with pytest.raises(ValueError, match="window_sec"):
        recent_temperature_change_c([], window_sec=-1.0)
