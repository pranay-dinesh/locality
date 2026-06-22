from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class Prediction:
    predicted_temp_c: float
    uncertainty_c: float
    horizon_sec: float
    slope_c_per_sec: float
    method: str = "slope"


def _linear_regression_slope(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    x_avg = sum(xs) / len(xs)
    y_avg = sum(ys) / len(ys)
    denominator = sum((x - x_avg) ** 2 for x in xs)
    if denominator == 0:
        return 0.0
    numerator = sum((x - x_avg) * (y - y_avg) for x, y in zip(xs, ys, strict=True))
    return numerator / denominator


def predict_temperature_from_samples(
    samples: list[dict[str, Any]],
    *,
    horizon_sec: float = 30.0,
    history_sec: float = 60.0,
    uncertainty_margin_c: float = 2.0,
    min_history_samples: int = 2,
    min_history_sec: float = 0.0,
    max_warming_slope_c_per_sec: float | None = None,
    temp_field: str = "temperature_gpu_c",
) -> Prediction | None:
    usable = [sample for sample in samples if sample.get(temp_field) is not None]
    if not usable:
        return None

    latest_ts_ns = int(usable[-1]["ts_ns"])
    history_start_ns = latest_ts_ns - int(history_sec * 1_000_000_000)
    history = [sample for sample in usable if int(sample["ts_ns"]) >= history_start_ns]
    if not history:
        history = [usable[-1]]

    start_ts_ns = int(history[0]["ts_ns"])
    xs = [(int(sample["ts_ns"]) - start_ts_ns) / 1_000_000_000 for sample in history]
    ys = [float(sample[temp_field]) for sample in history]
    observed_history_sec = xs[-1] - xs[0] if len(xs) >= 2 else 0.0
    if len(history) < min_history_samples or observed_history_sec < min_history_sec:
        slope_c_per_sec = 0.0
    else:
        slope_c_per_sec = _linear_regression_slope(xs, ys)
    if max_warming_slope_c_per_sec is not None:
        slope_c_per_sec = min(slope_c_per_sec, max_warming_slope_c_per_sec)
    current_temp_c = ys[-1]
    predicted_temp_c = current_temp_c + slope_c_per_sec * horizon_sec

    return Prediction(
        predicted_temp_c=predicted_temp_c,
        uncertainty_c=uncertainty_margin_c,
        horizon_sec=horizon_sec,
        slope_c_per_sec=slope_c_per_sec,
    )
