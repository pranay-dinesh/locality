from __future__ import annotations

from statistics import mean
from typing import Any

NANOSECONDS_PER_SEC = 1_000_000_000


def non_null_values(samples: list[dict[str, Any]], field: str) -> list[float]:
    values: list[float] = []
    for sample in samples:
        value = sample.get(field)
        if value is not None:
            values.append(float(value))
    return values


def numeric_summary(samples: list[dict[str, Any]], field: str) -> dict[str, float | None]:
    values = non_null_values(samples, field)
    if not values:
        return {"min": None, "max": None, "avg": None}
    return {"min": min(values), "max": max(values), "avg": mean(values)}


def _sample_points(
    samples: list[dict[str, Any]],
    *,
    threshold_c: float,
    temp_field: str,
) -> list[tuple[int, float]]:
    points: list[tuple[int, float]] = []
    for sample in samples:
        temp = sample.get(temp_field)
        excess_c = max(0.0, float(temp) - threshold_c) if temp is not None else 0.0
        points.append((int(sample["ts_ns"]), excess_c))
    return sorted(points, key=lambda point: point[0])


def _temperature_points(
    samples: list[dict[str, Any]],
    *,
    temp_field: str,
) -> list[tuple[int, float]]:
    points: list[tuple[int, float]] = []
    for sample in samples:
        temp = sample.get(temp_field)
        if temp is not None:
            points.append((int(sample["ts_ns"]), float(temp)))
    return sorted(points, key=lambda point: point[0])


def _interpolated_excess(points: list[tuple[int, float]], ts_ns: int) -> float:
    if not points:
        return 0.0
    if ts_ns <= points[0][0]:
        return points[0][1]
    if ts_ns >= points[-1][0]:
        return points[-1][1]

    previous_ts, previous_excess = points[0]
    for next_ts, next_excess in points[1:]:
        if next_ts == ts_ns:
            return next_excess
        if next_ts > ts_ns:
            span = next_ts - previous_ts
            if span <= 0:
                return next_excess
            fraction = (ts_ns - previous_ts) / span
            return previous_excess + (next_excess - previous_excess) * fraction
        previous_ts, previous_excess = next_ts, next_excess
    return points[-1][1]


def _interpolated_temperature(points: list[tuple[int, float]], ts_ns: int) -> float | None:
    if not points:
        return None
    if ts_ns <= points[0][0]:
        return points[0][1]
    if ts_ns >= points[-1][0]:
        return points[-1][1]

    previous_ts, previous_temp = points[0]
    for next_ts, next_temp in points[1:]:
        if next_ts == ts_ns:
            return next_temp
        if next_ts > ts_ns:
            span = next_ts - previous_ts
            if span <= 0:
                return next_temp
            fraction = (ts_ns - previous_ts) / span
            return previous_temp + (next_temp - previous_temp) * fraction
        previous_ts, previous_temp = next_ts, next_temp
    return points[-1][1]


def _integrate_excess_points(points: list[tuple[int, float]]) -> float:
    cumulative_c_s = 0.0
    previous_ts_ns: int | None = None
    previous_excess_c = 0.0

    for ts_ns, excess_c in points:
        if previous_ts_ns is not None:
            dt_sec = max(0.0, (ts_ns - previous_ts_ns) / NANOSECONDS_PER_SEC)
            cumulative_c_s += ((previous_excess_c + excess_c) / 2.0) * dt_sec

        previous_ts_ns = ts_ns
        previous_excess_c = excess_c

    return cumulative_c_s


def thermal_debt_series(
    samples: list[dict[str, Any]],
    *,
    threshold_c: float,
    temp_field: str = "temperature_gpu_c",
) -> list[tuple[float, float]]:
    """Return cumulative thermal debt in C*s.

    Thermal debt is accumulated recent heat burden above a threshold. Phase 1
    computes it from recorded telemetry only; later phases can use it in control
    policies.
    """

    series: list[tuple[float, float]] = []
    cumulative_c_s = 0.0
    points = _sample_points(samples, threshold_c=threshold_c, temp_field=temp_field)

    previous_ts_ns: int | None = None
    previous_excess_c = 0.0
    for ts_ns, excess_c in points:
        if previous_ts_ns is not None:
            dt_sec = max(0.0, (ts_ns - previous_ts_ns) / NANOSECONDS_PER_SEC)
            cumulative_c_s += ((previous_excess_c + excess_c) / 2.0) * dt_sec

        series.append((ts_ns / NANOSECONDS_PER_SEC, cumulative_c_s))
        previous_ts_ns = ts_ns
        previous_excess_c = excess_c

    return series


def thermal_debt_c_s(
    samples: list[dict[str, Any]],
    *,
    threshold_c: float,
    window_sec: float | None = None,
    end_ts_ns: int | None = None,
    temp_field: str = "temperature_gpu_c",
) -> float:
    if window_sec is not None:
        return recent_thermal_debt_c_s(
            samples,
            threshold_c=threshold_c,
            window_sec=window_sec,
            end_ts_ns=end_ts_ns,
            temp_field=temp_field,
        )
    series = thermal_debt_series(samples, threshold_c=threshold_c)
    if not series:
        return 0.0
    return series[-1][1]


def recent_thermal_debt_c_s(
    samples: list[dict[str, Any]],
    *,
    threshold_c: float,
    window_sec: float,
    end_ts_ns: int | None = None,
    temp_field: str = "temperature_gpu_c",
) -> float:
    if window_sec < 0:
        raise ValueError("window_sec must be non-negative")

    points = _sample_points(samples, threshold_c=threshold_c, temp_field=temp_field)
    if not points or window_sec == 0:
        return 0.0

    resolved_end_ts_ns = end_ts_ns if end_ts_ns is not None else points[-1][0]
    start_ts_ns = resolved_end_ts_ns - int(window_sec * NANOSECONDS_PER_SEC)
    if start_ts_ns >= resolved_end_ts_ns:
        return 0.0

    window_points = [
        (ts_ns, excess_c)
        for ts_ns, excess_c in points
        if start_ts_ns < ts_ns < resolved_end_ts_ns
    ]
    window_points.extend(
        [
            (start_ts_ns, _interpolated_excess(points, start_ts_ns)),
            (resolved_end_ts_ns, _interpolated_excess(points, resolved_end_ts_ns)),
        ]
    )
    deduped = {
        ts_ns: excess_c
        for ts_ns, excess_c in sorted(window_points, key=lambda point: point[0])
    }
    return _integrate_excess_points(list(deduped.items()))


def recent_temperature_change_c(
    samples: list[dict[str, Any]],
    *,
    window_sec: float,
    end_ts_ns: int | None = None,
    temp_field: str = "temperature_gpu_c",
) -> float | None:
    """Return measured temperature change over a recent window.

    Positive values mean the GPU is still warming; negative values mean it is recovering. Boundary
    temperatures are linearly interpolated and clamped to the first/last available sample, matching
    the recent-debt window behavior.
    """

    if window_sec < 0:
        raise ValueError("window_sec must be non-negative")

    points = _temperature_points(samples, temp_field=temp_field)
    if not points:
        return None
    if window_sec == 0:
        return 0.0

    resolved_end_ts_ns = end_ts_ns if end_ts_ns is not None else points[-1][0]
    start_ts_ns = resolved_end_ts_ns - int(window_sec * NANOSECONDS_PER_SEC)
    if start_ts_ns >= resolved_end_ts_ns:
        return 0.0

    start_temp = _interpolated_temperature(points, start_ts_ns)
    end_temp = _interpolated_temperature(points, resolved_end_ts_ns)
    if start_temp is None or end_temp is None:
        return None
    return end_temp - start_temp
