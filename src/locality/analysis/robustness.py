from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any, cast


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _dict_rows(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    rows: list[dict[str, Any]] = []
    for item in value:
        if isinstance(item, dict):
            rows.append(cast(dict[str, Any], item))
    return rows


def _resolve_comparison_path(path: Path) -> Path:
    if path.is_dir():
        return path / "comparison.json"
    return path


def _read_comparison(path: Path) -> tuple[Path, dict[str, Any]]:
    comparison_path = _resolve_comparison_path(path)
    data = json.loads(comparison_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Comparison JSON must be an object: {comparison_path}")
    return comparison_path, cast(dict[str, Any], data)


def _row_with_label(rows: list[dict[str, Any]], label: str) -> dict[str, Any] | None:
    for row in rows:
        if row.get("label") == label:
            return row
    return None


def _threshold_row(
    rows: list[dict[str, Any]],
    *,
    label: str,
    threshold_c: float,
) -> dict[str, Any] | None:
    for row in rows:
        if row.get("label") != label:
            continue
        row_threshold = _as_float(row.get("max_start_temp_delta_c"))
        if row_threshold is not None and abs(row_threshold - threshold_c) < 1e-9:
            return row
    return None


def _candidate_labels(data: dict[str, Any], reference_label: str) -> list[str]:
    labels: list[str] = []
    for section in ("paired_summary", "aggregate"):
        for row in _dict_rows(data.get(section)):
            label = row.get("label")
            if not isinstance(label, str) or label == reference_label:
                continue
            if label not in labels:
                labels.append(label)
    return labels


def _source_name(input_path: Path, comparison_path: Path) -> str:
    if input_path.is_dir():
        return input_path.name
    return comparison_path.parent.name or comparison_path.stem


def _delta(candidate: Any, reference: Any) -> float | None:
    candidate_value = _as_float(candidate)
    reference_value = _as_float(reference)
    if candidate_value is None or reference_value is None:
        return None
    return candidate_value - reference_value


def _pct_delta(candidate: Any, reference: Any) -> float | None:
    candidate_value = _as_float(candidate)
    reference_value = _as_float(reference)
    if candidate_value is None or reference_value is None or reference_value == 0:
        return None
    return ((candidate_value - reference_value) / reference_value) * 100.0


def _source_rows(
    *,
    input_path: Path,
    comparison_path: Path,
    data: dict[str, Any],
    matched_threshold_c: float,
    post_warmup_threshold_c: float,
) -> list[dict[str, Any]]:
    reference_label = str(data.get("reference_label") or "")
    if not reference_label:
        return []
    aggregate_rows = _dict_rows(data.get("aggregate"))
    reference_aggregate = _row_with_label(aggregate_rows, reference_label)
    paired_summary_rows = _dict_rows(data.get("paired_summary"))
    first_matched_rows = _dict_rows(data.get("paired_start_matched_summary"))
    post_warmup_rows = _dict_rows(data.get("paired_post_warmup_start_matched_summary"))
    admission_rows = _dict_rows(data.get("paired_admission_start_matched_summary"))
    post_warmup_admission_rows = _dict_rows(
        data.get("paired_post_warmup_admission_start_matched_summary")
    )

    rows: list[dict[str, Any]] = []
    for label in _candidate_labels(data, reference_label):
        paired = _row_with_label(paired_summary_rows, label) or {}
        paired_n = _as_int(paired.get("n")) or 0
        if paired_n <= 0:
            continue
        aggregate = _row_with_label(aggregate_rows, label) or {}
        first_matched = (
            _threshold_row(first_matched_rows, label=label, threshold_c=matched_threshold_c)
            or {}
        )
        post_warmup_matched = (
            _threshold_row(
                post_warmup_rows,
                label=label,
                threshold_c=post_warmup_threshold_c,
            )
            or {}
        )
        admission_matched = (
            _threshold_row(
                admission_rows,
                label=label,
                threshold_c=matched_threshold_c,
            )
            or {}
        )
        post_warmup_admission_matched = (
            _threshold_row(
                post_warmup_admission_rows,
                label=label,
                threshold_c=post_warmup_threshold_c,
            )
            or {}
        )

        max_temp_delta_c = None
        llm_request_p95_latency_delta_pct = None
        llm_request_p99_latency_delta_pct = None
        llm_requests_per_sec_delta_pct = _as_float(
            aggregate.get("llm_requests_per_sec_delta_vs_reference_pct")
        )
        joules_per_llm_request_delta_pct = _as_float(
            aggregate.get("joules_per_llm_request_delta_vs_reference_pct")
        )
        if reference_aggregate is not None:
            max_temp_delta_c = _delta(
                aggregate.get("max_temp_c_mean"),
                reference_aggregate.get("max_temp_c_mean"),
            )
            llm_request_p95_latency_delta_pct = _pct_delta(
                aggregate.get("llm_request_p95_latency_ms_mean"),
                reference_aggregate.get("llm_request_p95_latency_ms_mean"),
            )
            llm_request_p99_latency_delta_pct = _pct_delta(
                aggregate.get("llm_request_p99_latency_ms_mean"),
                reference_aggregate.get("llm_request_p99_latency_ms_mean"),
            )
            if llm_requests_per_sec_delta_pct is None:
                llm_requests_per_sec_delta_pct = _pct_delta(
                    aggregate.get("llm_requests_per_sec_mean"),
                    reference_aggregate.get("llm_requests_per_sec_mean"),
                )
            if joules_per_llm_request_delta_pct is None:
                joules_per_llm_request_delta_pct = _pct_delta(
                    aggregate.get("joules_per_llm_request_estimate_mean"),
                    reference_aggregate.get("joules_per_llm_request_estimate_mean"),
                )

        rows.append(
            {
                "report": _source_name(input_path, comparison_path),
                "comparison_path": str(comparison_path),
                "reference_label": reference_label,
                "label": label,
                "aggregate_n": _as_int(aggregate.get("n")) or paired_n,
                "paired_n": paired_n,
                "paired_jobs_per_sec_delta_pct_mean": _as_float(
                    paired.get("jobs_per_sec_delta_pct_mean")
                ),
                "paired_jobs_per_sec_delta_pct_stdev": _as_float(
                    paired.get("jobs_per_sec_delta_pct_stdev")
                ),
                "paired_win_count": _as_int(paired.get("win_count")) or 0,
                "paired_win_rate": _as_float(paired.get("win_rate")),
                "paired_one_sided_sign_p": _as_float(paired.get("one_sided_sign_p")),
                "aggregate_jobs_per_sec_delta_pct": _as_float(
                    aggregate.get("jobs_per_sec_delta_vs_reference_pct")
                ),
                "thermal_debt_delta_c_s": _as_float(
                    aggregate.get("thermal_debt_delta_vs_reference_c_s")
                ),
                "thermal_debt_c_s": _as_float(aggregate.get("thermal_debt_c_s_mean")),
                "joules_per_job_delta_pct": _as_float(
                    aggregate.get("joules_per_job_delta_vs_reference_pct")
                ),
                "joules_per_llm_request_delta_pct": joules_per_llm_request_delta_pct,
                "joules_per_llm_request": _as_float(
                    aggregate.get("joules_per_llm_request_estimate_mean")
                ),
                "max_temp_delta_c": max_temp_delta_c,
                "max_temp_c": _as_float(aggregate.get("max_temp_c_mean")),
                "llm_requests_per_sec": _as_float(
                    aggregate.get("llm_requests_per_sec_mean")
                ),
                "llm_requests_per_sec_delta_pct": llm_requests_per_sec_delta_pct,
                "llm_request_p95_latency_ms": _as_float(
                    aggregate.get("llm_request_p95_latency_ms_mean")
                ),
                "llm_request_p95_latency_delta_pct": llm_request_p95_latency_delta_pct,
                "llm_request_p99_latency_ms": _as_float(
                    aggregate.get("llm_request_p99_latency_ms_mean")
                ),
                "llm_request_p99_latency_delta_pct": llm_request_p99_latency_delta_pct,
                "first_start_matched_n": _as_int(first_matched.get("n")) or 0,
                "first_start_matched_jobs_pct_mean": _as_float(
                    first_matched.get("jobs_per_sec_delta_pct_mean")
                ),
                "first_start_matched_debt_c_s_mean": _as_float(
                    first_matched.get("thermal_debt_delta_c_s_mean")
                ),
                "first_start_matched_joules_pct_mean": _as_float(
                    first_matched.get("joules_per_job_delta_pct_mean")
                ),
                "post_warmup_matched_n": _as_int(post_warmup_matched.get("n")) or 0,
                "post_warmup_matched_jobs_pct_mean": _as_float(
                    post_warmup_matched.get("jobs_per_sec_delta_pct_mean")
                ),
                "post_warmup_matched_debt_c_s_mean": _as_float(
                    post_warmup_matched.get("thermal_debt_delta_c_s_mean")
                ),
                "post_warmup_matched_joules_pct_mean": _as_float(
                    post_warmup_matched.get("joules_per_job_delta_pct_mean")
                ),
                "admission_matched_n": _as_int(admission_matched.get("n")) or 0,
                "admission_matched_jobs_pct_mean": _as_float(
                    admission_matched.get("jobs_per_sec_delta_pct_mean")
                ),
                "admission_matched_debt_c_s_mean": _as_float(
                    admission_matched.get("thermal_debt_delta_c_s_mean")
                ),
                "admission_matched_joules_pct_mean": _as_float(
                    admission_matched.get("joules_per_job_delta_pct_mean")
                ),
                "post_warmup_admission_matched_n": _as_int(
                    post_warmup_admission_matched.get("n")
                )
                or 0,
                "post_warmup_admission_matched_jobs_pct_mean": _as_float(
                    post_warmup_admission_matched.get("jobs_per_sec_delta_pct_mean")
                ),
                "post_warmup_admission_matched_debt_c_s_mean": _as_float(
                    post_warmup_admission_matched.get("thermal_debt_delta_c_s_mean")
                ),
                "post_warmup_admission_matched_joules_pct_mean": _as_float(
                    post_warmup_admission_matched.get("joules_per_job_delta_pct_mean")
                ),
            }
        )
    return rows


def _weighted_mean(rows: list[dict[str, Any]], value_field: str, weight_field: str) -> float | None:
    weighted_sum = 0.0
    weight_sum = 0
    for row in rows:
        value = _as_float(row.get(value_field))
        weight = _as_int(row.get(weight_field)) or 0
        if value is None or weight <= 0:
            continue
        weighted_sum += value * weight
        weight_sum += weight
    if weight_sum == 0:
        return None
    return weighted_sum / weight_sum


def _mean_field(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [_as_float(row.get(field)) for row in rows]
    resolved_values = [value for value in values if value is not None]
    if not resolved_values:
        return None
    return mean(resolved_values)


def _rate(count: int, total: int) -> float | None:
    if total <= 0:
        return None
    return count / total


def _field_values(rows: list[dict[str, Any]], field: str) -> list[float]:
    values = [_as_float(row.get(field)) for row in rows]
    return [value for value in values if value is not None]


def _ci95_low(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    return float(mean(values) - 1.96 * (stdev(values) / (len(values) ** 0.5)))


def _ci95_high(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    return float(mean(values) + 1.96 * (stdev(values) / (len(values) ** 0.5)))


def _count_where(
    rows: list[dict[str, Any]],
    field: str,
    *,
    greater_than_zero: bool = False,
    less_equal_zero: bool = False,
    less_equal: float | None = None,
) -> int:
    count = 0
    for row in rows:
        value = _as_float(row.get(field))
        if value is None:
            continue
        if greater_than_zero and value > 0:
            count += 1
        elif less_equal_zero and value <= 0:
            count += 1
        elif less_equal is not None and value <= less_equal:
            count += 1
    return count


def _is_pareto_clean(row: dict[str, Any]) -> bool:
    paired_delta = _as_float(row.get("paired_jobs_per_sec_delta_pct_mean"))
    debt_delta = _as_float(row.get("thermal_debt_delta_c_s"))
    joules_delta = _as_float(row.get("joules_per_job_delta_pct"))
    max_temp_delta = _as_float(row.get("max_temp_delta_c"))
    return (
        paired_delta is not None
        and paired_delta > 0
        and debt_delta is not None
        and debt_delta <= 0
        and joules_delta is not None
        and joules_delta <= 0
        and max_temp_delta is not None
        and max_temp_delta <= 0
    )


def _summary_rows(source_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in source_rows:
        grouped[str(row["label"])].append(row)

    rows: list[dict[str, Any]] = []
    for label, group in grouped.items():
        paired_n = sum(_as_int(row.get("paired_n")) or 0 for row in group)
        paired_win_count = sum(_as_int(row.get("paired_win_count")) or 0 for row in group)
        paired_values = [
            value
            for value in (
                _as_float(row.get("paired_jobs_per_sec_delta_pct_mean"))
                for row in group
            )
            if value is not None
        ]
        llm_request_values = _field_values(group, "llm_requests_per_sec_delta_pct")
        llm_p95_values = _field_values(group, "llm_request_p95_latency_delta_pct")
        llm_p99_values = _field_values(group, "llm_request_p99_latency_delta_pct")
        request_energy_values = _field_values(
            group,
            "joules_per_llm_request_delta_pct",
        )
        debt_values = _field_values(group, "thermal_debt_delta_c_s")
        max_temp_values = _field_values(group, "max_temp_delta_c")
        llm_throughput_positive_report_count = _count_where(
            group,
            "llm_requests_per_sec_delta_pct",
            greater_than_zero=True,
        )
        llm_p95_improved_report_count = _count_where(
            group,
            "llm_request_p95_latency_delta_pct",
            less_equal_zero=True,
        )
        llm_p99_improved_report_count = _count_where(
            group,
            "llm_request_p99_latency_delta_pct",
            less_equal_zero=True,
        )
        llm_request_energy_clean_report_count = _count_where(
            group,
            "joules_per_llm_request_delta_pct",
            less_equal_zero=True,
        )
        debt_clean_report_count = _count_where(
            group,
            "thermal_debt_delta_c_s",
            less_equal_zero=True,
        )
        max_temp_clean_report_count = _count_where(
            group,
            "max_temp_delta_c",
            less_equal_zero=True,
        )
        rows.append(
            {
                "label": label,
                "report_count": len(group),
                "aggregate_n": sum(_as_int(row.get("aggregate_n")) or 0 for row in group),
                "paired_n": paired_n,
                "paired_jobs_per_sec_delta_pct_weighted_mean": _weighted_mean(
                    group,
                    "paired_jobs_per_sec_delta_pct_mean",
                    "paired_n",
                ),
                "paired_jobs_per_sec_delta_pct_mean": _mean_field(
                    group,
                    "paired_jobs_per_sec_delta_pct_mean",
                ),
                "worst_paired_jobs_per_sec_delta_pct": (
                    min(paired_values) if paired_values else None
                ),
                "llm_requests_per_sec_delta_pct_weighted_mean": _weighted_mean(
                    group,
                    "llm_requests_per_sec_delta_pct",
                    "aggregate_n",
                ),
                "llm_requests_per_sec_delta_pct_mean": _mean_field(
                    group,
                    "llm_requests_per_sec_delta_pct",
                ),
                "llm_requests_per_sec_report_count": len(llm_request_values),
                "llm_requests_per_sec_delta_pct_ci95_low": _ci95_low(
                    llm_request_values,
                ),
                "llm_requests_per_sec_delta_pct_ci95_high": _ci95_high(
                    llm_request_values,
                ),
                "worst_llm_requests_per_sec_delta_pct": (
                    min(llm_request_values) if llm_request_values else None
                ),
                "llm_throughput_positive_report_count": (
                    llm_throughput_positive_report_count
                ),
                "llm_throughput_positive_report_rate": _rate(
                    llm_throughput_positive_report_count,
                    len(llm_request_values),
                ),
                "llm_request_p95_latency_delta_pct_weighted_mean": _weighted_mean(
                    group,
                    "llm_request_p95_latency_delta_pct",
                    "aggregate_n",
                ),
                "llm_request_p95_latency_delta_pct_ci95_low": _ci95_low(
                    llm_p95_values,
                ),
                "llm_request_p95_latency_delta_pct_ci95_high": _ci95_high(
                    llm_p95_values,
                ),
                "llm_request_p99_latency_delta_pct_weighted_mean": _weighted_mean(
                    group,
                    "llm_request_p99_latency_delta_pct",
                    "aggregate_n",
                ),
                "llm_request_p99_latency_delta_pct_ci95_low": _ci95_low(
                    llm_p99_values,
                ),
                "llm_request_p99_latency_delta_pct_ci95_high": _ci95_high(
                    llm_p99_values,
                ),
                "llm_p95_improved_report_count": llm_p95_improved_report_count,
                "llm_p95_improved_report_rate": _rate(
                    llm_p95_improved_report_count,
                    len(llm_p95_values),
                ),
                "llm_p99_improved_report_count": llm_p99_improved_report_count,
                "llm_p99_improved_report_rate": _rate(
                    llm_p99_improved_report_count,
                    len(llm_p99_values),
                ),
                "joules_per_llm_request_delta_pct_weighted_mean": _weighted_mean(
                    group,
                    "joules_per_llm_request_delta_pct",
                    "aggregate_n",
                ),
                "joules_per_llm_request_delta_pct_ci95_low": _ci95_low(
                    request_energy_values,
                ),
                "joules_per_llm_request_delta_pct_ci95_high": _ci95_high(
                    request_energy_values,
                ),
                "llm_request_energy_clean_report_count": (
                    llm_request_energy_clean_report_count
                ),
                "llm_request_energy_clean_report_rate": _rate(
                    llm_request_energy_clean_report_count,
                    len(request_energy_values),
                ),
                "thermal_debt_delta_c_s_weighted_mean": _weighted_mean(
                    group,
                    "thermal_debt_delta_c_s",
                    "aggregate_n",
                ),
                "thermal_debt_delta_c_s_ci95_low": _ci95_low(debt_values),
                "thermal_debt_delta_c_s_ci95_high": _ci95_high(debt_values),
                "joules_per_job_delta_pct_weighted_mean": _weighted_mean(
                    group,
                    "joules_per_job_delta_pct",
                    "aggregate_n",
                ),
                "max_temp_delta_c_mean": _mean_field(group, "max_temp_delta_c"),
                "max_temp_delta_c_ci95_low": _ci95_low(max_temp_values),
                "max_temp_delta_c_ci95_high": _ci95_high(max_temp_values),
                "paired_win_count": paired_win_count,
                "paired_win_rate": paired_win_count / paired_n if paired_n else None,
                "throughput_positive_report_count": _count_where(
                    group,
                    "paired_jobs_per_sec_delta_pct_mean",
                    greater_than_zero=True,
                ),
                "significant_report_count": _count_where(
                    group,
                    "paired_one_sided_sign_p",
                    less_equal=0.05,
                ),
                "debt_clean_report_count": debt_clean_report_count,
                "debt_clean_report_rate": _rate(
                    debt_clean_report_count,
                    len(debt_values),
                ),
                "energy_clean_report_count": _count_where(
                    group,
                    "joules_per_job_delta_pct",
                    less_equal_zero=True,
                ),
                "max_temp_clean_report_count": max_temp_clean_report_count,
                "max_temp_clean_report_rate": _rate(
                    max_temp_clean_report_count,
                    len(max_temp_values),
                ),
                "pareto_clean_report_count": sum(1 for row in group if _is_pareto_clean(row)),
                "first_start_matched_n": sum(
                    _as_int(row.get("first_start_matched_n")) or 0 for row in group
                ),
                "first_start_matched_jobs_pct_weighted_mean": _weighted_mean(
                    group,
                    "first_start_matched_jobs_pct_mean",
                    "first_start_matched_n",
                ),
                "post_warmup_matched_n": sum(
                    _as_int(row.get("post_warmup_matched_n")) or 0 for row in group
                ),
                "post_warmup_matched_jobs_pct_weighted_mean": _weighted_mean(
                    group,
                    "post_warmup_matched_jobs_pct_mean",
                    "post_warmup_matched_n",
                ),
                "admission_matched_n": sum(
                    _as_int(row.get("admission_matched_n")) or 0 for row in group
                ),
                "admission_matched_jobs_pct_weighted_mean": _weighted_mean(
                    group,
                    "admission_matched_jobs_pct_mean",
                    "admission_matched_n",
                ),
                "post_warmup_admission_matched_n": sum(
                    _as_int(row.get("post_warmup_admission_matched_n")) or 0
                    for row in group
                ),
                "post_warmup_admission_matched_jobs_pct_weighted_mean": _weighted_mean(
                    group,
                    "post_warmup_admission_matched_jobs_pct_mean",
                    "post_warmup_admission_matched_n",
                ),
            }
        )

    rows.sort(
        key=lambda row: (
            row["pareto_clean_report_count"],
            row["throughput_positive_report_count"],
            row["paired_jobs_per_sec_delta_pct_weighted_mean"] or -999.0,
            row["worst_paired_jobs_per_sec_delta_pct"] or -999.0,
        ),
        reverse=True,
    )
    return rows


def _fmt(value: Any, decimals: int = 3) -> str:
    resolved = _as_float(value)
    if resolved is None:
        return "n/a"
    return f"{resolved:.{decimals}f}"


def _fmt_ci(low: Any, high: Any, decimals: int = 3) -> str:
    resolved_low = _as_float(low)
    resolved_high = _as_float(high)
    if resolved_low is None or resolved_high is None:
        return "n/a"
    return f"[{resolved_low:.{decimals}f}, {resolved_high:.{decimals}f}]"


def _write_markdown(
    *,
    out_dir: Path,
    comparison_count: int,
    matched_threshold_c: float,
    post_warmup_threshold_c: float,
    rows: list[dict[str, Any]],
) -> None:
    lines = [
        "# Comparison Robustness Summary",
        "",
        f"Comparison reports: {comparison_count}",
        f"First-start matched threshold C: {_fmt(matched_threshold_c, 1)}",
        f"Post-warmup matched threshold C: {_fmt(post_warmup_threshold_c, 1)}",
        "Admission-start matching uses controller decision temperature before any "
        "admission delay; first-start matching uses actual job launch temperature.",
        "",
        "| Policy | Reports | Paired N | Mean jobs vs ref % | Worst jobs % | Wins | "
        "Significant reports | Pareto-clean reports | Debt-clean | J/job-clean | "
        "Max-temp-clean | First-start matched % (N) | Post-warmup matched % (N) | "
        "Admission matched % (N) | Post-warm admission matched % (N) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        wins = f"{row['paired_win_count']}/{row['paired_n']}"
        first_matched = (
            f"{_fmt(row['first_start_matched_jobs_pct_weighted_mean'])} "
            f"({row['first_start_matched_n']})"
        )
        post_warmup_matched = (
            f"{_fmt(row['post_warmup_matched_jobs_pct_weighted_mean'])} "
            f"({row['post_warmup_matched_n']})"
        )
        admission_matched = (
            f"{_fmt(row['admission_matched_jobs_pct_weighted_mean'])} "
            f"({row['admission_matched_n']})"
        )
        post_warmup_admission_matched = (
            f"{_fmt(row['post_warmup_admission_matched_jobs_pct_weighted_mean'])} "
            f"({row['post_warmup_admission_matched_n']})"
        )
        lines.append(
            "| {label} | {report_count} | {paired_n} | "
            "{mean_jobs} | {worst_jobs} | {wins} | {significant_report_count} | "
            "{pareto_clean_report_count} | {debt_clean_report_count} | "
            "{energy_clean_report_count} | {max_temp_clean_report_count} | "
            "{first_matched} | {post_warmup_matched} | {admission_matched} | "
            "{post_warmup_admission_matched} |".format(
                **row,
                mean_jobs=_fmt(row["paired_jobs_per_sec_delta_pct_weighted_mean"]),
                worst_jobs=_fmt(row["worst_paired_jobs_per_sec_delta_pct"]),
                wins=wins,
                first_matched=first_matched,
                post_warmup_matched=post_warmup_matched,
                admission_matched=admission_matched,
                post_warmup_admission_matched=post_warmup_admission_matched,
            )
        )
    lines.extend(
        [
            "",
            "## LLM Serving Rollup",
            "",
            "Request-level fields are populated when comparison reports include "
            "external-serving request metrics. Lower latency, lower energy, lower "
            "thermal debt, and lower max temperature deltas are better.",
            "",
            "| Policy | Reports | Aggregate N | Req/s vs ref % | Req/s 95% CI | "
            "Worst req/s % | p95 latency vs ref % | p99 latency vs ref % | "
            "J/request vs ref % | Debt C*s vs ref | Max temp C vs ref | "
            "Req/s positive | p95 improved | p99 improved | J/request clean | "
            "Debt-clean | Max-temp-clean |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        req_positive = (
            f"{row['llm_throughput_positive_report_count']}/"
            f"{row['llm_requests_per_sec_report_count']} "
            f"({_fmt(row['llm_throughput_positive_report_rate'])})"
        )
        p95_improved = (
            f"{row['llm_p95_improved_report_count']}/{row['report_count']} "
            f"({_fmt(row['llm_p95_improved_report_rate'])})"
        )
        p99_improved = (
            f"{row['llm_p99_improved_report_count']}/{row['report_count']} "
            f"({_fmt(row['llm_p99_improved_report_rate'])})"
        )
        request_energy_clean = (
            f"{row['llm_request_energy_clean_report_count']}/{row['report_count']} "
            f"({_fmt(row['llm_request_energy_clean_report_rate'])})"
        )
        debt_clean = (
            f"{row['debt_clean_report_count']}/{row['report_count']} "
            f"({_fmt(row['debt_clean_report_rate'])})"
        )
        max_temp_clean = (
            f"{row['max_temp_clean_report_count']}/{row['report_count']} "
            f"({_fmt(row['max_temp_clean_report_rate'])})"
        )
        lines.append(
            "| {label} | {report_count} | {aggregate_n} | {req_mean} | "
            "{req_ci} | {req_worst} | {p95_delta} | {p99_delta} | "
            "{request_energy_delta} | {debt_delta} | {max_temp_delta} | "
            "{req_positive} | {p95_improved} | {p99_improved} | "
            "{request_energy_clean} | {debt_clean} | {max_temp_clean} |".format(
                **row,
                req_mean=_fmt(row["llm_requests_per_sec_delta_pct_weighted_mean"]),
                req_ci=_fmt_ci(
                    row["llm_requests_per_sec_delta_pct_ci95_low"],
                    row["llm_requests_per_sec_delta_pct_ci95_high"],
                ),
                req_worst=_fmt(row["worst_llm_requests_per_sec_delta_pct"]),
                p95_delta=_fmt(
                    row["llm_request_p95_latency_delta_pct_weighted_mean"]
                ),
                p99_delta=_fmt(
                    row["llm_request_p99_latency_delta_pct_weighted_mean"]
                ),
                request_energy_delta=_fmt(
                    row["joules_per_llm_request_delta_pct_weighted_mean"]
                ),
                debt_delta=_fmt(row["thermal_debt_delta_c_s_weighted_mean"]),
                max_temp_delta=_fmt(row["max_temp_delta_c_mean"]),
                req_positive=req_positive,
                p95_improved=p95_improved,
                p99_improved=p99_improved,
                request_energy_clean=request_energy_clean,
                debt_clean=debt_clean,
                max_temp_clean=max_temp_clean,
            )
        )
    (out_dir / "comparison_robustness.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def summarize_comparisons(
    *,
    comparison_paths: list[Path],
    out_dir: Path,
    matched_threshold_c: float = 2.0,
    post_warmup_threshold_c: float = 2.0,
) -> dict[str, Any]:
    if not comparison_paths:
        raise ValueError("At least one comparison report is required")

    out_dir.mkdir(parents=True, exist_ok=True)
    source_rows: list[dict[str, Any]] = []
    for input_path in comparison_paths:
        comparison_path, data = _read_comparison(input_path)
        source_rows.extend(
            _source_rows(
                input_path=input_path,
                comparison_path=comparison_path,
                data=data,
                matched_threshold_c=matched_threshold_c,
                post_warmup_threshold_c=post_warmup_threshold_c,
            )
        )

    summary_rows = _summary_rows(source_rows)
    result = {
        "comparison_count": len(comparison_paths),
        "matched_threshold_c": matched_threshold_c,
        "post_warmup_threshold_c": post_warmup_threshold_c,
        "sources": source_rows,
        "summary": summary_rows,
    }
    (out_dir / "comparison_robustness.json").write_text(
        json.dumps(result, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _write_markdown(
        out_dir=out_dir,
        comparison_count=len(comparison_paths),
        matched_threshold_c=matched_threshold_c,
        post_warmup_threshold_c=post_warmup_threshold_c,
        rows=summary_rows,
    )
    return result
