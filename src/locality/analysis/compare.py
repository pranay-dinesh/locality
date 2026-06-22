from __future__ import annotations

import json
from collections import defaultdict
from math import comb, sqrt
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def _load_summary(spec: str) -> tuple[str, dict[str, Any]]:
    if "=" in spec:
        label, path_text = spec.split("=", 1)
        path = Path(path_text)
    else:
        path = Path(spec)
        label = path.parent.name or path.stem
    data = json.loads(path.read_text(encoding="utf-8"))
    return label, data


def _metric_row(label: str, summary: dict[str, Any], occurrence: int) -> dict[str, Any]:
    metrics = summary["metrics"]
    jobs = int(metrics["completed_job_count"])
    duration_sec = float(metrics["duration_sec"])
    p95_latency = metrics["latency_ms"]["p95"]
    p99_latency = metrics["latency_ms"].get("p99")
    avg_power = metrics["power_draw_w"]["avg"]
    llm_requests = summary.get("external_llm_requests") or {}
    external_serving = summary.get("external_serving") or {}
    completed_requests = int(llm_requests.get("completed_request_count") or 0)
    request_latency = llm_requests.get("latency_ms") or {}
    return {
        "label": label,
        "occurrence": occurrence,
        "run_id": summary["run_id"],
        "run_name": summary["run_name"],
        "duration_sec": duration_sec,
        "completed_jobs": jobs,
        "jobs_per_sec": jobs / duration_sec if duration_sec > 0 else 0.0,
        "llm_request_count": int(llm_requests.get("request_count") or 0),
        "llm_completed_request_count": completed_requests,
        "llm_requests_per_sec": (
            float(llm_requests["requests_per_sec"])
            if llm_requests.get("requests_per_sec") is not None
            else None
        ),
        "llm_request_p95_latency_ms": request_latency.get("p95"),
        "llm_request_p99_latency_ms": request_latency.get("p99"),
        "external_serving_scheduler": external_serving.get("scheduler"),
        "external_serving_decode_window_prefill_wait_sec": float(
            external_serving.get("decode_window_prefill_wait_sec") or 0.0
        ),
        "external_serving_work_conserving_admission": bool(
            external_serving.get("work_conserving_admission", False)
        ),
        "external_serving_work_conserving_admission_mode": str(
            external_serving.get("work_conserving_admission_mode", "any-delay")
        ),
        "external_serving_scheduler_reorder_count": int(
            external_serving.get("scheduler_reorder_count") or 0
        ),
        "external_serving_scheduler_delay_bypass_count": int(
            external_serving.get("scheduler_delay_bypass_count") or 0
        ),
        "external_serving_scheduler_delay_ms_slept": int(
            external_serving.get("scheduler_delay_ms_slept") or 0
        ),
        "external_serving_scheduler_work_conserving_admit_count": int(
            external_serving.get("scheduler_work_conserving_admit_count") or 0
        ),
        "p95_latency_ms": p95_latency,
        "p99_latency_ms": p99_latency,
        "avg_latency_ms": metrics["latency_ms"]["avg"],
        "avg_temp_c": metrics["temperature_gpu_c"]["avg"],
        "max_temp_c": metrics["temperature_gpu_c"]["max"],
        "first_job_start_temp_c": metrics.get("first_job_start_temp_c"),
        "first_post_warmup_start_temp_c": metrics.get(
            "first_post_warmup_start_temp_c"
        ),
        "first_admission_decision_temp_c": metrics.get(
            "first_admission_decision_temp_c"
        ),
        "first_post_warmup_admission_decision_temp_c": metrics.get(
            "first_post_warmup_admission_decision_temp_c"
        ),
        "first_admitted_decision_temp_c": metrics.get(
            "first_admitted_decision_temp_c"
        ),
        "first_post_warmup_admitted_decision_temp_c": metrics.get(
            "first_post_warmup_admitted_decision_temp_c"
        ),
        "avg_power_w": avg_power,
        "max_power_w": metrics["power_draw_w"]["max"],
        "thermal_debt_c_s": metrics["thermal_debt_c_s"],
        "thermal_debt_threshold_c": metrics["thermal_debt_threshold_c"],
        "throttle_sample_count": metrics["throttle_sample_count"],
        "throttle_thermal_sample_count": metrics.get("throttle_thermal_sample_count"),
        "throttle_power_sample_count": metrics.get("throttle_power_sample_count"),
        "throttle_hw_slowdown_sample_count": metrics.get(
            "throttle_hw_slowdown_sample_count"
        ),
        "energy_estimate_j": (avg_power or 0.0) * duration_sec,
        "joules_per_job_estimate": ((avg_power or 0.0) * duration_sec / jobs) if jobs else None,
        "joules_per_llm_request_estimate": (
            ((avg_power or 0.0) * duration_sec / completed_requests)
            if completed_requests
            else None
        ),
    }


def _class_metric_rows(
    label: str,
    summary: dict[str, Any],
    occurrence: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fingerprint in summary.get("fingerprints", []):
        workload_class = fingerprint.get("workload_class")
        if not workload_class:
            continue
        rows.append(
            {
                "label": label,
                "occurrence": occurrence,
                "run_id": summary["run_id"],
                "run_name": summary["run_name"],
                "workload_class": workload_class,
                "job_count": int(fingerprint.get("job_count") or 0),
                "p95_latency_ms": fingerprint.get("p95_latency_ms"),
                "avg_temp_rise_c": fingerprint.get("avg_temp_rise_c"),
                "max_temp_rise_c": fingerprint.get("max_temp_rise_c"),
                "avg_power_w": fingerprint.get("avg_power_w"),
                "suggested_required_credit_c": fingerprint.get("suggested_required_credit_c"),
            }
        )
    return rows


def _phase_metric_rows(
    label: str,
    summary: dict[str, Any],
    occurrence: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fingerprint in summary.get("phase_fingerprints", []):
        phase_key = fingerprint.get("phase_key")
        workload_class = fingerprint.get("workload_class")
        if not phase_key or not workload_class:
            continue
        rows.append(
            {
                "label": label,
                "occurrence": occurrence,
                "run_id": summary["run_id"],
                "run_name": summary["run_name"],
                "phase_key": phase_key,
                "workload_class": workload_class,
                "job_count": int(fingerprint.get("job_count") or 0),
                "avg_start_temp_c": fingerprint.get("avg_start_temp_c"),
                "avg_end_temp_c": fingerprint.get("avg_end_temp_c"),
                "avg_peak_temp_c": fingerprint.get("avg_peak_temp_c"),
                "max_peak_temp_c": fingerprint.get("max_peak_temp_c"),
                "avg_temp_rise_c": fingerprint.get("avg_temp_rise_c"),
                "max_temp_rise_c": fingerprint.get("max_temp_rise_c"),
                "avg_peak_temp_rise_c": fingerprint.get("avg_peak_temp_rise_c"),
                "max_peak_temp_rise_c": fingerprint.get("max_peak_temp_rise_c"),
                "avg_power_w": fingerprint.get("avg_power_w"),
                "p95_latency_ms": fingerprint.get("p95_latency_ms"),
            }
        )
    return rows


def _plot_bar(rows: list[dict[str, Any]], field: str, title: str, y_label: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
    labels = [row["label"] for row in rows]
    values = [row[field] or 0.0 for row in rows]
    ax.bar(labels, values)
    ax.set_title(title)
    ax.set_ylabel(y_label)
    ax.tick_params(axis="x", rotation=20)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _plot_aggregate_bar(
    rows: list[dict[str, Any]],
    field: str,
    title: str,
    y_label: str,
    out: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
    labels = [row["label"] for row in rows]
    values = [row[f"{field}_mean"] or 0.0 for row in rows]
    errors = [row[f"{field}_stdev"] or 0.0 for row in rows]
    ax.bar(labels, values, yerr=errors, capsize=4)
    ax.set_title(title)
    ax.set_ylabel(y_label)
    ax.tick_params(axis="x", rotation=20)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _write_markdown(rows: list[dict[str, Any]], out_dir: Path) -> None:
    lines = [
        "# Run Comparison",
        "",
        "| Run | Scheduler | Decode wait s | Work-conserving | WC mode | Reorders | Delay bypasses | WC admits | Sched delay ms | First admitted C | First job C | Jobs/sec | LLM req/sec | Jobs | LLM reqs | p95 job ms | p99 job ms | p95 req ms | p99 req ms | Max temp C | Debt C*s | J/job est | J/req est |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {label} | {external_serving_scheduler} | "
            "{external_serving_decode_window_prefill_wait_sec:.3f} | "
            "{external_serving_work_conserving_admission} | "
            "{external_serving_work_conserving_admission_mode} | "
            "{external_serving_scheduler_reorder_count} | "
            "{external_serving_scheduler_delay_bypass_count} | "
            "{external_serving_scheduler_work_conserving_admit_count} | "
            "{external_serving_scheduler_delay_ms_slept} | "
            "{first_post_warmup_admitted_decision_temp_c} | "
            "{first_post_warmup_start_temp_c} | "
            "{jobs_per_sec:.3f} | {llm_requests_per_sec} | "
            "{completed_jobs} | {llm_completed_request_count} | "
            "{p95_latency_ms:.3f} | {p99_latency_ms} | "
            "{llm_request_p95_latency_ms} | {llm_request_p99_latency_ms} | "
            "{max_temp_c:.3f} | {thermal_debt_c_s:.3f} | "
            "{joules_per_job_estimate:.3f} | {joules_per_llm_request_estimate} |".format(
                **{
                    **row,
                    "external_serving_scheduler": (
                        row["external_serving_scheduler"] or "n/a"
                    ),
                    "joules_per_job_estimate": row["joules_per_job_estimate"] or 0.0,
                    "joules_per_llm_request_estimate": _format_optional_number(
                        row["joules_per_llm_request_estimate"]
                    ),
                    "llm_requests_per_sec": _format_optional_number(
                        row["llm_requests_per_sec"]
                    ),
                    "llm_request_p95_latency_ms": _format_optional_number(
                        row["llm_request_p95_latency_ms"]
                    ),
                    "llm_request_p99_latency_ms": _format_optional_number(
                        row["llm_request_p99_latency_ms"]
                    ),
                    "p99_latency_ms": _format_optional_number(row["p99_latency_ms"]),
                    "first_post_warmup_admitted_decision_temp_c": (
                        _format_optional_number(
                            row["first_post_warmup_admitted_decision_temp_c"]
                        )
                    ),
                    "first_post_warmup_start_temp_c": _format_optional_number(
                        row["first_post_warmup_start_temp_c"]
                    ),
                }
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation Guardrail",
            "",
            "A policy is not interesting if it only lowers temperature by doing much less work. "
            "Look for lower thermal debt or throttle residency at similar jobs/sec, latency, and J/job.",
        ]
    )
    (out_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _format_optional_number(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.3f}"


def _mean_stdev(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    if len(values) == 1:
        return mean(values), 0.0
    return mean(values), stdev(values)


def _reference_row(rows: list[dict[str, Any]], reference_label: str | None) -> dict[str, Any]:
    if reference_label is None:
        return rows[0]
    for row in rows:
        if row["label"] == reference_label:
            return row
    raise ValueError(f"Reference label not found: {reference_label}")


def _pct_delta(value: float | None, reference: float | None) -> float | None:
    if value is None or not reference:
        return None
    return ((value / reference) - 1.0) * 100.0


def _cohens_d(
    value_mean: float | None,
    value_stdev: float | None,
    reference_mean: float | None,
    reference_stdev: float | None,
) -> float | None:
    if value_mean is None or reference_mean is None:
        return None
    if value_stdev is None or reference_stdev is None:
        return None
    pooled_stdev = sqrt(((value_stdev**2) + (reference_stdev**2)) / 2.0)
    if pooled_stdev == 0:
        return None
    return (value_mean - reference_mean) / pooled_stdev


def _one_sided_sign_test_p(wins: int, n: int) -> float | None:
    if n <= 0:
        return None
    return float(sum(comb(n, k) for k in range(wins, n + 1)) / (2**n))


def _format_p_value(value: float | None) -> str:
    if value is None:
        return "n/a"
    if 0.0 < value < 0.0001:
        return "<0.0001"
    return f"{value:.4f}"


def _aggregate_rows(rows: list[dict[str, Any]], reference_label: str | None) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["label"]].append(row)

    aggregate_rows: list[dict[str, Any]] = []
    for label, group in grouped.items():
        aggregate: dict[str, Any] = {"label": label, "n": len(group)}
        for field in [
            "jobs_per_sec",
            "llm_requests_per_sec",
            "llm_request_p95_latency_ms",
            "llm_request_p99_latency_ms",
            "p95_latency_ms",
            "p99_latency_ms",
            "avg_temp_c",
            "max_temp_c",
            "first_job_start_temp_c",
            "first_post_warmup_start_temp_c",
            "first_admission_decision_temp_c",
            "first_post_warmup_admission_decision_temp_c",
            "first_admitted_decision_temp_c",
            "first_post_warmup_admitted_decision_temp_c",
            "thermal_debt_c_s",
            "joules_per_job_estimate",
            "joules_per_llm_request_estimate",
        ]:
            values = [float(row[field]) for row in group if row.get(field) is not None]
            field_mean, field_stdev = _mean_stdev(values)
            aggregate[f"{field}_mean"] = field_mean
            aggregate[f"{field}_stdev"] = field_stdev
        aggregate["completed_jobs_mean"], aggregate["completed_jobs_stdev"] = _mean_stdev(
            [float(row["completed_jobs"]) for row in group]
        )
        aggregate["llm_completed_request_count_mean"], aggregate[
            "llm_completed_request_count_stdev"
        ] = _mean_stdev(
            [float(row["llm_completed_request_count"]) for row in group]
        )
        aggregate["external_serving_schedulers"] = sorted(
            {
                str(row["external_serving_scheduler"])
                for row in group
                if row.get("external_serving_scheduler")
            }
        )
        aggregate["external_serving_scheduler_reorder_count_mean"], aggregate[
            "external_serving_scheduler_reorder_count_stdev"
        ] = _mean_stdev(
            [
                float(row["external_serving_scheduler_reorder_count"])
                for row in group
            ]
        )
        aggregate["external_serving_decode_window_prefill_wait_sec_mean"], aggregate[
            "external_serving_decode_window_prefill_wait_sec_stdev"
        ] = _mean_stdev(
            [
                float(row["external_serving_decode_window_prefill_wait_sec"])
                for row in group
            ]
        )
        aggregate["external_serving_scheduler_delay_bypass_count_mean"], aggregate[
            "external_serving_scheduler_delay_bypass_count_stdev"
        ] = _mean_stdev(
            [
                float(row["external_serving_scheduler_delay_bypass_count"])
                for row in group
            ]
        )
        aggregate["external_serving_scheduler_work_conserving_admit_count_mean"], aggregate[
            "external_serving_scheduler_work_conserving_admit_count_stdev"
        ] = _mean_stdev(
            [
                float(row["external_serving_scheduler_work_conserving_admit_count"])
                for row in group
            ]
        )
        aggregate["external_serving_scheduler_delay_ms_slept_mean"], aggregate[
            "external_serving_scheduler_delay_ms_slept_stdev"
        ] = _mean_stdev(
            [
                float(row["external_serving_scheduler_delay_ms_slept"])
                for row in group
            ]
        )
        aggregate_rows.append(aggregate)

    baseline = aggregate_rows[0]
    reference = _reference_row(aggregate_rows, reference_label)
    baseline_jobs_per_sec = baseline["jobs_per_sec_mean"] or 0.0
    baseline_debt = baseline["thermal_debt_c_s_mean"] or 0.0
    reference_jobs_per_sec = reference["jobs_per_sec_mean"]
    reference_jobs_per_sec_stdev = reference["jobs_per_sec_stdev"]
    reference_requests_per_sec = reference["llm_requests_per_sec_mean"]
    reference_requests_per_sec_stdev = reference["llm_requests_per_sec_stdev"]
    reference_debt = reference["thermal_debt_c_s_mean"]
    reference_joules_per_job = reference["joules_per_job_estimate_mean"]
    reference_joules_per_request = reference["joules_per_llm_request_estimate_mean"]
    for row in aggregate_rows:
        row["throughput_retention_vs_first_mean"] = (
            row["jobs_per_sec_mean"] / baseline_jobs_per_sec if baseline_jobs_per_sec else None
        )
        row["thermal_debt_reduction_vs_first_mean"] = (
            (baseline_debt - row["thermal_debt_c_s_mean"]) / baseline_debt
            if baseline_debt and row["thermal_debt_c_s_mean"] is not None
            else None
        )
        row["jobs_per_sec_delta_vs_reference_pct"] = _pct_delta(
            row["jobs_per_sec_mean"],
            reference_jobs_per_sec,
        )
        row["jobs_per_sec_cohens_d_vs_reference"] = _cohens_d(
            row["jobs_per_sec_mean"],
            row["jobs_per_sec_stdev"],
            reference_jobs_per_sec,
            reference_jobs_per_sec_stdev,
        )
        row["llm_requests_per_sec_delta_vs_reference_pct"] = _pct_delta(
            row["llm_requests_per_sec_mean"],
            reference_requests_per_sec,
        )
        row["llm_requests_per_sec_cohens_d_vs_reference"] = _cohens_d(
            row["llm_requests_per_sec_mean"],
            row["llm_requests_per_sec_stdev"],
            reference_requests_per_sec,
            reference_requests_per_sec_stdev,
        )
        row["thermal_debt_delta_vs_reference_c_s"] = (
            row["thermal_debt_c_s_mean"] - reference_debt
            if row["thermal_debt_c_s_mean"] is not None and reference_debt is not None
            else None
        )
        row["joules_per_job_delta_vs_reference_pct"] = _pct_delta(
            row["joules_per_job_estimate_mean"],
            reference_joules_per_job,
        )
        row["joules_per_llm_request_delta_vs_reference_pct"] = _pct_delta(
            row["joules_per_llm_request_estimate_mean"],
            reference_joules_per_request,
        )
    return aggregate_rows


def _aggregate_class_rows(
    rows: list[dict[str, Any]],
    reference_label: str | None,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["label"], row["workload_class"])].append(row)

    aggregate_rows: list[dict[str, Any]] = []
    for (label, workload_class), group in grouped.items():
        aggregate: dict[str, Any] = {
            "label": label,
            "workload_class": workload_class,
            "n": len(group),
        }
        for field in [
            "job_count",
            "p95_latency_ms",
            "avg_temp_rise_c",
            "max_temp_rise_c",
            "avg_power_w",
            "suggested_required_credit_c",
        ]:
            values = [float(row[field]) for row in group if row.get(field) is not None]
            field_mean, field_stdev = _mean_stdev(values)
            aggregate[f"{field}_mean"] = field_mean
            aggregate[f"{field}_stdev"] = field_stdev
        aggregate_rows.append(aggregate)

    baseline_by_class: dict[str, float] = {}
    reference_by_class: dict[str, tuple[float, float]] = {}
    for row in aggregate_rows:
        workload_class = row["workload_class"]
        if workload_class not in baseline_by_class:
            baseline_by_class[workload_class] = row["job_count_mean"] or 0.0
        if row["label"] == reference_label:
            reference_by_class[workload_class] = (
                row["job_count_mean"] or 0.0,
                row["job_count_stdev"] or 0.0,
            )

    for row in aggregate_rows:
        baseline_jobs = baseline_by_class[row["workload_class"]]
        reference_jobs, reference_jobs_stdev = reference_by_class.get(
            row["workload_class"],
            (baseline_jobs, 0.0),
        )
        row["job_count_retention_vs_first_mean"] = (
            row["job_count_mean"] / baseline_jobs if baseline_jobs else None
        )
        row["job_count_delta_vs_reference_pct"] = _pct_delta(
            row["job_count_mean"],
            reference_jobs,
        )
        row["job_count_cohens_d_vs_reference"] = _cohens_d(
            row["job_count_mean"],
            row["job_count_stdev"],
            reference_jobs,
            reference_jobs_stdev,
        )
    return aggregate_rows


def _aggregate_phase_rows(
    rows: list[dict[str, Any]],
    reference_label: str | None,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["label"], row["phase_key"], row["workload_class"])].append(row)

    aggregate_rows: list[dict[str, Any]] = []
    for (label, phase_key, workload_class), group in grouped.items():
        aggregate: dict[str, Any] = {
            "label": label,
            "phase_key": phase_key,
            "workload_class": workload_class,
            "n": len(group),
        }
        for field in [
            "job_count",
            "avg_start_temp_c",
            "avg_end_temp_c",
            "avg_peak_temp_c",
            "max_peak_temp_c",
            "avg_temp_rise_c",
            "max_temp_rise_c",
            "avg_peak_temp_rise_c",
            "max_peak_temp_rise_c",
            "avg_power_w",
            "p95_latency_ms",
        ]:
            values = [float(row[field]) for row in group if row.get(field) is not None]
            field_mean, field_stdev = _mean_stdev(values)
            aggregate[f"{field}_mean"] = field_mean
            aggregate[f"{field}_stdev"] = field_stdev
        aggregate_rows.append(aggregate)

    reference_by_phase = {
        (row["phase_key"], row["workload_class"]): row
        for row in aggregate_rows
        if row["label"] == reference_label
    }
    for row in aggregate_rows:
        reference = reference_by_phase.get((row["phase_key"], row["workload_class"]))
        for field in [
            "job_count",
            "avg_start_temp_c",
            "avg_end_temp_c",
            "avg_peak_temp_c",
            "max_peak_temp_c",
            "avg_temp_rise_c",
            "max_temp_rise_c",
            "avg_peak_temp_rise_c",
            "max_peak_temp_rise_c",
            "avg_power_w",
        ]:
            reference_mean = reference.get(f"{field}_mean") if reference else None
            row[f"{field}_delta_vs_reference"] = (
                row[f"{field}_mean"] - reference_mean
                if row.get(f"{field}_mean") is not None and reference_mean is not None
                else None
            )
    return sorted(
        aggregate_rows,
        key=lambda row: (str(row["phase_key"]), str(row["label"])),
    )


def _paired_rows(rows: list[dict[str, Any]], reference_label: str) -> list[dict[str, Any]]:
    reference_by_occurrence = {
        row["occurrence"]: row for row in rows if row["label"] == reference_label
    }
    paired_rows: list[dict[str, Any]] = []
    for row in rows:
        reference = reference_by_occurrence.get(row["occurrence"])
        if reference is None:
            continue
        paired_rows.append(
            {
                "label": row["label"],
                "occurrence": row["occurrence"],
                "reference_label": reference_label,
                "jobs_per_sec": row["jobs_per_sec"],
                "reference_jobs_per_sec": reference["jobs_per_sec"],
                "jobs_per_sec_delta_pct": _pct_delta(
                    row["jobs_per_sec"],
                    reference["jobs_per_sec"],
                ),
                "llm_requests_per_sec": row["llm_requests_per_sec"],
                "reference_llm_requests_per_sec": reference[
                    "llm_requests_per_sec"
                ],
                "llm_requests_per_sec_delta_pct": _pct_delta(
                    row["llm_requests_per_sec"],
                    reference["llm_requests_per_sec"],
                ),
                "thermal_debt_c_s": row["thermal_debt_c_s"],
                "reference_thermal_debt_c_s": reference["thermal_debt_c_s"],
                "thermal_debt_delta_c_s": row["thermal_debt_c_s"]
                - reference["thermal_debt_c_s"],
                "first_job_start_temp_c": row["first_job_start_temp_c"],
                "reference_first_job_start_temp_c": reference[
                    "first_job_start_temp_c"
                ],
                "first_job_start_temp_delta_c": (
                    row["first_job_start_temp_c"]
                    - reference["first_job_start_temp_c"]
                    if row["first_job_start_temp_c"] is not None
                    and reference["first_job_start_temp_c"] is not None
                    else None
                ),
                "first_post_warmup_start_temp_c": row[
                    "first_post_warmup_start_temp_c"
                ],
                "reference_first_post_warmup_start_temp_c": reference[
                    "first_post_warmup_start_temp_c"
                ],
                "first_post_warmup_start_temp_delta_c": (
                    row["first_post_warmup_start_temp_c"]
                    - reference["first_post_warmup_start_temp_c"]
                    if row["first_post_warmup_start_temp_c"] is not None
                    and reference["first_post_warmup_start_temp_c"] is not None
                    else None
                ),
                "first_admission_decision_temp_c": row[
                    "first_admission_decision_temp_c"
                ],
                "reference_first_admission_decision_temp_c": reference[
                    "first_admission_decision_temp_c"
                ],
                "first_admission_decision_temp_delta_c": (
                    row["first_admission_decision_temp_c"]
                    - reference["first_admission_decision_temp_c"]
                    if row["first_admission_decision_temp_c"] is not None
                    and reference["first_admission_decision_temp_c"] is not None
                    else None
                ),
                "first_post_warmup_admission_decision_temp_c": row[
                    "first_post_warmup_admission_decision_temp_c"
                ],
                "reference_first_post_warmup_admission_decision_temp_c": reference[
                    "first_post_warmup_admission_decision_temp_c"
                ],
                "first_post_warmup_admission_decision_temp_delta_c": (
                    row["first_post_warmup_admission_decision_temp_c"]
                    - reference["first_post_warmup_admission_decision_temp_c"]
                    if row["first_post_warmup_admission_decision_temp_c"] is not None
                    and reference[
                        "first_post_warmup_admission_decision_temp_c"
                    ]
                    is not None
                    else None
                ),
                "joules_per_job_estimate": row["joules_per_job_estimate"],
                "reference_joules_per_job_estimate": reference[
                    "joules_per_job_estimate"
                ],
                "joules_per_job_delta_pct": _pct_delta(
                    row["joules_per_job_estimate"],
                    reference["joules_per_job_estimate"],
                ),
                "joules_per_llm_request_estimate": row[
                    "joules_per_llm_request_estimate"
                ],
                "reference_joules_per_llm_request_estimate": reference[
                    "joules_per_llm_request_estimate"
                ],
                "joules_per_llm_request_delta_pct": _pct_delta(
                    row["joules_per_llm_request_estimate"],
                    reference["joules_per_llm_request_estimate"],
                ),
            }
        )
    return paired_rows


def _paired_class_rows(
    rows: list[dict[str, Any]],
    reference_label: str,
) -> list[dict[str, Any]]:
    reference_by_key = {
        (row["occurrence"], row["workload_class"]): row
        for row in rows
        if row["label"] == reference_label
    }
    paired_rows: list[dict[str, Any]] = []
    for row in rows:
        reference = reference_by_key.get((row["occurrence"], row["workload_class"]))
        if reference is None:
            continue
        paired_rows.append(
            {
                "label": row["label"],
                "occurrence": row["occurrence"],
                "reference_label": reference_label,
                "workload_class": row["workload_class"],
                "job_count": row["job_count"],
                "reference_job_count": reference["job_count"],
                "job_count_delta_pct": _pct_delta(
                    float(row["job_count"]),
                    float(reference["job_count"]),
                ),
                "p95_latency_ms": row["p95_latency_ms"],
                "reference_p95_latency_ms": reference["p95_latency_ms"],
                "p95_latency_delta_pct": _pct_delta(
                    row["p95_latency_ms"],
                    reference["p95_latency_ms"],
                ),
            }
        )
    return paired_rows


def _paired_summary_rows(
    rows: list[dict[str, Any]],
    *,
    value_field: str,
    group_fields: list[str],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[field] for field in group_fields)].append(row)

    summary_rows: list[dict[str, Any]] = []
    for key, group in grouped.items():
        values = [float(row[value_field]) for row in group if row.get(value_field) is not None]
        value_mean, value_stdev = _mean_stdev(values)
        wins = sum(1 for value in values if value > 0)
        summary = {field: key[index] for index, field in enumerate(group_fields)}
        summary.update(
            {
                "n": len(values),
                f"{value_field}_mean": value_mean,
                f"{value_field}_stdev": value_stdev,
                "win_count": wins,
                "win_rate": wins / len(values) if values else None,
                "one_sided_sign_p": _one_sided_sign_test_p(wins, len(values)),
            }
        )
        summary_rows.append(summary)
    return summary_rows


def _paired_start_matched_summary_rows(
    rows: list[dict[str, Any]],
    *,
    start_delta_field: str = "first_job_start_temp_delta_c",
    thresholds_c: list[float] | None = None,
) -> list[dict[str, Any]]:
    thresholds = thresholds_c or [0.0, 1.0, 2.0]
    labels: list[str] = []
    for row in rows:
        label = str(row["label"])
        if label not in labels:
            labels.append(label)

    summary_rows: list[dict[str, Any]] = []
    for label in labels:
        label_rows = [row for row in rows if row["label"] == label]
        for threshold_c in thresholds:
            matched_rows = [
                row
                for row in label_rows
                if row.get(start_delta_field) is not None
                and abs(float(row[start_delta_field])) <= threshold_c
            ]
            jobs_values = [
                float(row["jobs_per_sec_delta_pct"])
                for row in matched_rows
                if row.get("jobs_per_sec_delta_pct") is not None
            ]
            debt_values = [
                float(row["thermal_debt_delta_c_s"])
                for row in matched_rows
                if row.get("thermal_debt_delta_c_s") is not None
            ]
            joules_values = [
                float(row["joules_per_job_delta_pct"])
                for row in matched_rows
                if row.get("joules_per_job_delta_pct") is not None
            ]
            start_values = [
                abs(float(row[start_delta_field]))
                for row in matched_rows
                if row.get(start_delta_field) is not None
            ]
            jobs_mean, jobs_stdev = _mean_stdev(jobs_values)
            debt_mean, debt_stdev = _mean_stdev(debt_values)
            joules_mean, joules_stdev = _mean_stdev(joules_values)
            start_mean, start_stdev = _mean_stdev(start_values)
            wins = sum(1 for value in jobs_values if value > 0)
            summary_rows.append(
                {
                    "label": label,
                    "max_start_temp_delta_c": threshold_c,
                    "n": len(jobs_values),
                    "jobs_per_sec_delta_pct_mean": jobs_mean,
                    "jobs_per_sec_delta_pct_stdev": jobs_stdev,
                    "win_count": wins,
                    "win_rate": wins / len(jobs_values) if jobs_values else None,
                    "one_sided_sign_p": _one_sided_sign_test_p(wins, len(jobs_values)),
                    "thermal_debt_delta_c_s_mean": debt_mean,
                    "thermal_debt_delta_c_s_stdev": debt_stdev,
                    "joules_per_job_delta_pct_mean": joules_mean,
                    "joules_per_job_delta_pct_stdev": joules_stdev,
                    "absolute_start_temp_delta_c_mean": start_mean,
                    "absolute_start_temp_delta_c_stdev": start_stdev,
                }
            )
    return summary_rows


def _write_aggregate_markdown(
    rows: list[dict[str, Any]],
    out_dir: Path,
    reference_label: str,
) -> None:
    lines = [
        "# Aggregate Run Comparison",
        "",
        f"Reference label: `{reference_label}`",
        "",
        "| Policy | N | Schedulers | Decode wait mean | Reorders mean | Delay bypasses mean | WC admits mean | Sched delay ms mean | "
        "Jobs/sec mean | Jobs/sec sd | Jobs vs ref % | Jobs d vs ref | "
        "Retain vs first | "
        "Start temp mean | Post-warm start mean | Debt C*s mean | Debt sd | Debt vs ref | Debt reduction | "
        "Max temp mean | J/job mean | "
        "J/job vs ref % |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {label} | {n} | {external_serving_schedulers} | "
            "{external_serving_decode_window_prefill_wait_sec_mean:.3f} | "
            "{external_serving_scheduler_reorder_count_mean:.3f} | "
            "{external_serving_scheduler_delay_bypass_count_mean:.3f} | "
            "{external_serving_scheduler_work_conserving_admit_count_mean:.3f} | "
            "{external_serving_scheduler_delay_ms_slept_mean:.3f} | "
            "{jobs_per_sec_mean:.3f} | {jobs_per_sec_stdev:.3f} | "
            "{jobs_per_sec_delta_vs_reference_pct:.3f} | "
            "{jobs_per_sec_cohens_d_vs_reference:.3f} | "
            "{throughput_retention_vs_first_mean:.3f} | "
            "{first_job_start_temp_c_mean:.3f} | "
            "{first_post_warmup_start_temp_c_mean:.3f} | "
            "{thermal_debt_c_s_mean:.3f} | "
            "{thermal_debt_c_s_stdev:.3f} | {thermal_debt_delta_vs_reference_c_s:.3f} | "
            "{thermal_debt_reduction_vs_first_mean:.3f} | {max_temp_c_mean:.3f} | "
            "{joules_per_job_estimate_mean:.3f} | "
            "{joules_per_job_delta_vs_reference_pct:.3f} |".format(
                **{
                    **row,
                    "external_serving_schedulers": (
                        ", ".join(row.get("external_serving_schedulers") or [])
                        or "n/a"
                    ),
                    "external_serving_decode_window_prefill_wait_sec_mean": row[
                        "external_serving_decode_window_prefill_wait_sec_mean"
                    ]
                    or 0.0,
                    "external_serving_scheduler_reorder_count_mean": row[
                        "external_serving_scheduler_reorder_count_mean"
                    ]
                    or 0.0,
                    "external_serving_scheduler_delay_bypass_count_mean": row[
                        "external_serving_scheduler_delay_bypass_count_mean"
                    ]
                    or 0.0,
                    "external_serving_scheduler_work_conserving_admit_count_mean": row[
                        "external_serving_scheduler_work_conserving_admit_count_mean"
                    ]
                    or 0.0,
                    "external_serving_scheduler_delay_ms_slept_mean": row[
                        "external_serving_scheduler_delay_ms_slept_mean"
                    ]
                    or 0.0,
                    "jobs_per_sec_mean": row["jobs_per_sec_mean"] or 0.0,
                    "jobs_per_sec_stdev": row["jobs_per_sec_stdev"] or 0.0,
                    "jobs_per_sec_delta_vs_reference_pct": row[
                        "jobs_per_sec_delta_vs_reference_pct"
                    ]
                    or 0.0,
                    "jobs_per_sec_cohens_d_vs_reference": row[
                        "jobs_per_sec_cohens_d_vs_reference"
                    ]
                    or 0.0,
                    "throughput_retention_vs_first_mean": row[
                        "throughput_retention_vs_first_mean"
                    ]
                    or 0.0,
                    "first_job_start_temp_c_mean": row["first_job_start_temp_c_mean"]
                    or 0.0,
                    "first_post_warmup_start_temp_c_mean": row[
                        "first_post_warmup_start_temp_c_mean"
                    ]
                    or 0.0,
                    "thermal_debt_c_s_mean": row["thermal_debt_c_s_mean"] or 0.0,
                    "thermal_debt_c_s_stdev": row["thermal_debt_c_s_stdev"] or 0.0,
                    "thermal_debt_delta_vs_reference_c_s": row[
                        "thermal_debt_delta_vs_reference_c_s"
                    ]
                    or 0.0,
                    "thermal_debt_reduction_vs_first_mean": row[
                        "thermal_debt_reduction_vs_first_mean"
                    ]
                    or 0.0,
                    "max_temp_c_mean": row["max_temp_c_mean"] or 0.0,
                    "joules_per_job_estimate_mean": row["joules_per_job_estimate_mean"]
                    or 0.0,
                    "joules_per_job_delta_vs_reference_pct": row[
                        "joules_per_job_delta_vs_reference_pct"
                    ]
                    or 0.0,
                }
            )
        )
    (out_dir / "aggregate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_class_aggregate_markdown(
    rows: list[dict[str, Any]],
    out_dir: Path,
    reference_label: str,
) -> None:
    lines = [
        "# Aggregate Class Comparison",
        "",
        f"Reference label: `{reference_label}`",
        "",
        "| Policy | Class | N | Jobs mean | Jobs sd | Jobs vs ref % | Jobs d vs ref | "
        "Retain vs first | "
        "Avg rise C | Max rise C | p95 latency ms | Avg power W |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {label} | {workload_class} | {n} | {job_count_mean:.3f} | "
            "{job_count_stdev:.3f} | {job_count_delta_vs_reference_pct:.3f} | "
            "{job_count_cohens_d_vs_reference:.3f} | "
            "{job_count_retention_vs_first_mean:.3f} | {avg_temp_rise_c_mean:.3f} | "
            "{max_temp_rise_c_mean:.3f} | "
            "{p95_latency_ms_mean:.3f} | {avg_power_w_mean:.3f} |".format(
                **{
                    **row,
                    "job_count_mean": row["job_count_mean"] or 0.0,
                    "job_count_stdev": row["job_count_stdev"] or 0.0,
                    "job_count_delta_vs_reference_pct": row[
                        "job_count_delta_vs_reference_pct"
                    ]
                    or 0.0,
                    "job_count_cohens_d_vs_reference": row[
                        "job_count_cohens_d_vs_reference"
                    ]
                    or 0.0,
                    "job_count_retention_vs_first_mean": row[
                        "job_count_retention_vs_first_mean"
                    ]
                    or 0.0,
                    "avg_temp_rise_c_mean": row["avg_temp_rise_c_mean"] or 0.0,
                    "max_temp_rise_c_mean": row["max_temp_rise_c_mean"] or 0.0,
                    "p95_latency_ms_mean": row["p95_latency_ms_mean"] or 0.0,
                    "avg_power_w_mean": row["avg_power_w_mean"] or 0.0,
                }
            )
        )
    (out_dir / "class_aggregate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_phase_aggregate_markdown(
    rows: list[dict[str, Any]],
    out_dir: Path,
    reference_label: str,
) -> None:
    lines = [
        "# Aggregate Phase Comparison",
        "",
        f"Reference label: `{reference_label}`",
        "",
        "| Policy | Phase | Class | N | Jobs mean | Avg rise C | Avg rise vs ref | "
        "Max rise C | Max rise vs ref | Avg peak rise C | Max peak rise C | "
        "Avg start C | Avg peak C | Peak C vs ref | Max peak C | "
        "Avg power W | Avg power vs ref |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {label} | {phase_key} | {workload_class} | {n} | "
            "{job_count_mean:.3f} | {avg_temp_rise_c_mean:.3f} | "
            "{avg_temp_rise_c_delta_vs_reference:.3f} | "
            "{max_temp_rise_c_mean:.3f} | "
            "{max_temp_rise_c_delta_vs_reference:.3f} | "
            "{avg_peak_temp_rise_c_mean:.3f} | "
            "{max_peak_temp_rise_c_mean:.3f} | {avg_start_temp_c_mean:.3f} | "
            "{avg_peak_temp_c_mean:.3f} | "
            "{avg_peak_temp_c_delta_vs_reference:.3f} | "
            "{max_peak_temp_c_mean:.3f} | {avg_power_w_mean:.3f} | "
            "{avg_power_w_delta_vs_reference:.3f} |".format(
                **{
                    **row,
                    "job_count_mean": row["job_count_mean"] or 0.0,
                    "avg_start_temp_c_mean": row["avg_start_temp_c_mean"] or 0.0,
                    "avg_peak_temp_c_mean": row["avg_peak_temp_c_mean"] or 0.0,
                    "avg_peak_temp_c_delta_vs_reference": row[
                        "avg_peak_temp_c_delta_vs_reference"
                    ]
                    or 0.0,
                    "max_peak_temp_c_mean": row["max_peak_temp_c_mean"] or 0.0,
                    "avg_temp_rise_c_mean": row["avg_temp_rise_c_mean"] or 0.0,
                    "avg_temp_rise_c_delta_vs_reference": row[
                        "avg_temp_rise_c_delta_vs_reference"
                    ]
                    or 0.0,
                    "max_temp_rise_c_mean": row["max_temp_rise_c_mean"] or 0.0,
                    "max_temp_rise_c_delta_vs_reference": row[
                        "max_temp_rise_c_delta_vs_reference"
                    ]
                    or 0.0,
                    "avg_peak_temp_rise_c_mean": row[
                        "avg_peak_temp_rise_c_mean"
                    ]
                    or 0.0,
                    "max_peak_temp_rise_c_mean": row[
                        "max_peak_temp_rise_c_mean"
                    ]
                    or 0.0,
                    "avg_power_w_mean": row["avg_power_w_mean"] or 0.0,
                    "avg_power_w_delta_vs_reference": row[
                        "avg_power_w_delta_vs_reference"
                    ]
                    or 0.0,
                }
            )
        )
    (out_dir / "phase_aggregate.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def _write_paired_markdown(rows: list[dict[str, Any]], out_dir: Path) -> None:
    lines = [
        "# Paired Run Deltas",
        "",
        "| Policy | Repeat | Jobs vs ref % | Start temp vs ref C | "
        "Post-warm start vs ref C | Admission temp vs ref C | "
        "Post-warm admission vs ref C | Debt vs ref C*s | J/job vs ref % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {label} | {occurrence} | {jobs_per_sec_delta_pct:.3f} | "
            "{first_job_start_temp_delta_c:.3f} | "
            "{first_post_warmup_start_temp_delta_c:.3f} | "
            "{first_admission_decision_temp_delta_c:.3f} | "
            "{first_post_warmup_admission_decision_temp_delta_c:.3f} | "
            "{thermal_debt_delta_c_s:.3f} | "
            "{joules_per_job_delta_pct:.3f} |".format(
                **{
                    **row,
                    "jobs_per_sec_delta_pct": row["jobs_per_sec_delta_pct"] or 0.0,
                    "first_job_start_temp_delta_c": row[
                        "first_job_start_temp_delta_c"
                    ]
                    or 0.0,
                    "first_post_warmup_start_temp_delta_c": row[
                        "first_post_warmup_start_temp_delta_c"
                    ]
                    or 0.0,
                    "first_admission_decision_temp_delta_c": row[
                        "first_admission_decision_temp_delta_c"
                    ]
                    or 0.0,
                    "first_post_warmup_admission_decision_temp_delta_c": row[
                        "first_post_warmup_admission_decision_temp_delta_c"
                    ]
                    or 0.0,
                    "thermal_debt_delta_c_s": row["thermal_debt_delta_c_s"] or 0.0,
                    "joules_per_job_delta_pct": row["joules_per_job_delta_pct"] or 0.0,
                }
            )
        )
    (out_dir / "paired_deltas.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_paired_summary_markdown(rows: list[dict[str, Any]], out_dir: Path) -> None:
    lines = [
        "# Paired Run Delta Summary",
        "",
        "| Policy | N | Mean jobs vs ref % | SD | Wins | Win rate | Sign p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {label} | {n} | {jobs_per_sec_delta_pct_mean:.3f} | "
            "{jobs_per_sec_delta_pct_stdev:.3f} | {win_count} | {win_rate:.3f} | "
            "{one_sided_sign_p} |".format(
                **{
                    **row,
                    "jobs_per_sec_delta_pct_mean": row[
                        "jobs_per_sec_delta_pct_mean"
                    ]
                    or 0.0,
                    "jobs_per_sec_delta_pct_stdev": row[
                        "jobs_per_sec_delta_pct_stdev"
                    ]
                    or 0.0,
                    "win_rate": row["win_rate"] or 0.0,
                    "one_sided_sign_p": _format_p_value(row["one_sided_sign_p"]),
                }
            )
        )
    (out_dir / "paired_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_paired_start_matched_summary_markdown(
    rows: list[dict[str, Any]],
    out_dir: Path,
    *,
    filename: str = "paired_start_matched_summary.md",
    title: str = "Paired Start-Matched Delta Summary",
) -> None:
    lines = [
        f"# {title}",
        "",
        "| Policy | Max start delta C | N | Mean jobs vs ref % | SD | Wins | Win rate | "
        "Sign p | Mean debt vs ref C*s | Mean J/job vs ref % | Mean abs start delta C |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {label} | {max_start_temp_delta_c:.1f} | {n} | "
            "{jobs_per_sec_delta_pct_mean:.3f} | "
            "{jobs_per_sec_delta_pct_stdev:.3f} | {win_count} | {win_rate:.3f} | "
            "{one_sided_sign_p} | {thermal_debt_delta_c_s_mean:.3f} | "
            "{joules_per_job_delta_pct_mean:.3f} | "
            "{absolute_start_temp_delta_c_mean:.3f} |".format(
                **{
                    **row,
                    "jobs_per_sec_delta_pct_mean": row[
                        "jobs_per_sec_delta_pct_mean"
                    ]
                    or 0.0,
                    "jobs_per_sec_delta_pct_stdev": row[
                        "jobs_per_sec_delta_pct_stdev"
                    ]
                    or 0.0,
                    "win_rate": row["win_rate"] or 0.0,
                    "one_sided_sign_p": _format_p_value(row["one_sided_sign_p"]),
                    "thermal_debt_delta_c_s_mean": row[
                        "thermal_debt_delta_c_s_mean"
                    ]
                    or 0.0,
                    "joules_per_job_delta_pct_mean": row[
                        "joules_per_job_delta_pct_mean"
                    ]
                    or 0.0,
                    "absolute_start_temp_delta_c_mean": row[
                        "absolute_start_temp_delta_c_mean"
                    ]
                    or 0.0,
                }
            )
        )
    (out_dir / filename).write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def _write_paired_class_summary_markdown(rows: list[dict[str, Any]], out_dir: Path) -> None:
    lines = [
        "# Paired Class Delta Summary",
        "",
        "| Policy | Class | N | Mean jobs vs ref % | SD | Wins | Win rate | Sign p |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {label} | {workload_class} | {n} | {job_count_delta_pct_mean:.3f} | "
            "{job_count_delta_pct_stdev:.3f} | {win_count} | {win_rate:.3f} | "
            "{one_sided_sign_p} |".format(
                **{
                    **row,
                    "job_count_delta_pct_mean": row["job_count_delta_pct_mean"] or 0.0,
                    "job_count_delta_pct_stdev": row["job_count_delta_pct_stdev"]
                    or 0.0,
                    "win_rate": row["win_rate"] or 0.0,
                    "one_sided_sign_p": _format_p_value(row["one_sided_sign_p"]),
                }
            )
        )
    (out_dir / "paired_class_summary.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def compare_summaries(
    *,
    summary_specs: list[str],
    out_dir: Path,
    reference_label: str | None = None,
) -> list[dict[str, Any]]:
    if len(summary_specs) < 2:
        raise ValueError("At least two summaries are required for comparison")

    out_dir.mkdir(parents=True, exist_ok=True)
    loaded_summaries = [_load_summary(spec) for spec in summary_specs]
    label_counts: dict[str, int] = defaultdict(int)
    loaded_with_occurrences: list[tuple[str, int, dict[str, Any]]] = []
    for label, summary in loaded_summaries:
        label_counts[label] += 1
        loaded_with_occurrences.append((label, label_counts[label], summary))

    rows = [
        _metric_row(label, summary, occurrence)
        for label, occurrence, summary in loaded_with_occurrences
    ]
    resolved_reference_label = reference_label or rows[0]["label"]
    class_rows = [
        class_row
        for label, occurrence, summary in loaded_with_occurrences
        for class_row in _class_metric_rows(label, summary, occurrence)
    ]
    phase_rows = [
        phase_row
        for label, occurrence, summary in loaded_with_occurrences
        for phase_row in _phase_metric_rows(label, summary, occurrence)
    ]
    baseline = rows[0]
    baseline_jobs_per_sec = baseline["jobs_per_sec"] or 0.0
    baseline_debt = baseline["thermal_debt_c_s"] or 0.0
    for row in rows:
        row["throughput_retention_vs_first"] = (
            row["jobs_per_sec"] / baseline_jobs_per_sec if baseline_jobs_per_sec else None
        )
        row["thermal_debt_reduction_vs_first"] = (
            (baseline_debt - row["thermal_debt_c_s"]) / baseline_debt if baseline_debt else None
        )
    aggregate_rows = _aggregate_rows(rows, resolved_reference_label)
    class_aggregate_rows = _aggregate_class_rows(class_rows, resolved_reference_label)
    phase_aggregate_rows = _aggregate_phase_rows(phase_rows, resolved_reference_label)
    paired_rows = _paired_rows(rows, resolved_reference_label)
    paired_class_rows = _paired_class_rows(class_rows, resolved_reference_label)
    paired_summary_rows = _paired_summary_rows(
        paired_rows,
        value_field="jobs_per_sec_delta_pct",
        group_fields=["label"],
    )
    paired_start_matched_summary_rows = _paired_start_matched_summary_rows(paired_rows)
    paired_post_warmup_start_matched_summary_rows = (
        _paired_start_matched_summary_rows(
            paired_rows,
            start_delta_field="first_post_warmup_start_temp_delta_c",
        )
    )
    paired_admission_start_matched_summary_rows = (
        _paired_start_matched_summary_rows(
            paired_rows,
            start_delta_field="first_admission_decision_temp_delta_c",
        )
    )
    paired_post_warmup_admission_start_matched_summary_rows = (
        _paired_start_matched_summary_rows(
            paired_rows,
            start_delta_field="first_post_warmup_admission_decision_temp_delta_c",
        )
    )
    paired_class_summary_rows = _paired_summary_rows(
        paired_class_rows,
        value_field="job_count_delta_pct",
        group_fields=["label", "workload_class"],
    )
    (out_dir / "comparison.json").write_text(
        json.dumps(
            {
                "runs": rows,
                "aggregate": aggregate_rows,
                "class_runs": class_rows,
                "class_aggregate": class_aggregate_rows,
                "phase_runs": phase_rows,
                "phase_aggregate": phase_aggregate_rows,
                "paired_vs_reference": paired_rows,
                "paired_summary": paired_summary_rows,
                "paired_start_matched_summary": paired_start_matched_summary_rows,
                "paired_post_warmup_start_matched_summary": (
                    paired_post_warmup_start_matched_summary_rows
                ),
                "paired_admission_start_matched_summary": (
                    paired_admission_start_matched_summary_rows
                ),
                "paired_post_warmup_admission_start_matched_summary": (
                    paired_post_warmup_admission_start_matched_summary_rows
                ),
                "class_paired_vs_reference": paired_class_rows,
                "class_paired_summary": paired_class_summary_rows,
                "reference_label": resolved_reference_label,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    _write_markdown(rows, out_dir)
    _write_aggregate_markdown(aggregate_rows, out_dir, resolved_reference_label)
    _write_class_aggregate_markdown(class_aggregate_rows, out_dir, resolved_reference_label)
    if phase_aggregate_rows:
        _write_phase_aggregate_markdown(
            phase_aggregate_rows,
            out_dir,
            resolved_reference_label,
        )
    _write_paired_markdown(paired_rows, out_dir)
    _write_paired_summary_markdown(paired_summary_rows, out_dir)
    _write_paired_start_matched_summary_markdown(
        paired_start_matched_summary_rows,
        out_dir,
    )
    _write_paired_start_matched_summary_markdown(
        paired_post_warmup_start_matched_summary_rows,
        out_dir,
        filename="paired_post_warmup_start_matched_summary.md",
        title="Paired Post-Warmup Start-Matched Delta Summary",
    )
    _write_paired_start_matched_summary_markdown(
        paired_admission_start_matched_summary_rows,
        out_dir,
        filename="paired_admission_start_matched_summary.md",
        title="Paired Admission-Start-Matched Delta Summary",
    )
    _write_paired_start_matched_summary_markdown(
        paired_post_warmup_admission_start_matched_summary_rows,
        out_dir,
        filename="paired_post_warmup_admission_start_matched_summary.md",
        title="Paired Post-Warmup Admission-Start-Matched Delta Summary",
    )
    _write_paired_class_summary_markdown(paired_class_summary_rows, out_dir)
    _plot_bar(rows, "jobs_per_sec", "Throughput", "Jobs/sec", out_dir / "jobs_per_sec.png")
    _plot_bar(rows, "max_temp_c", "Max temperature", "Temperature (C)", out_dir / "max_temp.png")
    _plot_bar(rows, "thermal_debt_c_s", "Thermal debt", "C*s", out_dir / "thermal_debt.png")
    _plot_bar(
        rows,
        "joules_per_job_estimate",
        "Energy per job estimate",
        "J/job",
        out_dir / "joules_per_job.png",
    )
    _plot_aggregate_bar(
        aggregate_rows,
        "jobs_per_sec",
        "Aggregate throughput",
        "Jobs/sec",
        out_dir / "aggregate_jobs_per_sec.png",
    )
    _plot_aggregate_bar(
        aggregate_rows,
        "thermal_debt_c_s",
        "Aggregate thermal debt",
        "C*s",
        out_dir / "aggregate_thermal_debt.png",
    )
    return rows
