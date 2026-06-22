from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from locality.analysis.fingerprints import compute_fingerprints, compute_phase_fingerprints
from locality.analysis.metrics import numeric_summary, thermal_debt_c_s, thermal_debt_series
from locality.telemetry.storage import (
    connect,
    fetch_controller_decisions,
    fetch_gpu_samples,
    fetch_workload_events,
    get_run,
    resolve_run_id,
)


def _iso_from_ns(value: int | None) -> str | None:
    if value is None:
        return None
    return datetime.fromtimestamp(value / 1_000_000_000, tz=UTC).isoformat()


def _relative_time_sec(samples: list[dict[str, Any]]) -> list[float]:
    if not samples:
        return []
    start_ns = int(samples[0]["ts_ns"])
    return [(int(sample["ts_ns"]) - start_ns) / 1_000_000_000 for sample in samples]


def _relative_event_time_sec(events: list[dict[str, Any]], start_ns: int) -> list[float]:
    return [(int(event["ts_ns"]) - start_ns) / 1_000_000_000 for event in events]


def _draw_phase_markers(ax: Any, events: list[dict[str, Any]], start_ns: int) -> None:
    phase_starts = [event for event in events if event.get("event_type") == "phase_start"]
    for event in phase_starts[:40]:
        x_value = (int(event["ts_ns"]) - start_ns) / 1_000_000_000
        ax.axvline(x_value, color="black", alpha=0.12, linewidth=0.8)


def _plot_lines(
    *,
    samples: list[dict[str, Any]],
    fields: list[tuple[str, str]],
    title: str,
    y_label: str,
    output_path: Path,
    events: list[dict[str, Any]] | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
    x_values = _relative_time_sec(samples)
    plotted = False

    for field, label in fields:
        points = [
            (x, sample.get(field))
            for x, sample in zip(x_values, samples, strict=False)
            if sample.get(field) is not None
        ]
        if not points:
            continue
        xs: list[float] = []
        ys: list[float] = []
        for x_value, y_value in points:
            if y_value is None:
                continue
            xs.append(x_value)
            ys.append(float(y_value))
        ax.plot(xs, ys, label=label)
        plotted = True

    ax.set_title(title)
    ax.set_xlabel("Time since run start (sec)")
    ax.set_ylabel(y_label)
    if samples and events:
        _draw_phase_markers(ax, events, int(samples[0]["ts_ns"]))
    if plotted:
        ax.legend(loc="best")
    else:
        ax.text(0.5, 0.5, "No GPU samples", ha="center", va="center", transform=ax.transAxes)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def _plot_thermal_debt(samples: list[dict[str, Any]], threshold_c: float, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
    debt = thermal_debt_series(samples, threshold_c=threshold_c)
    if debt:
        start_sec = debt[0][0]
        ax.plot([point[0] - start_sec for point in debt], [point[1] for point in debt], label="debt")
        ax.legend(loc="best")
    else:
        ax.text(0.5, 0.5, "No GPU samples", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Thermal debt")
    ax.set_xlabel("Time since run start (sec)")
    ax.set_ylabel("Cumulative debt (C*s)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def _plot_throttle_reasons(samples: list[dict[str, Any]], output_path: Path) -> None:
    fields = [
        ("throttle_active", "active"),
        ("throttle_reason_sw_power_cap", "sw power cap"),
        ("throttle_reason_hw_slowdown", "hw slowdown"),
        ("throttle_reason_hw_thermal", "hw thermal"),
        ("throttle_reason_sw_thermal", "sw thermal"),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
    x_values = _relative_time_sec(samples)
    plotted = False

    for offset, (field, label) in enumerate(fields):
        points = [
            (x, sample.get(field))
            for x, sample in zip(x_values, samples, strict=False)
            if sample.get(field) is not None
        ]
        if not points:
            continue
        xs = []
        ys = []
        for x_value, y_value in points:
            if y_value is None:
                continue
            xs.append(x_value)
            ys.append(offset + int(y_value) * 0.8)
        ax.step(xs, ys, where="post", label=label)
        plotted = True

    ax.set_title("Throttle reasons")
    ax.set_xlabel("Time since run start (sec)")
    ax.set_yticks(range(len(fields)))
    ax.set_yticklabels([label for _, label in fields])
    if plotted:
        ax.legend(loc="best")
    else:
        ax.text(0.5, 0.5, "No throttle data", ha="center", va="center", transform=ax.transAxes)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def _throttle_count(samples: list[dict[str, Any]], field: str) -> int:
    return sum(1 for sample in samples if sample.get(field) == 1)


def _throttle_reason_counts(samples: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "active": _throttle_count(samples, "throttle_active"),
        "gpu_idle": _throttle_count(samples, "throttle_reason_gpu_idle"),
        "app_clocks": _throttle_count(samples, "throttle_reason_app_clocks"),
        "sw_power_cap": _throttle_count(samples, "throttle_reason_sw_power_cap"),
        "hw_slowdown": _throttle_count(samples, "throttle_reason_hw_slowdown"),
        "hw_thermal": _throttle_count(samples, "throttle_reason_hw_thermal"),
        "sw_thermal": _throttle_count(samples, "throttle_reason_sw_thermal"),
        "sync_boost": _throttle_count(samples, "throttle_reason_sync_boost"),
        "hw_power_brake": _throttle_count(samples, "throttle_reason_hw_power_brake"),
    }


def _plot_latency(events: list[dict[str, Any]], start_ns: int, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
    latency_events = [
        event for event in events if event.get("event_type") == "job_end" and event.get("latency_ms") is not None
    ]
    if latency_events:
        xs = _relative_event_time_sec(latency_events, start_ns)
        ys = [float(event["latency_ms"]) for event in latency_events]
        ax.plot(xs, ys, marker="o", linewidth=1.0, label="job latency")
        ax.legend(loc="best")
    else:
        ax.text(0.5, 0.5, "No latency events", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Workload latency")
    ax.set_xlabel("Time since run start (sec)")
    ax.set_ylabel("Latency (ms)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def _write_summary_md(out_dir: Path, summary: dict[str, Any]) -> None:
    metrics = summary["metrics"]
    lines = [
        f"# Run Summary: {summary['run_name']}",
        "",
        "## Run",
        "",
        f"- Run ID: `{summary['run_id']}`",
        f"- Started: {summary['started_at']}",
        f"- Ended: {summary['ended_at']}",
        f"- Hostname: {summary['hostname']}",
        "",
        "## Key Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| GPU samples | {metrics['gpu_sample_count']} |",
        f"| Raw GPU samples | {metrics['raw_gpu_sample_count']} |",
        f"| Start-gate samples excluded | {metrics['start_gate_sample_count']} |",
        f"| Start-gate accepted samples | {metrics['start_gate_accepted_sample_count']} |",
        f"| Max start-gate temp | {_format_value(metrics['start_gate_temperature_gpu_c']['max'], ' C')} |",
        f"| Duration | {metrics['duration_sec']:.3f} sec |",
        f"| Max GPU temp | {_format_value(metrics['temperature_gpu_c']['max'], ' C')} |",
        f"| Avg GPU temp | {_format_value(metrics['temperature_gpu_c']['avg'], ' C')} |",
        f"| First job start temp | {_format_value(metrics.get('first_job_start_temp_c'), ' C')} |",
        f"| First post-warmup start temp | {_format_value(metrics.get('first_post_warmup_start_temp_c'), ' C')} |",
        f"| First admission decision temp | {_format_value(metrics.get('first_admission_decision_temp_c'), ' C')} |",
        f"| First post-warmup admission decision temp | {_format_value(metrics.get('first_post_warmup_admission_decision_temp_c'), ' C')} |",
        f"| First admitted decision temp | {_format_value(metrics.get('first_admitted_decision_temp_c'), ' C')} |",
        f"| First post-warmup admitted decision temp | {_format_value(metrics.get('first_post_warmup_admitted_decision_temp_c'), ' C')} |",
        f"| Max power draw | {_format_value(metrics['power_draw_w']['max'], ' W')} |",
        f"| Avg power draw | {_format_value(metrics['power_draw_w']['avg'], ' W')} |",
        f"| Thermal debt | {metrics['thermal_debt_c_s']:.3f} C*s |",
        f"| Throttle samples | {metrics['throttle_sample_count']} |",
        f"| Thermal throttle samples | {metrics.get('throttle_thermal_sample_count', 0)} |",
        f"| Power throttle samples | {metrics.get('throttle_power_sample_count', 0)} |",
        f"| Workload events | {metrics['workload_event_count']} |",
        f"| Completed jobs | {metrics['completed_job_count']} |",
        f"| Controller decisions | {metrics['controller_decision_count']} |",
        f"| Delayed decisions | {metrics['delayed_decision_count']} |",
        f"| Controller delay | {metrics['controller_delay_ms']} ms |",
        f"| p95 job latency | {_format_value(metrics['latency_ms']['p95'], ' ms')} |",
        f"| p99 job latency | {_format_value(metrics['latency_ms'].get('p99'), ' ms')} |",
        "",
        "## Plots",
        "",
        "- `temperature.png`",
        "- `power.png`",
        "- `clocks.png`",
        "- `utilization.png`",
        "- `thermal_debt.png`",
        "- `throttle_reasons.png`",
        "- `decision_summary.md`",
    ]
    if metrics["latency_ms"]["count"]:
        lines.append("- `latency.png`")
    gpu_preflight = summary.get("gpu_environment_preflight")
    if gpu_preflight:
        lines.extend(
            [
                "",
                "## GPU Environment Preflight",
                "",
                "| Metric | Value |",
                "|---|---:|",
                f"| Available | {_yes_no(bool(gpu_preflight.get('available')))} |",
                f"| GPU temp | {_format_value(gpu_preflight.get('temperature_gpu_c'), ' C')} |",
                f"| Max GPU temp | {_format_value(gpu_preflight.get('temperature_gpu_c_max'), ' C')} |",
                f"| Power draw | {_format_value(gpu_preflight.get('power_draw_w'), ' W')} |",
                f"| Max power draw | {_format_value(gpu_preflight.get('power_draw_w_max'), ' W')} |",
                f"| GPU utilization | {_format_value(gpu_preflight.get('utilization_gpu_pct'), ' %')} |",
                f"| Max GPU utilization | {_format_value(gpu_preflight.get('utilization_gpu_pct_max'), ' %')} |",
                f"| Memory used | {_format_value(gpu_preflight.get('memory_used_mb'), ' MB')} |",
                f"| Max memory used | {_format_value(gpu_preflight.get('memory_used_mb_max'), ' MB')} |",
                f"| Warning | {gpu_preflight.get('warning') or 'none'} |",
            ]
        )
    llm_requests = summary.get("external_llm_requests")
    if llm_requests and llm_requests.get("request_count"):
        latency = llm_requests.get("latency_ms") or {}
        lines.extend(
            [
                "",
                "## External LLM Requests",
                "",
                "| Metric | Value |",
                "|---|---:|",
                f"| Requests | {llm_requests['request_count']} |",
                f"| Completed requests | {llm_requests['completed_request_count']} |",
                f"| Requests/sec | {llm_requests['requests_per_sec']:.3f} |",
                f"| p95 request latency | {_format_value(latency.get('p95'), ' ms')} |",
                f"| p99 request latency | {_format_value(latency.get('p99'), ' ms')} |",
                "",
                "| Request | Prefill jobs | Decode jobs | Latency ms |",
                "|---|---:|---:|---:|",
            ]
        )
        for request in llm_requests.get("requests", []):
            lines.append(
                "| {request_id} | {prefill_job_count} | {decode_job_count} | "
                "{latency_ms} |".format(
                    **{
                        **request,
                        "latency_ms": _format_value(request.get("latency_ms"), ""),
                    }
                )
            )
    external_serving = summary.get("external_serving")
    if external_serving and external_serving.get("scheduler"):
        lines.extend(
            [
                "",
                "## External Serving Scheduler",
                "",
                "| Metric | Value |",
                "|---|---:|",
                f"| Scheduler | {external_serving['scheduler']} |",
                "| Decode-window prefill wait | "
                f"{external_serving['decode_window_prefill_wait_sec']:.3f} s |",
                f"| Work-conserving admission | "
                f"{external_serving.get('work_conserving_admission', False)} |",
                f"| Work-conserving mode | "
                f"{external_serving.get('work_conserving_admission_mode', 'any-delay')} |",
                f"| Requests | {external_serving['request_count']} |",
                f"| Completed requests | {external_serving['completed_request_count']} |",
                f"| Successful jobs | {external_serving['successful_count']} |",
                f"| Failed jobs | {external_serving['failed_count']} |",
                f"| Reorders | {external_serving['scheduler_reorder_count']} |",
                f"| Delay bypasses | {external_serving['scheduler_delay_bypass_count']} |",
                f"| Work-conserving admits | "
                f"{external_serving.get('scheduler_work_conserving_admit_count', 0)} |",
                f"| Scheduler sleep | {external_serving['scheduler_delay_ms_slept']} ms |",
            ]
        )
    job_temperature_diagnostics = summary.get("job_temperature_diagnostics")
    if job_temperature_diagnostics:
        lines.extend(
            [
                "",
                "## Job Temperature Diagnostics",
                "",
                "| Job | Class | Phase | Decision | Decision temp C | Start temp C | Sample age ms | Decision-to-start ms |",
                "|---|---|---|---|---:|---:|---:|---:|",
            ]
        )
        for row in job_temperature_diagnostics:
            lines.append(
                "| {job_id} | {workload_class} | {phase_key} | {decision} | "
                "{decision_temp_c} | {start_temp_c} | {start_sample_age_ms} | "
                "{decision_to_start_ms} |".format(
                    **{
                        **row,
                        "phase_key": row.get("phase_key") or "n/a",
                        "decision": row.get("decision") or "n/a",
                        "decision_temp_c": _format_value(
                            row.get("decision_current_temp_c"),
                            "",
                        ),
                        "start_temp_c": _format_value(
                            row.get("job_start_temp_c"),
                            "",
                        ),
                        "start_sample_age_ms": _format_value(
                            row.get("job_start_sample_age_ms"),
                            "",
                        ),
                        "decision_to_start_ms": _format_value(
                            row.get("decision_to_start_ms"),
                            "",
                        ),
                    }
                )
            )
    if summary.get("fingerprints"):
        lines.extend(["", "## Thermal Fingerprints", ""])
        lines.append("| Class | Jobs | Avg rise C | Max rise C | Avg power W | Suggested credit C |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for fingerprint in summary["fingerprints"]:
            lines.append(
                "| {workload_class} | {job_count} | {avg_temp_rise_c:.3f} | "
                "{max_temp_rise_c:.3f} | {avg_power_w:.3f} | {suggested_required_credit_c:.4f} |".format(
                    **{
                        **fingerprint,
                        "avg_temp_rise_c": fingerprint["avg_temp_rise_c"] or 0.0,
                        "max_temp_rise_c": fingerprint["max_temp_rise_c"] or 0.0,
                        "avg_power_w": fingerprint["avg_power_w"] or 0.0,
                    }
                )
            )
    if summary.get("phase_fingerprints"):
        lines.extend(["", "## Phase Thermal Fingerprints", ""])
        lines.append(
            "| Phase | Class | Jobs | Avg rise C | Max rise C | Avg peak rise C | "
            "Max peak rise C | Avg start C | Avg peak C | Max peak C | Avg power W |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for fingerprint in summary["phase_fingerprints"]:
            lines.append(
                "| {phase_key} | {workload_class} | {job_count} | "
                "{avg_temp_rise_c:.3f} | {max_temp_rise_c:.3f} | "
                "{avg_peak_temp_rise_c:.3f} | {max_peak_temp_rise_c:.3f} | "
                "{avg_start_temp_c:.3f} | {avg_peak_temp_c:.3f} | "
                "{max_peak_temp_c:.3f} | {avg_power_w:.3f} |".format(
                    **{
                        **fingerprint,
                        "avg_temp_rise_c": fingerprint["avg_temp_rise_c"] or 0.0,
                        "max_temp_rise_c": fingerprint["max_temp_rise_c"] or 0.0,
                        "avg_peak_temp_rise_c": fingerprint["avg_peak_temp_rise_c"]
                        or 0.0,
                        "max_peak_temp_rise_c": fingerprint["max_peak_temp_rise_c"]
                        or 0.0,
                        "avg_start_temp_c": fingerprint["avg_start_temp_c"] or 0.0,
                        "avg_peak_temp_c": fingerprint["avg_peak_temp_c"] or 0.0,
                        "max_peak_temp_c": fingerprint["max_peak_temp_c"] or 0.0,
                        "avg_power_w": fingerprint["avg_power_w"] or 0.0,
                    }
                )
            )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _format_value(value: float | None, suffix: str) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}{suffix}"


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


def _latency_summary(events: list[dict[str, Any]]) -> dict[str, float | int | None]:
    latencies = [
        float(event["latency_ms"])
        for event in events
        if event.get("event_type") == "job_end" and event.get("latency_ms") is not None
    ]
    if not latencies:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "avg": None,
            "p95": None,
            "p99": None,
        }
    ordered = sorted(latencies)
    return {
        "count": len(latencies),
        "min": min(latencies),
        "max": max(latencies),
        "avg": sum(latencies) / len(latencies),
        "p95": _percentile_from_ordered(ordered, 0.95),
        "p99": _percentile_from_ordered(ordered, 0.99),
    }


def _external_llm_request_summary(
    events: list[dict[str, Any]],
    *,
    duration_sec: float,
) -> dict[str, Any]:
    requests: dict[str, dict[str, Any]] = {}
    for event in events:
        if event.get("event_type") not in {"job_start", "job_end"}:
            continue
        if _is_warmup_event(event):
            continue
        request_id = _request_id_from_event(event)
        if request_id is None:
            continue
        phase_type = _phase_type_from_event(event)
        if phase_type not in {"prefill", "decode"}:
            continue

        request = requests.setdefault(
            request_id,
            {
                "request_id": request_id,
                "start_ts_ns": None,
                "end_ts_ns": None,
                "prefill_job_count": 0,
                "decode_job_count": 0,
                "successful_prefill_job_count": 0,
                "successful_decode_job_count": 0,
                "failed_job_count": 0,
            },
        )
        ts_ns = int(event["ts_ns"])
        if event.get("event_type") == "job_start":
            start_ts_ns = request["start_ts_ns"]
            request["start_ts_ns"] = (
                ts_ns if start_ts_ns is None else min(int(start_ts_ns), ts_ns)
            )
            if phase_type == "prefill":
                request["prefill_job_count"] += 1
            else:
                request["decode_job_count"] += 1
            continue

        end_ts_ns = request["end_ts_ns"]
        request["end_ts_ns"] = ts_ns if end_ts_ns is None else max(int(end_ts_ns), ts_ns)
        if bool(event.get("success")):
            if phase_type == "prefill":
                request["successful_prefill_job_count"] += 1
            else:
                request["successful_decode_job_count"] += 1
        else:
            request["failed_job_count"] += 1

    request_rows = sorted(requests.values(), key=lambda row: str(row["request_id"]))
    completed = [
        row
        for row in request_rows
        if row["successful_decode_job_count"] > 0 and row["failed_job_count"] == 0
    ]
    latencies = [
        ((int(row["end_ts_ns"]) - int(row["start_ts_ns"])) / 1_000_000.0)
        for row in completed
        if row["start_ts_ns"] is not None and row["end_ts_ns"] is not None
    ]
    return {
        "request_count": len(request_rows),
        "completed_request_count": len(completed),
        "requests_per_sec": (
            len(completed) / duration_sec if duration_sec > 0 else 0.0
        ),
        "latency_ms": _value_summary(latencies),
        "requests": [
            {
                **row,
                "latency_ms": _request_latency_ms(row),
            }
            for row in request_rows
        ],
    }


def _external_serving_summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    serving_start: dict[str, Any] | None = None
    serving_end: dict[str, Any] | None = None
    for event in events:
        metadata = _event_metadata(event)
        if event.get("event_type") == "workload_start" and metadata.get("scheduler"):
            serving_start = metadata
        elif (
            event.get("event_type") == "workload_end"
            and metadata.get("scheduler_reorder_count") is not None
        ):
            serving_end = metadata

    if serving_start is None and serving_end is None:
        return {}

    start = serving_start or {}
    end = serving_end or {}
    return {
        "scheduler": start.get("scheduler"),
        "decode_window_prefill_wait_sec": _metadata_float(
            start.get("decode_window_prefill_wait_sec")
        ),
        "work_conserving_admission": bool(start.get("work_conserving_admission", False)),
        "work_conserving_admission_mode": str(
            start.get("work_conserving_admission_mode", "any-delay")
        ),
        "request_count": _metadata_int(
            end.get("request_count"),
            fallback=start.get("request_count"),
        ),
        "completed_request_count": _metadata_int(end.get("completed_request_count")),
        "job_count": _metadata_int(end.get("job_count")),
        "successful_count": _metadata_int(end.get("successful_count")),
        "failed_count": _metadata_int(end.get("failed_count")),
        "scheduler_delay_ms_slept": _metadata_int(
            end.get("scheduler_delay_ms_slept")
        ),
        "scheduler_reorder_count": _metadata_int(end.get("scheduler_reorder_count")),
        "scheduler_delay_bypass_count": _metadata_int(
            end.get("scheduler_delay_bypass_count")
        ),
        "scheduler_work_conserving_admit_count": _metadata_int(
            end.get("scheduler_work_conserving_admit_count")
        ),
    }


def _gpu_environment_preflight_summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    for event in events:
        if event.get("event_type") != "gpu_environment_preflight":
            continue
        return _event_metadata(event)
    return {}


def _metadata_int(value: Any, *, fallback: Any = 0) -> int:
    raw_value = value if value is not None else fallback
    if raw_value is None:
        return 0
    return int(raw_value)


def _metadata_float(value: Any, *, fallback: Any = 0.0) -> float:
    raw_value = value if value is not None else fallback
    if raw_value is None:
        return 0.0
    return float(raw_value)


def _value_summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "avg": None,
            "p95": None,
            "p99": None,
        }
    ordered = sorted(values)
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "avg": sum(values) / len(values),
        "p95": _percentile_from_ordered(ordered, 0.95),
        "p99": _percentile_from_ordered(ordered, 0.99),
    }


def _percentile_from_ordered(ordered: list[float], percentile: float) -> float:
    index = min(len(ordered) - 1, int(round((len(ordered) - 1) * percentile)))
    return ordered[index]


def _request_latency_ms(row: dict[str, Any]) -> float | None:
    if row["start_ts_ns"] is None or row["end_ts_ns"] is None:
        return None
    return (int(row["end_ts_ns"]) - int(row["start_ts_ns"])) / 1_000_000.0


def _request_id_from_event(event: dict[str, Any]) -> str | None:
    metadata = _event_metadata(event)
    request_id = metadata.get("request_id")
    if isinstance(request_id, str) and request_id:
        return request_id
    label = metadata.get("label")
    if isinstance(label, str) and label.startswith("req") and "-" in label:
        return label.split("-", 1)[0]
    job_id = event.get("job_id")
    if isinstance(job_id, str) and job_id.startswith("req") and "-" in job_id:
        return job_id.split("-", 1)[0]
    return None


def _phase_type_from_event(event: dict[str, Any]) -> str | None:
    metadata = _event_metadata(event)
    phase_type = metadata.get("phase_type")
    if isinstance(phase_type, str) and phase_type:
        return phase_type
    workload_class = event.get("workload_class")
    if workload_class in {"prefill", "decode"}:
        return str(workload_class)
    label = metadata.get("label")
    if isinstance(label, str):
        if "-prefill-" in label:
            return "prefill"
        if "-decode-" in label:
            return "decode"
    job_id = event.get("job_id")
    if isinstance(job_id, str):
        if "-prefill-" in job_id:
            return "prefill"
        if "-decode-" in job_id:
            return "decode"
    return None


def _first_job_start_temp_c(
    samples: list[dict[str, Any]],
    events: list[dict[str, Any]],
    *,
    temp_field: str = "temperature_gpu_c",
) -> float | None:
    return _job_start_temp_c(
        samples,
        events,
        temp_field=temp_field,
        include_event=lambda _event: True,
    )


def _event_metadata(event: dict[str, Any]) -> dict[str, Any]:
    return _metadata_from_json(event.get("metadata_json"))


def _decision_metadata(decision: dict[str, Any]) -> dict[str, Any]:
    return _metadata_from_json(decision.get("metadata_json"))


def _metadata_from_json(raw_metadata: Any) -> dict[str, Any]:
    if not isinstance(raw_metadata, str) or not raw_metadata:
        return {}
    try:
        parsed = json.loads(raw_metadata)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _sample_metadata(sample: dict[str, Any]) -> dict[str, Any]:
    return _metadata_from_json(sample.get("raw_json"))


def _is_start_temperature_gate_sample(sample: dict[str, Any]) -> bool:
    value = _sample_metadata(sample).get("start_temperature_gate")
    return value is True or value == 1 or value == "true"


def _is_accepted_start_temperature_gate_sample(sample: dict[str, Any]) -> bool:
    value = _sample_metadata(sample).get("start_temperature_gate_accepted")
    return value is True or value == 1 or value == "true"


def _is_warmup_event(event: dict[str, Any]) -> bool:
    metadata = _event_metadata(event)
    if bool(metadata.get("warmup", False)):
        return True
    label = metadata.get("label")
    if isinstance(label, str) and "warm" in label.lower():
        return True
    job_id = event.get("job_id")
    return isinstance(job_id, str) and "warm" in job_id.lower()


def _first_post_warmup_start_temp_c(
    samples: list[dict[str, Any]],
    events: list[dict[str, Any]],
    *,
    temp_field: str = "temperature_gpu_c",
) -> float | None:
    return _job_start_temp_c(
        samples,
        events,
        temp_field=temp_field,
        include_event=lambda event: not _is_warmup_event(event),
    )


def _job_start_temp_c(
    samples: list[dict[str, Any]],
    events: list[dict[str, Any]],
    *,
    temp_field: str,
    include_event: Any,
) -> float | None:
    job_starts = [
        int(event["ts_ns"])
        for event in events
        if event.get("event_type") == "job_start"
        and event.get("ts_ns") is not None
        and include_event(event)
    ]
    if not job_starts:
        return None
    first_job_ts_ns = min(job_starts)
    temp_samples = sorted(
        [
            (int(sample["ts_ns"]), float(sample[temp_field]))
            for sample in samples
            if sample.get("ts_ns") is not None and sample.get(temp_field) is not None
        ],
        key=lambda point: point[0],
    )
    if not temp_samples:
        return None

    before_or_at = [point for point in temp_samples if point[0] <= first_job_ts_ns]
    if before_or_at:
        return before_or_at[-1][1]
    after = [point for point in temp_samples if point[0] >= first_job_ts_ns]
    if after:
        return after[0][1]
    return None


def _temperature_sample_at_event(
    samples: list[dict[str, Any]],
    event_ts_ns: int,
    *,
    temp_field: str = "temperature_gpu_c",
) -> dict[str, float | int | str] | None:
    temp_samples = sorted(
        [
            (int(sample["ts_ns"]), float(sample[temp_field]))
            for sample in samples
            if sample.get("ts_ns") is not None and sample.get(temp_field) is not None
        ],
        key=lambda point: point[0],
    )
    if not temp_samples:
        return None
    before_or_at = [point for point in temp_samples if point[0] <= event_ts_ns]
    if before_or_at:
        sample_ts_ns, temp_c = before_or_at[-1]
        return {
            "ts_ns": sample_ts_ns,
            "temperature_c": temp_c,
            "age_ms": (event_ts_ns - sample_ts_ns) / 1_000_000.0,
            "position": "before_or_at",
        }
    sample_ts_ns, temp_c = temp_samples[0]
    return {
        "ts_ns": sample_ts_ns,
        "temperature_c": temp_c,
        "age_ms": (event_ts_ns - sample_ts_ns) / 1_000_000.0,
        "position": "after",
    }


def _is_warmup_job_id(job_id: Any) -> bool:
    return isinstance(job_id, str) and "warm" in job_id.lower()


def _warmup_job_ids(events: list[dict[str, Any]]) -> set[str]:
    return {
        str(event["job_id"])
        for event in events
        if event.get("job_id") is not None and _is_warmup_event(event)
    }


def _decision_current_temp_c(decision: dict[str, Any]) -> float | None:
    metadata = _decision_metadata(decision)
    value = metadata.get("current_temp_c")
    return float(value) if value is not None else None


def _first_admission_decision_temp_c(
    decisions: list[dict[str, Any]],
    events: list[dict[str, Any]],
    *,
    include_warmup: bool,
    admitted_only: bool = False,
) -> float | None:
    warmup_ids = _warmup_job_ids(events)
    for decision in sorted(
        decisions,
        key=lambda row: (
            int(row["ts_ns"]) if row.get("ts_ns") is not None else 0,
            int(row["id"]) if row.get("id") is not None else 0,
        ),
    ):
        job_id = decision.get("job_id")
        if not include_warmup and (
            (job_id is not None and str(job_id) in warmup_ids)
            or _is_warmup_job_id(job_id)
        ):
            continue
        if admitted_only and decision.get("decision") != "admit":
            continue
        temp_c = _decision_current_temp_c(decision)
        if temp_c is not None:
            return temp_c
    return None


def _job_temperature_diagnostics(
    *,
    samples: list[dict[str, Any]],
    events: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    decisions_by_job: dict[str, list[dict[str, Any]]] = {}
    for decision in decisions:
        job_id = decision.get("job_id")
        if job_id is None:
            continue
        decisions_by_job.setdefault(str(job_id), []).append(decision)
    for job_decisions in decisions_by_job.values():
        job_decisions.sort(
            key=lambda row: (
                int(row["ts_ns"]) if row.get("ts_ns") is not None else 0,
                int(row["id"]) if row.get("id") is not None else 0,
            )
        )

    rows: list[dict[str, Any]] = []
    for event in events:
        if event.get("event_type") != "job_start":
            continue
        if _is_warmup_event(event):
            continue
        job_id = event.get("job_id")
        if job_id is None or event.get("ts_ns") is None:
            continue
        job_id_str = str(job_id)
        start_ts_ns = int(event["ts_ns"])
        matching_decision = _matching_decision_for_start(
            decisions_by_job.get(job_id_str, []),
            start_ts_ns,
        )
        metadata = _event_metadata(event)
        start_sample = _temperature_sample_at_event(samples, start_ts_ns)
        phase_key = metadata.get("label") or metadata.get("phase_key")
        if phase_key is None:
            phase_key = metadata.get("phase_type")
        row: dict[str, Any] = {
            "job_id": job_id_str,
            "workload_class": event.get("workload_class"),
            "phase_key": phase_key,
            "job_start_ts_ns": start_ts_ns,
            "job_start_temp_c": (
                start_sample["temperature_c"] if start_sample is not None else None
            ),
            "job_start_sample_age_ms": (
                start_sample["age_ms"] if start_sample is not None else None
            ),
            "job_start_sample_position": (
                start_sample["position"] if start_sample is not None else None
            ),
            "decision": None,
            "decision_reason": None,
            "decision_delay_ms": None,
            "decision_current_temp_c": None,
            "decision_to_start_ms": None,
        }
        if matching_decision is not None:
            decision_ts_ns = (
                int(matching_decision["ts_ns"])
                if matching_decision.get("ts_ns") is not None
                else None
            )
            row.update(
                {
                    "decision": matching_decision.get("decision"),
                    "decision_reason": matching_decision.get("reason"),
                    "decision_delay_ms": matching_decision.get("delay_ms"),
                    "decision_current_temp_c": _decision_current_temp_c(
                        matching_decision
                    ),
                    "decision_to_start_ms": (
                        (start_ts_ns - decision_ts_ns) / 1_000_000.0
                        if decision_ts_ns is not None
                        else None
                    ),
                }
            )
        rows.append(row)
    return rows


def _matching_decision_for_start(
    decisions: list[dict[str, Any]],
    start_ts_ns: int,
) -> dict[str, Any] | None:
    before_or_at = [
        decision
        for decision in decisions
        if decision.get("ts_ns") is not None and int(decision["ts_ns"]) <= start_ts_ns
    ]
    if before_or_at:
        return before_or_at[-1]
    return decisions[0] if decisions else None


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _average(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _group_average(group: list[dict[str, Any]], field: str) -> float | None:
    values = [
        value
        for value in (_optional_float(row.get(field)) for row in group)
        if value is not None
    ]
    return _average(values)


def _metadata_group_average(group: list[dict[str, Any]], field: str) -> float | None:
    values: list[float] = []
    for row in group:
        value = _optional_float(_decision_metadata(row).get(field))
        if value is not None:
            values.append(value)
    return _average(values)


def _controller_decision_summary(
    controller_decisions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for decision in controller_decisions:
        metadata = _decision_metadata(decision)
        key = (
            str(decision.get("decision") or ""),
            str(decision.get("reason") or ""),
            str(metadata.get("workload_class") or ""),
            str(metadata.get("phase_key") or ""),
        )
        grouped.setdefault(key, []).append(decision)

    rows: list[dict[str, Any]] = []
    for (decision_name, reason, workload_class, phase_key), group in grouped.items():
        delay_values = [
            int(value)
            for value in (row.get("delay_ms") for row in group)
            if value is not None
        ]
        rows.append(
            {
                "decision": decision_name,
                "reason": reason,
                "workload_class": workload_class,
                "phase_key": phase_key,
                "count": len(group),
                "total_delay_ms": sum(delay_values),
                "avg_delay_ms": _average([float(value) for value in delay_values]),
                "avg_current_temp_c": _metadata_group_average(group, "current_temp_c"),
                "avg_thermal_debt_c_s": _group_average(group, "thermal_debt_c_s"),
                "avg_recent_thermal_debt_c_s": _metadata_group_average(
                    group,
                    "recent_thermal_debt_c_s",
                ),
                "avg_recent_temperature_change_c": _metadata_group_average(
                    group,
                    "recent_temperature_change_c",
                ),
                "avg_current_temp_headroom_c": _metadata_group_average(
                    group,
                    "current_temp_headroom_c",
                ),
            }
        )
    rows.sort(
        key=lambda row: (
            -int(row["count"]),
            str(row["decision"]),
            str(row["reason"]),
            str(row["workload_class"]),
            str(row["phase_key"]),
        )
    )
    return rows


def _format_optional_float(value: Any) -> str:
    resolved = _optional_float(value)
    return "n/a" if resolved is None else f"{resolved:.3f}"


def _write_decision_summary_md(
    out_dir: Path,
    decision_summary: list[dict[str, Any]],
) -> None:
    lines = [
        "# Controller Decision Summary",
        "",
        "| Decision | Reason | Class | Phase | Count | Total delay ms | Avg delay ms | "
        "Avg temp C | Avg debt C*s | Avg recent debt C*s | Avg recent change C | "
        "Avg headroom C |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in decision_summary:
        lines.append(
            "| {decision} | {reason} | {workload_class} | {phase_key} | {count} | "
            "{total_delay_ms} | {avg_delay_ms} | {avg_current_temp_c} | "
            "{avg_thermal_debt_c_s} | {avg_recent_thermal_debt_c_s} | "
            "{avg_recent_temperature_change_c} | {avg_current_temp_headroom_c} |".format(
                decision=row["decision"],
                reason=row["reason"],
                workload_class=row["workload_class"],
                phase_key=row["phase_key"],
                count=row["count"],
                total_delay_ms=row["total_delay_ms"],
                avg_delay_ms=_format_optional_float(row["avg_delay_ms"]),
                avg_current_temp_c=_format_optional_float(row["avg_current_temp_c"]),
                avg_thermal_debt_c_s=_format_optional_float(
                    row["avg_thermal_debt_c_s"]
                ),
                avg_recent_thermal_debt_c_s=_format_optional_float(
                    row["avg_recent_thermal_debt_c_s"]
                ),
                avg_recent_temperature_change_c=_format_optional_float(
                    row["avg_recent_temperature_change_c"]
                ),
                avg_current_temp_headroom_c=_format_optional_float(
                    row["avg_current_temp_headroom_c"]
                ),
            )
        )
    (out_dir / "decision_summary.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def analyze_run(
    *,
    db_path: Path,
    run_id: str,
    out_dir: Path,
    debt_threshold_c: float = 75.0,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    with connect(db_path) as conn:
        resolved_run_id = resolve_run_id(conn, run_id)
        run = get_run(conn, resolved_run_id)
        raw_samples = fetch_gpu_samples(conn, resolved_run_id)
        workload_events = fetch_workload_events(conn, resolved_run_id)
        controller_decisions = fetch_controller_decisions(conn, resolved_run_id)

    start_gate_samples = [
        sample for sample in raw_samples if _is_start_temperature_gate_sample(sample)
    ]
    start_gate_sample_count = len(start_gate_samples)
    start_gate_accepted_sample_count = sum(
        1
        for sample in start_gate_samples
        if _is_accepted_start_temperature_gate_sample(sample)
    )
    samples = [
        sample
        for sample in raw_samples
        if not _is_start_temperature_gate_sample(sample)
    ]
    started_ns = int(run["started_at_ns"])
    ended_ns = int(run["ended_at_ns"]) if run["ended_at_ns"] is not None else None
    duration_sec = (
        (ended_ns - started_ns) / 1_000_000_000
        if ended_ns is not None
        else 0.0
    )
    throttle_reason_counts = _throttle_reason_counts(samples)
    throttle_sample_count = throttle_reason_counts["active"]
    throttle_thermal_sample_count = (
        throttle_reason_counts["hw_thermal"] + throttle_reason_counts["sw_thermal"]
    )
    throttle_power_sample_count = (
        throttle_reason_counts["sw_power_cap"] + throttle_reason_counts["hw_power_brake"]
    )
    delayed_decisions = [
        decision for decision in controller_decisions if decision.get("decision") == "delay"
    ]
    decision_summary = _controller_decision_summary(controller_decisions)
    job_temperature_diagnostics = _job_temperature_diagnostics(
        samples=samples,
        events=workload_events,
        decisions=controller_decisions,
    )
    latency_summary = _latency_summary(workload_events)
    external_llm_requests = _external_llm_request_summary(
        workload_events,
        duration_sec=duration_sec,
    )
    external_serving = _external_serving_summary(workload_events)
    gpu_environment_preflight = _gpu_environment_preflight_summary(workload_events)
    fingerprints = compute_fingerprints(samples=samples, events=workload_events)
    phase_fingerprints = compute_phase_fingerprints(
        samples=samples,
        events=workload_events,
    )

    summary: dict[str, Any] = {
        "run_id": resolved_run_id,
        "run_name": run["run_name"],
        "started_at": _iso_from_ns(started_ns),
        "ended_at": _iso_from_ns(ended_ns),
        "hostname": run["hostname"],
        "metrics": {
            "gpu_sample_count": len(samples),
            "raw_gpu_sample_count": len(raw_samples),
            "start_gate_sample_count": start_gate_sample_count,
            "start_gate_accepted_sample_count": start_gate_accepted_sample_count,
            "start_gate_temperature_gpu_c": numeric_summary(
                start_gate_samples,
                "temperature_gpu_c",
            ),
            "duration_sec": duration_sec,
            "temperature_gpu_c": numeric_summary(samples, "temperature_gpu_c"),
            "first_job_start_temp_c": _first_job_start_temp_c(samples, workload_events),
            "first_post_warmup_start_temp_c": _first_post_warmup_start_temp_c(
                samples,
                workload_events,
            ),
            "first_admission_decision_temp_c": _first_admission_decision_temp_c(
                controller_decisions,
                workload_events,
                include_warmup=True,
            ),
            "first_post_warmup_admission_decision_temp_c": (
                _first_admission_decision_temp_c(
                    controller_decisions,
                    workload_events,
                    include_warmup=False,
                )
            ),
            "first_admitted_decision_temp_c": _first_admission_decision_temp_c(
                controller_decisions,
                workload_events,
                include_warmup=True,
                admitted_only=True,
            ),
            "first_post_warmup_admitted_decision_temp_c": (
                _first_admission_decision_temp_c(
                    controller_decisions,
                    workload_events,
                    include_warmup=False,
                    admitted_only=True,
                )
            ),
            "power_draw_w": numeric_summary(samples, "power_draw_w"),
            "thermal_debt_c_s": thermal_debt_c_s(samples, threshold_c=debt_threshold_c),
            "thermal_debt_threshold_c": debt_threshold_c,
            "throttle_sample_count": throttle_sample_count,
            "throttle_thermal_sample_count": throttle_thermal_sample_count,
            "throttle_power_sample_count": throttle_power_sample_count,
            "throttle_hw_slowdown_sample_count": throttle_reason_counts["hw_slowdown"],
            "throttle_reason_counts": throttle_reason_counts,
            "workload_event_count": len(workload_events),
            "completed_job_count": latency_summary["count"],
            "latency_ms": latency_summary,
            "controller_decision_count": len(controller_decisions),
            "delayed_decision_count": len(delayed_decisions),
            "controller_delay_ms": sum(int(decision.get("delay_ms") or 0) for decision in delayed_decisions),
        },
        "fingerprints": fingerprints,
        "phase_fingerprints": phase_fingerprints,
        "decision_summary": decision_summary,
        "job_temperature_diagnostics": job_temperature_diagnostics,
        "external_llm_requests": external_llm_requests,
        "external_serving": external_serving,
        "gpu_environment_preflight": gpu_environment_preflight,
    }

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _write_summary_md(out_dir, summary)
    (out_dir / "fingerprints.json").write_text(
        json.dumps({"fingerprints": fingerprints}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (out_dir / "phase_fingerprints.json").write_text(
        json.dumps({"phase_fingerprints": phase_fingerprints}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (out_dir / "decision_summary.json").write_text(
        json.dumps({"decision_summary": decision_summary}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _write_decision_summary_md(out_dir, decision_summary)

    _plot_lines(
        samples=samples,
        fields=[
            ("temperature_gpu_c", "GPU"),
            ("temperature_memory_c", "memory"),
            ("temperature_hotspot_c", "hotspot"),
        ],
        title="GPU temperature",
        y_label="Temperature (C)",
        output_path=out_dir / "temperature.png",
        events=workload_events,
    )
    _plot_lines(
        samples=samples,
        fields=[("power_draw_w", "draw"), ("power_limit_w", "limit")],
        title="GPU power",
        y_label="Power (W)",
        output_path=out_dir / "power.png",
        events=workload_events,
    )
    _plot_lines(
        samples=samples,
        fields=[
            ("graphics_clock_mhz", "graphics"),
            ("sm_clock_mhz", "SM"),
            ("memory_clock_mhz", "memory"),
            ("video_clock_mhz", "video"),
        ],
        title="GPU clocks",
        y_label="Clock (MHz)",
        output_path=out_dir / "clocks.png",
        events=workload_events,
    )
    _plot_lines(
        samples=samples,
        fields=[("utilization_gpu_pct", "GPU"), ("utilization_memory_pct", "memory")],
        title="GPU utilization",
        y_label="Utilization (%)",
        output_path=out_dir / "utilization.png",
        events=workload_events,
    )
    _plot_thermal_debt(samples, debt_threshold_c, out_dir / "thermal_debt.png")
    _plot_throttle_reasons(samples, out_dir / "throttle_reasons.png")
    if latency_summary["count"]:
        _plot_latency(workload_events, started_ns, out_dir / "latency.png")

    return summary
