from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from typing import Any, cast


@dataclass(frozen=True, slots=True)
class ThermalFingerprint:
    workload_class: str
    phase_count: int
    job_count: int
    avg_phase_duration_sec: float | None
    avg_temp_rise_c: float | None
    max_temp_rise_c: float | None
    avg_power_w: float | None
    avg_gpu_utilization_pct: float | None
    p95_latency_ms: float | None
    suggested_required_credit_c: float


@dataclass(frozen=True, slots=True)
class PhaseThermalFingerprint:
    phase_key: str
    workload_class: str
    job_count: int
    avg_start_temp_c: float | None
    avg_end_temp_c: float | None
    avg_peak_temp_c: float | None
    max_peak_temp_c: float | None
    avg_temp_rise_c: float | None
    max_temp_rise_c: float | None
    avg_peak_temp_rise_c: float | None
    max_peak_temp_rise_c: float | None
    avg_power_w: float | None
    p95_latency_ms: float | None


def _loads(value: Any) -> dict[str, Any]:
    if not value:
        return {}
    if isinstance(value, dict):
        return cast(dict[str, Any], value)
    loaded = json.loads(str(value))
    return cast(dict[str, Any], loaded) if isinstance(loaded, dict) else {}


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((len(ordered) - 1) * 0.95)))
    return ordered[index]


def _avg(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _samples_in_window(
    samples: list[dict[str, Any]],
    start_ns: int,
    end_ns: int,
) -> list[dict[str, Any]]:
    return [sample for sample in samples if start_ns <= int(sample["ts_ns"]) <= end_ns]


def _phase_key(job_id: Any) -> str:
    job_id_text = str(job_id or "")
    return job_id_text.rsplit("-", 1)[0] if "-" in job_id_text else job_id_text


def _job_counts_by_phase(events: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for event in events:
        if event.get("event_type") != "job_end":
            continue
        phase_name = _phase_key(event.get("job_id"))
        counts[phase_name] = counts.get(phase_name, 0) + 1
    return counts


def _new_group() -> dict[str, list[float] | int]:
    return {
        "phase_durations": [],
        "temp_rises": [],
        "avg_powers": [],
        "avg_utils": [],
        "jobs_per_phase": [],
        "phase_count": 0,
    }


def _append_window(
    *,
    group: dict[str, list[float] | int],
    samples: list[dict[str, Any]],
    start_ns: int,
    end_ns: int,
    jobs_in_window: float,
) -> None:
    window_samples = _samples_in_window(samples, start_ns, end_ns)
    group["phase_count"] = cast(int, group["phase_count"]) + 1
    group["phase_durations"].append(max(0.0, (end_ns - start_ns) / 1_000_000_000))  # type: ignore[union-attr]
    group["jobs_per_phase"].append(jobs_in_window)  # type: ignore[union-attr]

    temps = [
        float(sample["temperature_gpu_c"])
        for sample in window_samples
        if sample.get("temperature_gpu_c") is not None
    ]
    if len(temps) >= 2:
        group["temp_rises"].append(temps[-1] - temps[0])  # type: ignore[union-attr]

    powers = [
        float(sample["power_draw_w"])
        for sample in window_samples
        if sample.get("power_draw_w") is not None
    ]
    if powers:
        group["avg_powers"].append(sum(powers) / len(powers))  # type: ignore[union-attr]

    utils = [
        float(sample["utilization_gpu_pct"])
        for sample in window_samples
        if sample.get("utilization_gpu_pct") is not None
    ]
    if utils:
        group["avg_utils"].append(sum(utils) / len(utils))  # type: ignore[union-attr]


def compute_fingerprints(
    *,
    samples: list[dict[str, Any]],
    events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compute thermal fingerprints by workload class.

    A thermal fingerprint is a compact summary of how a workload class changes
    temperature, power, utilization, and service latency. It is deliberately
    statistical and offline: later policies can use it to translate a job class
    into required thermal credit.
    """

    phase_starts: list[dict[str, Any]] = []
    phases: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for event in events:
        event_type = event.get("event_type")
        if event_type == "phase_start":
            phase_starts.append(event)
        elif event_type == "phase_end" and phase_starts:
            phases.append((phase_starts.pop(), event))

    jobs_by_class: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        if event.get("event_type") == "job_end" and event.get("workload_class"):
            jobs_by_class.setdefault(str(event["workload_class"]), []).append(event)

    job_counts_by_phase = _job_counts_by_phase(events)
    grouped: dict[str, dict[str, list[float] | int]] = {}
    classes_with_phase_windows: set[str] = set()

    for start, end in phases:
        workload_class = start.get("workload_class")
        if not workload_class or workload_class == "idle":
            continue
        class_name = str(workload_class)
        classes_with_phase_windows.add(class_name)
        group = grouped.setdefault(class_name, _new_group())

        start_ns = int(start["ts_ns"])
        end_ns = int(end["ts_ns"])
        metadata = _loads(start.get("metadata_json"))
        phase_name = str(metadata.get("phase") or "")
        _append_window(
            group=group,
            samples=samples,
            start_ns=start_ns,
            end_ns=end_ns,
            jobs_in_window=float(job_counts_by_phase.get(phase_name, 0)),
        )

    job_starts_by_id = {
        str(event.get("job_id")): event
        for event in events
        if event.get("event_type") == "job_start" and event.get("job_id") is not None
    }
    for workload_class, jobs in jobs_by_class.items():
        if workload_class in classes_with_phase_windows or workload_class == "idle":
            continue
        group = grouped.setdefault(workload_class, _new_group())
        for job in jobs:
            job_id = job.get("job_id")
            job_start = job_starts_by_id.get(str(job_id))
            if job_start is None:
                continue
            start_ns = int(job_start["ts_ns"])
            end_ns = int(job["ts_ns"])
            if end_ns < start_ns:
                continue
            _append_window(
                group=group,
                samples=samples,
                start_ns=start_ns,
                end_ns=end_ns,
                jobs_in_window=1.0,
            )

    fingerprints: list[ThermalFingerprint] = []
    for workload_class, group in grouped.items():
        phase_count = cast(int, group["phase_count"])
        jobs = jobs_by_class.get(workload_class, [])
        latencies = [
            float(job["latency_ms"])
            for job in jobs
            if job.get("latency_ms") is not None
        ]
        temp_rises = list(group["temp_rises"])  # type: ignore[arg-type]
        jobs_per_phase = [value for value in list(group["jobs_per_phase"]) if value > 0]  # type: ignore[arg-type]
        max_temp_rise = max(temp_rises) if temp_rises else None
        avg_jobs_per_phase = _avg(jobs_per_phase)
        suggested_credit = 0.0
        if max_temp_rise is not None and avg_jobs_per_phase:
            suggested_credit = max(0.0, min(1.0, max_temp_rise / avg_jobs_per_phase))

        fingerprints.append(
            ThermalFingerprint(
                workload_class=workload_class,
                phase_count=phase_count,
                job_count=len(jobs),
                avg_phase_duration_sec=_avg(list(group["phase_durations"])),  # type: ignore[arg-type]
                avg_temp_rise_c=_avg(temp_rises),
                max_temp_rise_c=max_temp_rise,
                avg_power_w=_avg(list(group["avg_powers"])),  # type: ignore[arg-type]
                avg_gpu_utilization_pct=_avg(list(group["avg_utils"])),  # type: ignore[arg-type]
                p95_latency_ms=_p95(latencies),
                suggested_required_credit_c=suggested_credit,
            )
        )

    return [
        asdict(fingerprint)
        for fingerprint in sorted(fingerprints, key=lambda item: item.workload_class)
    ]


def compute_phase_fingerprints(
    *,
    samples: list[dict[str, Any]],
    events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compute thermal fingerprints for each job-id phase key."""

    job_starts_by_id = {
        str(event.get("job_id")): event
        for event in events
        if event.get("event_type") == "job_start" and event.get("job_id") is not None
    }
    grouped: dict[tuple[str, str], dict[str, list[float] | int]] = {}

    for event in events:
        if event.get("event_type") != "job_end":
            continue
        job_id = event.get("job_id")
        workload_class = event.get("workload_class")
        if job_id is None or not workload_class:
            continue
        job_start = job_starts_by_id.get(str(job_id))
        if job_start is None:
            continue
        start_ns = int(job_start["ts_ns"])
        end_ns = int(event["ts_ns"])
        if end_ns < start_ns:
            continue

        phase_key = _phase_key(job_id)
        group = grouped.setdefault(
            (phase_key, str(workload_class)),
            {
                "job_count": 0,
                "start_temps": [],
                "end_temps": [],
                "peak_temps": [],
                "temp_rises": [],
                "peak_temp_rises": [],
                "avg_powers": [],
                "latencies": [],
            },
        )
        group["job_count"] = cast(int, group["job_count"]) + 1
        window_samples = _samples_in_window(samples, start_ns, end_ns)
        temps = [
            float(sample["temperature_gpu_c"])
            for sample in window_samples
            if sample.get("temperature_gpu_c") is not None
        ]
        if len(temps) >= 2:
            group["start_temps"].append(temps[0])  # type: ignore[union-attr]
            group["end_temps"].append(temps[-1])  # type: ignore[union-attr]
            group["peak_temps"].append(max(temps))  # type: ignore[union-attr]
            group["temp_rises"].append(temps[-1] - temps[0])  # type: ignore[union-attr]
            group["peak_temp_rises"].append(max(temps) - temps[0])  # type: ignore[union-attr]

        powers = [
            float(sample["power_draw_w"])
            for sample in window_samples
            if sample.get("power_draw_w") is not None
        ]
        if powers:
            group["avg_powers"].append(sum(powers) / len(powers))  # type: ignore[union-attr]
        if event.get("latency_ms") is not None:
            group["latencies"].append(float(event["latency_ms"]))  # type: ignore[union-attr]

    fingerprints: list[PhaseThermalFingerprint] = []
    for (phase_key, workload_class), group in grouped.items():
        start_temps = list(group["start_temps"])  # type: ignore[arg-type]
        end_temps = list(group["end_temps"])  # type: ignore[arg-type]
        peak_temps = list(group["peak_temps"])  # type: ignore[arg-type]
        temp_rises = list(group["temp_rises"])  # type: ignore[arg-type]
        peak_temp_rises = list(group["peak_temp_rises"])  # type: ignore[arg-type]
        fingerprints.append(
            PhaseThermalFingerprint(
                phase_key=phase_key,
                workload_class=workload_class,
                job_count=cast(int, group["job_count"]),
                avg_start_temp_c=_avg(start_temps),
                avg_end_temp_c=_avg(end_temps),
                avg_peak_temp_c=_avg(peak_temps),
                max_peak_temp_c=max(peak_temps) if peak_temps else None,
                avg_temp_rise_c=_avg(temp_rises),
                max_temp_rise_c=max(temp_rises) if temp_rises else None,
                avg_peak_temp_rise_c=_avg(peak_temp_rises),
                max_peak_temp_rise_c=max(peak_temp_rises)
                if peak_temp_rises
                else None,
                avg_power_w=_avg(list(group["avg_powers"])),  # type: ignore[arg-type]
                p95_latency_ms=_p95(list(group["latencies"])),  # type: ignore[arg-type]
            )
        )

    return [
        asdict(fingerprint)
        for fingerprint in sorted(
            fingerprints,
            key=lambda item: (item.workload_class, item.phase_key),
        )
    ]
