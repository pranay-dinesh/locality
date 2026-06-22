from __future__ import annotations

import json

from locality.analysis.fingerprints import compute_fingerprints, compute_phase_fingerprints


def test_compute_fingerprints_by_phase_and_class() -> None:
    samples = [
        {"ts_ns": 0, "temperature_gpu_c": 50.0, "power_draw_w": 100.0, "utilization_gpu_pct": 50.0},
        {"ts_ns": 1_000_000_000, "temperature_gpu_c": 52.0, "power_draw_w": 120.0, "utilization_gpu_pct": 70.0},
    ]
    events = [
        {
            "ts_ns": 0,
            "event_type": "phase_start",
            "workload_class": "matmul",
            "metadata_json": json.dumps({"phase": "matmul-0"}),
        },
        {"ts_ns": 100, "event_type": "job_end", "workload_class": "matmul", "job_id": "matmul-0-0", "latency_ms": 10.0},
        {"ts_ns": 200, "event_type": "job_end", "workload_class": "matmul", "job_id": "matmul-0-1", "latency_ms": 12.0},
        {
            "ts_ns": 1_000_000_000,
            "event_type": "phase_end",
            "workload_class": "matmul",
            "metadata_json": json.dumps({"phase": "matmul-0"}),
        },
    ]

    fingerprints = compute_fingerprints(samples=samples, events=events)

    assert len(fingerprints) == 1
    assert fingerprints[0]["workload_class"] == "matmul"
    assert fingerprints[0]["job_count"] == 2
    assert fingerprints[0]["max_temp_rise_c"] == 2.0
    assert fingerprints[0]["suggested_required_credit_c"] == 1.0


def test_compute_fingerprints_from_job_windows_without_phases() -> None:
    samples = [
        {"ts_ns": 0, "temperature_gpu_c": 50.0, "power_draw_w": 100.0, "utilization_gpu_pct": 40.0},
        {"ts_ns": 1_000_000_000, "temperature_gpu_c": 51.0, "power_draw_w": 110.0, "utilization_gpu_pct": 60.0},
        {"ts_ns": 2_000_000_000, "temperature_gpu_c": 53.0, "power_draw_w": 130.0, "utilization_gpu_pct": 70.0},
    ]
    events = [
        {"ts_ns": 0, "event_type": "job_start", "workload_class": "matmul", "job_id": "matmul-0"},
        {
            "ts_ns": 1_000_000_000,
            "event_type": "job_end",
            "workload_class": "matmul",
            "job_id": "matmul-0",
            "latency_ms": 1000.0,
        },
        {
            "ts_ns": 1_000_000_000,
            "event_type": "job_start",
            "workload_class": "matmul",
            "job_id": "matmul-1",
        },
        {
            "ts_ns": 2_000_000_000,
            "event_type": "job_end",
            "workload_class": "matmul",
            "job_id": "matmul-1",
            "latency_ms": 1000.0,
        },
    ]

    fingerprints = compute_fingerprints(samples=samples, events=events)

    assert len(fingerprints) == 1
    assert fingerprints[0]["workload_class"] == "matmul"
    assert fingerprints[0]["phase_count"] == 2
    assert fingerprints[0]["job_count"] == 2
    assert fingerprints[0]["avg_phase_duration_sec"] == 1.0
    assert fingerprints[0]["avg_temp_rise_c"] == 1.5
    assert fingerprints[0]["max_temp_rise_c"] == 2.0
    assert fingerprints[0]["p95_latency_ms"] == 1000.0
    assert fingerprints[0]["suggested_required_credit_c"] == 1.0


def test_compute_phase_fingerprints_groups_by_job_label() -> None:
    samples = [
        {"ts_ns": 0, "temperature_gpu_c": 50.0, "power_draw_w": 100.0},
        {"ts_ns": 1_000_000_000, "temperature_gpu_c": 55.0, "power_draw_w": 120.0},
        {"ts_ns": 2_000_000_000, "temperature_gpu_c": 53.0, "power_draw_w": 110.0},
        {"ts_ns": 3_000_000_000, "temperature_gpu_c": 54.0, "power_draw_w": 130.0},
    ]
    events = [
        {
            "ts_ns": 0,
            "event_type": "job_start",
            "workload_class": "matmul",
            "job_id": "matmul-base-0",
        },
        {
            "ts_ns": 2_000_000_000,
            "event_type": "job_end",
            "workload_class": "matmul",
            "job_id": "matmul-base-0",
            "latency_ms": 2000.0,
        },
        {
            "ts_ns": 2_000_000_000,
            "event_type": "job_start",
            "workload_class": "matmul",
            "job_id": "matmul-base-1",
        },
        {
            "ts_ns": 3_000_000_000,
            "event_type": "job_end",
            "workload_class": "matmul",
            "job_id": "matmul-base-1",
            "latency_ms": 1000.0,
        },
    ]

    fingerprints = compute_phase_fingerprints(samples=samples, events=events)

    assert len(fingerprints) == 1
    assert fingerprints[0]["phase_key"] == "matmul-base"
    assert fingerprints[0]["workload_class"] == "matmul"
    assert fingerprints[0]["job_count"] == 2
    assert fingerprints[0]["avg_start_temp_c"] == 51.5
    assert fingerprints[0]["avg_end_temp_c"] == 53.5
    assert fingerprints[0]["avg_peak_temp_c"] == 54.5
    assert fingerprints[0]["max_peak_temp_c"] == 55.0
    assert fingerprints[0]["avg_temp_rise_c"] == 2.0
    assert fingerprints[0]["max_temp_rise_c"] == 3.0
    assert fingerprints[0]["avg_peak_temp_rise_c"] == 3.0
    assert fingerprints[0]["max_peak_temp_rise_c"] == 5.0
