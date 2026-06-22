from __future__ import annotations

import json

import pytest

from locality.analysis.compare import compare_summaries


def _summary(
    run_id: str,
    jobs: int,
    duration: float,
    max_temp: float,
    first_job_start_temp: float = 50.0,
    first_post_warmup_start_temp: float | None = None,
    first_admission_decision_temp: float | None = None,
    first_post_warmup_admission_decision_temp: float | None = None,
    fingerprints: list[dict] | None = None,
    phase_fingerprints: list[dict] | None = None,
    llm_requests: dict | None = None,
    external_serving: dict | None = None,
    throttle_thermal_samples: int = 0,
    throttle_power_samples: int = 0,
    throttle_hw_slowdown_samples: int = 0,
) -> dict:
    post_warmup_start = (
        first_post_warmup_start_temp
        if first_post_warmup_start_temp is not None
        else first_job_start_temp
    )
    admission_temp = (
        first_admission_decision_temp
        if first_admission_decision_temp is not None
        else first_job_start_temp
    )
    post_warmup_admission_temp = (
        first_post_warmup_admission_decision_temp
        if first_post_warmup_admission_decision_temp is not None
        else post_warmup_start
    )
    summary = {
        "run_id": run_id,
        "run_name": run_id,
        "metrics": {
            "completed_job_count": jobs,
            "duration_sec": duration,
            "latency_ms": {"avg": 1.0, "p95": 2.0, "p99": 3.0},
            "temperature_gpu_c": {"avg": max_temp - 1, "max": max_temp},
            "first_job_start_temp_c": first_job_start_temp,
            "first_post_warmup_start_temp_c": post_warmup_start,
            "first_admission_decision_temp_c": admission_temp,
            "first_post_warmup_admission_decision_temp_c": (
                post_warmup_admission_temp
            ),
            "power_draw_w": {"avg": 100.0, "max": 120.0},
            "thermal_debt_c_s": 3.0,
            "thermal_debt_threshold_c": 65.0,
            "throttle_sample_count": 0,
            "throttle_thermal_sample_count": throttle_thermal_samples,
            "throttle_power_sample_count": throttle_power_samples,
            "throttle_hw_slowdown_sample_count": throttle_hw_slowdown_samples,
        },
    }
    if fingerprints is not None:
        summary["fingerprints"] = fingerprints
    if phase_fingerprints is not None:
        summary["phase_fingerprints"] = phase_fingerprints
    if llm_requests is not None:
        summary["external_llm_requests"] = llm_requests
    if external_serving is not None:
        summary["external_serving"] = external_serving
    return summary


def test_compare_summaries_writes_artifacts(tmp_path) -> None:
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    out = tmp_path / "compare"
    a.write_text(
        json.dumps(
            _summary(
                "a",
                10,
                5.0,
                60.0,
                fingerprints=[
                    {
                        "workload_class": "matmul",
                        "job_count": 4,
                        "p95_latency_ms": 5.0,
                        "avg_temp_rise_c": 2.0,
                        "max_temp_rise_c": 3.0,
                        "avg_power_w": 110.0,
                        "suggested_required_credit_c": 0.1,
                    }
                ],
                phase_fingerprints=[
                    {
                        "phase_key": "matmul-base",
                        "workload_class": "matmul",
                        "job_count": 1,
                        "avg_start_temp_c": 50.0,
                        "avg_end_temp_c": 54.0,
                        "avg_peak_temp_c": 55.0,
                        "max_peak_temp_c": 55.0,
                        "avg_temp_rise_c": 4.0,
                        "max_temp_rise_c": 4.0,
                        "avg_peak_temp_rise_c": 5.0,
                        "max_peak_temp_rise_c": 5.0,
                        "avg_power_w": 120.0,
                        "p95_latency_ms": 5.0,
                    }
                ],
            )
        ),
        encoding="utf-8",
    )
    b.write_text(
        json.dumps(
            _summary(
                "b",
                8,
                5.0,
                58.0,
                fingerprints=[
                    {
                        "workload_class": "matmul",
                        "job_count": 5,
                        "p95_latency_ms": 4.0,
                        "avg_temp_rise_c": 1.0,
                        "max_temp_rise_c": 2.0,
                        "avg_power_w": 90.0,
                        "suggested_required_credit_c": 0.2,
                    }
                ],
                phase_fingerprints=[
                    {
                        "phase_key": "matmul-base",
                        "workload_class": "matmul",
                        "job_count": 1,
                        "avg_start_temp_c": 49.0,
                        "avg_end_temp_c": 51.0,
                        "avg_peak_temp_c": 52.0,
                        "max_peak_temp_c": 52.0,
                        "avg_temp_rise_c": 2.0,
                        "max_temp_rise_c": 2.0,
                        "avg_peak_temp_rise_c": 3.0,
                        "max_peak_temp_rise_c": 3.0,
                        "avg_power_w": 80.0,
                        "p95_latency_ms": 4.0,
                    }
                ],
            )
        ),
        encoding="utf-8",
    )

    rows = compare_summaries(
        summary_specs=[f"a={a}", f"b={b}"],
        out_dir=out,
        reference_label="a",
    )

    assert rows[0]["jobs_per_sec"] == 2.0
    assert rows[0]["throttle_thermal_sample_count"] == 0
    assert (out / "comparison.json").exists()
    assert (out / "comparison.md").exists()
    assert (out / "class_aggregate.md").exists()
    assert (out / "phase_aggregate.md").exists()
    assert (out / "paired_summary.md").exists()
    assert (out / "paired_start_matched_summary.md").exists()
    assert (out / "paired_class_summary.md").exists()
    assert (out / "jobs_per_sec.png").exists()

    comparison = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    assert comparison["class_aggregate"][0]["workload_class"] == "matmul"
    assert comparison["class_aggregate"][1]["job_count_retention_vs_first_mean"] == 1.25
    assert comparison["class_aggregate"][1]["job_count_delta_vs_reference_pct"] == 25.0
    assert comparison["aggregate"][1]["jobs_per_sec_delta_vs_reference_pct"] == pytest.approx(
        -20.0
    )
    assert comparison["aggregate"][0]["first_job_start_temp_c_mean"] == 50.0
    assert comparison["aggregate"][0]["first_post_warmup_start_temp_c_mean"] == 50.0
    assert comparison["paired_vs_reference"][1]["first_job_start_temp_delta_c"] == 0.0
    assert (
        comparison["paired_vs_reference"][1][
            "first_post_warmup_start_temp_delta_c"
        ]
        == 0.0
    )
    assert comparison["paired_summary"][1]["jobs_per_sec_delta_pct_mean"] == pytest.approx(
        -20.0
    )
    assert comparison["paired_summary"][1]["one_sided_sign_p"] == 1.0
    assert comparison["paired_start_matched_summary"][4][
        "jobs_per_sec_delta_pct_mean"
    ] == pytest.approx(-20.0)
    assert comparison["class_paired_summary"][1]["job_count_delta_pct_mean"] == 25.0
    assert comparison["class_paired_summary"][1]["one_sided_sign_p"] == 0.5
    assert comparison["phase_aggregate"][1]["phase_key"] == "matmul-base"
    assert comparison["phase_aggregate"][1]["avg_temp_rise_c_delta_vs_reference"] == -2.0
    assert comparison["phase_aggregate"][1]["avg_peak_temp_c_delta_vs_reference"] == -3.0
    assert comparison["phase_aggregate"][1]["avg_power_w_delta_vs_reference"] == -40.0


def test_compare_summaries_reports_external_llm_request_metrics(tmp_path) -> None:
    ref = tmp_path / "ref.json"
    candidate = tmp_path / "candidate.json"
    out = tmp_path / "compare-llm"
    ref.write_text(
        json.dumps(
            _summary(
                "ref",
                7,
                10.0,
                56.0,
                llm_requests={
                    "request_count": 3,
                    "completed_request_count": 3,
                    "requests_per_sec": 0.3,
                    "latency_ms": {"avg": 5.0, "p95": 6.0, "p99": 7.0},
                    "requests": [],
                },
            )
        ),
        encoding="utf-8",
    )
    candidate.write_text(
        json.dumps(
            _summary(
                "candidate",
                9,
                12.0,
                55.0,
                llm_requests={
                    "request_count": 3,
                    "completed_request_count": 3,
                    "requests_per_sec": 0.25,
                    "latency_ms": {"avg": 7.0, "p95": 8.0, "p99": 9.0},
                    "requests": [],
                },
            )
        ),
        encoding="utf-8",
    )

    rows = compare_summaries(
        summary_specs=[f"ref={ref}", f"candidate={candidate}"],
        out_dir=out,
        reference_label="ref",
    )
    comparison = json.loads((out / "comparison.json").read_text(encoding="utf-8"))

    assert rows[1]["llm_requests_per_sec"] == 0.25
    assert rows[1]["llm_request_p99_latency_ms"] == 9.0
    assert comparison["aggregate"][1]["llm_request_p99_latency_ms_mean"] == 9.0
    assert rows[1]["joules_per_llm_request_estimate"] == pytest.approx(400.0)
    assert comparison["aggregate"][1][
        "llm_requests_per_sec_delta_vs_reference_pct"
    ] == pytest.approx(-16.6666666667)
    comparison_md = (out / "comparison.md").read_text(encoding="utf-8")
    assert "LLM req/sec" in comparison_md
    assert "p99 req ms" in comparison_md
    assert "First admitted C" in comparison_md


def test_compare_summaries_reports_external_serving_scheduler_metrics(tmp_path) -> None:
    ref = tmp_path / "ref.json"
    candidate = tmp_path / "candidate.json"
    out = tmp_path / "compare-serving"
    ref.write_text(
        json.dumps(
            _summary(
                "ref",
                7,
                10.0,
                56.0,
                external_serving={
                    "scheduler": "fifo",
                    "decode_window_prefill_wait_sec": 0.0,
                    "work_conserving_admission": False,
                    "work_conserving_admission_mode": "any-delay",
                    "request_count": 3,
                    "completed_request_count": 3,
                    "scheduler_reorder_count": 0,
                    "scheduler_delay_bypass_count": 0,
                    "scheduler_delay_ms_slept": 0,
                    "scheduler_work_conserving_admit_count": 0,
                },
            )
        ),
        encoding="utf-8",
    )
    candidate.write_text(
        json.dumps(
            _summary(
                "candidate",
                7,
                10.0,
                55.0,
                external_serving={
                    "scheduler": "decode-window",
                    "decode_window_prefill_wait_sec": 0.75,
                    "work_conserving_admission": True,
                    "work_conserving_admission_mode": "soft-delay",
                    "request_count": 3,
                    "completed_request_count": 3,
                    "scheduler_reorder_count": 2,
                    "scheduler_delay_bypass_count": 1,
                    "scheduler_delay_ms_slept": 250,
                    "scheduler_work_conserving_admit_count": 1,
                },
            )
        ),
        encoding="utf-8",
    )

    rows = compare_summaries(
        summary_specs=[f"fifo={ref}", f"phase={candidate}"],
        out_dir=out,
        reference_label="fifo",
    )
    comparison = json.loads((out / "comparison.json").read_text(encoding="utf-8"))

    assert rows[1]["external_serving_scheduler"] == "decode-window"
    assert rows[1]["external_serving_decode_window_prefill_wait_sec"] == 0.75
    assert rows[1]["external_serving_work_conserving_admission"] is True
    assert rows[1]["external_serving_work_conserving_admission_mode"] == "soft-delay"
    assert rows[1]["external_serving_scheduler_reorder_count"] == 2
    assert rows[1]["external_serving_scheduler_delay_bypass_count"] == 1
    assert rows[1]["external_serving_scheduler_work_conserving_admit_count"] == 1
    assert comparison["aggregate"][1]["external_serving_schedulers"] == [
        "decode-window"
    ]
    assert (
        comparison["aggregate"][1][
            "external_serving_decode_window_prefill_wait_sec_mean"
        ]
        == 0.75
    )
    assert (
        comparison["aggregate"][1][
            "external_serving_scheduler_delay_bypass_count_mean"
        ]
        == 1.0
    )
    assert (
        comparison["aggregate"][1][
            "external_serving_scheduler_work_conserving_admit_count_mean"
        ]
        == 1.0
    )
    assert (
        comparison["aggregate"][1][
            "external_serving_scheduler_delay_ms_slept_mean"
        ]
        == 250.0
    )
    comparison_md = (out / "comparison.md").read_text(encoding="utf-8")
    assert "Decode wait s" in comparison_md
    assert "WC admits" in comparison_md
    assert "WC mode" in comparison_md
    assert "Reorders" in comparison_md


def test_start_matched_summary_filters_by_first_job_temperature(tmp_path) -> None:
    specs = []
    pairs = [
        ("a", 45.0, 110, 45.5),
        ("b", 45.0, 120, 46.5),
    ]
    for index, (run_suffix, ref_start, candidate_jobs, candidate_start) in enumerate(pairs):
        ref = tmp_path / f"ref_{run_suffix}.json"
        candidate = tmp_path / f"candidate_{run_suffix}.json"
        ref.write_text(
            json.dumps(_summary(f"ref_{index}", 100, 10.0, 60.0, ref_start)),
            encoding="utf-8",
        )
        candidate.write_text(
            json.dumps(
                _summary(
                    f"candidate_{index}",
                    candidate_jobs,
                    10.0,
                    60.0,
                    candidate_start,
                )
            ),
            encoding="utf-8",
        )
        specs.extend([f"ref={ref}", f"candidate={candidate}"])

    out = tmp_path / "compare"
    compare_summaries(summary_specs=specs, out_dir=out, reference_label="ref")

    comparison = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    candidate_rows = [
        row
        for row in comparison["paired_start_matched_summary"]
        if row["label"] == "candidate"
    ]

    assert candidate_rows[0]["max_start_temp_delta_c"] == 0.0
    assert candidate_rows[0]["n"] == 0
    assert candidate_rows[1]["max_start_temp_delta_c"] == 1.0
    assert candidate_rows[1]["n"] == 1
    assert candidate_rows[1]["jobs_per_sec_delta_pct_mean"] == pytest.approx(10.0)
    assert candidate_rows[2]["max_start_temp_delta_c"] == 2.0
    assert candidate_rows[2]["n"] == 2
    assert candidate_rows[2]["jobs_per_sec_delta_pct_mean"] == pytest.approx(15.0)


def test_post_warmup_start_matched_summary_filters_by_post_warmup_temperature(
    tmp_path,
) -> None:
    specs = []
    pairs = [
        ("a", 45.0, 55.0, 110, 55.5),
        ("b", 45.0, 55.0, 120, 57.5),
    ]
    for index, (
        run_suffix,
        first_start,
        ref_post_warmup_start,
        candidate_jobs,
        candidate_post_warmup_start,
    ) in enumerate(pairs):
        ref = tmp_path / f"ref_{run_suffix}.json"
        candidate = tmp_path / f"candidate_{run_suffix}.json"
        ref.write_text(
            json.dumps(
                _summary(
                    f"ref_{index}",
                    100,
                    10.0,
                    60.0,
                    first_start,
                    ref_post_warmup_start,
                )
            ),
            encoding="utf-8",
        )
        candidate.write_text(
            json.dumps(
                _summary(
                    f"candidate_{index}",
                    candidate_jobs,
                    10.0,
                    60.0,
                    first_start,
                    candidate_post_warmup_start,
                )
            ),
            encoding="utf-8",
        )
        specs.extend([f"ref={ref}", f"candidate={candidate}"])

    out = tmp_path / "compare"
    compare_summaries(summary_specs=specs, out_dir=out, reference_label="ref")

    comparison = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    candidate_rows = [
        row
        for row in comparison["paired_post_warmup_start_matched_summary"]
        if row["label"] == "candidate"
    ]

    assert (out / "paired_post_warmup_start_matched_summary.md").exists()
    assert candidate_rows[0]["max_start_temp_delta_c"] == 0.0
    assert candidate_rows[0]["n"] == 0
    assert candidate_rows[1]["max_start_temp_delta_c"] == 1.0
    assert candidate_rows[1]["n"] == 1
    assert candidate_rows[1]["jobs_per_sec_delta_pct_mean"] == pytest.approx(10.0)
    assert candidate_rows[2]["max_start_temp_delta_c"] == 2.0
    assert candidate_rows[2]["n"] == 1


def test_admission_start_matched_summary_uses_pre_delay_controller_temperature(
    tmp_path,
) -> None:
    ref = tmp_path / "ref.json"
    candidate = tmp_path / "candidate.json"
    ref.write_text(
        json.dumps(
            _summary(
                "ref",
                100,
                10.0,
                60.0,
                first_job_start_temp=56.0,
                first_post_warmup_start_temp=55.0,
                first_admission_decision_temp=58.0,
                first_post_warmup_admission_decision_temp=57.0,
            )
        ),
        encoding="utf-8",
    )
    candidate.write_text(
        json.dumps(
            _summary(
                "candidate",
                97,
                10.0,
                59.0,
                first_job_start_temp=43.0,
                first_post_warmup_start_temp=43.0,
                first_admission_decision_temp=58.0,
                first_post_warmup_admission_decision_temp=57.5,
            )
        ),
        encoding="utf-8",
    )
    out = tmp_path / "compare"

    compare_summaries(
        summary_specs=[f"ref={ref}", f"candidate={candidate}"],
        out_dir=out,
        reference_label="ref",
    )

    comparison = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    job_start_rows = [
        row
        for row in comparison["paired_start_matched_summary"]
        if row["label"] == "candidate"
    ]
    admission_rows = [
        row
        for row in comparison["paired_admission_start_matched_summary"]
        if row["label"] == "candidate"
    ]
    post_warmup_admission_rows = [
        row
        for row in comparison["paired_post_warmup_admission_start_matched_summary"]
        if row["label"] == "candidate"
    ]

    assert (out / "paired_admission_start_matched_summary.md").exists()
    assert (out / "paired_post_warmup_admission_start_matched_summary.md").exists()
    assert job_start_rows[2]["n"] == 0
    assert admission_rows[0]["n"] == 1
    assert admission_rows[0]["jobs_per_sec_delta_pct_mean"] == pytest.approx(-3.0)
    assert post_warmup_admission_rows[1]["n"] == 1
    assert comparison["paired_vs_reference"][1][
        "first_admission_decision_temp_delta_c"
    ] == 0.0


def test_paired_summary_formats_small_nonzero_p_values(tmp_path) -> None:
    specs = []
    for index in range(15):
        ref = tmp_path / f"ref_{index}.json"
        candidate = tmp_path / f"candidate_{index}.json"
        ref.write_text(
            json.dumps(_summary(f"ref_{index}", 100, 10.0, 60.0)),
            encoding="utf-8",
        )
        candidate.write_text(
            json.dumps(_summary(f"candidate_{index}", 110, 10.0, 60.0)),
            encoding="utf-8",
        )
        specs.extend([f"ref={ref}", f"candidate={candidate}"])

    out = tmp_path / "compare"
    compare_summaries(summary_specs=specs, out_dir=out, reference_label="ref")

    paired_summary = (out / "paired_summary.md").read_text(encoding="utf-8")
    assert "<0.0001" in paired_summary
