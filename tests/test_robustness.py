from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from locality.analysis.robustness import summarize_comparisons
from locality.cli import app


def _comparison(
    *,
    paired_mean: float,
    paired_n: int,
    win_count: int,
    sign_p: float,
    debt_delta: float,
    joules_delta: float,
    reference_max_temp: float,
    candidate_max_temp: float,
    first_matched_mean: float,
    first_matched_n: int,
    post_warmup_mean: float,
    post_warmup_n: int,
    admission_mean: float | None = None,
    admission_n: int | None = None,
    post_warmup_admission_mean: float | None = None,
    post_warmup_admission_n: int | None = None,
) -> dict:
    resolved_admission_mean = (
        admission_mean if admission_mean is not None else first_matched_mean
    )
    resolved_admission_n = admission_n if admission_n is not None else first_matched_n
    resolved_post_warmup_admission_mean = (
        post_warmup_admission_mean
        if post_warmup_admission_mean is not None
        else post_warmup_mean
    )
    resolved_post_warmup_admission_n = (
        post_warmup_admission_n
        if post_warmup_admission_n is not None
        else post_warmup_n
    )
    return {
        "reference_label": "reactive60",
        "aggregate": [
            {
                "label": "reactive60",
                "max_temp_c_mean": reference_max_temp,
            },
            {
                "label": "candidate",
                "jobs_per_sec_delta_vs_reference_pct": paired_mean,
                "thermal_debt_delta_vs_reference_c_s": debt_delta,
                "joules_per_job_delta_vs_reference_pct": joules_delta,
                "max_temp_c_mean": candidate_max_temp,
            },
        ],
        "paired_summary": [
            {
                "label": "candidate",
                "n": paired_n,
                "jobs_per_sec_delta_pct_mean": paired_mean,
                "jobs_per_sec_delta_pct_stdev": 0.1,
                "win_count": win_count,
                "win_rate": win_count / paired_n,
                "one_sided_sign_p": sign_p,
            }
        ],
        "paired_start_matched_summary": [
            {
                "label": "candidate",
                "max_start_temp_delta_c": 2.0,
                "n": first_matched_n,
                "jobs_per_sec_delta_pct_mean": first_matched_mean,
                "thermal_debt_delta_c_s_mean": debt_delta,
                "joules_per_job_delta_pct_mean": joules_delta,
            }
        ],
        "paired_post_warmup_start_matched_summary": [
            {
                "label": "candidate",
                "max_start_temp_delta_c": 2.0,
                "n": post_warmup_n,
                "jobs_per_sec_delta_pct_mean": post_warmup_mean,
                "thermal_debt_delta_c_s_mean": debt_delta,
                "joules_per_job_delta_pct_mean": joules_delta,
            }
        ],
        "paired_admission_start_matched_summary": [
            {
                "label": "candidate",
                "max_start_temp_delta_c": 2.0,
                "n": resolved_admission_n,
                "jobs_per_sec_delta_pct_mean": resolved_admission_mean,
                "thermal_debt_delta_c_s_mean": debt_delta,
                "joules_per_job_delta_pct_mean": joules_delta,
            }
        ],
        "paired_post_warmup_admission_start_matched_summary": [
            {
                "label": "candidate",
                "max_start_temp_delta_c": 2.0,
                "n": resolved_post_warmup_admission_n,
                "jobs_per_sec_delta_pct_mean": resolved_post_warmup_admission_mean,
                "thermal_debt_delta_c_s_mean": debt_delta,
                "joules_per_job_delta_pct_mean": joules_delta,
            }
        ],
    }


def _write_comparison(path: Path, data: dict) -> Path:
    path.mkdir(parents=True)
    comparison_path = path / "comparison.json"
    comparison_path.write_text(json.dumps(data), encoding="utf-8")
    return comparison_path


def test_summarize_comparisons_ranks_policy_robustness(tmp_path: Path) -> None:
    report_a = tmp_path / "report_a"
    report_b = tmp_path / "report_b"
    _write_comparison(
        report_a,
        _comparison(
            paired_mean=1.0,
            paired_n=3,
            win_count=3,
            sign_p=0.125,
            debt_delta=-1.0,
            joules_delta=-0.5,
            reference_max_temp=61.0,
            candidate_max_temp=60.0,
            first_matched_mean=0.8,
            first_matched_n=2,
            post_warmup_mean=0.7,
            post_warmup_n=2,
            admission_mean=1.4,
            admission_n=3,
            post_warmup_admission_mean=1.1,
            post_warmup_admission_n=2,
        ),
    )
    _write_comparison(
        report_b,
        _comparison(
            paired_mean=-0.5,
            paired_n=2,
            win_count=1,
            sign_p=0.75,
            debt_delta=2.0,
            joules_delta=0.1,
            reference_max_temp=61.0,
            candidate_max_temp=61.5,
            first_matched_mean=-0.2,
            first_matched_n=1,
            post_warmup_mean=-0.4,
            post_warmup_n=1,
            admission_mean=-0.8,
            admission_n=1,
            post_warmup_admission_mean=-0.6,
            post_warmup_admission_n=1,
        ),
    )

    out = tmp_path / "robustness"
    result = summarize_comparisons(
        comparison_paths=[report_a, report_b / "comparison.json"],
        out_dir=out,
    )

    summary = result["summary"][0]
    assert summary["label"] == "candidate"
    assert summary["report_count"] == 2
    assert summary["paired_n"] == 5
    assert summary["paired_jobs_per_sec_delta_pct_weighted_mean"] == pytest.approx(0.4)
    assert summary["worst_paired_jobs_per_sec_delta_pct"] == -0.5
    assert summary["paired_win_count"] == 4
    assert summary["paired_win_rate"] == pytest.approx(0.8)
    assert summary["throughput_positive_report_count"] == 1
    assert summary["pareto_clean_report_count"] == 1
    assert summary["debt_clean_report_count"] == 1
    assert summary["debt_clean_report_rate"] == pytest.approx(0.5)
    assert summary["energy_clean_report_count"] == 1
    assert summary["max_temp_clean_report_count"] == 1
    assert summary["max_temp_clean_report_rate"] == pytest.approx(0.5)
    assert summary["first_start_matched_jobs_pct_weighted_mean"] == pytest.approx(
        (0.8 * 2 - 0.2) / 3
    )
    assert summary["post_warmup_matched_jobs_pct_weighted_mean"] == pytest.approx(
        (0.7 * 2 - 0.4) / 3
    )
    assert summary["admission_matched_jobs_pct_weighted_mean"] == pytest.approx(
        ((1.4 * 3) - 0.8) / 4
    )
    assert summary[
        "post_warmup_admission_matched_jobs_pct_weighted_mean"
    ] == pytest.approx(((1.1 * 2) - 0.6) / 3)
    assert (out / "comparison_robustness.json").exists()
    assert (out / "comparison_robustness.md").exists()


def test_summarize_comparisons_rolls_up_llm_request_metrics(tmp_path: Path) -> None:
    report = tmp_path / "external_serving"
    _write_comparison(
        report,
        {
            "reference_label": "fifo",
            "aggregate": [
                {
                    "label": "fifo",
                    "n": 2,
                    "llm_requests_per_sec_mean": 10.0,
                    "llm_request_p95_latency_ms_mean": 1000.0,
                    "llm_request_p99_latency_ms_mean": 1500.0,
                    "joules_per_llm_request_estimate_mean": 50.0,
                    "thermal_debt_c_s_mean": 40.0,
                    "max_temp_c_mean": 70.0,
                },
                {
                    "label": "thermal-credit",
                    "n": 2,
                    "llm_requests_per_sec_mean": 11.0,
                    "llm_requests_per_sec_delta_vs_reference_pct": 10.0,
                    "llm_request_p95_latency_ms_mean": 900.0,
                    "llm_request_p99_latency_ms_mean": 1200.0,
                    "joules_per_llm_request_estimate_mean": 45.0,
                    "joules_per_llm_request_delta_vs_reference_pct": -10.0,
                    "thermal_debt_c_s_mean": 8.0,
                    "thermal_debt_delta_vs_reference_c_s": -32.0,
                    "max_temp_c_mean": 62.0,
                },
            ],
            "paired_summary": [
                {
                    "label": "thermal-credit",
                    "n": 2,
                    "jobs_per_sec_delta_pct_mean": 10.0,
                    "jobs_per_sec_delta_pct_stdev": 0.0,
                    "win_count": 2,
                    "win_rate": 1.0,
                    "one_sided_sign_p": 0.25,
                }
            ],
        },
    )

    result = summarize_comparisons(comparison_paths=[report], out_dir=tmp_path / "out")

    summary = result["summary"][0]
    assert summary["label"] == "thermal-credit"
    assert summary["aggregate_n"] == 2
    assert summary["llm_requests_per_sec_delta_pct_weighted_mean"] == pytest.approx(
        10.0
    )
    assert summary[
        "llm_request_p95_latency_delta_pct_weighted_mean"
    ] == pytest.approx(-10.0)
    assert summary[
        "llm_request_p99_latency_delta_pct_weighted_mean"
    ] == pytest.approx(-20.0)
    assert summary[
        "joules_per_llm_request_delta_pct_weighted_mean"
    ] == pytest.approx(-10.0)
    assert summary["thermal_debt_delta_c_s_weighted_mean"] == pytest.approx(-32.0)
    assert summary["max_temp_delta_c_mean"] == pytest.approx(-8.0)
    assert summary["llm_throughput_positive_report_count"] == 1
    assert summary["llm_throughput_positive_report_rate"] == pytest.approx(1.0)
    assert summary["llm_requests_per_sec_delta_pct_ci95_low"] is None
    assert summary["llm_requests_per_sec_delta_pct_ci95_high"] is None
    assert summary["llm_p95_improved_report_count"] == 1
    assert summary["llm_p95_improved_report_rate"] == pytest.approx(1.0)
    assert summary["llm_p99_improved_report_count"] == 1
    assert summary["llm_request_energy_clean_report_count"] == 1
    assert summary["llm_request_energy_clean_report_rate"] == pytest.approx(1.0)
    report_md = (tmp_path / "out" / "comparison_robustness.md").read_text(
        encoding="utf-8"
    )
    assert "LLM Serving Rollup" in report_md
    assert "Req/s 95% CI" in report_md
    assert "J/request vs ref %" in report_md


def test_summarize_comparisons_adds_repeated_llm_uncertainty(
    tmp_path: Path,
) -> None:
    report_a = tmp_path / "external_a"
    report_b = tmp_path / "external_b"
    for report, request_delta, debt_delta, max_temp_delta in [
        (report_a, 6.0, -5.0, -2.0),
        (report_b, -2.0, -3.0, -1.0),
    ]:
        reference_rps = 10.0
        candidate_rps = reference_rps * (1.0 + request_delta / 100.0)
        reference_temp = 70.0
        _write_comparison(
            report,
            {
                "reference_label": "fifo",
                "aggregate": [
                    {
                        "label": "fifo",
                        "n": 1,
                        "llm_requests_per_sec_mean": reference_rps,
                        "thermal_debt_c_s_mean": 10.0,
                        "max_temp_c_mean": reference_temp,
                    },
                    {
                        "label": "thermal-credit",
                        "n": 1,
                        "llm_requests_per_sec_mean": candidate_rps,
                        "llm_requests_per_sec_delta_vs_reference_pct": request_delta,
                        "thermal_debt_c_s_mean": 10.0 + debt_delta,
                        "thermal_debt_delta_vs_reference_c_s": debt_delta,
                        "max_temp_c_mean": reference_temp + max_temp_delta,
                    },
                ],
                "paired_summary": [
                    {
                        "label": "thermal-credit",
                        "n": 1,
                        "jobs_per_sec_delta_pct_mean": request_delta,
                        "jobs_per_sec_delta_pct_stdev": 0.0,
                        "win_count": 1 if request_delta > 0 else 0,
                        "win_rate": 1.0 if request_delta > 0 else 0.0,
                        "one_sided_sign_p": 0.5,
                    }
                ],
            },
        )

    result = summarize_comparisons(
        comparison_paths=[report_a, report_b],
        out_dir=tmp_path / "out",
    )

    summary = result["summary"][0]
    assert summary["llm_requests_per_sec_report_count"] == 2
    assert summary["llm_throughput_positive_report_count"] == 1
    assert summary["llm_throughput_positive_report_rate"] == pytest.approx(0.5)
    assert summary["llm_requests_per_sec_delta_pct_ci95_low"] is not None
    assert summary["llm_requests_per_sec_delta_pct_ci95_high"] is not None
    assert summary["debt_clean_report_count"] == 2
    assert summary["max_temp_clean_report_count"] == 2


def test_summarize_comparisons_requires_input(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="At least one comparison"):
        summarize_comparisons(comparison_paths=[], out_dir=tmp_path / "out")


def test_summarize_comparisons_cli_writes_report(tmp_path: Path) -> None:
    report = tmp_path / "report"
    _write_comparison(
        report,
        _comparison(
            paired_mean=1.2,
            paired_n=2,
            win_count=2,
            sign_p=0.25,
            debt_delta=-0.1,
            joules_delta=-0.2,
            reference_max_temp=60.0,
            candidate_max_temp=60.0,
            first_matched_mean=1.1,
            first_matched_n=2,
            post_warmup_mean=1.0,
            post_warmup_n=2,
        ),
    )
    out = tmp_path / "robustness"

    result = CliRunner().invoke(
        app,
        [
            "summarize-comparisons",
            "--comparison",
            str(report),
            "--out",
            str(out),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Comparison Robustness" in result.output
    report = (out / "comparison_robustness.md").read_text(encoding="utf-8")
    assert "Admission-start matching" in report
    assert "LLM Serving Rollup" in report
