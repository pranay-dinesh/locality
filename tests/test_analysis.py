from __future__ import annotations

import json

from locality.analysis.report import analyze_run
from locality.collector import collect_to_sqlite
from locality.telemetry.mock_provider import MockTelemetryProvider
from locality.telemetry.schema import ControllerDecisionRecord, GpuSample, WorkloadEvent
from locality.telemetry.storage import (
    connect,
    create_run,
    finalize_run,
    initialize_schema,
    insert_controller_decisions,
    insert_gpu_samples,
    insert_workload_events,
)


def _sample(ts_ns: int, temp_c: float) -> GpuSample:
    return GpuSample(
        ts_ns=ts_ns,
        hostname="test-host",
        provider="mock",
        gpu_index=0,
        gpu_uuid="GPU-1",
        gpu_name="Mock GPU",
        temperature_gpu_c=temp_c,
        temperature_memory_c=None,
        temperature_hotspot_c=None,
        power_draw_w=100.0,
        power_limit_w=200.0,
        energy_j=None,
        utilization_gpu_pct=50.0,
        utilization_memory_pct=None,
        memory_used_mb=None,
        memory_total_mb=None,
        graphics_clock_mhz=None,
        sm_clock_mhz=None,
        memory_clock_mhz=None,
        video_clock_mhz=None,
        pstate=None,
        throttle_active=False,
        throttle_reason_gpu_idle=False,
        throttle_reason_app_clocks=False,
        throttle_reason_sw_power_cap=False,
        throttle_reason_hw_slowdown=False,
        throttle_reason_hw_thermal=False,
        throttle_reason_sw_thermal=False,
        throttle_reason_sync_boost=False,
        throttle_reason_hw_power_brake=False,
        raw={},
    )


def test_analyze_run_writes_phase1_artifacts(tmp_path) -> None:
    db_path = tmp_path / "mock.sqlite"
    out_dir = tmp_path / "report"

    result = collect_to_sqlite(
        db_path=db_path,
        run_name="analysis-test",
        provider=MockTelemetryProvider(hostname="test-host"),
        interval_sec=0.01,
        duration_sec=0.03,
        config={"provider": "mock"},
    )

    summary = analyze_run(db_path=db_path, run_id="latest", out_dir=out_dir)

    assert summary["run_id"] == result.run_id
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "summary.md").exists()
    assert (out_dir / "decision_summary.json").exists()
    assert (out_dir / "decision_summary.md").exists()
    for name in [
        "temperature.png",
        "power.png",
        "clocks.png",
        "utilization.png",
        "thermal_debt.png",
        "throttle_reasons.png",
    ]:
        assert (out_dir / name).exists()

    parsed = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert parsed["metrics"]["gpu_sample_count"] >= 1
    assert parsed["metrics"]["controller_decision_count"] == 0
    assert parsed["metrics"]["delayed_decision_count"] == 0
    assert parsed["metrics"]["controller_delay_ms"] == 0
    assert parsed["metrics"]["first_job_start_temp_c"] is None
    assert parsed["metrics"]["first_post_warmup_start_temp_c"] is None
    assert parsed["decision_summary"] == []


def test_analyze_run_records_first_post_warmup_start_temperature(tmp_path) -> None:
    db_path = tmp_path / "warmup.sqlite"
    out_dir = tmp_path / "report"

    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="warmup-analysis")
        insert_gpu_samples(
            conn,
            run_id,
            [
                _sample(900, 45.0),
                _sample(1900, 55.0),
                _sample(2900, 61.0),
            ],
        )
        insert_workload_events(
            conn,
            run_id,
            [
                WorkloadEvent(
                    ts_ns=1000,
                    event_type="job_start",
                    job_id="attention-warm-0",
                    workload_class="matmul",
                    metadata={"warmup": True, "label": "attention-warm"},
                ),
                WorkloadEvent(
                    ts_ns=2000,
                    event_type="job_start",
                    job_id="mlp-block-0",
                    workload_class="matmul",
                    metadata={"warmup": False, "label": "mlp-block"},
                ),
            ],
        )
        finalize_run(conn, run_id)
        conn.commit()

    summary = analyze_run(db_path=db_path, run_id=run_id, out_dir=out_dir)

    assert summary["metrics"]["first_job_start_temp_c"] == 45.0
    assert summary["metrics"]["first_post_warmup_start_temp_c"] == 55.0


def test_analyze_run_excludes_start_gate_samples_from_metrics(tmp_path) -> None:
    db_path = tmp_path / "start_gate.sqlite"
    out_dir = tmp_path / "report"

    gate_sample = _sample(900, 99.0)
    gate_sample.raw = {"start_temperature_gate": True}

    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="start-gate-analysis")
        insert_gpu_samples(conn, run_id, [gate_sample, _sample(1900, 55.0)])
        insert_workload_events(
            conn,
            run_id,
            [
                WorkloadEvent(
                    ts_ns=2000,
                    event_type="job_start",
                    job_id="mlp-block-0",
                    workload_class="matmul",
                    metadata={"label": "mlp-block"},
                ),
            ],
        )
        finalize_run(conn, run_id)
        conn.commit()

    summary = analyze_run(db_path=db_path, run_id=run_id, out_dir=out_dir)

    assert summary["metrics"]["gpu_sample_count"] == 1
    assert summary["metrics"]["raw_gpu_sample_count"] == 2
    assert summary["metrics"]["start_gate_sample_count"] == 1
    assert summary["metrics"]["start_gate_accepted_sample_count"] == 0
    assert summary["metrics"]["start_gate_temperature_gpu_c"]["max"] == 99.0
    assert summary["metrics"]["temperature_gpu_c"]["max"] == 55.0
    assert summary["metrics"]["first_job_start_temp_c"] == 55.0
    summary_md = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "Start-gate samples excluded" in summary_md


def test_analyze_run_records_throttle_reason_counts(tmp_path) -> None:
    db_path = tmp_path / "throttle-reasons.sqlite"
    out_dir = tmp_path / "report"

    thermal_sample = _sample(1000, 70.0)
    thermal_sample.throttle_active = True
    thermal_sample.throttle_reason_hw_thermal = True
    power_sample = _sample(2000, 58.0)
    power_sample.throttle_active = True
    power_sample.throttle_reason_sw_power_cap = True

    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="throttle-reason-analysis")
        insert_gpu_samples(conn, run_id, [thermal_sample, power_sample])
        finalize_run(conn, run_id)
        conn.commit()

    summary = analyze_run(db_path=db_path, run_id=run_id, out_dir=out_dir)

    metrics = summary["metrics"]
    assert metrics["throttle_sample_count"] == 2
    assert metrics["throttle_thermal_sample_count"] == 1
    assert metrics["throttle_power_sample_count"] == 1
    assert metrics["throttle_reason_counts"]["hw_thermal"] == 1
    summary_md = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "Thermal throttle samples" in summary_md


def test_analyze_run_reports_gpu_environment_preflight(tmp_path) -> None:
    db_path = tmp_path / "gpu_preflight.sqlite"
    out_dir = tmp_path / "report"

    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="gpu-preflight-analysis")
        insert_workload_events(
            conn,
            run_id,
            [
                WorkloadEvent(
                    ts_ns=1000,
                    event_type="gpu_environment_preflight",
                    workload_class="protocol",
                    success=False,
                    metadata={
                        "available": True,
                        "temperature_gpu_c": 48.0,
                        "power_draw_w": 40.0,
                        "utilization_gpu_pct": 18.0,
                        "memory_used_mb": 2048.0,
                        "warning": "GPU utilization is already 18% before controlled work",
                    },
                ),
            ],
        )
        finalize_run(conn, run_id)
        conn.commit()

    summary = analyze_run(db_path=db_path, run_id=run_id, out_dir=out_dir)

    preflight = summary["gpu_environment_preflight"]
    assert preflight["available"] is True
    assert preflight["power_draw_w"] == 40.0
    assert preflight["warning"] == "GPU utilization is already 18% before controlled work"
    summary_md = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "GPU Environment Preflight" in summary_md
    assert "GPU utilization is already 18% before controlled work" in summary_md


def test_analyze_run_summarizes_external_llm_requests(tmp_path) -> None:
    db_path = tmp_path / "external_llm.sqlite"
    out_dir = tmp_path / "report"

    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="external-llm-analysis")
        insert_gpu_samples(conn, run_id, [_sample(900, 54.0), _sample(5900, 56.0)])
        insert_workload_events(
            conn,
            run_id,
            [
                WorkloadEvent(
                    ts_ns=1000,
                    event_type="job_start",
                    job_id="req0-prefill-mlp-a-0",
                    workload_class="prefill",
                    metadata={"label": "req0-prefill-mlp-a"},
                ),
                WorkloadEvent(
                    ts_ns=2000,
                    event_type="job_end",
                    job_id="req0-prefill-mlp-a-0",
                    workload_class="prefill",
                    latency_ms=1.0,
                    success=True,
                    metadata={"label": "req0-prefill-mlp-a"},
                ),
                WorkloadEvent(
                    ts_ns=2500,
                    event_type="job_start",
                    job_id="req0-prefill-mlp-b-0",
                    workload_class="prefill",
                    metadata={"label": "req0-prefill-mlp-b"},
                ),
                WorkloadEvent(
                    ts_ns=3500,
                    event_type="job_end",
                    job_id="req0-prefill-mlp-b-0",
                    workload_class="prefill",
                    latency_ms=1.0,
                    success=True,
                    metadata={"label": "req0-prefill-mlp-b"},
                ),
                WorkloadEvent(
                    ts_ns=4000,
                    event_type="job_start",
                    job_id="req0-decode-norm-0",
                    workload_class="decode",
                    metadata={"label": "req0-decode-norm"},
                ),
                WorkloadEvent(
                    ts_ns=5000,
                    event_type="job_end",
                    job_id="req0-decode-norm-0",
                    workload_class="decode",
                    latency_ms=1.0,
                    success=True,
                    metadata={"label": "req0-decode-norm"},
                ),
            ],
        )
        finalize_run(conn, run_id)
        conn.commit()

    summary = analyze_run(db_path=db_path, run_id=run_id, out_dir=out_dir)

    llm_requests = summary["external_llm_requests"]
    assert llm_requests["request_count"] == 1
    assert llm_requests["completed_request_count"] == 1
    assert llm_requests["latency_ms"]["p99"] == 0.004
    assert llm_requests["requests"][0]["prefill_job_count"] == 2
    assert llm_requests["requests"][0]["decode_job_count"] == 1
    assert llm_requests["requests"][0]["latency_ms"] == 0.004
    summary_md = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "p99 job latency" in summary_md
    assert "p99 request latency" in summary_md
    assert "External LLM Requests" in summary_md


def test_analyze_run_summarizes_external_serving_scheduler(tmp_path) -> None:
    db_path = tmp_path / "external_serving.sqlite"
    out_dir = tmp_path / "report"

    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="external-serving-analysis")
        insert_gpu_samples(conn, run_id, [_sample(900, 54.0), _sample(5900, 56.0)])
        insert_workload_events(
            conn,
            run_id,
            [
                WorkloadEvent(
                    ts_ns=1000,
                    event_type="workload_start",
                    workload_class="external-llm-serving",
                    metadata={
                        "scheduler": "decode-window",
                        "decode_window_prefill_wait_sec": 0.75,
                        "work_conserving_admission": True,
                        "work_conserving_admission_mode": "soft-delay",
                        "request_count": 2,
                    },
                ),
                WorkloadEvent(
                    ts_ns=2000,
                    event_type="workload_end",
                    workload_class="external-llm-serving",
                    success=True,
                    metadata={
                        "request_count": 2,
                        "completed_request_count": 2,
                        "job_count": 5,
                        "successful_count": 5,
                        "failed_count": 0,
                        "scheduler_delay_ms_slept": 250,
                        "scheduler_reorder_count": 2,
                        "scheduler_delay_bypass_count": 1,
                        "scheduler_work_conserving_admit_count": 1,
                    },
                ),
            ],
        )
        finalize_run(conn, run_id)
        conn.commit()

    summary = analyze_run(db_path=db_path, run_id=run_id, out_dir=out_dir)

    assert summary["external_serving"]["scheduler"] == "decode-window"
    assert summary["external_serving"]["decode_window_prefill_wait_sec"] == 0.75
    assert summary["external_serving"]["scheduler_reorder_count"] == 2
    assert summary["external_serving"]["scheduler_delay_bypass_count"] == 1
    assert summary["external_serving"]["scheduler_delay_ms_slept"] == 250
    assert summary["external_serving"]["work_conserving_admission"] is True
    assert (
        summary["external_serving"]["work_conserving_admission_mode"]
        == "soft-delay"
    )
    assert summary["external_serving"]["scheduler_work_conserving_admit_count"] == 1
    summary_md = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "External Serving Scheduler" in summary_md
    assert "Decode-window prefill wait" in summary_md
    assert "Work-conserving mode" in summary_md
    assert "Work-conserving admits" in summary_md


def test_analyze_run_records_first_admission_decision_temperature(tmp_path) -> None:
    db_path = tmp_path / "admission_temp.sqlite"
    out_dir = tmp_path / "report"

    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="admission-temp-analysis")
        insert_gpu_samples(
            conn,
            run_id,
            [
                _sample(900, 58.0),
                _sample(1300, 43.0),
                _sample(1900, 55.0),
                _sample(2300, 44.0),
            ],
        )
        insert_controller_decisions(
            conn,
            run_id,
            [
                ControllerDecisionRecord(
                    ts_ns=1000,
                    policy_name="thermal-credit",
                    gpu_uuid="GPU-1",
                    job_id="attention-warm-0",
                    decision="delay",
                    delay_ms=350,
                    predicted_temp_c=59.0,
                    thermal_debt_c_s=0.0,
                    reason="current temperature guard",
                    metadata={"current_temp_c": 58.0, "workload_class": "prefill"},
                ),
                ControllerDecisionRecord(
                    ts_ns=2000,
                    policy_name="thermal-credit",
                    gpu_uuid="GPU-1",
                    job_id="mlp-block-0",
                    decision="admit",
                    delay_ms=0,
                    predicted_temp_c=56.0,
                    thermal_debt_c_s=0.0,
                    reason="sufficient thermal credit",
                    metadata={"current_temp_c": 55.0, "workload_class": "prefill"},
                ),
            ],
        )
        insert_workload_events(
            conn,
            run_id,
            [
                WorkloadEvent(
                    ts_ns=1400,
                    event_type="job_start",
                    job_id="attention-warm-0",
                    workload_class="prefill",
                    metadata={"warmup": True, "label": "attention-warm"},
                ),
                WorkloadEvent(
                    ts_ns=2400,
                    event_type="job_start",
                    job_id="mlp-block-0",
                    workload_class="prefill",
                    metadata={"warmup": False, "label": "mlp-block"},
                ),
            ],
        )
        finalize_run(conn, run_id)
        conn.commit()

    summary = analyze_run(db_path=db_path, run_id=run_id, out_dir=out_dir)

    assert summary["metrics"]["first_job_start_temp_c"] == 43.0
    assert summary["metrics"]["first_post_warmup_start_temp_c"] == 44.0
    assert summary["metrics"]["first_admission_decision_temp_c"] == 58.0
    assert (
        summary["metrics"]["first_post_warmup_admission_decision_temp_c"]
        == 55.0
    )
    assert summary["metrics"]["first_admitted_decision_temp_c"] == 55.0
    assert (
        summary["metrics"]["first_post_warmup_admitted_decision_temp_c"]
        == 55.0
    )
    diagnostics = summary["job_temperature_diagnostics"]
    assert len(diagnostics) == 1
    assert diagnostics[0]["job_id"] == "mlp-block-0"
    assert diagnostics[0]["decision_current_temp_c"] == 55.0
    assert diagnostics[0]["job_start_temp_c"] == 44.0
    assert diagnostics[0]["decision_to_start_ms"] is not None
    assert "Job Temperature Diagnostics" in (out_dir / "summary.md").read_text(
        encoding="utf-8"
    )


def test_analyze_run_writes_controller_decision_summary(tmp_path) -> None:
    db_path = tmp_path / "decisions.sqlite"
    out_dir = tmp_path / "report"

    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="decision-analysis")
        insert_gpu_samples(conn, run_id, [_sample(900, 58.0), _sample(1900, 59.0)])
        insert_controller_decisions(
            conn,
            run_id,
            [
                ControllerDecisionRecord(
                    ts_ns=1000,
                    policy_name="thermal-credit",
                    gpu_uuid="GPU-1",
                    job_id="mlp-block-0",
                    decision="delay",
                    delay_ms=150,
                    predicted_temp_c=59.0,
                    thermal_credit_c=None,
                    thermal_debt_c_s=4.0,
                    reason="phase transition guard",
                    metadata={
                        "workload_class": "matmul",
                        "phase_key": "mlp-block",
                        "current_temp_c": 58.0,
                        "recent_thermal_debt_c_s": 1.5,
                        "recent_temperature_change_c": 9.0,
                        "current_temp_headroom_c": 2.0,
                    },
                ),
                ControllerDecisionRecord(
                    ts_ns=2000,
                    policy_name="thermal-credit",
                    gpu_uuid="GPU-1",
                    job_id="norm-tail-0",
                    decision="admit",
                    delay_ms=None,
                    predicted_temp_c=59.0,
                    thermal_credit_c=1.0,
                    thermal_debt_c_s=2.0,
                    reason="sufficient thermal credit",
                    metadata={
                        "workload_class": "matmul",
                        "phase_key": "norm-tail",
                        "current_temp_c": 59.0,
                    },
                ),
            ],
        )
        finalize_run(conn, run_id)
        conn.commit()

    summary = analyze_run(db_path=db_path, run_id=run_id, out_dir=out_dir)
    rows = summary["decision_summary"]
    delay_row = next(row for row in rows if row["decision"] == "delay")
    admit_row = next(row for row in rows if row["decision"] == "admit")

    assert delay_row["reason"] == "phase transition guard"
    assert delay_row["phase_key"] == "mlp-block"
    assert delay_row["count"] == 1
    assert delay_row["total_delay_ms"] == 150
    assert delay_row["avg_delay_ms"] == 150.0
    assert delay_row["avg_current_temp_c"] == 58.0
    assert delay_row["avg_thermal_debt_c_s"] == 4.0
    assert delay_row["avg_recent_thermal_debt_c_s"] == 1.5
    assert delay_row["avg_recent_temperature_change_c"] == 9.0
    assert delay_row["avg_current_temp_headroom_c"] == 2.0
    assert admit_row["total_delay_ms"] == 0
    assert (out_dir / "decision_summary.md").exists()
