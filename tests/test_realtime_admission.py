from __future__ import annotations

import json
import time
from typing import Any

from locality.control.policy_base import ControlDecision, JobDescriptor, SystemState
from locality.control.reactive_threshold_policy import ReactiveThresholdConfig, ReactiveThresholdPolicy
from locality.control.realtime_admission import RealtimeAdmissionController
from locality.telemetry.schema import GpuSample
from locality.telemetry.storage import (
    connect,
    create_run,
    fetch_controller_decisions,
    initialize_schema,
    insert_gpu_samples,
)


def _sample(temp_c: float) -> GpuSample:
    return GpuSample(
        ts_ns=time.time_ns(),
        hostname="test",
        provider="mock",
        gpu_index=0,
        gpu_uuid="GPU-1",
        gpu_name="Mock",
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


class CapturingPolicy:
    name = "capture"

    def __init__(self) -> None:
        self.job_metadata: list[dict[str, Any]] = []

    def decide(self, state: SystemState, job: JobDescriptor | None) -> ControlDecision:
        assert job is not None
        self.job_metadata.append(dict(job.metadata))
        return ControlDecision(decision="admit", reason="captured")


def test_realtime_admission_logs_delay_decision(tmp_path) -> None:
    db_path = tmp_path / "admission.sqlite"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="admission")
        insert_gpu_samples(conn, run_id, [_sample(90.0)])
        conn.commit()

    controller = RealtimeAdmissionController(
        db_path=db_path,
        run_id=run_id,
        policy=ReactiveThresholdPolicy(ReactiveThresholdConfig(temp_limit_c=80.0, delay_ms=500)),
        config={},
    )

    decision = controller.before_job(
        job_id="job-1",
        workload_name="unit",
        workload_class="matmul",
        batch_size=1,
    )

    with connect(db_path) as conn:
        decisions = fetch_controller_decisions(conn, run_id)

    assert decision is not None
    assert decision.decision == "delay"
    assert controller.stats.delayed_count == 1
    assert decisions[0]["policy_name"] == "reactive-threshold-live"
    assert decisions[0]["decision"] == "delay"


def test_realtime_admission_threads_request_age_metadata(tmp_path) -> None:
    db_path = tmp_path / "admission_request_age.sqlite"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="admission-request-age")
        insert_gpu_samples(conn, run_id, [_sample(55.0)])
        conn.commit()

    policy = CapturingPolicy()
    controller = RealtimeAdmissionController(
        db_path=db_path,
        run_id=run_id,
        policy=policy,
        config={},
    )

    decision = controller.before_job(
        job_id="phase-label-0",
        workload_name="unit",
        workload_class="decode",
        batch_size=None,
        metadata={
            "request_id": "req42",
            "request_age_ms": 1234.5,
            "phase_type": "decode",
            "phase_index": 2,
        },
    )

    with connect(db_path) as conn:
        decisions = fetch_controller_decisions(conn, run_id)

    assert decision is not None
    assert decision.decision == "admit"
    assert policy.job_metadata[0]["request_id"] == "req42"
    assert policy.job_metadata[0]["request_age_ms"] == 1234.5
    assert policy.job_metadata[0]["request_wait_ms"] == 1234.5
    assert policy.job_metadata[0]["phase_type"] == "decode"
    decision_metadata = json.loads(decisions[0]["metadata_json"])
    assert decision_metadata["request_id"] == "req42"
    assert decision_metadata["request_wait_ms"] == 1234.5
