from __future__ import annotations

import json
import sys

from locality.control.policy_base import ControlDecision
from locality.telemetry.storage import connect, create_run, fetch_workload_events, initialize_schema
from locality.workloads.external import ExternalJobSpec, ExternalWorkloadConfig, run_external_workload


class DummyAdmissionController:
    def __init__(self) -> None:
        self.job_ids: list[str] = []
        self.workload_classes: list[str] = []

    def before_job(
        self,
        *,
        job_id: str,
        workload_name: str,
        workload_class: str,
        batch_size: int | None,
    ) -> ControlDecision:
        self.job_ids.append(job_id)
        self.workload_classes.append(workload_class)
        return ControlDecision(decision="delay", delay_ms=0, reason="unit-test")


def test_external_workload_logs_job_events(tmp_path) -> None:
    db_path = tmp_path / "external.sqlite"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="external")

    result = run_external_workload(
        db_path=db_path,
        run_id=run_id,
        config=ExternalWorkloadConfig(
            command=[sys.executable, "-c", "print('ok')"],
            workload_name="external",
        ),
    )

    with connect(db_path) as conn:
        events = fetch_workload_events(conn, run_id)

    assert result.success is True
    assert result.stdout_tail.strip() == "ok"
    assert result.job_count == 1
    assert result.successful_count == 1
    assert result.failed_count == 0
    assert {event["event_type"] for event in events} >= {
        "workload_start",
        "job_start",
        "job_end",
        "workload_end",
    }


def test_external_workload_repeats_and_records_admission_metadata(tmp_path) -> None:
    db_path = tmp_path / "external_repeat.sqlite"
    controller = DummyAdmissionController()
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="external-repeat")

    result = run_external_workload(
        db_path=db_path,
        run_id=run_id,
        config=ExternalWorkloadConfig(
            command=[sys.executable, "-c", "print('ok')"],
            workload_name="external-repeat",
            repeat_count=2,
        ),
        admission_controller=controller,
    )

    with connect(db_path) as conn:
        events = fetch_workload_events(conn, run_id)

    job_starts = [event for event in events if event["event_type"] == "job_start"]
    job_ends = [event for event in events if event["event_type"] == "job_end"]
    first_metadata = json.loads(job_starts[0]["metadata_json"])

    assert result.success is True
    assert result.job_count == 2
    assert result.successful_count == 2
    assert result.failed_count == 0
    assert controller.job_ids == ["external-0", "external-1"]
    assert len(job_starts) == 2
    assert len(job_ends) == 2
    assert first_metadata["admission_decision"] == "delay"
    assert first_metadata["admission_delay_ms"] == 0


def test_external_workload_runs_planned_jobs_with_distinct_classes(tmp_path) -> None:
    db_path = tmp_path / "external_plan.sqlite"
    controller = DummyAdmissionController()
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="external-plan")

    result = run_external_workload(
        db_path=db_path,
        run_id=run_id,
        config=ExternalWorkloadConfig(
            workload_name="mixed-plan",
            workload_class="external-plan",
            repeat_count=2,
            jobs=[
                ExternalJobSpec(
                    command=[sys.executable, "-c", "print('matmul')"],
                    workload_class="matmul",
                    label="hot",
                    warmup=True,
                ),
                ExternalJobSpec(
                    command=[sys.executable, "-c", "print('memory')"],
                    workload_class="memory",
                    label="cool",
                ),
            ],
        ),
        admission_controller=controller,
    )

    with connect(db_path) as conn:
        events = fetch_workload_events(conn, run_id)

    job_starts = [event for event in events if event["event_type"] == "job_start"]
    classes = [event["workload_class"] for event in job_starts]
    metadata = [json.loads(event["metadata_json"]) for event in job_starts]

    assert result.success is True
    assert result.job_count == 4
    assert result.successful_count == 4
    assert controller.job_ids == ["hot-0", "cool-0", "hot-1", "cool-1"]
    assert controller.workload_classes == ["matmul", "memory", "matmul", "memory"]
    assert classes == ["matmul", "memory", "matmul", "memory"]
    assert metadata[0]["cycle_index"] == 0
    assert metadata[0]["warmup"] is True
    assert metadata[1]["warmup"] is False
    assert metadata[2]["cycle_index"] == 1
