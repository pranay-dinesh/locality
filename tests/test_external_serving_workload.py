from __future__ import annotations

import json
import sys
from typing import Any, Mapping

import pytest

from locality.control.policy_base import ControlDecision
from locality.telemetry.storage import connect, create_run, fetch_workload_events, initialize_schema
from locality.workloads.external_serving import (
    ExternalServingConfig,
    ExternalServingPhaseSpec,
    ExternalServingRequestSpec,
    run_external_serving_workload,
)


def _python_phase(label: str) -> ExternalServingPhaseSpec:
    return ExternalServingPhaseSpec(
        command=[sys.executable, "-c", f"print({label!r})"],
        workload_class="prefill" if "prefill" in label else "decode",
        label=label,
        prompt_tokens=64 if "prefill" in label else None,
        output_tokens=8 if "decode" in label else None,
    )


def _job_start_order(db_path, run_id: str) -> list[str]:
    with connect(db_path) as conn:
        events = fetch_workload_events(conn, run_id)
    return [
        str(event["job_id"])
        for event in events
        if event["event_type"] == "job_start"
    ]


def _metadata_by_job(db_path, run_id: str) -> dict[str, dict[str, object]]:
    with connect(db_path) as conn:
        events = fetch_workload_events(conn, run_id)
    return {
        str(event["job_id"]): json.loads(event["metadata_json"])
        for event in events
        if event["event_type"] == "job_start"
    }


def test_external_serving_decode_first_runs_ready_decode_before_next_prefill(
    tmp_path,
) -> None:
    db_path = tmp_path / "external_serving.sqlite"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="external-serving")

    result = run_external_serving_workload(
        db_path=db_path,
        run_id=run_id,
        config=ExternalServingConfig(
            scheduler="decode-first",
            timeout_sec=5.0,
            requests=[
                ExternalServingRequestSpec(
                    request_id="req0",
                    prefill=[_python_phase("req0-prefill")],
                    decode=[_python_phase("req0-decode")],
                ),
                ExternalServingRequestSpec(
                    request_id="req1",
                    prefill=[_python_phase("req1-prefill")],
                ),
            ],
        ),
    )

    assert result.success is True
    assert result.completed_request_count == 2
    assert result.scheduler_reorder_count == 1
    assert result.scheduler_delay_bypass_count == 0
    assert _job_start_order(db_path, run_id) == [
        "req0-prefill-0",
        "req0-decode-0",
        "req1-prefill-0",
    ]
    assert _metadata_by_job(db_path, run_id)["req0-decode-0"]["request_id"] == "req0"


class DelayFirstDecodeController:
    def __init__(self) -> None:
        self.seen_decode = False

    def before_job(
        self,
        *,
        job_id: str,
        workload_name: str,
        workload_class: str,
        batch_size: int | None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ControlDecision:
        if workload_class == "decode" and not self.seen_decode:
            self.seen_decode = True
            return ControlDecision(
                decision="delay",
                delay_ms=500,
                reason="test delayed first decode",
                metadata={"job_id": job_id, "workload_name": workload_name},
            )
        return ControlDecision(
            decision="admit",
            reason="test admit",
            metadata={"job_id": job_id, "batch_size": batch_size},
        )


class MetadataCapturingController:
    def __init__(self) -> None:
        self.metadata: list[Mapping[str, Any] | None] = []

    def before_job(
        self,
        *,
        job_id: str,
        workload_name: str,
        workload_class: str,
        batch_size: int | None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ControlDecision:
        self.metadata.append(metadata)
        return ControlDecision(decision="admit", reason="capture")


class AlwaysDelayController:
    def before_job(
        self,
        *,
        job_id: str,
        workload_name: str,
        workload_class: str,
        batch_size: int | None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ControlDecision:
        return ControlDecision(
            decision="delay",
            delay_ms=5000,
            reason="test always delay",
            metadata={"job_id": job_id, "workload_name": workload_name},
        )


class AlwaysSoftDelayController:
    def before_job(
        self,
        *,
        job_id: str,
        workload_name: str,
        workload_class: str,
        batch_size: int | None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ControlDecision:
        return ControlDecision(
            decision="delay",
            delay_ms=5000,
            reason="mpc soft debt guard",
            metadata={"job_id": job_id, "workload_name": workload_name},
        )


class OneHardDelayThenAdmitController:
    def __init__(self) -> None:
        self.delayed = False

    def before_job(
        self,
        *,
        job_id: str,
        workload_name: str,
        workload_class: str,
        batch_size: int | None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ControlDecision:
        if not self.delayed:
            self.delayed = True
            return ControlDecision(
                decision="delay",
                delay_ms=1,
                reason="mpc action exceeds thermal envelope",
                metadata={"job_id": job_id, "workload_name": workload_name},
            )
        return ControlDecision(decision="admit", reason="test admit")


def test_external_serving_phase_aware_can_reorder_around_delayed_candidate(
    tmp_path,
) -> None:
    db_path = tmp_path / "external_serving_reorder.sqlite"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="external-serving-reorder")

    result = run_external_serving_workload(
        db_path=db_path,
        run_id=run_id,
        config=ExternalServingConfig(
            scheduler="phase-aware",
            timeout_sec=5.0,
            requests=[
                ExternalServingRequestSpec(
                    request_id="req0",
                    prefill=[_python_phase("req0-prefill")],
                    decode=[_python_phase("req0-decode")],
                ),
                ExternalServingRequestSpec(
                    request_id="req1",
                    prefill=[_python_phase("req1-prefill")],
                ),
            ],
        ),
        admission_controller=DelayFirstDecodeController(),
    )

    assert result.success is True
    assert result.scheduler_reorder_count == 1
    assert result.scheduler_delay_bypass_count == 1
    assert result.scheduler_delay_ms_slept == 0
    assert _job_start_order(db_path, run_id) == [
        "req0-prefill-0",
        "req1-prefill-0",
        "req0-decode-0",
    ]


def test_external_serving_work_conserving_admits_when_all_ready_phases_delay(
    tmp_path,
) -> None:
    db_path = tmp_path / "external_serving_work_conserving.sqlite"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="external-serving-work-conserving")

    result = run_external_serving_workload(
        db_path=db_path,
        run_id=run_id,
        config=ExternalServingConfig(
            scheduler="phase-aware",
            work_conserving_admission=True,
            timeout_sec=5.0,
            requests=[
                ExternalServingRequestSpec(
                    request_id="req0",
                    prefill=[_python_phase("req0-prefill")],
                ),
                ExternalServingRequestSpec(
                    request_id="req1",
                    prefill=[_python_phase("req1-prefill")],
                ),
            ],
        ),
        admission_controller=AlwaysDelayController(),
    )

    assert result.success is True
    assert result.scheduler_delay_ms_slept == 0
    assert result.scheduler_delay_bypass_count == 2
    assert result.scheduler_work_conserving_admit_count == 2
    assert _job_start_order(db_path, run_id) == [
        "req0-prefill-0",
        "req1-prefill-0",
    ]
    metadata = _metadata_by_job(db_path, run_id)
    assert metadata["req0-prefill-0"]["admission_decision"] == "admit"
    assert (
        metadata["req0-prefill-0"]["admission_reason"]
        == "work-conserving fallback after all ready phases delayed"
    )


def test_external_serving_soft_work_conserving_only_bypasses_soft_delays(
    tmp_path,
) -> None:
    db_path = tmp_path / "external_serving_soft_work_conserving.sqlite"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="external-serving-soft-work-conserving")

    result = run_external_serving_workload(
        db_path=db_path,
        run_id=run_id,
        config=ExternalServingConfig(
            scheduler="phase-aware",
            work_conserving_admission=True,
            work_conserving_admission_mode="soft-delay",
            timeout_sec=5.0,
            requests=[
                ExternalServingRequestSpec(
                    request_id="req0",
                    prefill=[_python_phase("req0-prefill")],
                )
            ],
        ),
        admission_controller=AlwaysSoftDelayController(),
    )

    assert result.success is True
    assert result.scheduler_delay_ms_slept == 0
    assert result.scheduler_delay_bypass_count == 1
    assert result.scheduler_work_conserving_admit_count == 1
    metadata = _metadata_by_job(db_path, run_id)["req0-prefill-0"]
    assert metadata["admission_decision"] == "admit"
    assert metadata["work_conserving_admission_mode"] == "soft-delay"
    assert metadata["original_reason"] == "mpc soft debt guard"


def test_external_serving_soft_work_conserving_respects_hard_delays(
    tmp_path,
) -> None:
    db_path = tmp_path / "external_serving_hard_delay.sqlite"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="external-serving-hard-delay")

    result = run_external_serving_workload(
        db_path=db_path,
        run_id=run_id,
        config=ExternalServingConfig(
            scheduler="phase-aware",
            work_conserving_admission=True,
            work_conserving_admission_mode="soft-delay",
            timeout_sec=5.0,
            requests=[
                ExternalServingRequestSpec(
                    request_id="req0",
                    prefill=[_python_phase("req0-prefill")],
                )
            ],
        ),
        admission_controller=OneHardDelayThenAdmitController(),
    )

    assert result.success is True
    assert result.scheduler_delay_ms_slept == 1
    assert result.scheduler_delay_bypass_count == 0
    assert result.scheduler_work_conserving_admit_count == 0
    metadata = _metadata_by_job(db_path, run_id)["req0-prefill-0"]
    assert metadata["admission_decision"] == "admit"
    assert metadata["admission_reason"] == "test admit"


def test_external_serving_passes_request_age_to_admission_controller(tmp_path) -> None:
    db_path = tmp_path / "external_serving_admission_metadata.sqlite"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="external-serving-admission-metadata")
    controller = MetadataCapturingController()

    result = run_external_serving_workload(
        db_path=db_path,
        run_id=run_id,
        config=ExternalServingConfig(
            scheduler="fifo",
            timeout_sec=5.0,
            requests=[
                ExternalServingRequestSpec(
                    request_id="req7",
                    prefill=[
                        ExternalServingPhaseSpec(
                            command=[sys.executable, "-c", "print('prefill')"],
                            workload_class="prefill",
                            label="custom-prefill-label",
                        )
                    ],
                ),
            ],
        ),
        admission_controller=controller,
    )

    assert result.success is True
    assert controller.metadata[0] is not None
    assert controller.metadata[0]["request_id"] == "req7"
    assert controller.metadata[0]["request_age_ms"] >= 0.0
    assert controller.metadata[0]["phase_type"] == "prefill"
    assert controller.metadata[0]["phase_index"] == 0


def test_external_serving_decode_window_prioritizes_decode_within_prefill_budget(
    tmp_path,
) -> None:
    db_path = tmp_path / "external_serving_decode_window.sqlite"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="external-serving-decode-window")

    result = run_external_serving_workload(
        db_path=db_path,
        run_id=run_id,
        config=ExternalServingConfig(
            scheduler="decode-window",
            decode_window_prefill_wait_sec=10.0,
            timeout_sec=5.0,
            requests=[
                ExternalServingRequestSpec(
                    request_id="req0",
                    prefill=[_python_phase("req0-prefill")],
                    decode=[_python_phase("req0-decode")],
                ),
                ExternalServingRequestSpec(
                    request_id="req1",
                    prefill=[_python_phase("req1-prefill")],
                ),
            ],
        ),
    )

    assert result.success is True
    assert result.scheduler_reorder_count == 1
    assert _job_start_order(db_path, run_id) == [
        "req0-prefill-0",
        "req0-decode-0",
        "req1-prefill-0",
    ]


def test_external_serving_decode_window_releases_prefill_after_wait_budget(
    tmp_path,
) -> None:
    db_path = tmp_path / "external_serving_decode_window_prefill.sqlite"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="external-serving-decode-window-prefill")

    result = run_external_serving_workload(
        db_path=db_path,
        run_id=run_id,
        config=ExternalServingConfig(
            scheduler="decode-window",
            decode_window_prefill_wait_sec=0.0,
            timeout_sec=5.0,
            requests=[
                ExternalServingRequestSpec(
                    request_id="req0",
                    prefill=[_python_phase("req0-prefill")],
                    decode=[_python_phase("req0-decode")],
                ),
                ExternalServingRequestSpec(
                    request_id="req1",
                    prefill=[_python_phase("req1-prefill")],
                ),
            ],
        ),
    )

    assert result.success is True
    assert result.scheduler_reorder_count == 0
    assert _job_start_order(db_path, run_id) == [
        "req0-prefill-0",
        "req1-prefill-0",
        "req0-decode-0",
    ]


def test_external_serving_rejects_negative_decode_window_wait(tmp_path) -> None:
    db_path = tmp_path / "external_serving_bad_decode_window.sqlite"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="external-serving-bad-decode-window")

    with pytest.raises(ValueError, match="decode_window_prefill_wait_sec"):
        run_external_serving_workload(
            db_path=db_path,
            run_id=run_id,
            config=ExternalServingConfig(
                scheduler="decode-window",
                decode_window_prefill_wait_sec=-0.1,
                requests=[
                    ExternalServingRequestSpec(
                        request_id="req0",
                        prefill=[_python_phase("req0-prefill")],
                    ),
                ],
            ),
        )


def test_external_serving_uses_phase_label_in_job_id_for_calibration(
    tmp_path,
) -> None:
    db_path = tmp_path / "external_serving_labeled_phase.sqlite"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="external-serving-labeled-phase")

    result = run_external_serving_workload(
        db_path=db_path,
        run_id=run_id,
        config=ExternalServingConfig(
            scheduler="fifo",
            timeout_sec=5.0,
            requests=[
                ExternalServingRequestSpec(
                    request_id="req1",
                    prefill=[
                        ExternalServingPhaseSpec(
                            command=[
                                sys.executable,
                                "-c",
                                "print('mlp prefill')",
                            ],
                            workload_class="prefill",
                            label="req1-prefill-mlp",
                        )
                    ],
                ),
            ],
        ),
    )

    assert result.success is True
    assert _job_start_order(db_path, run_id) == ["req1-prefill-mlp-0"]
    assert _metadata_by_job(db_path, run_id)["req1-prefill-mlp-0"]["label"] == (
        "req1-prefill-mlp"
    )
