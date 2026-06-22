from __future__ import annotations

import json
import sys
import time
from types import SimpleNamespace

import pytest

import locality.experiments.controlled_external_experiment as controlled_external
from locality.experiments.controlled_external_experiment import (
    ControlledExternalExperimentConfig,
    ControlledExternalServingExperimentConfig,
    ExperimentSafetyAbort,
    MaxTemperatureAbortConfig,
    StartTemperatureGateConfig,
    _SafetyAdmissionController,
    _reset_run_start_after_gate,
    _sample_max_temperature_guard,
    _wait_for_start_temperature_gate,
    run_controlled_external_experiment,
    run_controlled_external_serving_experiment,
)
from locality.telemetry.schema import GpuSample
from locality.telemetry.storage import (
    connect,
    create_run,
    fetch_controller_decisions,
    fetch_gpu_samples,
    fetch_workload_events,
    get_run,
    initialize_schema,
)
from locality.workloads.external_serving import (
    ExternalServingConfig,
    ExternalServingPhaseSpec,
    ExternalServingRequestSpec,
)


def _gpu_sample(temp_c: float) -> GpuSample:
    return GpuSample(
        ts_ns=time.time_ns(),
        hostname="test-host",
        provider="sequence",
        gpu_index=0,
        gpu_uuid="GPU-test",
        gpu_name="Test GPU",
        temperature_gpu_c=temp_c,
        temperature_memory_c=None,
        temperature_hotspot_c=None,
        power_draw_w=None,
        power_limit_w=None,
        energy_j=None,
        utilization_gpu_pct=None,
        utilization_memory_pct=None,
        memory_used_mb=None,
        memory_total_mb=None,
        graphics_clock_mhz=None,
        sm_clock_mhz=None,
        memory_clock_mhz=None,
        video_clock_mhz=None,
        pstate=None,
        throttle_active=None,
        throttle_reason_gpu_idle=None,
        throttle_reason_app_clocks=None,
        throttle_reason_sw_power_cap=None,
        throttle_reason_hw_slowdown=None,
        throttle_reason_hw_thermal=None,
        throttle_reason_sw_thermal=None,
        throttle_reason_sync_boost=None,
        throttle_reason_hw_power_brake=None,
    )


class SequenceTelemetryProvider:
    name = "sequence"

    def __init__(self, temps_c: list[float]) -> None:
        self._temps_c = temps_c
        self.sample_count = 0

    def is_available(self) -> bool:
        return True

    def sample(self) -> list[GpuSample]:
        index = min(self.sample_count, len(self._temps_c) - 1)
        self.sample_count += 1
        return [_gpu_sample(self._temps_c[index])]


@pytest.fixture(autouse=True)
def stub_gpu_environment_preflight(monkeypatch) -> None:
    monkeypatch.setattr(
        controlled_external,
        "_gpu_environment_preflight_metadata",
        lambda: {
            "available": True,
            "temperature_gpu_c": 40.0,
            "power_draw_w": 12.0,
            "utilization_gpu_pct": 0.0,
            "memory_used_mb": 1000.0,
            "warning": None,
        },
    )


def test_controlled_external_experiment_records_decisions_and_report(tmp_path) -> None:
    db_path = tmp_path / "controlled_external.sqlite"
    out_dir = tmp_path / "controlled_external_report"

    result = run_controlled_external_experiment(
        config=ControlledExternalExperimentConfig(
            command=[sys.executable, "-c", "print('ok')"],
            run_name="controlled-external",
            output_db=db_path,
            out_dir=out_dir,
            workload_class="matmul",
            provider="mock",
            interval_sec=0.01,
            timeout_sec=5.0,
            repeat_count=2,
        ),
        policy_name="noop",
        policy_config_path=None,
    )

    with connect(db_path) as conn:
        decisions = fetch_controller_decisions(conn, result.run_id)
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))

    assert result.policy_name == "noop"
    assert result.workload.success is True
    assert result.workload.job_count == 2
    assert result.workload.successful_count == 2
    assert result.controller_stats.decision_count == 2
    assert result.controller_stats.delayed_count == 0
    assert len(decisions) == 2
    assert json.loads(decisions[0]["metadata_json"])["workload_class"] == "matmul"
    assert summary["metrics"]["controller_decision_count"] == 2
    assert summary["metrics"]["delayed_decision_count"] == 0
    assert summary["gpu_environment_preflight"]["power_draw_w"] == 12.0
    assert (out_dir / "summary.json").exists()


def test_controlled_external_serving_records_logical_requests(tmp_path) -> None:
    db_path = tmp_path / "controlled_external_serving.sqlite"
    out_dir = tmp_path / "controlled_external_serving_report"

    result = run_controlled_external_serving_experiment(
        config=ControlledExternalServingExperimentConfig(
            serving=ExternalServingConfig(
                scheduler="decode-first",
                timeout_sec=5.0,
                requests=[
                    ExternalServingRequestSpec(
                        request_id="req0",
                        prompt_tokens=64,
                        output_tokens=8,
                        prefill=[
                            ExternalServingPhaseSpec(
                                command=[sys.executable, "-c", "print('prefill')"],
                                workload_class="prefill",
                                prompt_tokens=64,
                            )
                        ],
                        decode=[
                            ExternalServingPhaseSpec(
                                command=[sys.executable, "-c", "print('decode')"],
                                workload_class="decode",
                                output_tokens=8,
                            )
                        ],
                    )
                ],
            ),
            run_name="controlled-external-serving",
            output_db=db_path,
            out_dir=out_dir,
            provider="mock",
            interval_sec=0.01,
            debt_threshold_c=54.0,
        ),
        policy_name="noop",
        policy_config_path=None,
    )

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))

    assert result.policy_name == "noop"
    assert result.workload.success is True
    assert result.workload.completed_request_count == 1
    assert result.controller_stats.decision_count == 2
    assert summary["external_llm_requests"]["completed_request_count"] == 1
    assert summary["external_llm_requests"]["requests_per_sec"] is not None


def test_controlled_external_gate_failure_writes_report(
    tmp_path,
    monkeypatch,
) -> None:
    db_path = tmp_path / "controlled_external_gate_failure.sqlite"
    out_dir = tmp_path / "controlled_external_gate_failure_report"
    provider = SequenceTelemetryProvider([40.0, 41.0])
    monkeypatch.setattr(
        controlled_external,
        "select_provider",
        lambda _name: SimpleNamespace(provider=provider),
    )

    with pytest.raises(TimeoutError, match="did not reach start band"):
        run_controlled_external_experiment(
            config=ControlledExternalExperimentConfig(
                command=[sys.executable, "-c", "print('should-not-run')"],
                run_name="controlled-external-gate-failure",
                output_db=db_path,
                out_dir=out_dir,
                provider="sequence",
                interval_sec=0.01,
                start_temperature_gate=StartTemperatureGateConfig(
                    target_temp_c=55.0,
                    tolerance_c=1.0,
                    poll_sec=0.0,
                    max_cycles=2,
                ),
            ),
            policy_name="noop",
            policy_config_path=None,
        )

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    with connect(db_path) as conn:
        events = fetch_workload_events(conn, summary["run_id"])

    assert summary["metrics"]["raw_gpu_sample_count"] == 2
    assert summary["metrics"]["gpu_sample_count"] == 0
    assert summary["metrics"]["start_gate_sample_count"] == 2
    assert summary["metrics"]["start_gate_accepted_sample_count"] == 0
    assert summary["metrics"]["start_gate_temperature_gpu_c"]["max"] == 41.0
    assert summary["metrics"]["completed_job_count"] == 0
    failed_event = next(
        event for event in events if event["event_type"] == "start_temperature_gate_failed"
    )
    assert json.loads(failed_event["metadata_json"])["error"].startswith(
        "GPU did not reach start band"
    )


def test_controlled_external_serving_gate_failure_writes_report(
    tmp_path,
    monkeypatch,
) -> None:
    db_path = tmp_path / "controlled_external_serving_gate_failure.sqlite"
    out_dir = tmp_path / "controlled_external_serving_gate_failure_report"
    provider = SequenceTelemetryProvider([40.0, 41.0])
    monkeypatch.setattr(
        controlled_external,
        "select_provider",
        lambda _name: SimpleNamespace(provider=provider),
    )

    with pytest.raises(TimeoutError, match="did not reach start band"):
        run_controlled_external_serving_experiment(
            config=ControlledExternalServingExperimentConfig(
                serving=ExternalServingConfig(
                    requests=[
                        ExternalServingRequestSpec(
                            request_id="req0",
                            prefill=[
                                ExternalServingPhaseSpec(
                                    command=[sys.executable, "-c", "print('prefill')"],
                                    workload_class="prefill",
                                )
                            ],
                        )
                    ],
                ),
                run_name="controlled-external-serving-gate-failure",
                output_db=db_path,
                out_dir=out_dir,
                provider="sequence",
                interval_sec=0.01,
                start_temperature_gate=StartTemperatureGateConfig(
                    target_temp_c=55.0,
                    tolerance_c=1.0,
                    poll_sec=0.0,
                    max_cycles=2,
                ),
            ),
            policy_name="noop",
            policy_config_path=None,
        )

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))

    assert summary["metrics"]["raw_gpu_sample_count"] == 2
    assert summary["metrics"]["gpu_sample_count"] == 0
    assert summary["metrics"]["start_gate_sample_count"] == 2
    assert summary["metrics"]["start_gate_accepted_sample_count"] == 0
    assert summary["metrics"]["start_gate_temperature_gpu_c"]["max"] == 41.0
    assert summary["external_llm_requests"]["request_count"] == 0


def test_gpu_environment_preflight_warning_ignores_small_utilization_spike() -> None:
    warning = controlled_external._gpu_environment_preflight_warning(
        {
            "power_draw_w": 15.0,
            "power_draw_w_max": 16.0,
            "utilization_gpu_pct": 3.0,
            "utilization_gpu_pct_max": 9.0,
        }
    )

    assert warning is None


def test_gpu_environment_preflight_warning_flags_high_power() -> None:
    warning = controlled_external._gpu_environment_preflight_warning(
        {
            "power_draw_w": 20.0,
            "power_draw_w_max": 48.0,
            "utilization_gpu_pct": 3.0,
            "utilization_gpu_pct_max": 9.0,
        }
    )

    assert warning == "GPU power draw reached 48.0 W before controlled work"


def test_gpu_environment_preflight_warning_flags_sustained_utilization() -> None:
    warning = controlled_external._gpu_environment_preflight_warning(
        {
            "power_draw_w": 15.0,
            "power_draw_w_max": 16.0,
            "utilization_gpu_pct": 12.0,
            "utilization_gpu_pct_max": 18.0,
        }
    )

    assert warning == "GPU utilization averaged 12% before controlled work"


def test_start_temperature_gate_records_in_band_sample(tmp_path) -> None:
    db_path = tmp_path / "start_gate.sqlite"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="start-gate")

    provider = SequenceTelemetryProvider([40.0, 55.0])
    temp_c = _wait_for_start_temperature_gate(
        db_path=db_path,
        run_id=run_id,
        provider=provider,
        gate=StartTemperatureGateConfig(
            target_temp_c=55.0,
            tolerance_c=1.0,
            warmup_command=[sys.executable, "-c", "print('warm')"],
            poll_sec=0.0,
            max_cycles=3,
        ),
    )

    with connect(db_path) as conn:
        samples = fetch_gpu_samples(conn, run_id)

    assert temp_c == 55.0
    assert provider.sample_count == 2
    assert len(samples) == 2
    assert samples[0]["temperature_gpu_c"] == 40.0
    assert samples[1]["temperature_gpu_c"] == 55.0
    first_raw = json.loads(samples[0]["raw_json"])
    accepted_raw = json.loads(samples[1]["raw_json"])
    assert first_raw["start_temperature_gate"] is True
    assert first_raw["start_temperature_gate_accepted"] is False
    assert accepted_raw["start_temperature_gate_accepted"] is True


def test_start_temperature_gate_requires_stable_in_band_samples(tmp_path) -> None:
    db_path = tmp_path / "start_gate_stable.sqlite"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="start-gate-stable")

    provider = SequenceTelemetryProvider([55.0, 40.0, 55.0, 55.0])
    temp_c = _wait_for_start_temperature_gate(
        db_path=db_path,
        run_id=run_id,
        provider=provider,
        gate=StartTemperatureGateConfig(
            target_temp_c=55.0,
            tolerance_c=1.0,
            stable_samples=2,
            poll_sec=0.0,
            max_cycles=4,
        ),
    )

    with connect(db_path) as conn:
        samples = fetch_gpu_samples(conn, run_id)

    assert temp_c == 55.0
    assert provider.sample_count == 4
    assert len(samples) == 4
    assert samples[-1]["temperature_gpu_c"] == 55.0
    raw_rows = [json.loads(sample["raw_json"]) for sample in samples]
    assert [row["start_temperature_gate_accepted"] for row in raw_rows] == [
        False,
        False,
        False,
        True,
    ]
    assert raw_rows[-1]["start_temperature_gate_stable_count"] == 2


def test_start_temperature_gate_records_failed_gate_samples(tmp_path) -> None:
    db_path = tmp_path / "start_gate_failed_trace.sqlite"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="start-gate-failed-trace")

    provider = SequenceTelemetryProvider([40.0, 41.0])
    with pytest.raises(TimeoutError, match="did not reach start band"):
        _wait_for_start_temperature_gate(
            db_path=db_path,
            run_id=run_id,
            provider=provider,
            gate=StartTemperatureGateConfig(
                target_temp_c=55.0,
                tolerance_c=1.0,
                poll_sec=0.0,
                max_cycles=2,
            ),
        )

    with connect(db_path) as conn:
        samples = fetch_gpu_samples(conn, run_id)

    assert len(samples) == 2
    assert [sample["temperature_gpu_c"] for sample in samples] == [40.0, 41.0]
    raw_rows = [json.loads(sample["raw_json"]) for sample in samples]
    assert all(row["start_temperature_gate"] is True for row in raw_rows)
    assert all(row["start_temperature_gate_accepted"] is False for row in raw_rows)


def test_start_temperature_gate_uses_fine_warmup_near_band(tmp_path) -> None:
    db_path = tmp_path / "start_gate_fine.sqlite"
    coarse_marker = tmp_path / "coarse.txt"
    fine_marker = tmp_path / "fine.txt"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="start-gate-fine")

    provider = SequenceTelemetryProvider([40.0, 52.0, 55.0])
    temp_c = _wait_for_start_temperature_gate(
        db_path=db_path,
        run_id=run_id,
        provider=provider,
        gate=StartTemperatureGateConfig(
            target_temp_c=56.0,
            tolerance_c=1.0,
            warmup_command=[
                sys.executable,
                "-c",
                f"from pathlib import Path; Path({str(coarse_marker)!r}).write_text('coarse')",
            ],
            fine_warmup_command=[
                sys.executable,
                "-c",
                f"from pathlib import Path; Path({str(fine_marker)!r}).write_text('fine')",
            ],
            fine_warmup_within_c=4.0,
            poll_sec=0.0,
            max_cycles=4,
        ),
    )

    assert temp_c == 55.0
    assert coarse_marker.read_text(encoding="utf-8") == "coarse"
    assert fine_marker.read_text(encoding="utf-8") == "fine"


def test_start_temperature_gate_formats_adaptive_warmup_duration(tmp_path) -> None:
    db_path = tmp_path / "start_gate_adaptive.sqlite"
    duration_marker = tmp_path / "duration.txt"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="start-gate-adaptive")

    provider = SequenceTelemetryProvider([50.0, 55.0])
    temp_c = _wait_for_start_temperature_gate(
        db_path=db_path,
        run_id=run_id,
        provider=provider,
        gate=StartTemperatureGateConfig(
            target_temp_c=55.0,
            tolerance_c=1.0,
            warmup_command=[
                sys.executable,
                "-c",
                "import sys; from pathlib import Path; Path(sys.argv[1]).write_text(sys.argv[2])",
                str(duration_marker),
                "{duration_sec}",
            ],
            adaptive_warmup_sec_per_c=0.03,
            adaptive_warmup_min_sec=0.02,
            adaptive_warmup_max_sec=0.50,
            poll_sec=0.0,
            max_cycles=3,
        ),
    )

    assert temp_c == 55.0
    assert duration_marker.read_text(encoding="utf-8") == "0.120"


def test_start_temperature_gate_requires_adaptive_duration_for_placeholder(
    tmp_path,
) -> None:
    db_path = tmp_path / "start_gate_bad_adaptive.sqlite"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="start-gate-bad-adaptive")

    provider = SequenceTelemetryProvider([50.0])
    with pytest.raises(ValueError, match="duration_sec"):
        _wait_for_start_temperature_gate(
            db_path=db_path,
            run_id=run_id,
            provider=provider,
            gate=StartTemperatureGateConfig(
                target_temp_c=55.0,
                tolerance_c=1.0,
                warmup_command=["echo", "{duration_sec}"],
                poll_sec=0.0,
                max_cycles=1,
            ),
        )


def test_start_temperature_gate_formats_hold_warmup_duration(tmp_path) -> None:
    db_path = tmp_path / "start_gate_hold.sqlite"
    duration_marker = tmp_path / "hold-duration.txt"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="start-gate-hold")

    provider = SequenceTelemetryProvider([44.0, 44.0])
    temp_c = _wait_for_start_temperature_gate(
        db_path=db_path,
        run_id=run_id,
        provider=provider,
        gate=StartTemperatureGateConfig(
            target_temp_c=44.0,
            tolerance_c=1.0,
            stable_samples=2,
            hold_warmup_command=[
                sys.executable,
                "-c",
                "import sys; from pathlib import Path; Path(sys.argv[1]).write_text(sys.argv[2])",
                str(duration_marker),
                "{duration_sec}",
            ],
            hold_warmup_sec_per_c=0.05,
            hold_warmup_min_sec=0.02,
            hold_warmup_max_sec=0.20,
            poll_sec=0.0,
            max_cycles=2,
        ),
    )

    assert temp_c == 44.0
    assert duration_marker.read_text(encoding="utf-8") == "0.050"


def test_start_temperature_gate_requires_hold_duration_for_placeholder(
    tmp_path,
) -> None:
    db_path = tmp_path / "start_gate_bad_hold.sqlite"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="start-gate-bad-hold")

    provider = SequenceTelemetryProvider([44.0])
    with pytest.raises(ValueError, match="hold command uses"):
        _wait_for_start_temperature_gate(
            db_path=db_path,
            run_id=run_id,
            provider=provider,
            gate=StartTemperatureGateConfig(
                target_temp_c=44.0,
                tolerance_c=1.0,
                stable_samples=2,
                hold_warmup_command=["echo", "{duration_sec}"],
                poll_sec=0.0,
                max_cycles=1,
            ),
        )


def test_start_temperature_gate_uses_fast_poll_after_overshoot(
    tmp_path,
    monkeypatch,
) -> None:
    db_path = tmp_path / "start_gate_overshoot.sqlite"
    sleeps: list[float] = []
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="start-gate-overshoot")

    monkeypatch.setattr(time, "sleep", lambda seconds: sleeps.append(seconds))
    provider = SequenceTelemetryProvider([40.0, 58.0, 55.0])
    temp_c = _wait_for_start_temperature_gate(
        db_path=db_path,
        run_id=run_id,
        provider=provider,
        gate=StartTemperatureGateConfig(
            target_temp_c=54.0,
            tolerance_c=1.0,
            warmup_command=[sys.executable, "-c", "print('warm')"],
            poll_sec=2.0,
            overshoot_poll_sec=0.05,
            max_cycles=4,
        ),
    )

    assert temp_c == 55.0
    assert sleeps == [0.05]


def test_start_temperature_gate_rejects_negative_overshoot_poll(tmp_path) -> None:
    db_path = tmp_path / "start_gate_bad_overshoot.sqlite"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="start-gate-bad-overshoot")

    provider = SequenceTelemetryProvider([40.0])
    with pytest.raises(ValueError, match="overshoot poll"):
        _wait_for_start_temperature_gate(
            db_path=db_path,
            run_id=run_id,
            provider=provider,
            gate=StartTemperatureGateConfig(
                target_temp_c=54.0,
                tolerance_c=1.0,
                overshoot_poll_sec=-0.1,
            ),
        )


def test_start_temperature_gate_rejects_zero_stable_samples(tmp_path) -> None:
    db_path = tmp_path / "start_gate_bad_stable.sqlite"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="start-gate-bad-stable")

    provider = SequenceTelemetryProvider([55.0])
    with pytest.raises(ValueError, match="stable samples"):
        _wait_for_start_temperature_gate(
            db_path=db_path,
            run_id=run_id,
            provider=provider,
            gate=StartTemperatureGateConfig(
                target_temp_c=55.0,
                stable_samples=0,
            ),
        )


def test_start_temperature_gate_rejects_invalid_adaptive_warmup(tmp_path) -> None:
    db_path = tmp_path / "start_gate_bad_adaptive_config.sqlite"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="start-gate-bad-adaptive-config")

    provider = SequenceTelemetryProvider([50.0])
    with pytest.raises(ValueError, match="adaptive warmup seconds"):
        _wait_for_start_temperature_gate(
            db_path=db_path,
            run_id=run_id,
            provider=provider,
            gate=StartTemperatureGateConfig(
                target_temp_c=55.0,
                adaptive_warmup_sec_per_c=0.0,
            ),
        )


def test_start_temperature_gate_rejects_invalid_hold_warmup(tmp_path) -> None:
    db_path = tmp_path / "start_gate_bad_hold_config.sqlite"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="start-gate-bad-hold-config")

    provider = SequenceTelemetryProvider([44.0])
    with pytest.raises(ValueError, match="hold warmup seconds"):
        _wait_for_start_temperature_gate(
            db_path=db_path,
            run_id=run_id,
            provider=provider,
            gate=StartTemperatureGateConfig(
                target_temp_c=44.0,
                hold_warmup_sec_per_c=0.0,
            ),
        )


def test_start_temperature_gate_time_can_be_excluded_from_run_duration(tmp_path) -> None:
    db_path = tmp_path / "start_gate_duration.sqlite"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="start-gate-duration")
        original_started_at_ns = int(get_run(conn, run_id)["started_at_ns"])

    time.sleep(0.001)
    _reset_run_start_after_gate(db_path=db_path, run_id=run_id)

    with connect(db_path) as conn:
        updated_started_at_ns = int(get_run(conn, run_id)["started_at_ns"])

    assert updated_started_at_ns > original_started_at_ns


def test_max_temperature_guard_records_sample(tmp_path) -> None:
    db_path = tmp_path / "max_temp_guard.sqlite"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="max-temp-guard")

    temp_c = _sample_max_temperature_guard(
        db_path=db_path,
        run_id=run_id,
        provider=SequenceTelemetryProvider([61.0]),
        guard=MaxTemperatureAbortConfig(max_temp_c=62.0),
        job_id="req0-prefill-0",
    )

    with connect(db_path) as conn:
        samples = fetch_gpu_samples(conn, run_id)

    assert temp_c == 61.0
    assert len(samples) == 1
    raw = json.loads(samples[0]["raw_json"])
    assert raw["max_temperature_abort_guard"] is True
    assert raw["max_temperature_abort_c"] == 62.0
    assert raw["guarded_job_id"] == "req0-prefill-0"


class _InnerAdmissionController:
    def __init__(self) -> None:
        self.called = False

    def before_job(self, **_kwargs):
        self.called = True
        return None


def test_safety_admission_controller_aborts_before_hot_job(tmp_path) -> None:
    db_path = tmp_path / "max_temp_abort.sqlite"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="max-temp-abort")
    inner = _InnerAdmissionController()

    controller = _SafetyAdmissionController(
        inner=inner,
        db_path=db_path,
        run_id=run_id,
        provider=SequenceTelemetryProvider([63.0]),
        max_temperature_abort=MaxTemperatureAbortConfig(max_temp_c=62.0),
    )

    with pytest.raises(ExperimentSafetyAbort, match="abort ceiling"):
        controller.before_job(
            job_id="req0-prefill-0",
            workload_name="serving",
            workload_class="prefill",
            batch_size=None,
        )

    assert inner.called is False


def test_controlled_external_serving_safety_abort_writes_partial_report(
    tmp_path,
    monkeypatch,
) -> None:
    db_path = tmp_path / "serving_safety_abort.sqlite"
    out_dir = tmp_path / "serving_safety_abort_report"
    provider = SequenceTelemetryProvider([63.0])
    monkeypatch.setattr(
        "locality.experiments.controlled_external_experiment.select_provider",
        lambda _name: SimpleNamespace(provider=provider, notice=None),
    )

    with pytest.raises(ExperimentSafetyAbort, match="abort ceiling"):
        run_controlled_external_serving_experiment(
            config=ControlledExternalServingExperimentConfig(
                serving=ExternalServingConfig(
                    scheduler="fifo",
                    timeout_sec=5.0,
                    requests=[
                        ExternalServingRequestSpec(
                            request_id="req0",
                            prefill=[
                                ExternalServingPhaseSpec(
                                    command=[sys.executable, "-c", "print('prefill')"],
                                    workload_class="prefill",
                                )
                            ],
                        )
                    ],
                ),
                run_name="serving-safety-abort",
                output_db=db_path,
                out_dir=out_dir,
                provider="sequence",
                interval_sec=0.01,
                max_temperature_abort=MaxTemperatureAbortConfig(max_temp_c=62.0),
            ),
            policy_name="noop",
            policy_config_path=None,
        )

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["metrics"]["gpu_sample_count"] >= 1
    assert summary["metrics"]["controller_decision_count"] == 0
