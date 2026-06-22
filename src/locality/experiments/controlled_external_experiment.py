from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any, Callable, Mapping

from locality.analysis.report import analyze_run
from locality.collector import CollectionLoopResult, collect_existing_run_until_stopped
from locality.config import load_yaml
from locality.control.policy_base import ControlDecision
from locality.control.realtime_admission import RealtimeAdmissionController, RealtimeAdmissionStats
from locality.experiments.replay import build_policy
from locality.telemetry.base import TelemetryProvider
from locality.telemetry.providers import select_provider
from locality.telemetry.schema import GpuSample
from locality.telemetry.storage import (
    connect,
    create_run,
    finalize_run,
    initialize_schema,
    insert_gpu_samples,
)
from locality.workloads.external import (
    ExternalJobSpec,
    ExternalWorkloadConfig,
    ExternalWorkloadResult,
    run_external_workload,
)
from locality.workloads.external_serving import (
    ExternalServingConfig,
    ExternalServingWorkloadResult,
    run_external_serving_workload,
)
from locality.workloads.workload_events import WorkloadEventLogger


@dataclass(frozen=True, slots=True)
class StartTemperatureGateConfig:
    target_temp_c: float
    tolerance_c: float = 1.0
    warmup_command: list[str] = field(default_factory=list)
    fine_warmup_command: list[str] = field(default_factory=list)
    fine_warmup_within_c: float = 4.0
    poll_sec: float = 2.0
    overshoot_poll_sec: float | None = None
    stable_samples: int = 1
    hold_warmup_command: list[str] = field(default_factory=list)
    hold_warmup_sec_per_c: float | None = None
    hold_warmup_min_sec: float = 0.02
    hold_warmup_max_sec: float = 0.2
    adaptive_warmup_sec_per_c: float | None = None
    adaptive_warmup_min_sec: float = 0.02
    adaptive_warmup_max_sec: float = 1.0
    max_cycles: int = 90
    warmup_timeout_sec: float | None = None


@dataclass(frozen=True, slots=True)
class MaxTemperatureAbortConfig:
    max_temp_c: float


@dataclass(frozen=True, slots=True)
class ControlledExternalExperimentConfig:
    command: list[str]
    run_name: str
    output_db: Path
    out_dir: Path
    workload_class: str = "external"
    provider: str = "auto"
    interval_sec: float = 1.0
    timeout_sec: float | None = None
    repeat_count: int = 1
    cooldown_sec: float = 0.0
    debt_threshold_c: float = 75.0
    jobs: list[ExternalJobSpec] | None = None
    start_temperature_gate: StartTemperatureGateConfig | None = None
    max_temperature_abort: MaxTemperatureAbortConfig | None = None


@dataclass(frozen=True, slots=True)
class ControlledExternalServingExperimentConfig:
    serving: ExternalServingConfig
    run_name: str
    output_db: Path
    out_dir: Path
    provider: str = "auto"
    interval_sec: float = 1.0
    debt_threshold_c: float = 75.0
    start_temperature_gate: StartTemperatureGateConfig | None = None
    max_temperature_abort: MaxTemperatureAbortConfig | None = None


@dataclass(frozen=True, slots=True)
class ControlledExternalExperimentResult:
    run_id: str
    policy_name: str
    gpu_sample_count: int
    workload: ExternalWorkloadResult
    controller_stats: RealtimeAdmissionStats
    report_dir: Path
    collection_error: str | None = None


@dataclass(frozen=True, slots=True)
class ControlledExternalServingExperimentResult:
    run_id: str
    policy_name: str
    gpu_sample_count: int
    workload: ExternalServingWorkloadResult
    controller_stats: RealtimeAdmissionStats
    report_dir: Path
    collection_error: str | None = None


ProgressCallback = Callable[[str], None]


class ExperimentSafetyAbort(RuntimeError):
    """Raised when an experiment-level safety guard stops a run."""


class _SafetyAdmissionController:
    def __init__(
        self,
        *,
        inner: RealtimeAdmissionController,
        db_path: Path,
        run_id: str,
        provider: TelemetryProvider,
        max_temperature_abort: MaxTemperatureAbortConfig | None,
    ) -> None:
        self._inner = inner
        self._db_path = db_path
        self._run_id = run_id
        self._provider = provider
        self._max_temperature_abort = max_temperature_abort

    def before_job(
        self,
        *,
        job_id: str,
        workload_name: str,
        workload_class: str,
        batch_size: int | None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ControlDecision | None:
        if self._max_temperature_abort is not None:
            temp_c = _sample_max_temperature_guard(
                db_path=self._db_path,
                run_id=self._run_id,
                provider=self._provider,
                guard=self._max_temperature_abort,
                job_id=job_id,
            )
            if temp_c is not None and temp_c >= self._max_temperature_abort.max_temp_c:
                raise ExperimentSafetyAbort(
                    f"GPU temperature {temp_c:.1f} C reached abort ceiling "
                    f"{self._max_temperature_abort.max_temp_c:.1f} C before {job_id}"
                )
        return self._inner.before_job(
            job_id=job_id,
            workload_name=workload_name,
            workload_class=workload_class,
            batch_size=batch_size,
            metadata=metadata,
        )


def _primary_gpu_temp_c(samples: list[GpuSample]) -> float | None:
    for sample in samples:
        if sample.temperature_gpu_c is not None:
            return float(sample.temperature_gpu_c)
    return None


def _optional_float(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:
        return None


def _gpu_environment_preflight_metadata() -> dict[str, Any]:
    samples: list[dict[str, float | None]] = []
    raw_queries: list[str] = []
    for index in range(3):
        metadata = _gpu_environment_preflight_sample()
        if not metadata.get("available"):
            return metadata
        raw_query = metadata.get("raw_query")
        if isinstance(raw_query, str):
            raw_queries.append(raw_query)
        samples.append(
            {
                "temperature_gpu_c": metadata.get("temperature_gpu_c"),
                "power_draw_w": metadata.get("power_draw_w"),
                "utilization_gpu_pct": metadata.get("utilization_gpu_pct"),
                "memory_used_mb": metadata.get("memory_used_mb"),
            }
        )
        if index < 2:
            time.sleep(0.5)

    values = _summarize_gpu_environment_preflight_samples(samples)
    warning = _gpu_environment_preflight_warning(values)
    return {
        "available": True,
        "sample_count": len(samples),
        "raw_queries": raw_queries,
        **values,
        "warning": warning,
    }


def _gpu_environment_preflight_sample() -> dict[str, Any]:
    query_command = [
        "nvidia-smi",
        "--query-gpu=temperature.gpu,power.draw,utilization.gpu,memory.used",
        "--format=csv,noheader,nounits",
    ]
    try:
        query = subprocess.run(
            query_command,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "available": False,
            "warning": f"nvidia-smi preflight failed: {exc}",
        }
    if query.returncode != 0:
        return {
            "available": False,
            "warning": (query.stderr or query.stdout or "nvidia-smi preflight failed")[-1000:],
        }

    line = (query.stdout or "").strip().splitlines()[0] if query.stdout else ""
    parts = [part.strip() for part in line.split(",")]
    values = {
        "temperature_gpu_c": _optional_float(parts[0]) if len(parts) > 0 else None,
        "power_draw_w": _optional_float(parts[1]) if len(parts) > 1 else None,
        "utilization_gpu_pct": _optional_float(parts[2]) if len(parts) > 2 else None,
        "memory_used_mb": _optional_float(parts[3]) if len(parts) > 3 else None,
    }
    return {
        "available": True,
        "query_command": query_command,
        "raw_query": line,
        **values,
    }


def _summarize_gpu_environment_preflight_samples(
    samples: list[dict[str, float | None]],
) -> dict[str, float | None]:
    return {
        "temperature_gpu_c": _average_present(samples, "temperature_gpu_c"),
        "temperature_gpu_c_max": _max_present(samples, "temperature_gpu_c"),
        "power_draw_w": _average_present(samples, "power_draw_w"),
        "power_draw_w_max": _max_present(samples, "power_draw_w"),
        "utilization_gpu_pct": _average_present(samples, "utilization_gpu_pct"),
        "utilization_gpu_pct_max": _max_present(samples, "utilization_gpu_pct"),
        "memory_used_mb": _average_present(samples, "memory_used_mb"),
        "memory_used_mb_max": _max_present(samples, "memory_used_mb"),
    }


def _average_present(samples: list[dict[str, float | None]], field: str) -> float | None:
    values: list[float] = []
    for sample in samples:
        value = sample.get(field)
        if value is not None:
            values.append(value)
    return None if not values else float(sum(values) / len(values))


def _max_present(samples: list[dict[str, float | None]], field: str) -> float | None:
    values: list[float] = []
    for sample in samples:
        value = sample.get(field)
        if value is not None:
            values.append(value)
    return None if not values else float(max(values))


def _gpu_environment_preflight_warning(values: dict[str, float | None]) -> str | None:
    utilization = values.get("utilization_gpu_pct")
    max_utilization = values.get("utilization_gpu_pct_max")
    max_power_draw = values.get("power_draw_w_max")
    if max_power_draw is not None and max_power_draw > 30:
        return f"GPU power draw reached {max_power_draw:.1f} W before controlled work"
    if utilization is not None and utilization > 10:
        return f"GPU utilization averaged {utilization:.0f}% before controlled work"
    if max_utilization is not None and max_utilization > 20:
        return f"GPU utilization spiked to {max_utilization:.0f}% before controlled work"
    return None


def _record_gpu_environment_preflight(*, db_path: Path, run_id: str) -> None:
    metadata = _gpu_environment_preflight_metadata()
    WorkloadEventLogger(db_path, run_id).log(
        "gpu_environment_preflight",
        workload_name="gpu-environment-preflight",
        workload_class="protocol",
        success=metadata.get("warning") is None,
        metadata=metadata,
    )


def _sample_max_temperature_guard(
    *,
    db_path: Path,
    run_id: str,
    provider: TelemetryProvider,
    guard: MaxTemperatureAbortConfig,
    job_id: str,
) -> float | None:
    if guard.max_temp_c <= 0:
        raise ValueError("max temperature abort ceiling must be greater than zero")
    samples = list(provider.sample())
    temp_c = _primary_gpu_temp_c(samples)
    for sample in samples:
        sample.raw = {
            **sample.raw,
            "max_temperature_abort_guard": True,
            "max_temperature_abort_c": guard.max_temp_c,
            "guarded_job_id": job_id,
        }
    if samples:
        with connect(db_path) as conn:
            initialize_schema(conn)
            insert_gpu_samples(conn, run_id, samples)
            conn.commit()
    return temp_c


def _record_start_gate_sample(
    *,
    db_path: Path,
    run_id: str,
    samples: list[GpuSample],
    cycle: int,
    in_band: bool,
    stable_count: int,
    accepted: bool,
) -> None:
    for sample in samples:
        sample.raw = {
            **sample.raw,
            "start_temperature_gate": True,
            "start_temperature_gate_cycle": cycle,
            "start_temperature_gate_in_band": in_band,
            "start_temperature_gate_stable_count": stable_count,
            "start_temperature_gate_accepted": accepted,
        }
    with connect(db_path) as conn:
        initialize_schema(conn)
        insert_gpu_samples(conn, run_id, samples)
        conn.commit()


def _reset_run_start_after_gate(*, db_path: Path, run_id: str) -> None:
    with connect(db_path) as conn:
        conn.execute(
            "UPDATE runs SET started_at_ns = ? WHERE run_id = ?",
            (time.time_ns(), run_id),
        )
        conn.commit()


def _finalize_failed_start_gate_run(
    *,
    db_path: Path,
    run_id: str,
    out_dir: Path,
    debt_threshold_c: float,
    error: Exception,
) -> None:
    WorkloadEventLogger(db_path, run_id).log(
        "start_temperature_gate_failed",
        workload_name="start-temperature-gate",
        workload_class="protocol",
        success=False,
        metadata={"error": str(error)},
    )
    with connect(db_path) as conn:
        finalize_run(conn, run_id)
    analyze_run(
        db_path=db_path,
        run_id=run_id,
        out_dir=out_dir,
        debt_threshold_c=debt_threshold_c,
    )


def _run_warmup_command(
    *,
    command: list[str],
    timeout_sec: float | None,
) -> None:
    if not command:
        return
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    if completed.returncode == 0:
        return
    stderr_tail = (completed.stderr or "")[-1000:]
    stdout_tail = (completed.stdout or "")[-1000:]
    detail = stderr_tail or stdout_tail or "no output"
    raise RuntimeError(
        f"start-temperature warmup command failed with exit code {completed.returncode}: {detail}"
    )


def _start_gate_warmup_command(
    *,
    gate: StartTemperatureGateConfig,
    temp_c: float | None,
    low_temp_c: float,
) -> list[str]:
    if temp_c is None:
        return _format_start_gate_warmup_command(
            command=gate.warmup_command,
            gate=gate,
            temp_c=temp_c,
            low_temp_c=low_temp_c,
        )
    if (
        gate.fine_warmup_command
        and gate.fine_warmup_within_c >= 0
        and low_temp_c - temp_c <= gate.fine_warmup_within_c
    ):
        command = gate.fine_warmup_command
    else:
        command = gate.warmup_command
    return _format_start_gate_warmup_command(
        command=command,
        gate=gate,
        temp_c=temp_c,
        low_temp_c=low_temp_c,
    )


def _format_start_gate_warmup_command(
    *,
    command: list[str],
    gate: StartTemperatureGateConfig,
    temp_c: float | None,
    low_temp_c: float,
) -> list[str]:
    if not command:
        return []
    duration_sec = _adaptive_start_gate_duration_sec(
        gate=gate,
        temp_c=temp_c,
        low_temp_c=low_temp_c,
    )
    replacements = {
        "current_temp_c": "nan" if temp_c is None else f"{temp_c:.3f}",
        "deficit_c": "nan" if temp_c is None else f"{max(low_temp_c - temp_c, 0.0):.3f}",
        "duration_sec": "" if duration_sec is None else f"{duration_sec:.3f}",
        "low_temp_c": f"{low_temp_c:.3f}",
        "target_temp_c": f"{gate.target_temp_c:.3f}",
    }
    formatted: list[str] = []
    for arg in command:
        if "{" not in arg:
            formatted.append(arg)
            continue
        if "{duration_sec}" in arg and duration_sec is None:
            raise ValueError(
                "start warmup command uses {duration_sec} but "
                "adaptive warmup seconds per C is not configured"
            )
        try:
            formatted.append(arg.format(**replacements))
        except KeyError as exc:
            raise ValueError(f"unknown start warmup command placeholder: {exc}") from exc
    return formatted


def _format_start_gate_hold_command(
    *,
    gate: StartTemperatureGateConfig,
    temp_c: float,
    high_temp_c: float,
) -> list[str]:
    if not gate.hold_warmup_command:
        return []
    duration_sec = _hold_start_gate_duration_sec(
        gate=gate,
        temp_c=temp_c,
        high_temp_c=high_temp_c,
    )
    replacements = {
        "current_temp_c": f"{temp_c:.3f}",
        "duration_sec": "" if duration_sec is None else f"{duration_sec:.3f}",
        "headroom_c": f"{max(high_temp_c - temp_c, 0.0):.3f}",
        "high_temp_c": f"{high_temp_c:.3f}",
        "target_temp_c": f"{gate.target_temp_c:.3f}",
    }
    formatted: list[str] = []
    for arg in gate.hold_warmup_command:
        if "{" not in arg:
            formatted.append(arg)
            continue
        if "{duration_sec}" in arg and duration_sec is None:
            raise ValueError(
                "start hold command uses {duration_sec} but "
                "hold warmup seconds per C is not configured"
            )
        try:
            formatted.append(arg.format(**replacements))
        except KeyError as exc:
            raise ValueError(f"unknown start hold command placeholder: {exc}") from exc
    return formatted


def _adaptive_start_gate_duration_sec(
    *,
    gate: StartTemperatureGateConfig,
    temp_c: float | None,
    low_temp_c: float,
) -> float | None:
    if gate.adaptive_warmup_sec_per_c is None:
        return None
    deficit_c = 1.0 if temp_c is None else max(low_temp_c - temp_c, 0.0)
    duration_sec = deficit_c * gate.adaptive_warmup_sec_per_c
    return min(
        gate.adaptive_warmup_max_sec,
        max(gate.adaptive_warmup_min_sec, duration_sec),
    )


def _hold_start_gate_duration_sec(
    *,
    gate: StartTemperatureGateConfig,
    temp_c: float,
    high_temp_c: float,
) -> float | None:
    if gate.hold_warmup_sec_per_c is None:
        return None
    headroom_c = max(high_temp_c - temp_c, 0.0)
    duration_sec = headroom_c * gate.hold_warmup_sec_per_c
    return min(
        gate.hold_warmup_max_sec,
        max(gate.hold_warmup_min_sec, duration_sec),
    )


def _wait_for_start_temperature_gate(
    *,
    db_path: Path,
    run_id: str,
    provider: TelemetryProvider,
    gate: StartTemperatureGateConfig,
    progress_callback: ProgressCallback | None = None,
) -> float:
    if gate.target_temp_c <= 0:
        raise ValueError("start temperature target must be greater than zero")
    if gate.tolerance_c < 0:
        raise ValueError("start temperature tolerance must be non-negative")
    if gate.poll_sec < 0:
        raise ValueError("start temperature poll interval must be non-negative")
    if gate.overshoot_poll_sec is not None and gate.overshoot_poll_sec < 0:
        raise ValueError("start temperature overshoot poll interval must be non-negative")
    if gate.stable_samples < 1:
        raise ValueError("start temperature stable samples must be at least one")
    if gate.hold_warmup_sec_per_c is not None and gate.hold_warmup_sec_per_c <= 0:
        raise ValueError("hold warmup seconds per C must be greater than zero")
    if gate.hold_warmup_min_sec < 0:
        raise ValueError("hold warmup minimum duration must be non-negative")
    if gate.hold_warmup_max_sec < 0:
        raise ValueError("hold warmup maximum duration must be non-negative")
    if gate.hold_warmup_max_sec < gate.hold_warmup_min_sec:
        raise ValueError("hold warmup maximum duration must be at least minimum")
    if (
        gate.adaptive_warmup_sec_per_c is not None
        and gate.adaptive_warmup_sec_per_c <= 0
    ):
        raise ValueError("adaptive warmup seconds per C must be greater than zero")
    if gate.adaptive_warmup_min_sec < 0:
        raise ValueError("adaptive warmup minimum duration must be non-negative")
    if gate.adaptive_warmup_max_sec < 0:
        raise ValueError("adaptive warmup maximum duration must be non-negative")
    if gate.adaptive_warmup_max_sec < gate.adaptive_warmup_min_sec:
        raise ValueError("adaptive warmup maximum duration must be at least minimum")
    if gate.max_cycles < 1:
        raise ValueError("start temperature max cycles must be at least one")
    if gate.fine_warmup_within_c < 0:
        raise ValueError("fine warmup threshold must be non-negative")

    low_temp_c = gate.target_temp_c - gate.tolerance_c
    high_temp_c = gate.target_temp_c + gate.tolerance_c
    last_temp_c: float | None = None
    last_samples: list[GpuSample] = []
    in_band_count = 0

    for cycle in range(1, gate.max_cycles + 1):
        samples = list(provider.sample())
        temp_c = _primary_gpu_temp_c(samples)
        if temp_c is not None:
            last_temp_c = temp_c
            last_samples = samples
        if progress_callback is not None:
            temp_text = "unknown" if temp_c is None else f"{temp_c:.1f} C"
            progress_callback(
                f"GPU start temp: {temp_text} "
                f"(target {gate.target_temp_c:g} +/- {gate.tolerance_c:g} C, "
                f"cycle {cycle}/{gate.max_cycles})"
            )
        if temp_c is not None and low_temp_c <= temp_c <= high_temp_c:
            in_band_count += 1
            if in_band_count >= gate.stable_samples:
                _record_start_gate_sample(
                    db_path=db_path,
                    run_id=run_id,
                    samples=samples,
                    cycle=cycle,
                    in_band=True,
                    stable_count=in_band_count,
                    accepted=True,
                )
                return temp_c
            _record_start_gate_sample(
                db_path=db_path,
                run_id=run_id,
                samples=samples,
                cycle=cycle,
                in_band=True,
                stable_count=in_band_count,
                accepted=False,
            )
            hold_command = _format_start_gate_hold_command(
                gate=gate,
                temp_c=temp_c,
                high_temp_c=high_temp_c,
            )
            if hold_command:
                _run_warmup_command(
                    command=hold_command,
                    timeout_sec=gate.warmup_timeout_sec,
                )
            if gate.poll_sec > 0:
                time.sleep(gate.poll_sec)
            continue
        in_band_count = 0
        if samples:
            _record_start_gate_sample(
                db_path=db_path,
                run_id=run_id,
                samples=samples,
                cycle=cycle,
                in_band=False,
                stable_count=in_band_count,
                accepted=False,
            )
        warmup_command = _start_gate_warmup_command(
            gate=gate,
            temp_c=temp_c,
            low_temp_c=low_temp_c,
        )
        if temp_c is None or temp_c > high_temp_c or not warmup_command:
            poll_sec = _start_gate_poll_sec(
                gate=gate,
                temp_c=temp_c,
                high_temp_c=high_temp_c,
            )
            if poll_sec > 0:
                time.sleep(poll_sec)
            continue
        _run_warmup_command(
            command=warmup_command,
            timeout_sec=gate.warmup_timeout_sec,
        )

    if (
        last_temp_c is not None
        and low_temp_c <= last_temp_c <= high_temp_c
        and last_samples
        and in_band_count >= gate.stable_samples
    ):
        _record_start_gate_sample(
            db_path=db_path,
            run_id=run_id,
            samples=last_samples,
            cycle=gate.max_cycles,
            in_band=True,
            stable_count=in_band_count,
            accepted=True,
        )
        return last_temp_c
    final_text = "unknown" if last_temp_c is None else f"{last_temp_c:.1f} C"
    raise TimeoutError(
        f"GPU did not reach start band {low_temp_c:g}-{high_temp_c:g} C "
        f"after {gate.max_cycles} cycles; final temp {final_text}"
    )


def _start_gate_poll_sec(
    *,
    gate: StartTemperatureGateConfig,
    temp_c: float | None,
    high_temp_c: float,
) -> float:
    if temp_c is not None and temp_c > high_temp_c:
        return gate.overshoot_poll_sec if gate.overshoot_poll_sec is not None else gate.poll_sec
    return gate.poll_sec


def run_controlled_external_experiment(
    *,
    config: ControlledExternalExperimentConfig,
    policy_name: str,
    policy_config_path: Path | None,
    progress_callback: ProgressCallback | None = None,
) -> ControlledExternalExperimentResult:
    provider_selection = select_provider(config.provider)
    provider = provider_selection.provider
    policy_config = load_yaml(policy_config_path) if policy_config_path else {}
    policy = build_policy(policy_name, policy_config)

    with connect(config.output_db) as conn:
        initialize_schema(conn)
        run_id = create_run(
            conn,
            run_name=config.run_name,
            config={
                "command": config.command,
                "jobs": [
                    {
                        "command": job.command,
                        "workload_class": job.workload_class,
                        "workload_name": job.workload_name,
                        "label": job.label,
                        "warmup": job.warmup,
                    }
                    for job in (config.jobs or [])
                ],
                "workload_class": config.workload_class,
                "provider": config.provider,
                "interval_sec": config.interval_sec,
                "timeout_sec": config.timeout_sec,
                "repeat_count": config.repeat_count,
                "cooldown_sec": config.cooldown_sec,
                "policy_name": policy_name,
                "policy_config": policy_config,
                "control_mode": "external-admission-delay",
                "max_temperature_abort": (
                    {"max_temp_c": config.max_temperature_abort.max_temp_c}
                    if config.max_temperature_abort is not None
                    else None
                ),
                "start_temperature_gate": (
                    {
                        "target_temp_c": config.start_temperature_gate.target_temp_c,
                        "tolerance_c": config.start_temperature_gate.tolerance_c,
                        "warmup_command": config.start_temperature_gate.warmup_command,
                        "fine_warmup_command": (
                            config.start_temperature_gate.fine_warmup_command
                        ),
                        "fine_warmup_within_c": (
                            config.start_temperature_gate.fine_warmup_within_c
                        ),
                        "poll_sec": config.start_temperature_gate.poll_sec,
                        "overshoot_poll_sec": (
                            config.start_temperature_gate.overshoot_poll_sec
                        ),
                        "stable_samples": config.start_temperature_gate.stable_samples,
                        "hold_warmup_command": (
                            config.start_temperature_gate.hold_warmup_command
                        ),
                        "hold_warmup_sec_per_c": (
                            config.start_temperature_gate.hold_warmup_sec_per_c
                        ),
                        "hold_warmup_min_sec": (
                            config.start_temperature_gate.hold_warmup_min_sec
                        ),
                        "hold_warmup_max_sec": (
                            config.start_temperature_gate.hold_warmup_max_sec
                        ),
                        "adaptive_warmup_sec_per_c": (
                            config.start_temperature_gate.adaptive_warmup_sec_per_c
                        ),
                        "adaptive_warmup_min_sec": (
                            config.start_temperature_gate.adaptive_warmup_min_sec
                        ),
                        "adaptive_warmup_max_sec": (
                            config.start_temperature_gate.adaptive_warmup_max_sec
                        ),
                        "max_cycles": config.start_temperature_gate.max_cycles,
                        "warmup_timeout_sec": config.start_temperature_gate.warmup_timeout_sec,
                    }
                    if config.start_temperature_gate is not None
                    else None
                ),
            },
            notes="controlled external workload experiment",
        )

    _record_gpu_environment_preflight(db_path=config.output_db, run_id=run_id)

    if config.start_temperature_gate is not None:
        try:
            _wait_for_start_temperature_gate(
                db_path=config.output_db,
                run_id=run_id,
                provider=provider,
                gate=config.start_temperature_gate,
                progress_callback=progress_callback,
            )
            _reset_run_start_after_gate(db_path=config.output_db, run_id=run_id)
        except Exception as exc:
            _finalize_failed_start_gate_run(
                db_path=config.output_db,
                run_id=run_id,
                out_dir=config.out_dir,
                debt_threshold_c=config.debt_threshold_c,
                error=exc,
            )
            raise

    stop_event = threading.Event()
    collection_result: CollectionLoopResult | None = None

    def collect_loop() -> None:
        nonlocal collection_result
        collection_result = collect_existing_run_until_stopped(
            db_path=config.output_db,
            run_id=run_id,
            provider=provider,
            interval_sec=config.interval_sec,
            stop_event=stop_event,
        )

    controller = RealtimeAdmissionController(
        db_path=config.output_db,
        run_id=run_id,
        policy=policy,
        config=policy_config,
    )
    admission_controller = _SafetyAdmissionController(
        inner=controller,
        db_path=config.output_db,
        run_id=run_id,
        provider=provider,
        max_temperature_abort=config.max_temperature_abort,
    )
    thread = threading.Thread(target=collect_loop, name="locality-telemetry-collector", daemon=True)
    thread.start()
    safety_abort: ExperimentSafetyAbort | None = None
    workload_result: ExternalWorkloadResult | None = None
    try:
        workload_result = run_external_workload(
            db_path=config.output_db,
            run_id=run_id,
            config=ExternalWorkloadConfig(
                command=config.command,
                workload_name=config.run_name,
                workload_class=config.workload_class,
                timeout_sec=config.timeout_sec,
                repeat_count=config.repeat_count,
                cooldown_sec=config.cooldown_sec,
                jobs=config.jobs or [],
            ),
            admission_controller=admission_controller,
        )
    except ExperimentSafetyAbort as exc:
        safety_abort = exc
    finally:
        controller.close()
        stop_event.set()
        thread.join(timeout=max(5.0, config.interval_sec * 2.0))
        with connect(config.output_db) as conn:
            finalize_run(conn, run_id)

    if collection_result is None:
        collection_result = CollectionLoopResult(gpu_sample_count=0, error="collector did not finish")

    analyze_run(
        db_path=config.output_db,
        run_id=run_id,
        out_dir=config.out_dir,
        debt_threshold_c=config.debt_threshold_c,
    )

    if safety_abort is not None:
        raise safety_abort
    if workload_result is None:
        raise RuntimeError("controlled external workload did not produce a result")

    return ControlledExternalExperimentResult(
        run_id=run_id,
        policy_name=policy.name,
        gpu_sample_count=collection_result.gpu_sample_count,
        workload=workload_result,
        controller_stats=controller.stats,
        report_dir=config.out_dir,
        collection_error=collection_result.error,
    )


def run_controlled_external_serving_experiment(
    *,
    config: ControlledExternalServingExperimentConfig,
    policy_name: str,
    policy_config_path: Path | None,
    progress_callback: ProgressCallback | None = None,
) -> ControlledExternalServingExperimentResult:
    provider_selection = select_provider(config.provider)
    provider = provider_selection.provider
    policy_config = load_yaml(policy_config_path) if policy_config_path else {}
    policy = build_policy(policy_name, policy_config)

    with connect(config.output_db) as conn:
        initialize_schema(conn)
        run_id = create_run(
            conn,
            run_name=config.run_name,
            config={
                "serving": {
                    "workload_name": config.serving.workload_name,
                    "workload_class": config.serving.workload_class,
                    "scheduler": config.serving.scheduler,
                    "decode_window_prefill_wait_sec": (
                        config.serving.decode_window_prefill_wait_sec
                    ),
                    "work_conserving_admission": (
                        config.serving.work_conserving_admission
                    ),
                    "work_conserving_admission_mode": (
                        config.serving.work_conserving_admission_mode
                    ),
                    "timeout_sec": config.serving.timeout_sec,
                    "cooldown_sec": config.serving.cooldown_sec,
                    "request_count": len(config.serving.requests),
                },
                "provider": config.provider,
                "interval_sec": config.interval_sec,
                "policy_name": policy_name,
                "policy_config": policy_config,
                "control_mode": "external-serving-admission-delay",
                "max_temperature_abort": (
                    {"max_temp_c": config.max_temperature_abort.max_temp_c}
                    if config.max_temperature_abort is not None
                    else None
                ),
                "start_temperature_gate": (
                    {
                        "target_temp_c": config.start_temperature_gate.target_temp_c,
                        "tolerance_c": config.start_temperature_gate.tolerance_c,
                        "warmup_command": config.start_temperature_gate.warmup_command,
                        "fine_warmup_command": (
                            config.start_temperature_gate.fine_warmup_command
                        ),
                        "fine_warmup_within_c": (
                            config.start_temperature_gate.fine_warmup_within_c
                        ),
                        "poll_sec": config.start_temperature_gate.poll_sec,
                        "overshoot_poll_sec": (
                            config.start_temperature_gate.overshoot_poll_sec
                        ),
                        "stable_samples": config.start_temperature_gate.stable_samples,
                        "hold_warmup_command": (
                            config.start_temperature_gate.hold_warmup_command
                        ),
                        "hold_warmup_sec_per_c": (
                            config.start_temperature_gate.hold_warmup_sec_per_c
                        ),
                        "hold_warmup_min_sec": (
                            config.start_temperature_gate.hold_warmup_min_sec
                        ),
                        "hold_warmup_max_sec": (
                            config.start_temperature_gate.hold_warmup_max_sec
                        ),
                        "adaptive_warmup_sec_per_c": (
                            config.start_temperature_gate.adaptive_warmup_sec_per_c
                        ),
                        "adaptive_warmup_min_sec": (
                            config.start_temperature_gate.adaptive_warmup_min_sec
                        ),
                        "adaptive_warmup_max_sec": (
                            config.start_temperature_gate.adaptive_warmup_max_sec
                        ),
                        "max_cycles": config.start_temperature_gate.max_cycles,
                        "warmup_timeout_sec": config.start_temperature_gate.warmup_timeout_sec,
                    }
                    if config.start_temperature_gate is not None
                    else None
                ),
            },
            notes="controlled external serving workload experiment",
        )

    _record_gpu_environment_preflight(db_path=config.output_db, run_id=run_id)

    if config.start_temperature_gate is not None:
        try:
            _wait_for_start_temperature_gate(
                db_path=config.output_db,
                run_id=run_id,
                provider=provider,
                gate=config.start_temperature_gate,
                progress_callback=progress_callback,
            )
            _reset_run_start_after_gate(db_path=config.output_db, run_id=run_id)
        except Exception as exc:
            _finalize_failed_start_gate_run(
                db_path=config.output_db,
                run_id=run_id,
                out_dir=config.out_dir,
                debt_threshold_c=config.debt_threshold_c,
                error=exc,
            )
            raise

    stop_event = threading.Event()
    collection_result: CollectionLoopResult | None = None

    def collect_loop() -> None:
        nonlocal collection_result
        collection_result = collect_existing_run_until_stopped(
            db_path=config.output_db,
            run_id=run_id,
            provider=provider,
            interval_sec=config.interval_sec,
            stop_event=stop_event,
        )

    controller = RealtimeAdmissionController(
        db_path=config.output_db,
        run_id=run_id,
        policy=policy,
        config=policy_config,
    )
    admission_controller = _SafetyAdmissionController(
        inner=controller,
        db_path=config.output_db,
        run_id=run_id,
        provider=provider,
        max_temperature_abort=config.max_temperature_abort,
    )
    thread = threading.Thread(
        target=collect_loop,
        name="locality-telemetry-collector",
        daemon=True,
    )
    thread.start()
    safety_abort: ExperimentSafetyAbort | None = None
    workload_result: ExternalServingWorkloadResult | None = None
    try:
        workload_result = run_external_serving_workload(
            db_path=config.output_db,
            run_id=run_id,
            config=config.serving,
            admission_controller=admission_controller,
        )
    except ExperimentSafetyAbort as exc:
        safety_abort = exc
    finally:
        controller.close()
        stop_event.set()
        thread.join(timeout=max(5.0, config.interval_sec * 2.0))
        with connect(config.output_db) as conn:
            finalize_run(conn, run_id)

    if collection_result is None:
        collection_result = CollectionLoopResult(
            gpu_sample_count=0,
            error="collector did not finish",
        )

    analyze_run(
        db_path=config.output_db,
        run_id=run_id,
        out_dir=config.out_dir,
        debt_threshold_c=config.debt_threshold_c,
    )

    if safety_abort is not None:
        raise safety_abort
    if workload_result is None:
        raise RuntimeError("controlled external serving workload did not produce a result")

    return ControlledExternalServingExperimentResult(
        run_id=run_id,
        policy_name=policy.name,
        gpu_sample_count=collection_result.gpu_sample_count,
        workload=workload_result,
        controller_stats=controller.stats,
        report_dir=config.out_dir,
        collection_error=collection_result.error,
    )
