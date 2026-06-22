from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any, Mapping, Protocol

from locality.control.policy_base import ControlDecision

from locality.workloads.workload_events import WorkloadEventLogger


@dataclass(frozen=True, slots=True)
class ExternalJobSpec:
    command: list[str]
    workload_class: str
    workload_name: str | None = None
    label: str | None = None
    warmup: bool = False


@dataclass(frozen=True, slots=True)
class ExternalWorkloadConfig:
    command: list[str] = field(default_factory=list)
    workload_name: str = "external"
    workload_class: str = "external"
    timeout_sec: float | None = None
    repeat_count: int = 1
    cooldown_sec: float = 0.0
    jobs: list[ExternalJobSpec] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ExternalPlannedJob:
    command: list[str]
    workload_name: str
    workload_class: str
    job_id: str
    cycle_index: int
    job_index: int
    label: str | None = None
    warmup: bool = False


@dataclass(frozen=True, slots=True)
class ExternalWorkloadResult:
    returncode: int
    latency_ms: float
    stdout_tail: str
    stderr_tail: str
    job_count: int = 1
    successful_count: int = 0
    failed_count: int = 0

    @property
    def success(self) -> bool:
        return self.returncode == 0


class AdmissionController(Protocol):
    def before_job(
        self,
        *,
        job_id: str,
        workload_name: str,
        workload_class: str,
        batch_size: int | None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ControlDecision | None:
        """Return an admission decision before an external workload job starts."""


def _tail(value: str, limit: int = 4000) -> str:
    return value[-limit:]


def _as_text(value: bytes | str | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return value


def _planned_jobs(config: ExternalWorkloadConfig) -> list[ExternalPlannedJob]:
    if config.jobs:
        planned_jobs: list[ExternalPlannedJob] = []
        for cycle_index in range(config.repeat_count):
            for job_index, job in enumerate(config.jobs):
                label = job.label or f"{job.workload_class}-{job_index}"
                planned_jobs.append(
                    ExternalPlannedJob(
                        command=job.command,
                        workload_name=job.workload_name or config.workload_name,
                        workload_class=job.workload_class,
                        job_id=f"{label}-{cycle_index}",
                        cycle_index=cycle_index,
                        job_index=job_index,
                        label=job.label,
                        warmup=job.warmup,
                    )
                )
        return planned_jobs

    return [
        ExternalPlannedJob(
            command=config.command,
            workload_name=config.workload_name,
            workload_class=config.workload_class,
            job_id=f"{config.workload_class}-{job_index}",
            cycle_index=0,
            job_index=job_index,
        )
        for job_index in range(config.repeat_count)
    ]


def _validate_config(config: ExternalWorkloadConfig) -> None:
    if config.jobs:
        for index, job in enumerate(config.jobs):
            if not job.command:
                raise ValueError(f"external workload plan job {index} command must not be empty")
            if not job.workload_class:
                raise ValueError(f"external workload plan job {index} workload_class must not be empty")
    elif not config.command:
        raise ValueError("external workload command must not be empty")
    if config.repeat_count < 1:
        raise ValueError("repeat_count must be at least 1")
    if config.cooldown_sec < 0:
        raise ValueError("cooldown_sec must be non-negative")


def run_external_workload(
    *,
    db_path: Path,
    run_id: str,
    config: ExternalWorkloadConfig,
    admission_controller: AdmissionController | None = None,
) -> ExternalWorkloadResult:
    _validate_config(config)
    planned_jobs = _planned_jobs(config)

    logger = WorkloadEventLogger(db_path, run_id)
    logger.log(
        "workload_start",
        workload_name=config.workload_name,
        workload_class=config.workload_class,
        metadata={
            "command": config.command,
            "jobs": [
                {
                    "command": job.command,
                    "workload_class": job.workload_class,
                    "workload_name": job.workload_name,
                    "label": job.label,
                    "warmup": job.warmup,
                }
                for job in config.jobs
            ],
            "timeout_sec": config.timeout_sec,
            "repeat_count": config.repeat_count,
            "cooldown_sec": config.cooldown_sec,
        },
    )
    total_started = time.monotonic()
    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    first_failure_returncode: int | None = None
    successful_count = 0
    failed_count = 0

    for planned_index, job in enumerate(planned_jobs):
        controller_decision = None
        if admission_controller is not None:
            controller_decision = admission_controller.before_job(
                job_id=job.job_id,
                workload_name=job.workload_name,
                workload_class=job.workload_class,
                batch_size=None,
            )
            if controller_decision and controller_decision.decision == "delay":
                time.sleep(max(0, controller_decision.delay_ms) / 1000.0)

        logger.log(
            "job_start",
            job_id=job.job_id,
            workload_name=job.workload_name,
            workload_class=job.workload_class,
            metadata={
                "command": job.command,
                "job_index": job.job_index,
                "cycle_index": job.cycle_index,
                "planned_index": planned_index,
                "planned_count": len(planned_jobs),
                "label": job.label,
                "warmup": job.warmup,
                "admission_decision": controller_decision.decision
                if controller_decision
                else None,
                "admission_delay_ms": controller_decision.delay_ms
                if controller_decision
                else 0,
            },
        )
        job_started = time.monotonic()
        try:
            completed = subprocess.run(
                job.command,
                capture_output=True,
                text=True,
                timeout=config.timeout_sec,
                check=False,
            )
            returncode = completed.returncode
            stdout_tail = _tail(completed.stdout)
            stderr_tail = _tail(completed.stderr)
        except subprocess.TimeoutExpired as exc:
            returncode = 124
            stdout_tail = _tail(_as_text(exc.stdout))
            stderr_tail = _tail(_as_text(exc.stderr) or "timeout expired")
        latency_ms = (time.monotonic() - job_started) * 1000.0
        success = returncode == 0
        if success:
            successful_count += 1
        else:
            failed_count += 1
            if first_failure_returncode is None:
                first_failure_returncode = returncode

        stdout_chunks.append(stdout_tail)
        stderr_chunks.append(stderr_tail)
        logger.log(
            "job_end",
            job_id=job.job_id,
            workload_name=job.workload_name,
            workload_class=job.workload_class,
            latency_ms=latency_ms,
            success=success,
            metadata={
                "command": job.command,
                "job_index": job.job_index,
                "cycle_index": job.cycle_index,
                "planned_index": planned_index,
                "planned_count": len(planned_jobs),
                "label": job.label,
                "warmup": job.warmup,
                "returncode": returncode,
                "stdout_tail": stdout_tail,
                "stderr_tail": stderr_tail,
            },
        )

        if config.cooldown_sec > 0 and planned_index < len(planned_jobs) - 1:
            time.sleep(config.cooldown_sec)

    result = ExternalWorkloadResult(
        returncode=first_failure_returncode if first_failure_returncode is not None else 0,
        latency_ms=(time.monotonic() - total_started) * 1000.0,
        stdout_tail=_tail("\n".join(stdout_chunks)),
        stderr_tail=_tail("\n".join(stderr_chunks)),
        job_count=len(planned_jobs),
        successful_count=successful_count,
        failed_count=failed_count,
    )
    logger.log(
        "workload_end",
        workload_name=config.workload_name,
        workload_class=config.workload_class,
        success=result.success,
        metadata={
            "returncode": result.returncode,
            "elapsed_ms": result.latency_ms,
            "job_count": result.job_count,
            "successful_count": result.successful_count,
            "failed_count": result.failed_count,
        },
    )
    return result
