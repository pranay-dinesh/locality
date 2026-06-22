from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Literal

from locality.control.policy_base import ControlDecision
from locality.workloads.external import AdmissionController, _as_text, _tail
from locality.workloads.workload_events import WorkloadEventLogger

ExternalServingScheduler = Literal["fifo", "decode-first", "phase-aware", "decode-window"]
ExternalServingWorkConservingMode = Literal["any-delay", "soft-delay"]


@dataclass(frozen=True, slots=True)
class ExternalServingPhaseSpec:
    command: list[str]
    workload_class: str
    label: str | None = None
    prompt_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class ExternalServingRequestSpec:
    request_id: str
    arrival_sec: float = 0.0
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    prefill: list[ExternalServingPhaseSpec] = field(default_factory=list)
    decode: list[ExternalServingPhaseSpec] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ExternalServingConfig:
    workload_name: str = "external-llm-serving"
    workload_class: str = "external-llm-serving"
    timeout_sec: float | None = None
    cooldown_sec: float = 0.0
    scheduler: ExternalServingScheduler = "fifo"
    decode_window_prefill_wait_sec: float = 1.0
    work_conserving_admission: bool = False
    work_conserving_admission_mode: ExternalServingWorkConservingMode = "any-delay"
    requests: list[ExternalServingRequestSpec] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ExternalServingWorkloadResult:
    returncode: int
    latency_ms: float
    stdout_tail: str
    stderr_tail: str
    job_count: int
    successful_count: int
    failed_count: int
    request_count: int
    completed_request_count: int
    scheduler_delay_ms_slept: int
    scheduler_reorder_count: int
    scheduler_delay_bypass_count: int
    scheduler_work_conserving_admit_count: int

    @property
    def success(self) -> bool:
        return self.returncode == 0 and self.failed_count == 0


@dataclass(slots=True)
class _RequestRuntime:
    spec: ExternalServingRequestSpec
    prefill_index: int = 0
    decode_index: int = 0
    completed: bool = False


@dataclass(frozen=True, slots=True)
class _ReadyPhase:
    request_id: str
    arrival_sec: float
    phase_type: Literal["prefill", "decode"]
    phase_index: int
    spec: ExternalServingPhaseSpec
    ready_sec: float
    sequence: int

    @property
    def job_id(self) -> str:
        phase_label = self.spec.label or f"{self.request_id}-{self.phase_type}"
        return f"{phase_label}-{self.phase_index}"


def _validate_config(config: ExternalServingConfig) -> None:
    if config.scheduler not in {"fifo", "decode-first", "phase-aware", "decode-window"}:
        raise ValueError(f"unknown external serving scheduler: {config.scheduler}")
    if config.cooldown_sec < 0:
        raise ValueError("cooldown_sec must be non-negative")
    if config.decode_window_prefill_wait_sec < 0:
        raise ValueError("decode_window_prefill_wait_sec must be non-negative")
    if config.work_conserving_admission_mode not in {"any-delay", "soft-delay"}:
        raise ValueError(
            "work_conserving_admission_mode must be any-delay or soft-delay"
        )
    if not config.requests:
        raise ValueError("external serving workload must contain at least one request")
    request_ids: set[str] = set()
    for request in config.requests:
        if not request.request_id:
            raise ValueError("external serving request_id must not be empty")
        if request.request_id in request_ids:
            raise ValueError(f"duplicate external serving request_id: {request.request_id}")
        request_ids.add(request.request_id)
        if request.arrival_sec < 0:
            raise ValueError("external serving arrival_sec must be non-negative")
        if not request.prefill and not request.decode:
            raise ValueError(
                f"external serving request {request.request_id} must define at least one phase"
            )
        for phase in [*request.prefill, *request.decode]:
            if not phase.command:
                raise ValueError(
                    f"external serving request {request.request_id} phase command must not be empty"
                )
            if not phase.workload_class:
                raise ValueError(
                    f"external serving request {request.request_id} phase workload_class must not be empty"
                )


def run_external_serving_workload(
    *,
    db_path: Path,
    run_id: str,
    config: ExternalServingConfig,
    admission_controller: AdmissionController | None = None,
) -> ExternalServingWorkloadResult:
    _validate_config(config)
    logger = WorkloadEventLogger(db_path, run_id)
    runtimes = {
        request.request_id: _RequestRuntime(spec=request)
        for request in sorted(config.requests, key=lambda item: item.arrival_sec)
    }
    arrivals = sorted(config.requests, key=lambda item: item.arrival_sec)
    arrival_index = 0
    ready: list[_ReadyPhase] = []
    sequence = 0
    started = time.monotonic()
    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    first_failure_returncode: int | None = None
    successful_count = 0
    failed_count = 0
    scheduler_delay_ms_slept = 0
    scheduler_reorder_count = 0
    scheduler_delay_bypass_count = 0
    scheduler_work_conserving_admit_count = 0

    logger.log(
        "workload_start",
        workload_name=config.workload_name,
        workload_class=config.workload_class,
        metadata={
            "scheduler": config.scheduler,
            "timeout_sec": config.timeout_sec,
            "cooldown_sec": config.cooldown_sec,
            "decode_window_prefill_wait_sec": config.decode_window_prefill_wait_sec,
            "work_conserving_admission": config.work_conserving_admission,
            "work_conserving_admission_mode": config.work_conserving_admission_mode,
            "request_count": len(config.requests),
        },
    )

    def now_sec() -> float:
        return time.monotonic() - started

    def next_sequence() -> int:
        nonlocal sequence
        sequence += 1
        return sequence

    def admit_arrivals() -> None:
        nonlocal arrival_index
        current_sec = now_sec()
        while arrival_index < len(arrivals):
            request = arrivals[arrival_index]
            if request.arrival_sec > current_sec + 1e-9:
                break
            arrival_index += 1
            logger.log(
                "request_arrival",
                job_id=request.request_id,
                workload_name=config.workload_name,
                workload_class="llm-request",
                prompt_tokens=request.prompt_tokens,
                output_tokens=request.output_tokens,
                metadata={
                    "request_id": request.request_id,
                    "arrival_sec": request.arrival_sec,
                },
            )
            first_phase = _next_request_phase(
                runtimes[request.request_id],
                ready_sec=current_sec,
                sequence=next_sequence(),
            )
            if first_phase is not None:
                ready.append(first_phase)

    def has_work() -> bool:
        return arrival_index < len(arrivals) or bool(ready)

    admit_arrivals()
    while has_work():
        admit_arrivals()
        if not ready:
            next_arrival_sec = arrivals[arrival_index].arrival_sec
            sleep_sec = max(0.0, next_arrival_sec - now_sec())
            if sleep_sec > 0:
                time.sleep(sleep_sec)
            admit_arrivals()
            continue

        (
            scheduled,
            decision,
            reordered,
            delay_bypassed,
            work_conserving_admit,
        ) = _select_ready_phase(
            ready=ready,
            scheduler=config.scheduler,
            current_sec=now_sec(),
            decode_window_prefill_wait_sec=config.decode_window_prefill_wait_sec,
            work_conserving_admission=config.work_conserving_admission,
            work_conserving_admission_mode=config.work_conserving_admission_mode,
            admission_controller=admission_controller,
            workload_name=config.workload_name,
        )
        if reordered:
            scheduler_reorder_count += 1
        if delay_bypassed:
            scheduler_delay_bypass_count += 1
        if work_conserving_admit:
            scheduler_work_conserving_admit_count += 1
        if scheduled is None:
            delay_ms = max(0, decision.delay_ms if decision is not None else 0)
            if delay_ms > 0:
                scheduler_delay_ms_slept += delay_ms
                time.sleep(delay_ms / 1000.0)
            continue

        ready.remove(scheduled)
        returncode, stdout_tail, stderr_tail, latency_ms = _run_phase_command(
            phase=scheduled,
            config=config,
            decision=decision,
            logger=logger,
        )
        stdout_chunks.append(stdout_tail)
        stderr_chunks.append(stderr_tail)
        if returncode == 0:
            successful_count += 1
        else:
            failed_count += 1
            if first_failure_returncode is None:
                first_failure_returncode = returncode

        if returncode == 0:
            runtime = runtimes[scheduled.request_id]
            next_phase = _complete_phase(
                runtime=runtime,
                completed_phase=scheduled,
                ready_sec=now_sec(),
                sequence=next_sequence(),
                logger=logger,
                workload_name=config.workload_name,
                started=started,
            )
            if next_phase is not None:
                ready.append(next_phase)
        if config.cooldown_sec > 0 and has_work():
            time.sleep(config.cooldown_sec)

    result = ExternalServingWorkloadResult(
        returncode=first_failure_returncode if first_failure_returncode is not None else 0,
        latency_ms=(time.monotonic() - started) * 1000.0,
        stdout_tail=_tail("\n".join(stdout_chunks)),
        stderr_tail=_tail("\n".join(stderr_chunks)),
        job_count=successful_count + failed_count,
        successful_count=successful_count,
        failed_count=failed_count,
        request_count=len(runtimes),
        completed_request_count=sum(1 for runtime in runtimes.values() if runtime.completed),
        scheduler_delay_ms_slept=scheduler_delay_ms_slept,
        scheduler_reorder_count=scheduler_reorder_count,
        scheduler_delay_bypass_count=scheduler_delay_bypass_count,
        scheduler_work_conserving_admit_count=scheduler_work_conserving_admit_count,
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
            "request_count": result.request_count,
            "completed_request_count": result.completed_request_count,
            "scheduler_delay_ms_slept": result.scheduler_delay_ms_slept,
            "scheduler_reorder_count": result.scheduler_reorder_count,
            "scheduler_delay_bypass_count": result.scheduler_delay_bypass_count,
            "scheduler_work_conserving_admit_count": (
                result.scheduler_work_conserving_admit_count
            ),
        },
    )
    return result


def _next_request_phase(
    runtime: _RequestRuntime,
    *,
    ready_sec: float,
    sequence: int,
) -> _ReadyPhase | None:
    request = runtime.spec
    if runtime.prefill_index < len(request.prefill):
        return _ReadyPhase(
            request_id=request.request_id,
            arrival_sec=request.arrival_sec,
            phase_type="prefill",
            phase_index=runtime.prefill_index,
            spec=request.prefill[runtime.prefill_index],
            ready_sec=ready_sec,
            sequence=sequence,
        )
    if runtime.decode_index < len(request.decode):
        return _ReadyPhase(
            request_id=request.request_id,
            arrival_sec=request.arrival_sec,
            phase_type="decode",
            phase_index=runtime.decode_index,
            spec=request.decode[runtime.decode_index],
            ready_sec=ready_sec,
            sequence=sequence,
        )
    return None


def _complete_phase(
    *,
    runtime: _RequestRuntime,
    completed_phase: _ReadyPhase,
    ready_sec: float,
    sequence: int,
    logger: WorkloadEventLogger,
    workload_name: str,
    started: float,
) -> _ReadyPhase | None:
    if completed_phase.phase_type == "prefill":
        runtime.prefill_index += 1
    else:
        runtime.decode_index += 1
    next_phase = _next_request_phase(runtime, ready_sec=ready_sec, sequence=sequence)
    if next_phase is None and not runtime.completed:
        runtime.completed = True
        latency_ms = (time.monotonic() - started - runtime.spec.arrival_sec) * 1000.0
        logger.log(
            "request_end",
            job_id=runtime.spec.request_id,
            workload_name=workload_name,
            workload_class="llm-request",
            prompt_tokens=runtime.spec.prompt_tokens,
            output_tokens=runtime.spec.output_tokens,
            latency_ms=latency_ms,
            success=True,
            metadata={
                "request_id": runtime.spec.request_id,
                "arrival_sec": runtime.spec.arrival_sec,
                "completion_sec": time.monotonic() - started,
            },
        )
    return next_phase


def _select_ready_phase(
    *,
    ready: list[_ReadyPhase],
    scheduler: ExternalServingScheduler,
    current_sec: float,
    decode_window_prefill_wait_sec: float,
    work_conserving_admission: bool,
    work_conserving_admission_mode: ExternalServingWorkConservingMode,
    admission_controller: AdmissionController | None,
    workload_name: str,
) -> tuple[_ReadyPhase | None, ControlDecision | None, bool, bool, bool]:
    ordered = _ordered_ready_phases(
        ready,
        scheduler,
        current_sec=current_sec,
        decode_window_prefill_wait_sec=decode_window_prefill_wait_sec,
    )
    fifo_first = sorted(ready, key=lambda item: (item.ready_sec, item.sequence))[0]
    delayed_decision: ControlDecision | None = None
    delayed_candidate: _ReadyPhase | None = None
    fallback_decision: ControlDecision | None = None
    fallback_candidate: _ReadyPhase | None = None
    delayed_count = 0
    for candidate in ordered:
        decision = None
        if admission_controller is not None:
            decision = admission_controller.before_job(
                job_id=candidate.job_id,
                workload_name=workload_name,
                workload_class=candidate.spec.workload_class,
                batch_size=None,
                metadata={
                    "request_id": candidate.request_id,
                    "request_arrival_sec": candidate.arrival_sec,
                    "request_age_ms": max(
                        0.0,
                        (current_sec - candidate.arrival_sec) * 1000.0,
                    ),
                    "phase_type": candidate.phase_type,
                    "phase_index": candidate.phase_index,
                    "phase_ready_sec": candidate.ready_sec,
                    "phase_ready_wait_ms": max(
                        0.0,
                        (current_sec - candidate.ready_sec) * 1000.0,
                    ),
                },
            )
        if decision is None or decision.decision != "delay":
            priority_reordered = candidate is not fifo_first
            return (
                candidate,
                decision,
                priority_reordered or delayed_count > 0,
                delayed_count > 0,
                False,
            )
        delayed_decision = decision
        delayed_candidate = delayed_candidate or candidate
        if (
            fallback_candidate is None
            and work_conserving_admission
            and _work_conserving_fallback_allowed(
                decision,
                mode=work_conserving_admission_mode,
            )
        ):
            fallback_decision = decision
            fallback_candidate = candidate
        delayed_count += 1
        if scheduler == "fifo":
            break
    if work_conserving_admission and fallback_candidate is not None:
        fallback_admit = ControlDecision(
            decision="admit",
            reason="work-conserving fallback after all ready phases delayed",
            metadata={
                "original_decision": "delay",
                "original_reason": (
                    fallback_decision.reason if fallback_decision else None
                ),
                "original_delay_ms": (
                    fallback_decision.delay_ms if fallback_decision else 0
                ),
                "delayed_ready_count": delayed_count,
                "work_conserving_admission_mode": work_conserving_admission_mode,
            },
        )
        return (
            fallback_candidate,
            fallback_admit,
            fallback_candidate is not fifo_first or delayed_count > 0,
            True,
            True,
        )
    return None, delayed_decision, False, False, False


def _work_conserving_fallback_allowed(
    decision: ControlDecision,
    *,
    mode: ExternalServingWorkConservingMode,
) -> bool:
    if mode == "any-delay":
        return True
    if mode == "soft-delay":
        return "soft debt guard" in decision.reason.lower()
    return False


def _ordered_ready_phases(
    ready: list[_ReadyPhase],
    scheduler: ExternalServingScheduler,
    *,
    current_sec: float,
    decode_window_prefill_wait_sec: float,
) -> list[_ReadyPhase]:
    if scheduler == "fifo":
        return sorted(ready, key=lambda item: (item.ready_sec, item.sequence))
    if scheduler in {"decode-first", "phase-aware"}:
        return sorted(
            ready,
            key=lambda item: (
                0 if item.phase_type == "decode" else 1,
                item.ready_sec,
                item.sequence,
            ),
        )
    if scheduler == "decode-window":
        return sorted(
            ready,
            key=lambda item: (
                _decode_window_priority(
                    item,
                    current_sec=current_sec,
                    prefill_wait_budget_sec=decode_window_prefill_wait_sec,
                ),
                item.ready_sec,
                item.sequence,
            ),
        )
    raise ValueError(f"unknown external serving scheduler: {scheduler}")


def _decode_window_priority(
    item: _ReadyPhase,
    *,
    current_sec: float,
    prefill_wait_budget_sec: float,
) -> int:
    if item.phase_type == "prefill" and current_sec - item.ready_sec >= prefill_wait_budget_sec:
        return 0
    if item.phase_type == "decode":
        return 1
    return 2


def _run_phase_command(
    *,
    phase: _ReadyPhase,
    config: ExternalServingConfig,
    decision: ControlDecision | None,
    logger: WorkloadEventLogger,
) -> tuple[int, str, str, float]:
    decision_metadata = decision.metadata if decision is not None else {}
    logger.log(
        "job_start",
        job_id=phase.job_id,
        workload_name=config.workload_name,
        workload_class=phase.spec.workload_class,
        prompt_tokens=phase.spec.prompt_tokens,
        output_tokens=phase.spec.output_tokens,
        metadata={
            **decision_metadata,
            "command": phase.spec.command,
            "request_id": phase.request_id,
            "phase_type": phase.phase_type,
            "chunk_index": phase.phase_index,
            "phase_key": phase.phase_type,
            "label": phase.spec.label,
            "scheduler": config.scheduler,
            "admission_decision": decision.decision if decision else None,
            "admission_reason": decision.reason if decision else None,
            "admission_delay_ms": decision.delay_ms if decision else 0,
        },
    )
    phase_started = time.monotonic()
    try:
        completed = subprocess.run(
            phase.spec.command,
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
    latency_ms = (time.monotonic() - phase_started) * 1000.0
    logger.log(
        "job_end",
        job_id=phase.job_id,
        workload_name=config.workload_name,
        workload_class=phase.spec.workload_class,
        prompt_tokens=phase.spec.prompt_tokens,
        output_tokens=phase.spec.output_tokens,
        latency_ms=latency_ms,
        success=returncode == 0,
        metadata={
            "command": phase.spec.command,
            "request_id": phase.request_id,
            "phase_type": phase.phase_type,
            "chunk_index": phase.phase_index,
            "phase_key": phase.phase_type,
            "label": phase.spec.label,
            "scheduler": config.scheduler,
            "returncode": returncode,
            "stdout_tail": stdout_tail,
            "stderr_tail": stderr_tail,
        },
    )
    return returncode, stdout_tail, stderr_tail, latency_ms
