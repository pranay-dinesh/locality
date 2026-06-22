from __future__ import annotations

import importlib
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Protocol, cast

from locality.control.policy_base import ControlDecision
from locality.workloads.workload_events import WorkloadEventLogger

SyntheticMode = Literal["matmul", "memory", "sawtooth", "mixed", "stochastic", "trace", "idle"]
Precision = Literal["fp32", "fp16", "bf16"]


@dataclass(frozen=True, slots=True)
class SyntheticWorkloadConfig:
    mode: SyntheticMode = "idle"
    duration_sec: float = 10.0
    matrix_size: int = 2048
    precision: Precision = "fp16"
    duty_cycle: float = 1.0
    hot_sec: float = 5.0
    matmul_sec: float | None = None
    memory_sec: float | None = None
    cool_sec: float = 5.0
    cycles: int | None = None
    batch_size: int = 1
    shuffle_phases: bool = False
    phase_seed: int | None = None
    stochastic_seed: int | None = None
    stochastic_matmul_probability: float = 0.5
    stochastic_idle_probability: float = 0.2
    stochastic_min_hot_sec: float = 2.0
    stochastic_max_hot_sec: float = 8.0
    stochastic_min_idle_sec: float = 0.0
    stochastic_max_idle_sec: float = 2.0
    stochastic_min_matrix_size: int | None = None
    stochastic_max_matrix_size: int | None = None
    trace_phases: list[dict[str, Any]] = field(default_factory=list)
    workload_name: str = "synthetic"


@dataclass(frozen=True, slots=True)
class SyntheticWorkloadResult:
    mode: SyntheticMode
    duration_sec: float
    iterations: int
    used_torch: bool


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
        """Return an admission decision before a workload job starts."""


def _require_torch_cuda() -> Any:
    try:
        torch = importlib.import_module("torch")
    except ImportError as exc:
        raise RuntimeError(
            "Synthetic hot modes require PyTorch. Install with the project torch extra "
            "or use --mode idle for a no-GPU baseline."
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError("Synthetic hot modes require a CUDA-visible GPU in PyTorch.")
    return torch


def _torch_dtype(torch_module: Any, precision: Precision) -> Any:
    if precision == "fp16":
        return torch_module.float16
    if precision == "bf16":
        return torch_module.bfloat16
    return torch_module.float32


def _sleep_until(deadline: float) -> None:
    remaining = deadline - time.monotonic()
    if remaining > 0:
        time.sleep(remaining)


def _run_idle(logger: WorkloadEventLogger, config: SyntheticWorkloadConfig) -> int:
    deadline = time.monotonic() + config.duration_sec
    iteration = 0
    while time.monotonic() < deadline:
        phase_start = time.monotonic()
        logger.log(
            "phase_start",
            workload_name=config.workload_name,
            workload_class="idle",
            metadata={"phase": "idle", "iteration": iteration},
        )
        _sleep_until(min(deadline, phase_start + min(1.0, config.duration_sec)))
        logger.log(
            "phase_end",
            workload_name=config.workload_name,
            workload_class="idle",
            metadata={"phase": "idle", "iteration": iteration},
        )
        iteration += 1
    return iteration


def _make_torch_state(config: SyntheticWorkloadConfig) -> tuple[Any, Any, Any, Any]:
    torch = _require_torch_cuda()
    dtype = _torch_dtype(torch, config.precision)
    device = torch.device("cuda")
    size = config.matrix_size
    a = torch.randn((size, size), device=device, dtype=dtype)
    b = torch.randn((size, size), device=device, dtype=dtype)
    scratch = torch.empty_like(a)
    torch.cuda.synchronize()
    return torch, a, b, scratch


def _hot_iteration(
    torch: Any,
    a: Any,
    b: Any,
    scratch: Any,
    mode: SyntheticMode,
    *,
    matrix_size: int | None = None,
) -> None:
    if matrix_size is not None:
        a = a[:matrix_size, :matrix_size]
        b = b[:matrix_size, :matrix_size]
        scratch = scratch[:matrix_size, :matrix_size]
    if mode in {"matmul", "sawtooth"}:
        result = a @ b
        result.mean().backward() if result.requires_grad else None
    elif mode == "memory":
        scratch.copy_(a)
        scratch.add_(b)
        scratch.mul_(1.0001)
    torch.cuda.synchronize()


def _run_hot_phase(
    logger: WorkloadEventLogger,
    config: SyntheticWorkloadConfig,
    *,
    phase_name: str,
    duration_sec: float,
    iteration_offset: int,
    torch_state: tuple[Any, Any, Any, Any],
    hot_mode: SyntheticMode,
    matrix_size: int | None = None,
    admission_controller: AdmissionController | None = None,
) -> int:
    torch, a, b, scratch = torch_state
    deadline = time.monotonic() + duration_sec
    iteration = 0
    logger.log(
        "phase_start",
        workload_name=config.workload_name,
        workload_class=hot_mode,
        batch_size=config.batch_size,
        metadata={"phase": phase_name, "iteration_offset": iteration_offset},
    )
    while time.monotonic() < deadline:
        job_id = f"{phase_name}-{iteration_offset + iteration}"
        controller_decision = None
        if admission_controller is not None:
            controller_decision = admission_controller.before_job(
                job_id=job_id,
                workload_name=config.workload_name,
                workload_class=hot_mode,
                batch_size=config.batch_size,
            )
            if controller_decision and controller_decision.decision == "delay":
                time.sleep(max(0, controller_decision.delay_ms) / 1000.0)
                if time.monotonic() >= deadline:
                    break

        job_start = time.monotonic()
        logger.log(
            "job_start",
            job_id=job_id,
            workload_name=config.workload_name,
            workload_class=hot_mode,
            batch_size=config.batch_size,
            metadata={
                "mode": hot_mode,
                "precision": config.precision,
                "matrix_size": matrix_size or config.matrix_size,
                "admission_decision": controller_decision.decision if controller_decision else None,
                "admission_delay_ms": controller_decision.delay_ms if controller_decision else 0,
            },
        )
        _hot_iteration(torch, a, b, scratch, hot_mode, matrix_size=matrix_size)
        latency_ms = (time.monotonic() - job_start) * 1000.0
        logger.log(
            "job_end",
            job_id=job_id,
            workload_name=config.workload_name,
            workload_class=hot_mode,
            batch_size=config.batch_size,
            latency_ms=latency_ms,
            success=True,
            metadata={
                "mode": hot_mode,
                "precision": config.precision,
                "matrix_size": matrix_size or config.matrix_size,
            },
        )
        iteration += 1
    logger.log(
        "phase_end",
        workload_name=config.workload_name,
        workload_class=hot_mode,
        metadata={"phase": phase_name, "iterations": iteration},
    )
    return iteration


def _run_sustained_hot(
    logger: WorkloadEventLogger,
    config: SyntheticWorkloadConfig,
    admission_controller: AdmissionController | None = None,
) -> int:
    torch_state = _make_torch_state(config)
    deadline = time.monotonic() + config.duration_sec
    iterations = 0
    active_mode: SyntheticMode = "memory" if config.mode == "memory" else "matmul"
    duty_cycle = min(1.0, max(0.0, config.duty_cycle))

    while time.monotonic() < deadline:
        cycle_start = time.monotonic()
        active_sec = max(0.0, min(1.0, deadline - cycle_start) * duty_cycle)
        if active_sec > 0:
            iterations += _run_hot_phase(
                logger,
                config,
                phase_name="hot",
                duration_sec=active_sec,
                iteration_offset=iterations,
                torch_state=torch_state,
                hot_mode=active_mode,
                admission_controller=admission_controller,
            )
        _sleep_until(min(deadline, cycle_start + 1.0))
    return iterations


def _run_sawtooth(
    logger: WorkloadEventLogger,
    config: SyntheticWorkloadConfig,
    admission_controller: AdmissionController | None = None,
) -> int:
    torch_state = _make_torch_state(config)
    iterations = 0
    cycles = config.cycles or max(1, int(config.duration_sec // max(0.001, config.hot_sec + config.cool_sec)))
    experiment_deadline = time.monotonic() + config.duration_sec

    for cycle_index in range(cycles):
        if time.monotonic() >= experiment_deadline:
            break
        hot_duration = min(config.hot_sec, max(0.0, experiment_deadline - time.monotonic()))
        if hot_duration > 0:
            iterations += _run_hot_phase(
                logger,
                config,
                phase_name=f"hot-{cycle_index}",
                duration_sec=hot_duration,
                iteration_offset=iterations,
                torch_state=torch_state,
                hot_mode="matmul",
                admission_controller=admission_controller,
            )

        if time.monotonic() >= experiment_deadline:
            break
        cool_duration = min(config.cool_sec, max(0.0, experiment_deadline - time.monotonic()))
        logger.log(
            "phase_start",
            workload_name=config.workload_name,
            workload_class="idle",
            metadata={"phase": "cool", "cycle": cycle_index},
        )
        _sleep_until(time.monotonic() + cool_duration)
        logger.log(
            "phase_end",
            workload_name=config.workload_name,
            workload_class="idle",
            metadata={"phase": "cool", "cycle": cycle_index},
        )

    return iterations


def _run_mixed(
    logger: WorkloadEventLogger,
    config: SyntheticWorkloadConfig,
    admission_controller: AdmissionController | None = None,
) -> int:
    torch_state = _make_torch_state(config)
    iterations = 0
    experiment_deadline = time.monotonic() + config.duration_sec

    for phase in _mixed_phase_plan(config):
        if time.monotonic() >= experiment_deadline:
            break
        phase_duration = min(phase["duration_sec"], max(0.0, experiment_deadline - time.monotonic()))
        if phase_duration <= 0:
            break
        if phase["mode"] == "idle":
            logger.log(
                "phase_start",
                workload_name=config.workload_name,
                workload_class="idle",
                metadata={"phase": "cool", "cycle": phase["cycle"]},
            )
            _sleep_until(time.monotonic() + phase_duration)
            logger.log(
                "phase_end",
                workload_name=config.workload_name,
                workload_class="idle",
                metadata={"phase": "cool", "cycle": phase["cycle"]},
            )
            continue

        phase_mode = phase["mode"]
        if phase_mode in {"matmul", "memory"}:
            iterations += _run_hot_phase(
                logger,
                config,
                phase_name=f"{phase_mode}-{phase['cycle']}-{phase['order']}",
                duration_sec=phase_duration,
                iteration_offset=iterations,
                torch_state=torch_state,
                hot_mode=phase_mode,
                matrix_size=phase.get("matrix_size"),
                admission_controller=admission_controller,
            )

    return iterations


def _mixed_phase_plan(config: SyntheticWorkloadConfig) -> list[dict[str, Any]]:
    phase_durations = {
        "matmul": config.matmul_sec if config.matmul_sec is not None else config.hot_sec,
        "memory": config.memory_sec if config.memory_sec is not None else config.hot_sec,
    }
    mixed_cycle_sec = phase_durations["matmul"] + phase_durations["memory"] + config.cool_sec
    cycles = config.cycles or max(1, int(config.duration_sec // max(0.001, mixed_cycle_sec)))
    rng = random.Random(config.phase_seed)
    plan: list[dict[str, Any]] = []

    for cycle_index in range(cycles):
        hot_phases = [
            {"mode": "matmul", "duration_sec": phase_durations["matmul"]},
            {"mode": "memory", "duration_sec": phase_durations["memory"]},
        ]
        if config.shuffle_phases:
            rng.shuffle(hot_phases)
        for order_index, phase in enumerate(hot_phases):
            plan.append({**phase, "cycle": cycle_index, "order": order_index})
        if config.cool_sec > 0:
            plan.append(
                {
                    "mode": "idle",
                    "duration_sec": config.cool_sec,
                    "cycle": cycle_index,
                    "order": len(hot_phases),
                }
            )

    return plan


def _stochastic_phase_plan(config: SyntheticWorkloadConfig) -> list[dict[str, Any]]:
    seed = config.stochastic_seed if config.stochastic_seed is not None else config.phase_seed
    rng = random.Random(seed)
    min_matrix_size = config.stochastic_min_matrix_size or max(1, config.matrix_size // 2)
    max_matrix_size = config.stochastic_max_matrix_size or config.matrix_size
    elapsed_sec = 0.0
    phase_index = 0
    plan: list[dict[str, Any]] = []

    while elapsed_sec < config.duration_sec:
        if config.stochastic_idle_probability > 0 and rng.random() < config.stochastic_idle_probability:
            idle_sec = rng.uniform(config.stochastic_min_idle_sec, config.stochastic_max_idle_sec)
            if idle_sec > 0:
                plan.append(
                    {
                        "mode": "idle",
                        "duration_sec": idle_sec,
                        "phase": phase_index,
                        "matrix_size": None,
                    }
                )
                elapsed_sec += idle_sec
                phase_index += 1
                if elapsed_sec >= config.duration_sec:
                    break

        hot_mode = "matmul" if rng.random() < config.stochastic_matmul_probability else "memory"
        hot_sec = rng.uniform(config.stochastic_min_hot_sec, config.stochastic_max_hot_sec)
        matrix_size = rng.randint(min_matrix_size, max_matrix_size)
        plan.append(
            {
                "mode": hot_mode,
                "duration_sec": hot_sec,
                "phase": phase_index,
                "matrix_size": matrix_size,
            }
        )
        elapsed_sec += hot_sec
        phase_index += 1

    return plan


def _run_stochastic(
    logger: WorkloadEventLogger,
    config: SyntheticWorkloadConfig,
    admission_controller: AdmissionController | None = None,
) -> int:
    torch_state = _make_torch_state(config)
    iterations = 0
    experiment_deadline = time.monotonic() + config.duration_sec

    for phase in _stochastic_phase_plan(config):
        if time.monotonic() >= experiment_deadline:
            break
        phase_duration = min(phase["duration_sec"], max(0.0, experiment_deadline - time.monotonic()))
        if phase_duration <= 0:
            break
        if phase["mode"] == "idle":
            logger.log(
                "phase_start",
                workload_name=config.workload_name,
                workload_class="idle",
                metadata={"phase": f"stochastic-idle-{phase['phase']}"},
            )
            _sleep_until(time.monotonic() + phase_duration)
            logger.log(
                "phase_end",
                workload_name=config.workload_name,
                workload_class="idle",
                metadata={"phase": f"stochastic-idle-{phase['phase']}"},
            )
            continue

        hot_mode = cast(SyntheticMode, phase["mode"])
        if hot_mode in {"matmul", "memory"}:
            iterations += _run_hot_phase(
                logger,
                config,
                phase_name=f"{hot_mode}-stochastic-{phase['phase']}",
                duration_sec=phase_duration,
                iteration_offset=iterations,
                torch_state=torch_state,
                hot_mode=hot_mode,
                matrix_size=phase["matrix_size"],
                admission_controller=admission_controller,
            )

    return iterations


def _trace_phase_plan(config: SyntheticWorkloadConfig) -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []
    for phase_index, phase in enumerate(config.trace_phases):
        repeat = int(phase.get("repeat", 1))
        for repeat_index in range(repeat):
            mode = str(phase["mode"])
            label = str(phase.get("label") or f"trace-{phase_index}")
            plan.append(
                {
                    "mode": mode,
                    "duration_sec": float(phase["duration_sec"]),
                    "phase": f"{label}-{repeat_index}" if repeat > 1 else label,
                    "matrix_size": phase.get("matrix_size"),
                }
            )
    return plan


def _run_trace(
    logger: WorkloadEventLogger,
    config: SyntheticWorkloadConfig,
    admission_controller: AdmissionController | None = None,
) -> int:
    torch_state = _make_torch_state(config)
    iterations = 0
    experiment_deadline = time.monotonic() + config.duration_sec

    for phase in _trace_phase_plan(config):
        if time.monotonic() >= experiment_deadline:
            break
        phase_duration = min(phase["duration_sec"], max(0.0, experiment_deadline - time.monotonic()))
        if phase_duration <= 0:
            break
        if phase["mode"] == "idle":
            logger.log(
                "phase_start",
                workload_name=config.workload_name,
                workload_class="idle",
                metadata={"phase": phase["phase"]},
            )
            _sleep_until(time.monotonic() + phase_duration)
            logger.log(
                "phase_end",
                workload_name=config.workload_name,
                workload_class="idle",
                metadata={"phase": phase["phase"]},
            )
            continue

        hot_mode = phase["mode"]
        if hot_mode in {"matmul", "memory"}:
            iterations += _run_hot_phase(
                logger,
                config,
                phase_name=f"{hot_mode}-{phase['phase']}",
                duration_sec=phase_duration,
                iteration_offset=iterations,
                torch_state=torch_state,
                hot_mode=hot_mode,
                matrix_size=phase["matrix_size"],
                admission_controller=admission_controller,
            )

    return iterations


def _validate_config(config: SyntheticWorkloadConfig) -> None:
    if config.duration_sec < 0:
        raise ValueError("duration_sec must be non-negative")
    if config.matrix_size <= 0:
        raise ValueError("matrix_size must be greater than zero")
    if not 0.0 <= config.stochastic_matmul_probability <= 1.0:
        raise ValueError("stochastic_matmul_probability must be between 0 and 1")
    if not 0.0 <= config.stochastic_idle_probability <= 1.0:
        raise ValueError("stochastic_idle_probability must be between 0 and 1")
    if config.stochastic_min_hot_sec <= 0 or config.stochastic_max_hot_sec <= 0:
        raise ValueError("stochastic hot phase durations must be greater than zero")
    if config.stochastic_min_hot_sec > config.stochastic_max_hot_sec:
        raise ValueError("stochastic_min_hot_sec must not exceed stochastic_max_hot_sec")
    if config.stochastic_min_idle_sec < 0 or config.stochastic_max_idle_sec < 0:
        raise ValueError("stochastic idle phase durations must be non-negative")
    if config.stochastic_min_idle_sec > config.stochastic_max_idle_sec:
        raise ValueError("stochastic_min_idle_sec must not exceed stochastic_max_idle_sec")
    min_matrix_size = config.stochastic_min_matrix_size or max(1, config.matrix_size // 2)
    max_matrix_size = config.stochastic_max_matrix_size or config.matrix_size
    if min_matrix_size <= 0 or max_matrix_size <= 0:
        raise ValueError("stochastic matrix sizes must be greater than zero")
    if min_matrix_size > max_matrix_size:
        raise ValueError("stochastic_min_matrix_size must not exceed stochastic_max_matrix_size")
    if max_matrix_size > config.matrix_size:
        raise ValueError("stochastic_max_matrix_size must not exceed matrix_size")
    if config.mode == "trace":
        if not config.trace_phases:
            raise ValueError("trace mode requires at least one trace phase")
        for phase in config.trace_phases:
            phase_mode = str(phase.get("mode"))
            if phase_mode not in {"matmul", "memory", "idle"}:
                raise ValueError(f"unsupported trace phase mode: {phase_mode}")
            if float(phase.get("duration_sec", 0.0)) <= 0:
                raise ValueError("trace phase duration_sec must be greater than zero")
            if int(phase.get("repeat", 1)) <= 0:
                raise ValueError("trace phase repeat must be greater than zero")
            matrix_size = phase.get("matrix_size")
            if matrix_size is not None:
                if int(matrix_size) <= 0:
                    raise ValueError("trace phase matrix_size must be greater than zero")
                if int(matrix_size) > config.matrix_size:
                    raise ValueError("trace phase matrix_size must not exceed matrix_size")


def run_synthetic_workload(
    *,
    db_path: Path,
    run_id: str,
    config: SyntheticWorkloadConfig,
    admission_controller: AdmissionController | None = None,
) -> SyntheticWorkloadResult:
    _validate_config(config)

    logger = WorkloadEventLogger(db_path, run_id)
    start = time.monotonic()
    logger.log(
        "workload_start",
        workload_name=config.workload_name,
        workload_class=config.mode,
        metadata=asdict(config),
    )
    try:
        if config.mode == "idle":
            iterations = _run_idle(logger, config)
            used_torch = False
        elif config.mode in {"matmul", "memory"}:
            iterations = _run_sustained_hot(logger, config, admission_controller)
            used_torch = True
        elif config.mode == "sawtooth":
            iterations = _run_sawtooth(logger, config, admission_controller)
            used_torch = True
        elif config.mode == "mixed":
            iterations = _run_mixed(logger, config, admission_controller)
            used_torch = True
        elif config.mode == "stochastic":
            iterations = _run_stochastic(logger, config, admission_controller)
            used_torch = True
        elif config.mode == "trace":
            iterations = _run_trace(logger, config, admission_controller)
            used_torch = True
        else:
            raise ValueError(f"Unsupported synthetic mode: {config.mode}")
        success = True
        return SyntheticWorkloadResult(
            mode=config.mode,
            duration_sec=time.monotonic() - start,
            iterations=iterations,
            used_torch=used_torch,
        )
    except Exception as exc:
        success = False
        raise exc
    finally:
        logger.log(
            "workload_end",
            workload_name=config.workload_name,
            workload_class=config.mode,
            success=success,
            metadata={"elapsed_sec": time.monotonic() - start},
        )
