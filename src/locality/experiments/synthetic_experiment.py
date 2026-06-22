from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from locality.analysis.report import analyze_run
from locality.collector import CollectionLoopResult, collect_existing_run_until_stopped
from locality.config import SyntheticExperimentConfig
from locality.telemetry.providers import select_provider
from locality.telemetry.storage import connect, create_run, finalize_run, initialize_schema
from locality.workloads.synthetic_torch import SyntheticMode, SyntheticWorkloadConfig, run_synthetic_workload


@dataclass(frozen=True, slots=True)
class SyntheticExperimentResult:
    run_id: str
    gpu_sample_count: int
    workload_iterations: int
    report_dir: Path
    collection_error: str | None = None


def _workload_config(config: SyntheticExperimentConfig) -> SyntheticWorkloadConfig:
    workload = config.workload
    duration_sec = workload.duration_sec
    if duration_sec is None:
        matmul_sec = workload.matmul_sec if workload.matmul_sec is not None else workload.hot_sec
        memory_sec = workload.memory_sec if workload.memory_sec is not None else workload.hot_sec
        if workload.mode == "trace":
            duration_sec = sum(
                phase.duration_sec * phase.repeat for phase in workload.trace_phases
            )
        elif workload.cycles is not None:
            if workload.mode == "mixed":
                duration_sec = (matmul_sec + memory_sec + workload.cool_sec) * workload.cycles
            else:
                duration_sec = (workload.hot_sec + workload.cool_sec) * workload.cycles
        else:
            if workload.mode == "mixed":
                duration_sec = max(matmul_sec + memory_sec + workload.cool_sec, 1.0)
            else:
                duration_sec = max(workload.hot_sec + workload.cool_sec, 1.0)

    return SyntheticWorkloadConfig(
        mode=cast(SyntheticMode, workload.mode),
        duration_sec=duration_sec,
        matrix_size=workload.matrix_size,
        precision=cast(Any, workload.precision),
        duty_cycle=workload.duty_cycle,
        hot_sec=workload.hot_sec,
        matmul_sec=workload.matmul_sec,
        memory_sec=workload.memory_sec,
        cool_sec=workload.cool_sec,
        cycles=workload.cycles,
        batch_size=workload.batch_size,
        shuffle_phases=workload.shuffle_phases,
        phase_seed=workload.phase_seed,
        stochastic_seed=workload.stochastic_seed,
        stochastic_matmul_probability=workload.stochastic_matmul_probability,
        stochastic_idle_probability=workload.stochastic_idle_probability,
        stochastic_min_hot_sec=workload.stochastic_min_hot_sec,
        stochastic_max_hot_sec=workload.stochastic_max_hot_sec,
        stochastic_min_idle_sec=workload.stochastic_min_idle_sec,
        stochastic_max_idle_sec=workload.stochastic_max_idle_sec,
        stochastic_min_matrix_size=workload.stochastic_min_matrix_size,
        stochastic_max_matrix_size=workload.stochastic_max_matrix_size,
        trace_phases=[
            phase.model_dump(mode="json") for phase in workload.trace_phases
        ],
        workload_name=config.experiment_name,
    )


def run_synthetic_experiment(config: SyntheticExperimentConfig) -> SyntheticExperimentResult:
    provider_selection = select_provider(config.provider)
    provider = provider_selection.provider
    db_path = config.output_db

    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(
            conn,
            run_name=config.experiment_name,
            config=config.model_dump(mode="json"),
            notes="synthetic experiment",
        )

    stop_event = threading.Event()
    collection_result: CollectionLoopResult | None = None

    def collect_loop() -> None:
        nonlocal collection_result
        collection_result = collect_existing_run_until_stopped(
            db_path=db_path,
            run_id=run_id,
            provider=provider,
            interval_sec=config.interval_sec,
            stop_event=stop_event,
        )

    thread = threading.Thread(target=collect_loop, name="locality-telemetry-collector", daemon=True)
    thread.start()
    try:
        workload_result = run_synthetic_workload(
            db_path=db_path,
            run_id=run_id,
            config=_workload_config(config),
        )
    finally:
        stop_event.set()
        thread.join(timeout=max(5.0, config.interval_sec * 2.0))
        with connect(db_path) as conn:
            finalize_run(conn, run_id)

    if collection_result is None:
        collection_result = CollectionLoopResult(gpu_sample_count=0, error="collector did not finish")

    analyze_run(
        db_path=db_path,
        run_id=run_id,
        out_dir=config.analysis.out_dir,
        debt_threshold_c=config.analysis.debt_threshold_c,
    )

    return SyntheticExperimentResult(
        run_id=run_id,
        gpu_sample_count=collection_result.gpu_sample_count,
        workload_iterations=workload_result.iterations,
        report_dir=config.analysis.out_dir,
        collection_error=collection_result.error,
    )
