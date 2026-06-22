from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

from locality.analysis.report import analyze_run
from locality.collector import CollectionLoopResult, collect_existing_run_until_stopped
from locality.telemetry.providers import select_provider
from locality.telemetry.storage import connect, create_run, finalize_run, initialize_schema
from locality.workloads.workload_events import WorkloadEventLogger
from locality.workloads.webgl_stress import WebglStressConfig, WebglStressResult, run_webgl_stress


@dataclass(frozen=True, slots=True)
class WebglExperimentConfig:
    run_name: str
    output_db: Path
    out_dir: Path
    duration_sec: float = 30.0
    instances: int = 1
    cycles: int = 1
    cool_sec: float = 0.0
    provider: str = "auto"
    interval_sec: float = 1.0
    browser_path: Path | None = None
    debt_threshold_c: float = 75.0


@dataclass(frozen=True, slots=True)
class WebglExperimentResult:
    run_id: str
    gpu_sample_count: int
    workload: WebglStressResult
    workload_runs: int
    report_dir: Path
    collection_error: str | None = None


def run_webgl_experiment(config: WebglExperimentConfig) -> WebglExperimentResult:
    provider_selection = select_provider(config.provider)
    provider = provider_selection.provider

    with connect(config.output_db) as conn:
        initialize_schema(conn)
        run_id = create_run(
            conn,
            run_name=config.run_name,
            config={
                "provider": config.provider,
                "interval_sec": config.interval_sec,
                "duration_sec": config.duration_sec,
                "instances": config.instances,
                "cycles": config.cycles,
                "cool_sec": config.cool_sec,
                "browser_path": str(config.browser_path) if config.browser_path else None,
            },
            notes="webgl stress experiment",
        )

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

    thread = threading.Thread(target=collect_loop, name="locality-telemetry-collector", daemon=True)
    thread.start()
    workload_results: list[WebglStressResult] = []
    try:
        event_logger = WorkloadEventLogger(config.output_db, run_id)
        cycles = max(1, config.cycles)
        for cycle_index in range(cycles):
            workload_results.append(
                run_webgl_stress(
                    db_path=config.output_db,
                    run_id=run_id,
                    config=WebglStressConfig(
                        duration_sec=config.duration_sec,
                        instances=config.instances,
                        browser_path=config.browser_path,
                        workload_name=config.run_name,
                        job_id=f"webgl-{cycle_index}",
                    ),
                )
            )
            if cycle_index < cycles - 1 and config.cool_sec > 0:
                event_logger.log(
                    "phase_start",
                    workload_name=config.run_name,
                    workload_class="idle",
                    metadata={"phase": "cool", "cycle": cycle_index},
                )
                time.sleep(config.cool_sec)
                event_logger.log(
                    "phase_end",
                    workload_name=config.run_name,
                    workload_class="idle",
                    metadata={"phase": "cool", "cycle": cycle_index},
                )
    finally:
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

    return WebglExperimentResult(
        run_id=run_id,
        gpu_sample_count=collection_result.gpu_sample_count,
        workload=workload_results[-1],
        workload_runs=len(workload_results),
        report_dir=config.out_dir,
        collection_error=collection_result.error,
    )
