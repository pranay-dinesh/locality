from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

from locality.analysis.report import analyze_run
from locality.collector import CollectionLoopResult, collect_existing_run_until_stopped
from locality.telemetry.providers import select_provider
from locality.telemetry.storage import connect, create_run, finalize_run, initialize_schema
from locality.workloads.external import ExternalWorkloadConfig, ExternalWorkloadResult, run_external_workload


@dataclass(frozen=True, slots=True)
class ExternalExperimentConfig:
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


@dataclass(frozen=True, slots=True)
class ExternalExperimentResult:
    run_id: str
    gpu_sample_count: int
    workload: ExternalWorkloadResult
    report_dir: Path
    collection_error: str | None = None


def run_external_experiment(config: ExternalExperimentConfig) -> ExternalExperimentResult:
    provider_selection = select_provider(config.provider)
    provider = provider_selection.provider

    with connect(config.output_db) as conn:
        initialize_schema(conn)
        run_id = create_run(
            conn,
            run_name=config.run_name,
            config={
                "command": config.command,
                "workload_class": config.workload_class,
                "provider": config.provider,
                "interval_sec": config.interval_sec,
                "timeout_sec": config.timeout_sec,
                "repeat_count": config.repeat_count,
                "cooldown_sec": config.cooldown_sec,
            },
            notes="external workload experiment",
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
            ),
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

    return ExternalExperimentResult(
        run_id=run_id,
        gpu_sample_count=collection_result.gpu_sample_count,
        workload=workload_result,
        report_dir=config.out_dir,
        collection_error=collection_result.error,
    )
