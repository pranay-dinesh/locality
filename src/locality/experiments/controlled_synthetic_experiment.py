from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

from locality.analysis.report import analyze_run
from locality.collector import CollectionLoopResult, collect_existing_run_until_stopped
from locality.config import SyntheticExperimentConfig, load_yaml
from locality.control.realtime_admission import RealtimeAdmissionStats, RealtimeAdmissionController
from locality.experiments.replay import build_policy
from locality.experiments.synthetic_experiment import _workload_config
from locality.telemetry.providers import select_provider
from locality.telemetry.storage import connect, create_run, finalize_run, initialize_schema
from locality.workloads.synthetic_torch import run_synthetic_workload


@dataclass(frozen=True, slots=True)
class ControlledSyntheticExperimentResult:
    run_id: str
    policy_name: str
    gpu_sample_count: int
    workload_iterations: int
    controller_stats: RealtimeAdmissionStats
    report_dir: Path
    collection_error: str | None = None


def run_controlled_synthetic_experiment(
    *,
    config: SyntheticExperimentConfig,
    policy_name: str,
    policy_config_path: Path | None,
) -> ControlledSyntheticExperimentResult:
    provider_selection = select_provider(config.provider)
    provider = provider_selection.provider
    policy_config = load_yaml(policy_config_path) if policy_config_path else {}
    policy = build_policy(policy_name, policy_config)
    db_path = config.output_db

    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(
            conn,
            run_name=config.experiment_name,
            config={
                "experiment": config.model_dump(mode="json"),
                "policy_name": policy_name,
                "policy_config": policy_config,
                "control_mode": "observation-only-admission-delay",
            },
            notes="controlled synthetic experiment",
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

    controller = RealtimeAdmissionController(
        db_path=db_path,
        run_id=run_id,
        policy=policy,
        config=policy_config,
    )
    thread = threading.Thread(target=collect_loop, name="locality-telemetry-collector", daemon=True)
    thread.start()
    try:
        workload_result = run_synthetic_workload(
            db_path=db_path,
            run_id=run_id,
            config=_workload_config(config),
            admission_controller=controller,
        )
    finally:
        controller.close()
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

    return ControlledSyntheticExperimentResult(
        run_id=run_id,
        policy_name=policy.name,
        gpu_sample_count=collection_result.gpu_sample_count,
        workload_iterations=workload_result.iterations,
        controller_stats=controller.stats,
        report_dir=config.analysis.out_dir,
        collection_error=collection_result.error,
    )
