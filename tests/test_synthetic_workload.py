from __future__ import annotations

from locality.telemetry.storage import (
    connect,
    create_run,
    fetch_workload_events,
    finalize_run,
    initialize_schema,
)
from locality.workloads.synthetic_torch import SyntheticWorkloadConfig, run_synthetic_workload


def test_synthetic_idle_logs_events_without_torch(tmp_path) -> None:
    db_path = tmp_path / "synthetic.sqlite"
    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="idle")

    result = run_synthetic_workload(
        db_path=db_path,
        run_id=run_id,
        config=SyntheticWorkloadConfig(mode="idle", duration_sec=0.02, workload_name="idle"),
    )
    with connect(db_path) as conn:
        finalize_run(conn, run_id)
        events = fetch_workload_events(conn, run_id)

    assert result.used_torch is False
    assert result.iterations >= 1
    assert {event["event_type"] for event in events} >= {
        "workload_start",
        "phase_start",
        "phase_end",
        "workload_end",
    }
