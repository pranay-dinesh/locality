from __future__ import annotations

import sqlite3

from locality.telemetry.mock_provider import MockTelemetryProvider
from locality.telemetry.schema import WorkloadEvent
from locality.telemetry.storage import (
    connect,
    create_run,
    fetch_gpu_samples,
    fetch_workload_events,
    finalize_run,
    get_latest_run_id,
    get_run,
    initialize_schema,
    insert_gpu_samples,
    insert_workload_event,
)


def test_storage_creates_schema_and_writes_samples(tmp_path) -> None:
    db_path = tmp_path / "storage.sqlite"
    provider = MockTelemetryProvider(hostname="test-host")

    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="unit", config={"provider": "mock"})
        inserted = insert_gpu_samples(conn, run_id, provider.sample())
        conn.commit()
        finalize_run(conn, run_id)

        assert inserted == 1
        assert get_latest_run_id(conn) == run_id
        run = get_run(conn, run_id)
        samples = fetch_gpu_samples(conn, run_id)

    assert run["ended_at_ns"] is not None
    assert len(samples) == 1
    assert samples[0]["provider"] == "mock"
    assert samples[0]["throttle_active"] in (0, 1)


def test_schema_enforces_run_foreign_key(tmp_path) -> None:
    db_path = tmp_path / "storage.sqlite"
    provider = MockTelemetryProvider()

    with connect(db_path) as conn:
        initialize_schema(conn)
        try:
            insert_gpu_samples(conn, "missing-run", provider.sample())
            conn.commit()
        except sqlite3.IntegrityError:
            pass
        else:
            raise AssertionError("expected missing run foreign key to fail")


def test_storage_writes_workload_events(tmp_path) -> None:
    db_path = tmp_path / "events.sqlite"

    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name="events")
        insert_workload_event(
            conn,
            run_id,
            WorkloadEvent(
                ts_ns=123,
                event_type="job_end",
                job_id="job-1",
                workload_name="unit",
                workload_class="idle",
                latency_ms=12.5,
                success=True,
                metadata={"phase": "test"},
            ),
        )
        conn.commit()
        events = fetch_workload_events(conn, run_id)

    assert len(events) == 1
    assert events[0]["event_type"] == "job_end"
    assert events[0]["success"] == 1
    assert events[0]["latency_ms"] == 12.5
