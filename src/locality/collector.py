from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Any

from locality.telemetry.base import TelemetryProvider
from locality.telemetry.storage import connect, create_run, finalize_run, initialize_schema, insert_gpu_samples


@dataclass(frozen=True, slots=True)
class CollectResult:
    run_id: str
    gpu_sample_count: int
    interrupted: bool


@dataclass(frozen=True, slots=True)
class CollectionLoopResult:
    gpu_sample_count: int
    error: str | None = None


def collect_to_sqlite(
    *,
    db_path: Path,
    run_name: str,
    provider: TelemetryProvider,
    interval_sec: float,
    duration_sec: float,
    config: dict[str, Any] | None = None,
    notes: str | None = None,
) -> CollectResult:
    """Collect telemetry from a provider into SQLite and finalize the run."""

    if interval_sec <= 0:
        raise ValueError("interval_sec must be greater than zero")
    if duration_sec < 0:
        raise ValueError("duration_sec must be non-negative")

    sample_count = 0
    interrupted = False

    with connect(db_path) as conn:
        initialize_schema(conn)
        run_id = create_run(conn, run_name=run_name, config=config, notes=notes)
        started = time.monotonic()
        deadline = started + duration_sec
        next_sample = started

        try:
            while True:
                now = time.monotonic()
                if sample_count > 0 and now >= deadline:
                    break

                if now < next_sample:
                    sleep_until = min(next_sample, deadline)
                    sleep_sec = max(0.0, sleep_until - now)
                    if sleep_sec > 0:
                        time.sleep(sleep_sec)
                    continue

                samples = list(provider.sample())
                if samples:
                    insert_gpu_samples(conn, run_id, samples)
                    conn.commit()
                    sample_count += len(samples)

                next_sample += interval_sec

                if duration_sec == 0:
                    break
        except KeyboardInterrupt:
            interrupted = True
        finally:
            finalize_run(conn, run_id)

    return CollectResult(run_id=run_id, gpu_sample_count=sample_count, interrupted=interrupted)


def collect_existing_run_until_stopped(
    *,
    db_path: Path,
    run_id: str,
    provider: TelemetryProvider,
    interval_sec: float,
    stop_event: Event,
) -> CollectionLoopResult:
    """Collect telemetry into an existing run until `stop_event` is set."""

    if interval_sec <= 0:
        raise ValueError("interval_sec must be greater than zero")

    sample_count = 0
    next_sample = time.monotonic()
    try:
        with connect(db_path) as conn:
            initialize_schema(conn)
            while not stop_event.is_set():
                now = time.monotonic()
                if now < next_sample:
                    stop_event.wait(max(0.0, next_sample - now))
                    continue

                samples = list(provider.sample())
                if samples:
                    insert_gpu_samples(conn, run_id, samples)
                    conn.commit()
                    sample_count += len(samples)
                next_sample += interval_sec
    except Exception as exc:  # Telemetry failures must not kill the workload.
        return CollectionLoopResult(gpu_sample_count=sample_count, error=str(exc))

    return CollectionLoopResult(gpu_sample_count=sample_count)
