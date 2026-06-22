from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from locality.telemetry.schema import WorkloadEvent
from locality.telemetry.storage import connect, initialize_schema, insert_workload_event


def now_event(event_type: str, **kwargs: Any) -> WorkloadEvent:
    return WorkloadEvent(ts_ns=time.time_ns(), event_type=event_type, **kwargs)


class WorkloadEventLogger:
    """Small SQLite-backed event logger for correlating work phases and telemetry."""

    def __init__(self, db_path: Path, run_id: str) -> None:
        self._db_path = db_path
        self._run_id = run_id

    def log(self, event_type: str, **kwargs: Any) -> None:
        event = now_event(event_type, **kwargs)
        with connect(self._db_path) as conn:
            initialize_schema(conn)
            insert_workload_event(conn, self._run_id, event)
            conn.commit()
