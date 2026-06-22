from __future__ import annotations

import json
import socket
import sqlite3
import subprocess
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from types import TracebackType
from typing import Any, Iterable, Literal

from locality.telemetry.schema import ControllerDecisionRecord, CpuSample, GpuSample, WorkloadEvent


class TcsConnection(sqlite3.Connection):
    """SQLite connection whose context manager closes the file handle.

    The standard sqlite3 connection context manager commits or rolls back, but
    leaves the connection open. Closing matters on Windows because open database
    handles prevent temporary directories from being removed during doctor/tests.
    """

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> Literal[False]:
        try:
            super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()
        return False


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    run_name TEXT NOT NULL,
    started_at_ns INTEGER NOT NULL,
    ended_at_ns INTEGER,
    hostname TEXT,
    git_commit TEXT,
    config_json TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS gpu_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    ts_ns INTEGER NOT NULL,
    hostname TEXT,
    provider TEXT,
    gpu_index INTEGER,
    gpu_uuid TEXT,
    gpu_name TEXT,

    temperature_gpu_c REAL,
    temperature_memory_c REAL,
    temperature_hotspot_c REAL,

    power_draw_w REAL,
    power_limit_w REAL,
    energy_j REAL,

    utilization_gpu_pct REAL,
    utilization_memory_pct REAL,
    memory_used_mb REAL,
    memory_total_mb REAL,

    graphics_clock_mhz REAL,
    sm_clock_mhz REAL,
    memory_clock_mhz REAL,
    video_clock_mhz REAL,
    pstate TEXT,

    throttle_active INTEGER,
    throttle_reason_gpu_idle INTEGER,
    throttle_reason_app_clocks INTEGER,
    throttle_reason_sw_power_cap INTEGER,
    throttle_reason_hw_slowdown INTEGER,
    throttle_reason_hw_thermal INTEGER,
    throttle_reason_sw_thermal INTEGER,
    throttle_reason_sync_boost INTEGER,
    throttle_reason_hw_power_brake INTEGER,

    raw_json TEXT,
    FOREIGN KEY(run_id) REFERENCES runs(run_id)
);

CREATE INDEX IF NOT EXISTS idx_gpu_samples_run_ts
ON gpu_samples(run_id, ts_ns);

CREATE TABLE IF NOT EXISTS cpu_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    ts_ns INTEGER NOT NULL,
    hostname TEXT,
    cpu_utilization_pct REAL,
    cpu_freq_mhz REAL,
    cpu_package_temp_c REAL,
    cpu_power_w REAL,
    memory_used_mb REAL,
    memory_total_mb REAL,
    raw_json TEXT,
    FOREIGN KEY(run_id) REFERENCES runs(run_id)
);

CREATE INDEX IF NOT EXISTS idx_cpu_samples_run_ts
ON cpu_samples(run_id, ts_ns);

CREATE TABLE IF NOT EXISTS workload_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    ts_ns INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    job_id TEXT,
    workload_name TEXT,
    workload_class TEXT,
    model_id TEXT,
    prompt_tokens INTEGER,
    output_tokens INTEGER,
    batch_size INTEGER,
    concurrency INTEGER,
    latency_ms REAL,
    success INTEGER,
    metadata_json TEXT,
    FOREIGN KEY(run_id) REFERENCES runs(run_id)
);

CREATE INDEX IF NOT EXISTS idx_workload_events_run_ts
ON workload_events(run_id, ts_ns);

CREATE TABLE IF NOT EXISTS controller_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    ts_ns INTEGER NOT NULL,
    policy_name TEXT NOT NULL,
    gpu_uuid TEXT,
    job_id TEXT,
    decision TEXT NOT NULL,
    delay_ms INTEGER,
    predicted_temp_c REAL,
    thermal_credit_c REAL,
    thermal_debt_c_s REAL,
    reason TEXT,
    metadata_json TEXT,
    FOREIGN KEY(run_id) REFERENCES runs(run_id)
);

CREATE TABLE IF NOT EXISTS actuator_actions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    ts_ns INTEGER NOT NULL,
    action_type TEXT NOT NULL,
    gpu_uuid TEXT,
    old_value TEXT,
    new_value TEXT,
    dry_run INTEGER NOT NULL,
    success INTEGER,
    error TEXT,
    metadata_json TEXT,
    FOREIGN KEY(run_id) REFERENCES runs(run_id)
);
"""


GPU_INSERT_FIELDS = [
    "ts_ns",
    "hostname",
    "provider",
    "gpu_index",
    "gpu_uuid",
    "gpu_name",
    "temperature_gpu_c",
    "temperature_memory_c",
    "temperature_hotspot_c",
    "power_draw_w",
    "power_limit_w",
    "energy_j",
    "utilization_gpu_pct",
    "utilization_memory_pct",
    "memory_used_mb",
    "memory_total_mb",
    "graphics_clock_mhz",
    "sm_clock_mhz",
    "memory_clock_mhz",
    "video_clock_mhz",
    "pstate",
    "throttle_active",
    "throttle_reason_gpu_idle",
    "throttle_reason_app_clocks",
    "throttle_reason_sw_power_cap",
    "throttle_reason_hw_slowdown",
    "throttle_reason_hw_thermal",
    "throttle_reason_sw_thermal",
    "throttle_reason_sync_boost",
    "throttle_reason_hw_power_brake",
    "raw_json",
]

CPU_INSERT_FIELDS = [
    "ts_ns",
    "hostname",
    "cpu_utilization_pct",
    "cpu_freq_mhz",
    "cpu_package_temp_c",
    "cpu_power_w",
    "memory_used_mb",
    "memory_total_mb",
    "raw_json",
]

WORKLOAD_EVENT_INSERT_FIELDS = [
    "ts_ns",
    "event_type",
    "job_id",
    "workload_name",
    "workload_class",
    "model_id",
    "prompt_tokens",
    "output_tokens",
    "batch_size",
    "concurrency",
    "latency_ms",
    "success",
    "metadata_json",
]

CONTROLLER_DECISION_INSERT_FIELDS = [
    "ts_ns",
    "policy_name",
    "gpu_uuid",
    "job_id",
    "decision",
    "delay_ms",
    "predicted_temp_c",
    "thermal_credit_c",
    "thermal_debt_c_s",
    "reason",
    "metadata_json",
]


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, factory=TcsConnection)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def initialize_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA_SQL)
    conn.commit()


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def create_run(
    conn: sqlite3.Connection,
    *,
    run_name: str,
    config: dict[str, Any] | None = None,
    notes: str | None = None,
    run_id: str | None = None,
) -> str:
    run_id = run_id or str(uuid.uuid4())
    conn.execute(
        """
        INSERT INTO runs (
            run_id, run_name, started_at_ns, hostname, git_commit, config_json, notes
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run_id,
            run_name,
            time.time_ns(),
            socket.gethostname(),
            _git_commit(),
            json.dumps(config or {}, sort_keys=True),
            notes,
        ),
    )
    conn.commit()
    return run_id


def finalize_run(conn: sqlite3.Connection, run_id: str, ended_at_ns: int | None = None) -> None:
    conn.execute(
        "UPDATE runs SET ended_at_ns = ? WHERE run_id = ?",
        (ended_at_ns or time.time_ns(), run_id),
    )
    conn.commit()


def _bool_to_int(value: bool | None) -> int | None:
    if value is None:
        return None
    return int(value)


def _gpu_row(run_id: str, sample: GpuSample) -> tuple[Any, ...]:
    row = asdict(sample)
    raw = row.pop("raw")
    for field_name in list(row):
        if field_name.startswith("throttle_"):
            row[field_name] = _bool_to_int(row[field_name])
    row["raw_json"] = json.dumps(raw, sort_keys=True)
    return (run_id, *(row[field_name] for field_name in GPU_INSERT_FIELDS))


def insert_gpu_samples(
    conn: sqlite3.Connection,
    run_id: str,
    samples: Iterable[GpuSample],
) -> int:
    rows = [_gpu_row(run_id, sample) for sample in samples]
    if not rows:
        return 0

    columns = ", ".join(["run_id", *GPU_INSERT_FIELDS])
    placeholders = ", ".join("?" for _ in ["run_id", *GPU_INSERT_FIELDS])
    conn.executemany(
        f"INSERT INTO gpu_samples ({columns}) VALUES ({placeholders})",
        rows,
    )
    return len(rows)


def _cpu_row(run_id: str, sample: CpuSample) -> tuple[Any, ...]:
    row = asdict(sample)
    raw = row.pop("raw")
    row["raw_json"] = json.dumps(raw, sort_keys=True)
    return (run_id, *(row[field_name] for field_name in CPU_INSERT_FIELDS))


def insert_cpu_samples(
    conn: sqlite3.Connection,
    run_id: str,
    samples: Iterable[CpuSample],
) -> int:
    rows = [_cpu_row(run_id, sample) for sample in samples]
    if not rows:
        return 0

    columns = ", ".join(["run_id", *CPU_INSERT_FIELDS])
    placeholders = ", ".join("?" for _ in ["run_id", *CPU_INSERT_FIELDS])
    conn.executemany(
        f"INSERT INTO cpu_samples ({columns}) VALUES ({placeholders})",
        rows,
    )
    return len(rows)


def _workload_event_row(run_id: str, event: WorkloadEvent) -> tuple[Any, ...]:
    row = asdict(event)
    metadata = row.pop("metadata")
    row["success"] = _bool_to_int(row["success"])
    row["metadata_json"] = json.dumps(metadata, sort_keys=True)
    return (run_id, *(row[field_name] for field_name in WORKLOAD_EVENT_INSERT_FIELDS))


def insert_workload_events(
    conn: sqlite3.Connection,
    run_id: str,
    events: Iterable[WorkloadEvent],
) -> int:
    rows = [_workload_event_row(run_id, event) for event in events]
    if not rows:
        return 0

    columns = ", ".join(["run_id", *WORKLOAD_EVENT_INSERT_FIELDS])
    placeholders = ", ".join("?" for _ in ["run_id", *WORKLOAD_EVENT_INSERT_FIELDS])
    conn.executemany(
        f"INSERT INTO workload_events ({columns}) VALUES ({placeholders})",
        rows,
    )
    return len(rows)


def insert_workload_event(
    conn: sqlite3.Connection,
    run_id: str,
    event: WorkloadEvent,
) -> None:
    insert_workload_events(conn, run_id, [event])


def _controller_decision_row(
    run_id: str,
    decision: ControllerDecisionRecord,
) -> tuple[Any, ...]:
    row = asdict(decision)
    metadata = row.pop("metadata")
    row["metadata_json"] = json.dumps(metadata, sort_keys=True)
    return (run_id, *(row[field_name] for field_name in CONTROLLER_DECISION_INSERT_FIELDS))


def insert_controller_decisions(
    conn: sqlite3.Connection,
    run_id: str,
    decisions: Iterable[ControllerDecisionRecord],
) -> int:
    rows = [_controller_decision_row(run_id, decision) for decision in decisions]
    if not rows:
        return 0

    columns = ", ".join(["run_id", *CONTROLLER_DECISION_INSERT_FIELDS])
    placeholders = ", ".join("?" for _ in ["run_id", *CONTROLLER_DECISION_INSERT_FIELDS])
    conn.executemany(
        f"INSERT INTO controller_decisions ({columns}) VALUES ({placeholders})",
        rows,
    )
    return len(rows)


def delete_controller_decisions(
    conn: sqlite3.Connection,
    run_id: str,
    policy_name: str,
) -> None:
    conn.execute(
        "DELETE FROM controller_decisions WHERE run_id = ? AND policy_name = ?",
        (run_id, policy_name),
    )


def get_latest_run_id(conn: sqlite3.Connection) -> str:
    row = conn.execute(
        "SELECT run_id FROM runs ORDER BY started_at_ns DESC LIMIT 1"
    ).fetchone()
    if row is None:
        raise ValueError("No runs found in database")
    return str(row["run_id"])


def resolve_run_id(conn: sqlite3.Connection, run_id: str) -> str:
    if run_id == "latest":
        return get_latest_run_id(conn)
    row = conn.execute("SELECT run_id FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if row is None:
        raise ValueError(f"Run not found: {run_id}")
    return str(row["run_id"])


def get_run(conn: sqlite3.Connection, run_id: str) -> dict[str, Any]:
    resolved = resolve_run_id(conn, run_id)
    row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (resolved,)).fetchone()
    if row is None:
        raise ValueError(f"Run not found: {run_id}")
    return dict(row)


def fetch_gpu_samples(conn: sqlite3.Connection, run_id: str) -> list[dict[str, Any]]:
    resolved = resolve_run_id(conn, run_id)
    rows = conn.execute(
        "SELECT * FROM gpu_samples WHERE run_id = ? ORDER BY ts_ns ASC, gpu_index ASC",
        (resolved,),
    ).fetchall()
    return [dict(row) for row in rows]


def fetch_workload_events(conn: sqlite3.Connection, run_id: str) -> list[dict[str, Any]]:
    resolved = resolve_run_id(conn, run_id)
    rows = conn.execute(
        "SELECT * FROM workload_events WHERE run_id = ? ORDER BY ts_ns ASC, id ASC",
        (resolved,),
    ).fetchall()
    return [dict(row) for row in rows]


def fetch_controller_decisions(conn: sqlite3.Connection, run_id: str) -> list[dict[str, Any]]:
    resolved = resolve_run_id(conn, run_id)
    rows = conn.execute(
        "SELECT * FROM controller_decisions WHERE run_id = ? ORDER BY ts_ns ASC, id ASC",
        (resolved,),
    ).fetchall()
    return [dict(row) for row in rows]
