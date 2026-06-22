from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from locality.telemetry.schema import GpuSample
from locality.telemetry.storage import (
    connect,
    create_run,
    finalize_run,
    initialize_schema,
    insert_gpu_samples,
)


OUT_DB = Path("runs/agent_trace_joined_context_telemetry.sqlite")
RUN_ID = "agent-trace-joined-context-telemetry"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create mock GPU telemetry aligned to the joined agent-trace demo."
    )
    parser.add_argument(
        "--out-db",
        type=Path,
        default=OUT_DB,
        help=f"SQLite telemetry DB to write. Default: {OUT_DB}",
    )
    parser.add_argument(
        "--run-id",
        default=RUN_ID,
        help=f"Telemetry run id to store. Default: {RUN_ID}",
    )
    return parser.parse_args()


def _ns(timestamp: str) -> int:
    return int(datetime.fromisoformat(timestamp.replace("Z", "+00:00")).timestamp() * 1e9)


def _sample(
    *,
    timestamp: str,
    temp_c: float,
    power_w: float,
    energy_j: float,
    gpu_util_pct: float,
    throttle_active: bool = False,
    thermal_throttle: bool = False,
    power_throttle: bool = False,
) -> GpuSample:
    return GpuSample(
        ts_ns=_ns(timestamp),
        hostname="demo-node",
        provider="mock",
        gpu_index=0,
        gpu_uuid="GPU-demo-0",
        gpu_name="Demo GPU",
        temperature_gpu_c=temp_c,
        temperature_memory_c=None,
        temperature_hotspot_c=None,
        power_draw_w=power_w,
        power_limit_w=180.0,
        energy_j=energy_j,
        utilization_gpu_pct=gpu_util_pct,
        utilization_memory_pct=35.0,
        memory_used_mb=18_432.0,
        memory_total_mb=24_576.0,
        graphics_clock_mhz=None,
        sm_clock_mhz=1710.0,
        memory_clock_mhz=7000.0,
        video_clock_mhz=None,
        pstate="P0",
        throttle_active=throttle_active,
        throttle_reason_gpu_idle=False,
        throttle_reason_app_clocks=False,
        throttle_reason_sw_power_cap=power_throttle,
        throttle_reason_hw_slowdown=False,
        throttle_reason_hw_thermal=thermal_throttle,
        throttle_reason_sw_thermal=False,
        throttle_reason_sync_boost=False,
        throttle_reason_hw_power_brake=False,
    )


def main() -> None:
    args = parse_args()
    out_db = args.out_db
    run_id_label = args.run_id

    out_db.parent.mkdir(parents=True, exist_ok=True)
    if out_db.exists():
        out_db.unlink()

    samples = [
        _sample(
            timestamp="2026-06-17T00:00:00Z",
            temp_c=54.0,
            power_w=115.0,
            energy_j=1000.0,
            gpu_util_pct=45.0,
        ),
        _sample(
            timestamp="2026-06-17T00:00:03Z",
            temp_c=57.0,
            power_w=132.0,
            energy_j=1390.0,
            gpu_util_pct=68.0,
        ),
        _sample(
            timestamp="2026-06-17T00:00:07Z",
            temp_c=61.0,
            power_w=146.0,
            energy_j=1975.0,
            gpu_util_pct=82.0,
        ),
        _sample(
            timestamp="2026-06-17T00:00:10Z",
            temp_c=62.0,
            power_w=141.0,
            energy_j=2398.0,
            gpu_util_pct=74.0,
        ),
        _sample(
            timestamp="2026-06-17T00:00:15Z",
            temp_c=58.0,
            power_w=128.0,
            energy_j=3030.0,
            gpu_util_pct=58.0,
        ),
        _sample(
            timestamp="2026-06-17T00:00:18Z",
            temp_c=60.0,
            power_w=136.0,
            energy_j=3438.0,
            gpu_util_pct=65.0,
            throttle_active=True,
            power_throttle=True,
        ),
        _sample(
            timestamp="2026-06-17T00:01:00Z",
            temp_c=53.0,
            power_w=104.0,
            energy_j=5000.0,
            gpu_util_pct=35.0,
        ),
        _sample(
            timestamp="2026-06-17T00:01:03Z",
            temp_c=56.0,
            power_w=120.0,
            energy_j=5360.0,
            gpu_util_pct=58.0,
        ),
        _sample(
            timestamp="2026-06-17T00:01:06Z",
            temp_c=59.0,
            power_w=139.0,
            energy_j=5777.0,
            gpu_util_pct=78.0,
        ),
        _sample(
            timestamp="2026-06-17T00:01:09Z",
            temp_c=60.0,
            power_w=134.0,
            energy_j=6179.0,
            gpu_util_pct=72.0,
        ),
    ]

    with connect(out_db) as conn:
        initialize_schema(conn)
        run_id = create_run(
            conn,
            run_name="agent_trace_joined_context_telemetry",
            run_id=run_id_label,
            config={"source": "data/agent_trace_examples/joined_context"},
            notes="Mock GPU telemetry aligned to the joined agent-trace demo.",
        )
        insert_gpu_samples(conn, run_id, samples)
        finalize_run(conn, run_id, ended_at_ns=_ns("2026-06-17T00:01:10Z"))
        conn.commit()

    print(f"Wrote {out_db} with run_id={run_id_label} and {len(samples)} GPU samples")


if __name__ == "__main__":
    main()
