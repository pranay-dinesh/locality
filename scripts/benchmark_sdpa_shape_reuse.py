from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from locality.analysis.bootstrap import (  # noqa: E402
    hierarchical_paired_improvement_percent,
)

from benchmark_sdpa_guard import environment_record, temporary_priority  # noqa: E402


@dataclass(frozen=True)
class Trace:
    name: str
    batch: int
    first_kv_length: int
    steps: int
    query_heads: int = 28
    kv_heads: int = 4
    head_dim: int = 128


TRACES = [
    Trace("growing_decode_b1_k512", batch=1, first_kv_length=512, steps=12),
    Trace("growing_decode_b1_k4096", batch=1, first_kv_length=4096, steps=12),
]

ARM_ORDERS: dict[str, list[int] | None] = {
    "upstream_default": None,
    "cudnn_before_math": [1, 2, 3, 0, 4],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fresh-process cold/warm test for growing-KV SDPA shapes."
    )
    parser.add_argument("--starts", type=int, default=3)
    parser.add_argument("--requests", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20260709)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--child-output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--trace", choices=[trace.name for trace in TRACES])
    parser.add_argument("--arm", choices=list(ARM_ORDERS))
    parser.add_argument("--start-index", type=int, default=0, help=argparse.SUPPRESS)
    return parser.parse_args()


def trace_by_name(name: str) -> Trace:
    return next(trace for trace in TRACES if trace.name == name)


def run_child(args: argparse.Namespace) -> None:
    import torch

    trace = trace_by_name(args.trace)
    order = ARM_ORDERS[args.arm]
    seed = args.seed + args.start_index * 100_003
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    max_length = trace.first_kv_length + trace.steps - 1
    query = torch.randn(
        trace.batch,
        trace.query_heads,
        1,
        trace.head_dim,
        generator=generator,
        device="cuda",
        dtype=torch.float16,
    )
    key = torch.randn(
        trace.batch,
        trace.kv_heads,
        max_length,
        trace.head_dim,
        generator=generator,
        device="cuda",
        dtype=torch.float16,
    )
    value = torch.randn(
        trace.batch,
        trace.kv_heads,
        max_length,
        trace.head_dim,
        generator=generator,
        device="cuda",
        dtype=torch.float16,
    )
    request_records: list[dict[str, Any]] = []
    torch.cuda.reset_peak_memory_stats()
    for request_index in range(args.requests):
        host_samples: list[float] = []
        gpu_samples: list[float] = []
        request_started = time.perf_counter()
        for offset in range(trace.steps):
            length = trace.first_kv_length + offset
            key_view = key[:, :, :length, :]
            value_view = value[:, :, :length, :]
            start_event = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
            end_event = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
            with temporary_priority(torch, order):
                torch.cuda.synchronize()
                started = time.perf_counter()
                start_event.record()
                output = torch.nn.functional.scaled_dot_product_attention(
                    query,
                    key_view,
                    value_view,
                    dropout_p=0.0,
                    is_causal=False,
                    enable_gqa=True,
                )
                end_event.record()
                end_event.synchronize()
                host_samples.append((time.perf_counter() - started) * 1000.0)
                gpu_samples.append(start_event.elapsed_time(end_event) * 1000.0)
        request_records.append(
            {
                "request_index": request_index,
                "wall_ms": (time.perf_counter() - request_started) * 1000.0,
                "sum_host_ms": sum(host_samples),
                "sum_gpu_us": sum(gpu_samples),
                "step_host_ms": host_samples,
                "step_gpu_us": gpu_samples,
                "finite": bool(torch.isfinite(output).all().item()),
            }
        )
    record = {
        "schema": "gpualpha-sdpa-shape-reuse-raw-v1",
        "trace": asdict(trace),
        "arm": args.arm,
        "process_start": args.start_index,
        "seed": seed,
        "requests": request_records,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(),
        "environment": environment_record(torch),
    }
    args.child_output.parent.mkdir(parents=True, exist_ok=True)
    args.child_output.write_text(json.dumps(record, indent=2), encoding="utf-8")


def summarize(records: list[dict[str, Any]], output_dir: Path, seed: int) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for trace in TRACES:
        by_arm = {
            arm: sorted(
                [
                    record
                    for record in records
                    if record["trace"]["name"] == trace.name and record["arm"] == arm
                ],
                key=lambda record: record["process_start"],
            )
            for arm in ARM_ORDERS
        }
        upstream_groups = [
            [request["sum_host_ms"] for request in record["requests"]]
            for record in by_arm["upstream_default"]
        ]
        candidate_groups = [
            [request["sum_host_ms"] for request in record["requests"]]
            for record in by_arm["cudnn_before_math"]
        ]
        # Cold plan construction occurs exactly once per process and must not be
        # bootstrapped away as if it were an exchangeable warm request. Treat
        # each complete 30-request process total as the independent observation.
        interval = hierarchical_paired_improvement_percent(
            [[sum(group)] for group in upstream_groups],
            [[sum(group)] for group in candidate_groups],
            seed=seed + len(rows),
        )
        first_upstream = statistics.fmean(group[0] for group in upstream_groups)
        first_candidate = statistics.fmean(group[0] for group in candidate_groups)
        warm_upstream = statistics.fmean(value for group in upstream_groups for value in group[1:])
        warm_candidate = statistics.fmean(value for group in candidate_groups for value in group[1:])
        cold_overhead = max(0.0, first_candidate - first_upstream)
        warm_saving = warm_upstream - warm_candidate
        break_even = (
            1 + math.ceil(cold_overhead / warm_saving) if warm_saving > 0.0 else None
        )
        rows.append(
            {
                "trace": asdict(trace),
                "upstream_first_request_ms": first_upstream,
                "candidate_first_request_ms": first_candidate,
                "cold_overhead_ms": cold_overhead,
                "upstream_warm_request_mean_ms": warm_upstream,
                "candidate_warm_request_mean_ms": warm_candidate,
                "warm_saving_ms": warm_saving,
                "break_even_requests": break_even,
                "thirty_request_improvement_percent": asdict(interval),
                "all_finite": all(
                    request["finite"]
                    for arm_records in by_arm.values()
                    for record in arm_records
                    for request in record["requests"]
                ),
            }
        )
    summary = {
        "schema": "gpualpha-sdpa-shape-reuse-summary-v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "process_starts_per_arm": len(
            [record for record in records if record["arm"] == "upstream_default"]
        )
        // len(TRACES),
        "requests_per_start": len(records[0]["requests"]),
        "rows": rows,
        "environments": [record["environment"] for record in records],
    }
    output_dir.joinpath("summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    lines = [
        "# Growing-KV cold and reuse result",
        "",
        "| Trace | First upstream ms | First cuDNN ms | Warm upstream ms | Warm cuDNN ms | 30-request improvement (95% CI) | Break-even requests |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        interval = row["thirty_request_improvement_percent"]
        lines.append(
            "| {trace} | {u_first:.2f} | {c_first:.2f} | {u_warm:.2f} | {c_warm:.2f} | "
            "{estimate:.1f}% [{low:.1f}, {high:.1f}] | {break_even} |".format(
                trace=row["trace"]["name"],
                u_first=row["upstream_first_request_ms"],
                c_first=row["candidate_first_request_ms"],
                u_warm=row["upstream_warm_request_mean_ms"],
                c_warm=row["candidate_warm_request_mean_ms"],
                estimate=interval["estimate"],
                low=interval["low"],
                high=interval["high"],
                break_even=row["break_even_requests"],
            )
        )
    output_dir.joinpath("summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def run_parent(args: argparse.Namespace) -> None:
    if args.starts < 3 or args.requests < 30:
        raise ValueError("requires at least three starts and 30 requests per arm")
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_dir or REPO_ROOT / "runs" / f"sdpa_shape_reuse_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        (start, trace, arm)
        for start in range(args.starts)
        for trace in TRACES
        for arm in ARM_ORDERS
    ]
    random.Random(args.seed).shuffle(jobs)
    raw_paths: list[Path] = []
    for job_index, (start, trace, arm) in enumerate(jobs):
        print(f"job={job_index + 1}/{len(jobs)} start={start} trace={trace.name} arm={arm}")
        path = output_dir / f"raw_{trace.name}_{arm}_start{start}.json"
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--starts",
                str(args.starts),
                "--requests",
                str(args.requests),
                "--seed",
                str(args.seed),
                "--child-output",
                str(path),
                "--trace",
                trace.name,
                "--arm",
                arm,
                "--start-index",
                str(start),
            ],
            cwd=REPO_ROOT,
            check=True,
            timeout=20 * 60,
        )
        raw_paths.append(path)
    records = [json.loads(path.read_text(encoding="utf-8")) for path in raw_paths]
    summarize(records, output_dir, args.seed)
    output_dir.joinpath("manifest.json").write_text(
        json.dumps(
            {
                "schema": "gpualpha-sdpa-shape-reuse-manifest-v1",
                "randomized_fresh_process_job_order": [
                    {"start": start, "trace": trace.name, "arm": arm}
                    for start, trace, arm in jobs
                ],
                "raw_files": [path.name for path in raw_paths],
                "estimated_gpu_cost_usd": 0.0,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {output_dir}")


def main() -> None:
    args = parse_args()
    if args.child_output:
        if args.trace is None or args.arm is None:
            raise ValueError("child mode requires --trace and --arm")
        run_child(args)
    else:
        run_parent(args)


if __name__ == "__main__":
    main()
