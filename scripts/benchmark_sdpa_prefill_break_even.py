from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import random
import statistics
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Iterator


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(SCRIPT_DIR))

from benchmark_sdpa_guard import correctness_record, environment_record  # noqa: E402
from locality.analysis.bootstrap import (  # noqa: E402
    hierarchical_paired_improvement_percent,
)
from locality.sdpa_guard import (  # noqa: E402
    decide_sm120_gqa_cudnn,
    guarded_scaled_dot_product_attention,
    metadata_from_tensors,
)


ARMS = ("upstream", "persistent_public_manual", "runtime_guard")


@dataclass(frozen=True)
class PrefillShape:
    name: str
    sequence_length: int
    batch: int = 1
    query_heads: int = 28
    kv_heads: int = 4
    head_dim: int = 128


SHAPES = (
    PrefillShape("prefill_128", 128),
    PrefillShape("prefill_512", 512),
    PrefillShape("prefill_2048", 2048),
)
SHAPE_BY_NAME = {shape.name: shape for shape in SHAPES}


@dataclass(frozen=True)
class Job:
    start_index: int
    shape_name: str
    arm: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fresh-process cold/prewarm break-even benchmark for the SM120 causal-prefill "
            "SDPA guard."
        )
    )
    parser.add_argument("--starts", type=int, default=3)
    parser.add_argument("--requests", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20260709)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--child-output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--shape", choices=tuple(SHAPE_BY_NAME), help=argparse.SUPPRESS)
    parser.add_argument("--arm", choices=ARMS, help=argparse.SUPPRESS)
    parser.add_argument("--start-index", type=int, default=0, help=argparse.SUPPRESS)
    return parser.parse_args()


def build_jobs(*, starts: int, seed: int) -> list[Job]:
    jobs = [
        Job(start_index=start_index, shape_name=shape.name, arm=arm)
        for start_index in range(starts)
        for shape in SHAPES
        for arm in ARMS
    ]
    random.Random(seed).shuffle(jobs)
    return jobs


def break_even_requests(
    *, prewarm_ms: float, upstream_steady_ms: float, candidate_steady_ms: float
) -> int | None:
    """Return calls needed to repay explicit prewarm, or ``None`` without a saving."""

    saving_ms = upstream_steady_ms - candidate_steady_ms
    if saving_ms <= 0.0:
        return None
    return math.ceil(max(0.0, prewarm_ms) / saving_ms)


def _shape_seed(base_seed: int, start_index: int, shape_name: str) -> int:
    shape_index = next(index for index, shape in enumerate(SHAPES) if shape.name == shape_name)
    # Deliberately omit the arm so matched arm processes receive identical tensors.
    return base_seed + start_index * 100_003 + shape_index * 1_009


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_hashes() -> dict[str, str]:
    paths = (
        Path(__file__).resolve(),
        SCRIPT_DIR / "benchmark_sdpa_guard.py",
        REPO_ROOT / "src" / "locality" / "sdpa_guard.py",
        REPO_ROOT / "src" / "locality" / "analysis" / "bootstrap.py",
    )
    return {str(path.relative_to(REPO_ROOT)): _sha256(path) for path in paths}


def _git_state() -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        branch = subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        return {"commit": commit, "branch": branch, "worktree_dirty": bool(status.strip())}
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        return {
            "commit": "unknown",
            "branch": "unknown",
            "worktree_dirty": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _make_inputs(torch: Any, shape: PrefillShape, seed: int) -> tuple[Any, Any, Any]:
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    common = {
        "generator": generator,
        "device": "cuda",
        "dtype": torch.float16,
    }
    query = torch.randn(
        shape.batch,
        shape.query_heads,
        shape.sequence_length,
        shape.head_dim,
        **common,
    )
    key = torch.randn(
        shape.batch,
        shape.kv_heads,
        shape.sequence_length,
        shape.head_dim,
        **common,
    )
    value = torch.randn(
        shape.batch,
        shape.kv_heads,
        shape.sequence_length,
        shape.head_dim,
        **common,
    )
    return query, key, value


def _sdpa(torch: Any, query: Any, key: Any, value: Any) -> Any:
    return torch.nn.functional.scaled_dot_product_attention(
        query,
        key,
        value,
        dropout_p=0.0,
        is_causal=True,
        enable_gqa=True,
    )


def _timed_call(torch: Any, function: Callable[[], Any]) -> tuple[Any, float, float]:
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    host_started = time.perf_counter()
    start_event.record()
    output = function()
    end_event.record()
    end_event.synchronize()
    host_ms = (time.perf_counter() - host_started) * 1000.0
    gpu_us = start_event.elapsed_time(end_event) * 1000.0
    return output, host_ms, gpu_us


def _forced_cudnn_prewarm(torch: Any, query: Any, key: Any, value: Any) -> Any:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION, set_priority=True):
        return _sdpa(torch, query, key, value)


@contextlib.contextmanager
def _persistent_arm_context(torch: Any, arm: str) -> Iterator[None]:
    if arm != "persistent_public_manual":
        yield
        return

    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(
        [
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
            SDPBackend.CUDNN_ATTENTION,
            SDPBackend.MATH,
        ],
        set_priority=True,
    ):
        yield


def _arm_call(torch: Any, arm: str, query: Any, key: Any, value: Any) -> Any:
    if arm == "runtime_guard":
        return guarded_scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=0.0,
            is_causal=True,
            enable_gqa=True,
            plan_is_warm=True,
        )
    return _sdpa(torch, query, key, value)


def _child_environment(torch: Any) -> dict[str, Any]:
    record = environment_record(torch)
    record["git_state"] = _git_state()
    record["source_sha256"] = _source_hashes()
    record["sdpa_state"] = {
        "priority_order": list(torch._C._get_sdp_priority_order()),
        "flash_compiled": torch.backends.cuda.is_flash_attention_available(),
        "flash_enabled": torch.backends.cuda.flash_sdp_enabled(),
        "efficient_enabled": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "cudnn_enabled": torch.backends.cuda.cudnn_sdp_enabled(),
        "math_enabled": torch.backends.cuda.math_sdp_enabled(),
    }
    return record


def _execute_child(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.shape is None or args.arm is None:
        raise ValueError("child mode requires --shape and --arm")

    shape = SHAPE_BY_NAME[args.shape]
    seed = _shape_seed(args.seed, args.start_index, args.shape)
    query, key, value = _make_inputs(torch, shape, seed)
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    allocated_before = torch.cuda.memory_allocated()
    reserved_before = torch.cuda.memory_reserved()
    prewarm_performed = args.arm in {"persistent_public_manual", "runtime_guard"}
    prewarm_host_ms = 0.0
    prewarm_gpu_us = 0.0
    request_host_ms: list[float] = []
    request_gpu_us: list[float] = []
    measured_output = None

    # Candidate arms pay one forced-cuDNN plan build in their measured total.
    # No policy/backend warmup occurs outside this interval.
    torch.cuda.synchronize()
    total_started = time.perf_counter()
    if prewarm_performed:
        prewarm_output, prewarm_host_ms, prewarm_gpu_us = _timed_call(
            torch, lambda: _forced_cudnn_prewarm(torch, query, key, value)
        )
        # The plan remains cached; retaining its full output would unfairly add
        # a second live attention output during candidate request measurement.
        del prewarm_output

    with _persistent_arm_context(torch, args.arm):
        for _ in range(args.requests):
            measured_output, host_ms, gpu_us = _timed_call(
                torch,
                lambda: _arm_call(torch, args.arm, query, key, value),
            )
            request_host_ms.append(host_ms)
            request_gpu_us.append(gpu_us)
    torch.cuda.synchronize()
    total_wall_ms = (time.perf_counter() - total_started) * 1000.0
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()

    # Compute the numerical reference after timing so the math backend does not
    # receive an unaccounted exact-shape warmup before the upstream arm.
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.MATH, set_priority=True):
        reference = _sdpa(torch, query, key, value)
        torch.cuda.synchronize()
    if measured_output is None:
        raise RuntimeError("no measured request completed")
    prewarm_verification_output = None
    if prewarm_performed:
        prewarm_verification_output = _forced_cudnn_prewarm(torch, query, key, value)
        torch.cuda.synchronize()

    metadata = metadata_from_tensors(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        enable_gqa=True,
        is_causal=True,
        plan_is_warm=prewarm_performed,
    )
    decision = decide_sm120_gqa_cudnn(metadata)
    correctness = {
        "measured_output": correctness_record(torch, measured_output, reference),
        "prewarm_output": (
            correctness_record(torch, prewarm_verification_output, reference)
            if prewarm_verification_output is not None
            else None
        ),
    }
    return {
        "schema": "gpualpha-sdpa-prefill-break-even-process-v1",
        "status": "ok",
        "shape": asdict(shape),
        "arm": args.arm,
        "start_index": args.start_index,
        "seed": seed,
        "requests": args.requests,
        "prewarm": {
            "performed": prewarm_performed,
            "host_ms": prewarm_host_ms,
            "gpu_us": prewarm_gpu_us,
            "policy": (
                "forced CUDNN_ATTENTION via public sdpa_kernel"
                if prewarm_performed
                else "none"
            ),
        },
        "request_host_ms": request_host_ms,
        "request_gpu_us": request_gpu_us,
        "total_wall_ms_including_prewarm": total_wall_ms,
        "total_gpu_us_including_prewarm": prewarm_gpu_us + sum(request_gpu_us),
        "peak_memory": {
            "allocated_before_bytes": allocated_before,
            "reserved_before_bytes": reserved_before,
            "peak_allocated_bytes": peak_allocated,
            "peak_reserved_bytes": peak_reserved,
            "peak_extra_allocated_bytes": max(0, peak_allocated - allocated_before),
            "peak_extra_reserved_bytes": max(0, peak_reserved - reserved_before),
        },
        "guard_decision_for_shape": asdict(decision),
        "correctness": correctness,
        "environment": _child_environment(torch),
    }


def run_child(args: argparse.Namespace) -> None:
    if args.child_output is None:
        raise ValueError("child output path is required")
    try:
        record = _execute_child(args)
    except Exception as exc:  # noqa: BLE001 - failures are benchmark evidence.
        record = {
            "schema": "gpualpha-sdpa-prefill-break-even-process-v1",
            "status": "error",
            "shape": args.shape,
            "arm": args.arm,
            "start_index": args.start_index,
            "seed": (
                _shape_seed(args.seed, args.start_index, args.shape)
                if args.shape in SHAPE_BY_NAME
                else None
            ),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "git_state": _git_state(),
            "source_sha256": _source_hashes(),
        }
    args.child_output.parent.mkdir(parents=True, exist_ok=True)
    args.child_output.write_text(json.dumps(record, indent=2), encoding="utf-8")
    if record["status"] != "ok":
        raise RuntimeError(str(record["error"]))


def _successful_records(
    records: list[dict[str, Any]], *, shape_name: str, arm: str
) -> list[dict[str, Any]]:
    return sorted(
        [
            record
            for record in records
            if record.get("status") == "ok"
            and record.get("shape", {}).get("name") == shape_name
            and record.get("arm") == arm
        ],
        key=lambda record: int(record["start_index"]),
    )


def _correct(record: dict[str, Any]) -> bool:
    measured = record["correctness"]["measured_output"]
    prewarm = record["correctness"]["prewarm_output"]
    return bool(measured["finite"] and measured["allclose"]) and (
        prewarm is None or bool(prewarm["finite"] and prewarm["allclose"])
    )


def summarize(
    records: list[dict[str, Any]], *, starts: int, requests: int, seed: int
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for shape in SHAPES:
        by_arm = {
            arm: _successful_records(records, shape_name=shape.name, arm=arm) for arm in ARMS
        }
        arm_summaries: dict[str, Any] = {}
        for arm, arm_records in by_arm.items():
            if len(arm_records) != starts:
                continue
            request_values = [
                float(value) for record in arm_records for value in record["request_host_ms"]
            ]
            steady_values = [
                float(value)
                for record in arm_records
                for value in record["request_host_ms"][1:]
            ]
            totals = [
                float(record["total_wall_ms_including_prewarm"]) for record in arm_records
            ]
            arm_summaries[arm] = {
                "process_starts": len(arm_records),
                "prewarm_host_mean_ms": statistics.fmean(
                    float(record["prewarm"]["host_ms"]) for record in arm_records
                ),
                "request_host_mean_ms": statistics.fmean(request_values),
                "request_host_median_ms": statistics.median(request_values),
                "steady_request_host_mean_ms": statistics.fmean(steady_values),
                "total_wall_mean_ms_including_prewarm": statistics.fmean(totals),
                "total_wall_by_start_ms_including_prewarm": totals,
                "total_gpu_mean_us_including_prewarm": statistics.fmean(
                    float(record["total_gpu_us_including_prewarm"])
                    for record in arm_records
                ),
                "peak_extra_allocated_bytes": max(
                    int(record["peak_memory"]["peak_extra_allocated_bytes"])
                    for record in arm_records
                ),
                "correct": all(_correct(record) for record in arm_records),
                "max_abs": max(
                    float(record["correctness"]["measured_output"]["max_abs"])
                    for record in arm_records
                ),
                "relative_l2_max": max(
                    float(record["correctness"]["measured_output"]["relative_l2"])
                    for record in arm_records
                ),
            }

        row: dict[str, Any] = {
            "shape": asdict(shape),
            "arms": arm_summaries,
            "comparisons": {},
        }
        upstream_records = by_arm["upstream"]
        if len(upstream_records) == starts:
            upstream_steady = statistics.fmean(
                float(value)
                for record in upstream_records
                for value in record["request_host_ms"][1:]
            )
            for candidate_arm in ("persistent_public_manual", "runtime_guard"):
                candidate_records = by_arm[candidate_arm]
                if len(candidate_records) != starts:
                    continue
                total_interval = hierarchical_paired_improvement_percent(
                    [
                        [float(record["total_wall_ms_including_prewarm"])]
                        for record in upstream_records
                    ],
                    [
                        [float(record["total_wall_ms_including_prewarm"])]
                        for record in candidate_records
                    ],
                    seed=seed + len(rows) * 101 + ARMS.index(candidate_arm),
                )
                warm_interval = hierarchical_paired_improvement_percent(
                    [
                        [float(value) for value in record["request_host_ms"][1:]]
                        for record in upstream_records
                    ],
                    [
                        [float(value) for value in record["request_host_ms"][1:]]
                        for record in candidate_records
                    ],
                    seed=seed + 10_000 + len(rows) * 101 + ARMS.index(candidate_arm),
                )
                candidate_steady = statistics.fmean(
                    float(value)
                    for record in candidate_records
                    for value in record["request_host_ms"][1:]
                )
                prewarm_mean = statistics.fmean(
                    float(record["prewarm"]["host_ms"]) for record in candidate_records
                )
                per_start_improvement = []
                for upstream_record, candidate_record in zip(
                    upstream_records, candidate_records, strict=True
                ):
                    upstream_total = float(
                        upstream_record["total_wall_ms_including_prewarm"]
                    )
                    candidate_total = float(
                        candidate_record["total_wall_ms_including_prewarm"]
                    )
                    per_start_improvement.append(
                        (upstream_total - candidate_total) / upstream_total * 100.0
                    )
                row["comparisons"][candidate_arm] = {
                    "relative_to": "upstream",
                    "thirty_request_total_improvement_percent": asdict(total_interval),
                    "steady_request_improvement_percent": asdict(warm_interval),
                    "per_start_thirty_request_improvement_percent": per_start_improvement,
                    "prewarm_host_mean_ms": prewarm_mean,
                    "upstream_steady_request_mean_ms": upstream_steady,
                    "candidate_steady_request_mean_ms": candidate_steady,
                    "steady_saving_ms_per_request": upstream_steady - candidate_steady,
                    "break_even_requests": break_even_requests(
                        prewarm_ms=prewarm_mean,
                        upstream_steady_ms=upstream_steady,
                        candidate_steady_ms=candidate_steady,
                    ),
                    "break_even_scope": (
                        "Explicit forced-cuDNN prewarm divided by measured steady per-call "
                        "saving; excludes tensor/model setup but the 30-request total does not "
                        "exclude public policy-context overhead."
                    ),
                }
            manual_records = by_arm["persistent_public_manual"]
            guard_records = by_arm["runtime_guard"]
            if len(manual_records) == starts and len(guard_records) == starts:
                total_interval = hierarchical_paired_improvement_percent(
                    [
                        [float(record["total_wall_ms_including_prewarm"])]
                        for record in manual_records
                    ],
                    [
                        [float(record["total_wall_ms_including_prewarm"])]
                        for record in guard_records
                    ],
                    seed=seed + 20_000 + len(rows),
                )
                steady_interval = hierarchical_paired_improvement_percent(
                    [
                        [float(value) for value in record["request_host_ms"][1:]]
                        for record in manual_records
                    ],
                    [
                        [float(value) for value in record["request_host_ms"][1:]]
                        for record in guard_records
                    ],
                    seed=seed + 30_000 + len(rows),
                )
                row["guard_vs_persistent_public_manual"] = {
                    "thirty_request_total_improvement_percent": asdict(total_interval),
                    "steady_request_improvement_percent": asdict(steady_interval),
                }
        rows.append(row)

    failures = [record for record in records if record.get("status") != "ok"]
    return {
        "schema": "gpualpha-sdpa-prefill-break-even-summary-v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "design": {
            "process_starts_per_arm_shape": starts,
            "measured_requests_per_process": requests,
            "fresh_process_per_arm_shape_start": True,
            "candidate_prewarm_included_in_total": True,
            "arm_order_randomized_by_parent": True,
        },
        "rows": rows,
        "failed_jobs": [
            {
                "shape": record.get("shape"),
                "arm": record.get("arm"),
                "start_index": record.get("start_index"),
                "error": record.get("error"),
            }
            for record in failures
        ],
        "uncertainty_note": (
            "The total-cost interval resamples three paired process totals. With only three "
            "independent starts, inspect the reported per-start effects and do not interpret "
            "the bootstrap endpoints as high-precision tail estimates."
        ),
    }


def _summary_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Causal-prefill SDPA prewarm break-even",
        "",
        "Each arm/shape/start ran in a fresh process. Candidate totals include one explicit "
        "forced-cuDNN prewarm followed by 30 calls. Positive improvement means lower total time.",
        "",
        "| Shape | Arm | Prewarm mean ms | 30-call total mean ms | Total improvement (95% CI) | Steady call mean ms | Break-even calls | Correct |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary["rows"]:
        shape_name = row["shape"]["name"]
        for arm in ARMS:
            arm_summary = row["arms"].get(arm)
            if arm_summary is None:
                continue
            comparison = row["comparisons"].get(arm)
            if comparison is None:
                interval_text = "baseline"
                break_even_text = "n/a"
            else:
                interval = comparison["thirty_request_total_improvement_percent"]
                interval_text = (
                    f"{interval['estimate']:.1f}% "
                    f"[{interval['low']:.1f}, {interval['high']:.1f}]"
                )
                break_even = comparison["break_even_requests"]
                break_even_text = str(break_even) if break_even is not None else "none"
            lines.append(
                "| {shape} | {arm} | {prewarm:.2f} | {total:.2f} | {interval} | "
                "{steady:.4f} | {break_even} | {correct} |".format(
                    shape=shape_name,
                    arm=arm,
                    prewarm=arm_summary["prewarm_host_mean_ms"],
                    total=arm_summary["total_wall_mean_ms_including_prewarm"],
                    interval=interval_text,
                    steady=arm_summary["steady_request_host_mean_ms"],
                    break_even=break_even_text,
                    correct="yes" if arm_summary["correct"] else "NO",
                )
            )
    if summary["failed_jobs"]:
        lines.extend(["", f"Failed jobs: {len(summary['failed_jobs'])}. See `summary.json`."])
    lines.extend(
        [
            "",
            "## Runtime guard versus preselected public manual policy",
            "",
            "Positive means the runtime guard is faster.",
            "",
            "| Shape | 30-call total improvement (95% CI) | Steady-call improvement (95% CI) |",
            "|---|---:|---:|",
        ]
    )
    for row in summary["rows"]:
        comparison = row.get("guard_vs_persistent_public_manual")
        if comparison is None:
            continue

        def format_comparison_interval(key: str) -> str:
            interval = comparison[key]
            return (
                f"{interval['estimate']:.1f}% "
                f"[{interval['low']:.1f}, {interval['high']:.1f}]"
            )

        lines.append(
            f"| {row['shape']['name']} | "
            f"{format_comparison_interval('thirty_request_total_improvement_percent')} | "
            f"{format_comparison_interval('steady_request_improvement_percent')} |"
        )
    lines.extend(["", summary["uncertainty_note"]])
    return "\n".join(lines) + "\n"


def run_parent(args: argparse.Namespace) -> None:
    if args.starts < 3:
        raise ValueError("requires at least three independent process starts")
    if args.requests < 30:
        raise ValueError("requires at least 30 measured requests per arm")
    jobs = build_jobs(starts=args.starts, seed=args.seed)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "jobs": [asdict(job) for job in jobs],
                    "job_count": len(jobs),
                    "source_sha256": _source_hashes(),
                },
                indent=2,
            )
        )
        return

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_dir or REPO_ROOT / "runs" / f"sdpa_prefill_break_even_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_paths: list[Path] = []
    records: list[dict[str, Any]] = []
    for job_index, job in enumerate(jobs):
        print(
            f"job={job_index + 1}/{len(jobs)} start={job.start_index} "
            f"shape={job.shape_name} arm={job.arm}",
            flush=True,
        )
        raw_path = output_dir / (
            f"raw_{job.shape_name}_{job.arm}_start{job.start_index}.json"
        )
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--requests",
            str(args.requests),
            "--seed",
            str(args.seed),
            "--child-output",
            str(raw_path),
            "--shape",
            job.shape_name,
            "--arm",
            job.arm,
            "--start-index",
            str(job.start_index),
        ]
        completed = subprocess.run(
            command,
            cwd=REPO_ROOT,
            check=False,
            timeout=20 * 60,
        )
        raw_paths.append(raw_path)
        if raw_path.exists():
            records.append(json.loads(raw_path.read_text(encoding="utf-8")))
        else:
            records.append(
                {
                    "schema": "gpualpha-sdpa-prefill-break-even-process-v1",
                    "status": "error",
                    "shape": job.shape_name,
                    "arm": job.arm,
                    "start_index": job.start_index,
                    "error": f"child exited {completed.returncode} without an artifact",
                }
            )

    summary = summarize(
        records,
        starts=args.starts,
        requests=args.requests,
        seed=args.seed,
    )
    output_dir.joinpath("summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    output_dir.joinpath("summary.md").write_text(
        _summary_markdown(summary), encoding="utf-8"
    )
    manifest = {
        "schema": "gpualpha-sdpa-prefill-break-even-manifest-v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "command": sys.argv,
        "git_state": _git_state(),
        "source_sha256": _source_hashes(),
        "randomized_job_order": [asdict(job) for job in jobs],
        "raw_files": [path.name for path in raw_paths],
        "summary_files": ["summary.json", "summary.md"],
        "estimated_gpu_cost_usd": 0.0,
        "timeout_seconds_per_child": 20 * 60,
    }
    output_dir.joinpath("manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Wrote {output_dir}")


def main() -> None:
    args = parse_args()
    if args.child_output is not None:
        run_child(args)
    else:
        run_parent(args)


if __name__ == "__main__":
    main()
