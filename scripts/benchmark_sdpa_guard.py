from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from locality.analysis.bootstrap import (  # noqa: E402
    hierarchical_paired_improvement_percent,
)
from locality.sdpa_guard import guarded_scaled_dot_product_attention  # noqa: E402


@dataclass(frozen=True)
class Shape:
    name: str
    workload: str
    batch: int
    query_heads: int
    kv_heads: int
    query_length: int
    kv_length: int
    head_dim: int = 128
    causal: bool = False
    bottom_right_mask: bool = False
    important: bool = False


FULL_SHAPES = [
    Shape("prefill_128", "prefill_heavy", 1, 28, 4, 128, 128, causal=True),
    Shape("prefill_512", "prefill_heavy", 1, 28, 4, 512, 512, causal=True, important=True),
    Shape("prefill_2048", "long_context_prefill", 1, 28, 4, 2048, 2048, causal=True),
    Shape("decode_512", "decode_heavy", 1, 28, 4, 1, 512),
    Shape("decode_4096", "decode_heavy", 1, 28, 4, 1, 4096, important=True),
    Shape("long_decode_16384", "long_context_decode", 1, 28, 4, 1, 16384, important=True),
    Shape(
        "verify_2",
        "speculative_verification",
        1,
        28,
        4,
        2,
        4097,
        bottom_right_mask=True,
    ),
    Shape(
        "verify_4",
        "speculative_verification",
        1,
        28,
        4,
        4,
        4099,
        bottom_right_mask=True,
    ),
    Shape(
        "verify_8",
        "speculative_verification",
        1,
        28,
        4,
        8,
        4103,
        bottom_right_mask=True,
    ),
    Shape("batched_decode_b8", "batched_decode", 8, 28, 4, 1, 4096, important=True),
    Shape("batched_decode_b32", "batched_decode", 32, 28, 4, 1, 4096),
    Shape("mha_prefill_64", "mha_regression_control", 1, 8, 8, 64, 64, causal=True),
    Shape("mha_prefill_128", "mha_regression_control", 1, 8, 8, 128, 128, causal=True),
    Shape("mha_prefill_512", "mha_regression_control", 1, 8, 8, 512, 512, causal=True),
]

SMOKE_NAMES = {
    "prefill_128",
    "prefill_512",
    "decode_4096",
    "verify_4",
    "batched_decode_b8",
    "mha_prefill_128",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Randomized multi-process benchmark for the narrow SM120 SDPA guard."
    )
    parser.add_argument("--suite", choices=("smoke", "full"), default="full")
    parser.add_argument("--starts", type=int, default=3)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260709)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--energy-seconds", type=float, default=0.0)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--child-output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--start-index", type=int, default=0, help=argparse.SUPPRESS)
    return parser.parse_args()


def selected_shapes(suite: str) -> list[Shape]:
    if suite == "full":
        return FULL_SHAPES
    return [shape for shape in FULL_SHAPES if shape.name in SMOKE_NAMES]


def environment_record(torch: Any) -> dict[str, Any]:
    packages: dict[str, str] = {}
    for package in ("torch", "numpy", "nvidia-ml-py"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = "not-installed"
    try:
        git_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        git_commit = os.environ.get("GPUALPHA_GIT_COMMIT", "unknown")
    smi = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,uuid,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    props = torch.cuda.get_device_properties(0)
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_commit": git_commit,
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "torch_version": torch.__version__,
        "torch_git_version": torch.version.git_version,
        "torch_cuda": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu_name": props.name,
        "compute_capability": [props.major, props.minor],
        "gpu_memory_bytes": props.total_memory,
        "multiprocessors": props.multi_processor_count,
        "nvidia_smi": smi,
    }


def make_inputs(torch: Any, shape: Shape, dtype: Any, seed: int) -> tuple[Any, Any, Any, Any]:
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    query = torch.randn(
        shape.batch,
        shape.query_heads,
        shape.query_length,
        shape.head_dim,
        generator=generator,
        device="cuda",
        dtype=dtype,
    )
    key = torch.randn(
        shape.batch,
        shape.kv_heads,
        shape.kv_length,
        shape.head_dim,
        generator=generator,
        device="cuda",
        dtype=dtype,
    )
    value = torch.randn(
        shape.batch,
        shape.kv_heads,
        shape.kv_length,
        shape.head_dim,
        generator=generator,
        device="cuda",
        dtype=dtype,
    )
    mask = None
    if shape.bottom_right_mask:
        query_positions = torch.arange(shape.query_length, device="cuda")
        key_positions = torch.arange(shape.kv_length, device="cuda")
        prefix = shape.kv_length - shape.query_length
        mask = key_positions[None, :] <= (prefix + query_positions[:, None])
    return query, key, value, mask


def make_arm_functions(
    torch: Any,
    query: Any,
    key: Any,
    value: Any,
    mask: Any,
    shape: Shape,
) -> dict[str, Callable[[], Any]]:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    kwargs = {
        "attn_mask": mask,
        "dropout_p": 0.0,
        "is_causal": shape.causal and mask is None,
        "enable_gqa": shape.query_heads != shape.kv_heads,
    }

    def upstream() -> Any:
        return torch.nn.functional.scaled_dot_product_attention(query, key, value, **kwargs)

    def one_backend(backend: Any) -> Callable[[], Any]:
        def call() -> Any:
            with sdpa_kernel(backend):
                return torch.nn.functional.scaled_dot_product_attention(
                    query, key, value, **kwargs
                )

        return call

    def cudnn_first_public_api() -> Any:
        with sdpa_kernel(
            [
                SDPBackend.CUDNN_ATTENTION,
                SDPBackend.FLASH_ATTENTION,
                SDPBackend.EFFICIENT_ATTENTION,
                SDPBackend.MATH,
            ],
            set_priority=True,
        ):
            return torch.nn.functional.scaled_dot_product_attention(query, key, value, **kwargs)

    def runtime_guard() -> Any:
        # The production guard requires an out-of-band warm-plan signal.  This
        # benchmark prewarms every arm before measurement, so the signal is
        # truthful for the repeated fixed-shape cohort.  The separate
        # shape-reuse benchmark measures when that prewarming pays back.
        return guarded_scaled_dot_product_attention(
            query, key, value, plan_is_warm=True, **kwargs
        )

    return {
        "upstream_default": upstream,
        # These two call upstream directly. run_shape sets the priority outside
        # the timed region to simulate a zero-Python-overhead upstream patch.
        "cudnn_first_static": upstream,
        "manual_flash_cudnn_math_static": upstream,
        "cudnn_first_public_api": cudnn_first_public_api,
        "runtime_guard": runtime_guard,
        "cudnn_only": one_backend(SDPBackend.CUDNN_ATTENTION),
        "flash_only": one_backend(SDPBackend.FLASH_ATTENTION),
        "efficient_only": one_backend(SDPBackend.EFFICIENT_ATTENTION),
        "math_only": one_backend(SDPBackend.MATH),
    }


PRIORITY_ORDERS = {
    "cudnn_first_static": [3, 1, 2, 0, 4],
    # Preserve Flash and efficient first, but try a supported cuDNN fused path
    # before math. This is the proposed narrow upstream ordering change.
    "manual_flash_cudnn_math_static": [1, 2, 3, 0, 4],
}


@contextlib.contextmanager
def temporary_priority(torch: Any, order: list[int] | None) -> Any:
    previous = torch._C._get_sdp_priority_order()
    if order is not None:
        torch._C._set_sdp_priority_order(order)
    try:
        yield
    finally:
        if order is not None:
            torch._C._set_sdp_priority_order(previous)


def timed_call(
    torch: Any, function: Callable[[], Any], priority_order: list[int] | None = None
) -> tuple[Any, float, float]:
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    with temporary_priority(torch, priority_order):
        torch.cuda.synchronize()
        host_started = time.perf_counter()
        start_event.record()
        output = function()
        end_event.record()
        end_event.synchronize()
        host_ms = (time.perf_counter() - host_started) * 1000.0
        gpu_us = start_event.elapsed_time(end_event) * 1000.0
    return output, host_ms, gpu_us


def correctness_record(torch: Any, output: Any, reference: Any) -> dict[str, Any]:
    delta = (output - reference).float()
    reference_float = reference.float()
    denominator = torch.linalg.vector_norm(reference_float).clamp_min(1e-12)
    return {
        "finite": bool(torch.isfinite(output).all().item()),
        "max_abs": float(delta.abs().max().item()),
        "mean_abs": float(delta.abs().mean().item()),
        "relative_l2": float((torch.linalg.vector_norm(delta) / denominator).item()),
        "allclose": bool(torch.allclose(output, reference, atol=5e-3, rtol=5e-2)),
    }


def profile_record(
    torch: Any, function: Callable[[], Any], priority_order: list[int] | None
) -> dict[str, Any] | None:
    try:
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with temporary_priority(torch, priority_order):
            with torch.profiler.profile(activities=activities) as profiler:
                function()
                torch.cuda.synchronize()
        cuda_events = [
            event for event in profiler.events() if "CUDA" in str(event.device_type).upper()
        ]
        names: dict[str, int] = {}
        for event in cuda_events:
            names[event.name] = names.get(event.name, 0) + 1
        return {
            "cuda_event_count": len(cuda_events),
            "cuda_time_us": float(
                sum(float(getattr(event, "self_device_time_total", 0.0)) for event in cuda_events)
            ),
            "top_cuda_events": sorted(names.items(), key=lambda item: (-item[1], item[0]))[:12],
        }
    except Exception as exc:  # profiler availability differs across wheels
        return {"error": f"{type(exc).__name__}: {exc}"}


def energy_record(
    torch: Any,
    function: Callable[[], Any],
    duration_sec: float,
    priority_order: list[int] | None,
) -> dict[str, Any] | None:
    if duration_sec <= 0.0:
        return None
    try:
        import pynvml  # type: ignore[import-untyped]

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
        energy_before = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
        samples: list[tuple[float, float, float]] = []
        stop = threading.Event()

        def sample_utilization() -> None:
            while not stop.is_set():
                utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
                samples.append((time.perf_counter(), utilization.gpu, utilization.memory))
                stop.wait(0.02)

        sampler = threading.Thread(target=sample_utilization, daemon=True)
        sampler.start()
        with temporary_priority(torch, priority_order):
            torch.cuda.synchronize()
            started = time.perf_counter()
            iterations = 0
            while time.perf_counter() - started < duration_sec:
                function()
                iterations += 1
                if iterations % 64 == 0:
                    torch.cuda.synchronize()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
        stop.set()
        sampler.join(timeout=1.0)
        energy_after = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
        energy_j = (energy_after - energy_before) / 1000.0
        pynvml.nvmlShutdown()
        return {
            "iterations": iterations,
            "elapsed_sec": elapsed,
            "energy_j": energy_j,
            "energy_mj_per_call": energy_j * 1000.0 / max(1, iterations),
            "mean_gpu_util_pct": statistics.fmean(sample[1] for sample in samples)
            if samples
            else None,
            "mean_memory_util_pct": statistics.fmean(sample[2] for sample in samples)
            if samples
            else None,
        }
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def run_shape(
    torch: Any,
    shape: Shape,
    *,
    dtype: Any,
    samples: int,
    warmups: int,
    seed: int,
    profile: bool,
    energy_seconds: float,
) -> dict[str, Any]:
    query, key, value, mask = make_inputs(torch, shape, dtype, seed)
    arms = make_arm_functions(torch, query, key, value, mask, shape)
    rng = random.Random(seed)
    result: dict[str, Any] = {"shape": asdict(shape), "arms": {}, "errors": {}}

    reference = arms["math_only"]()
    torch.cuda.synchronize()
    valid_arms: dict[str, Callable[[], Any]] = {}
    arm_names = list(arms)
    rng.shuffle(arm_names)
    for name in arm_names:
        function = arms[name]
        try:
            torch.cuda.reset_peak_memory_stats()
            allocated_before = torch.cuda.memory_allocated()
            priority_order = PRIORITY_ORDERS.get(name)
            output, first_host_ms, first_gpu_us = timed_call(
                torch, function, priority_order
            )
            peak_extra = max(0, torch.cuda.max_memory_allocated() - allocated_before)
            with temporary_priority(torch, priority_order):
                for _ in range(max(0, warmups - 1)):
                    function()
                torch.cuda.synchronize()
            valid_arms[name] = function
            result["arms"][name] = {
                "first_host_ms": first_host_ms,
                "first_gpu_us": first_gpu_us,
                "peak_extra_vram_bytes": peak_extra,
                "correctness": correctness_record(torch, output, reference),
                "host_ms": [],
                "gpu_us": [],
            }
        except Exception as exc:
            result["errors"][name] = f"{type(exc).__name__}: {exc}"
            torch.cuda.empty_cache()

    for _ in range(samples):
        randomized = list(valid_arms)
        rng.shuffle(randomized)
        for name in randomized:
            _, host_ms, gpu_us = timed_call(
                torch, valid_arms[name], PRIORITY_ORDERS.get(name)
            )
            result["arms"][name]["host_ms"].append(host_ms)
            result["arms"][name]["gpu_us"].append(gpu_us)

    io_bytes = sum(tensor.numel() * tensor.element_size() for tensor in (query, key, value))
    io_bytes += query.numel() * value.element_size()
    for name, record in result["arms"].items():
        median_gpu_us = statistics.median(record["gpu_us"])
        record["io_lower_bound_gbps"] = io_bytes / max(median_gpu_us / 1e6, 1e-12) / 1e9
        if profile and shape.important and name in {
            "upstream_default",
            "cudnn_first_static",
            "manual_flash_cudnn_math_static",
            "runtime_guard",
        }:
            record["profile"] = profile_record(
                torch, valid_arms[name], PRIORITY_ORDERS.get(name)
            )
        if shape.important and name in {
            "upstream_default",
            "cudnn_first_static",
            "manual_flash_cudnn_math_static",
            "runtime_guard",
        }:
            record["energy"] = energy_record(
                torch,
                valid_arms[name],
                energy_seconds,
                PRIORITY_ORDERS.get(name),
            )

    del query, key, value, mask, reference
    torch.cuda.empty_cache()
    return result


def run_child(args: argparse.Namespace) -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    record = {
        "schema": "gpualpha-sdpa-guard-raw-v1",
        "process_start": args.start_index,
        "seed": args.seed + args.start_index * 100_003,
        "samples_per_arm": args.samples,
        "warmups": args.warmups,
        "environment": environment_record(torch),
        "shapes": [],
    }
    for shape_index, shape in enumerate(selected_shapes(args.suite)):
        print(f"start={args.start_index} shape={shape.name}", flush=True)
        record["shapes"].append(
            run_shape(
                torch,
                shape,
                dtype=dtype,
                samples=args.samples,
                warmups=args.warmups,
                seed=record["seed"] + shape_index,
                profile=args.profile,
                energy_seconds=args.energy_seconds,
            )
        )
    args.child_output.parent.mkdir(parents=True, exist_ok=True)
    args.child_output.write_text(json.dumps(record, indent=2), encoding="utf-8")


def shape_lookup(record: dict[str, Any], shape_name: str) -> dict[str, Any]:
    return next(item for item in record["shapes"] if item["shape"]["name"] == shape_name)


def summarize(records: list[dict[str, Any]], output_dir: Path) -> dict[str, Any]:
    summary_rows: list[dict[str, Any]] = []
    for shape in selected_shapes(records[0].get("suite", "full")):
        per_start = [shape_lookup(record, shape.name) for record in records]
        available = set.intersection(*(set(item["arms"]) for item in per_start))
        arm_summaries: dict[str, Any] = {}
        for arm in sorted(available):
            host_groups = [item["arms"][arm]["host_ms"] for item in per_start]
            gpu_groups = [item["arms"][arm]["gpu_us"] for item in per_start]
            arm_summaries[arm] = {
                "host_median_ms": statistics.median(value for group in host_groups for value in group),
                "host_mean_ms": statistics.fmean(value for group in host_groups for value in group),
                "gpu_median_us": statistics.median(value for group in gpu_groups for value in group),
                "gpu_mean_us": statistics.fmean(value for group in gpu_groups for value in group),
                "first_host_mean_ms": statistics.fmean(
                    item["arms"][arm]["first_host_ms"] for item in per_start
                ),
                "peak_extra_vram_bytes": max(
                    item["arms"][arm]["peak_extra_vram_bytes"] for item in per_start
                ),
                "correct": all(item["arms"][arm]["correctness"]["allclose"] for item in per_start),
                "max_abs": max(
                    item["arms"][arm]["correctness"]["max_abs"] for item in per_start
                ),
            }
        row: dict[str, Any] = {
            "shape": shape.name,
            "workload": shape.workload,
            "arms": arm_summaries,
            "errors": [item["errors"] for item in per_start],
        }
        if "upstream_default" in available and "runtime_guard" in available:
            guard_interval = hierarchical_paired_improvement_percent(
                [item["arms"]["upstream_default"]["host_ms"] for item in per_start],
                [item["arms"]["runtime_guard"]["host_ms"] for item in per_start],
                seed=records[0]["seed"] + len(summary_rows),
            )
            row["runtime_guard_vs_upstream_percent"] = asdict(guard_interval)
            row["compile_break_even_calls"] = None
            row["compile_break_even_note"] = (
                "measured separately because cuDNN plans are shared across arms in one process"
            )
        if (
            "upstream_default" in available
            and "manual_flash_cudnn_math_static" in available
        ):
            static_interval = hierarchical_paired_improvement_percent(
                [item["arms"]["upstream_default"]["host_ms"] for item in per_start],
                [
                    item["arms"]["manual_flash_cudnn_math_static"]["host_ms"]
                    for item in per_start
                ],
                seed=records[0]["seed"] + 1000 + len(summary_rows),
            )
            row["static_policy_vs_upstream_percent"] = asdict(static_interval)
        if (
            "manual_flash_cudnn_math_static" in available
            and "runtime_guard" in available
        ):
            manual_interval = hierarchical_paired_improvement_percent(
                [
                    item["arms"]["manual_flash_cudnn_math_static"]["host_ms"]
                    for item in per_start
                ],
                [item["arms"]["runtime_guard"]["host_ms"] for item in per_start],
                seed=records[0]["seed"] + 2000 + len(summary_rows),
            )
            row["runtime_guard_vs_preselected_manual_percent"] = asdict(
                manual_interval
            )
        manual_candidates = {
            name: details
            for name, details in arm_summaries.items()
            if name
            in {
                "upstream_default",
                "cudnn_first_static",
                "cudnn_first_public_api",
                "cudnn_only",
                "flash_only",
                "efficient_only",
                "math_only",
                "manual_flash_cudnn_math_static",
            }
            and details["correct"]
        }
        if manual_candidates:
            best_name, best = min(
                manual_candidates.items(), key=lambda item: item[1]["host_median_ms"]
            )
            row["best_manual_arm"] = best_name
            row["best_manual_host_median_ms"] = best["host_median_ms"]
            if "runtime_guard" in arm_summaries:
                row["runtime_guard_vs_best_manual_percent"] = (
                    best["host_median_ms"]
                    - arm_summaries["runtime_guard"]["host_median_ms"]
                ) / best["host_median_ms"] * 100.0
        summary_rows.append(row)

    summary = {
        "schema": "gpualpha-sdpa-guard-summary-v2",
        "created_utc": datetime.now(UTC).isoformat(),
        "process_starts": len(records),
        "samples_per_arm_per_start": records[0]["samples_per_arm"],
        "environments": [record["environment"] for record in records],
        "rows": summary_rows,
    }
    output_dir.joinpath("summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    lines = [
        "# Correctness-guarded SDPA dispatch summary",
        "",
        "The runtime guard is only allowed to dispatch after an out-of-band warm-plan signal. "
        "The static-policy column is a diagnostic/manual equivalent, not the implemented guard.",
        "",
        "| Shape | Workload | Upstream mean ms | Runtime guard mean ms | Guard vs upstream (95% CI) | Preselected manual mean ms | Manual vs upstream (95% CI) | Guard vs manual (95% CI) | Best observed manual |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary_rows:
        arms = row["arms"]
        if (
            "upstream_default" not in arms
            or "runtime_guard" not in arms
            or "manual_flash_cudnn_math_static" not in arms
        ):
            continue
        guard_interval = row["runtime_guard_vs_upstream_percent"]
        static_interval = row["static_policy_vs_upstream_percent"]
        manual_interval = row["runtime_guard_vs_preselected_manual_percent"]
        lines.append(
            "| {shape} | {workload} | {upstream:.4f} | {guard:.4f} | "
            "{guard_estimate:.1f}% [{guard_low:.1f}, {guard_high:.1f}] | "
            "{static:.4f} | {static_estimate:.1f}% [{static_low:.1f}, {static_high:.1f}] | "
            "{manual_estimate:.1f}% [{manual_low:.1f}, {manual_high:.1f}] | {best} |".format(
                shape=row["shape"],
                workload=row["workload"],
                upstream=arms["upstream_default"]["host_mean_ms"],
                guard=arms["runtime_guard"]["host_mean_ms"],
                guard_estimate=guard_interval["estimate"],
                guard_low=guard_interval["low"],
                guard_high=guard_interval["high"],
                static=arms["manual_flash_cudnn_math_static"]["host_mean_ms"],
                static_estimate=static_interval["estimate"],
                static_low=static_interval["low"],
                static_high=static_interval["high"],
                manual_estimate=manual_interval["estimate"],
                manual_low=manual_interval["low"],
                manual_high=manual_interval["high"],
                best=row.get("best_manual_arm", "n/a"),
            )
        )
    output_dir.joinpath("summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def run_parent(args: argparse.Namespace) -> None:
    if args.starts < 3:
        raise ValueError("important experiments require at least three process starts")
    if args.samples < 30:
        raise ValueError("important experiments require at least 30 measured calls per arm")
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_dir or REPO_ROOT / "runs" / f"sdpa_guard_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_paths: list[Path] = []
    for start_index in range(args.starts):
        raw_path = output_dir / f"raw_start_{start_index}.json"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--suite",
            args.suite,
            "--starts",
            str(args.starts),
            "--samples",
            str(args.samples),
            "--warmups",
            str(args.warmups),
            "--seed",
            str(args.seed),
            "--dtype",
            args.dtype,
            "--energy-seconds",
            str(args.energy_seconds),
            "--child-output",
            str(raw_path),
            "--start-index",
            str(start_index),
        ]
        if args.profile:
            command.append("--profile")
        subprocess.run(command, cwd=REPO_ROOT, check=True, timeout=20 * 60)
        raw_paths.append(raw_path)
    records = [json.loads(path.read_text(encoding="utf-8")) for path in raw_paths]
    for record in records:
        record["suite"] = args.suite
    summary = summarize(records, output_dir)
    manifest = {
        "schema": "gpualpha-sdpa-guard-manifest-v1",
        "command": sys.argv,
        "output_dir": str(output_dir.resolve()),
        "raw_files": [path.name for path in raw_paths],
        "summary_file": "summary.json",
        "external_gpu_cost_usd": 0.0,
        "cost_scope": (
            "The benchmark process runs on a user-supplied GPU. A hosting wrapper must "
            "record provider cost separately."
        ),
        "randomized_arm_order": True,
        "process_starts": args.starts,
        "samples_per_arm_per_start": args.samples,
        "summary_rows": len(summary["rows"]),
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
