from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from typing import Any


def _torch_dtype(torch_module: Any, precision: str) -> Any:
    if precision == "fp16":
        return torch_module.float16
    if precision == "bf16":
        return torch_module.bfloat16
    return torch_module.float32


def _run_matmul(torch_module: Any, a: Any, b: Any, duration_sec: float) -> tuple[int, float]:
    deadline = time.monotonic() + duration_sec
    iterations = 0
    result = None
    while time.monotonic() < deadline:
        result = a @ b
        torch_module.cuda.synchronize()
        iterations += 1
    checksum = float(result[0, 0].float().item()) if result is not None else 0.0
    return iterations, checksum


def _run_memory(torch_module: Any, a: Any, b: Any, scratch: Any, duration_sec: float) -> tuple[int, float]:
    deadline = time.monotonic() + duration_sec
    iterations = 0
    while time.monotonic() < deadline:
        scratch.copy_(a)
        scratch.add_(b)
        scratch.mul_(1.0001)
        torch_module.cuda.synchronize()
        iterations += 1
    checksum = float(scratch[0, 0].float().item()) if iterations else 0.0
    return iterations, checksum


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one external CUDA benchmark job.")
    parser.add_argument("--mode", choices=["matmul", "memory"], default="matmul")
    parser.add_argument("--duration-sec", type=float, default=1.0)
    parser.add_argument("--matrix-size", type=int, default=2048)
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp16")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    if args.duration_sec < 0:
        raise ValueError("--duration-sec must be non-negative")
    if args.matrix_size < 1:
        raise ValueError("--matrix-size must be at least 1")

    torch = importlib.import_module("torch")
    if not torch.cuda.is_available():
        print(json.dumps({"success": False, "error": "CUDA is not available"}), file=sys.stderr)
        return 2

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    dtype = _torch_dtype(torch, args.precision)
    a = torch.randn((args.matrix_size, args.matrix_size), device=device, dtype=dtype)
    b = torch.randn((args.matrix_size, args.matrix_size), device=device, dtype=dtype)
    scratch = torch.empty_like(a)
    torch.cuda.synchronize()

    started = time.monotonic()
    if args.mode == "memory":
        iterations, checksum = _run_memory(torch, a, b, scratch, args.duration_sec)
    else:
        iterations, checksum = _run_matmul(torch, a, b, args.duration_sec)
    elapsed_sec = time.monotonic() - started

    print(
        json.dumps(
            {
                "success": True,
                "mode": args.mode,
                "precision": args.precision,
                "matrix_size": args.matrix_size,
                "duration_sec": args.duration_sec,
                "elapsed_sec": elapsed_sec,
                "iterations": iterations,
                "iterations_per_sec": iterations / elapsed_sec if elapsed_sec > 0 else 0.0,
                "checksum": checksum,
                "device": torch.cuda.get_device_name(0),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
