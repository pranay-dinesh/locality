from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
import time
from typing import Any


def _torch_dtype(torch_module: Any, precision: str) -> Any:
    if precision == "fp16":
        return torch_module.float16
    if precision == "bf16":
        return torch_module.bfloat16
    return torch_module.float32


def _checksum(tensor: Any) -> float:
    return float(tensor.reshape(-1)[0].float().item())


def _run_attention(
    torch_module: Any,
    q: Any,
    k: Any,
    v: Any,
    duration_sec: float,
) -> tuple[int, float]:
    deadline = time.monotonic() + duration_sec
    iterations = 0
    result = None
    scale = 1.0 / math.sqrt(q.shape[-1])
    while time.monotonic() < deadline:
        if hasattr(torch_module.nn.functional, "scaled_dot_product_attention"):
            result = torch_module.nn.functional.scaled_dot_product_attention(q, k, v)
        else:
            weights = (q @ k.transpose(-2, -1)) * scale
            result = weights.softmax(dim=-1) @ v
        torch_module.cuda.synchronize()
        iterations += 1
    return iterations, _checksum(result) if result is not None else 0.0


def _run_mlp(
    torch_module: Any,
    x: Any,
    w1: Any,
    w2: Any,
    duration_sec: float,
) -> tuple[int, float]:
    deadline = time.monotonic() + duration_sec
    iterations = 0
    result = None
    while time.monotonic() < deadline:
        hidden = torch_module.nn.functional.gelu(x @ w1)
        result = hidden @ w2
        torch_module.cuda.synchronize()
        iterations += 1
    return iterations, _checksum(result) if result is not None else 0.0


def _run_conv(
    torch_module: Any,
    x: Any,
    weight: Any,
    duration_sec: float,
) -> tuple[int, float]:
    deadline = time.monotonic() + duration_sec
    iterations = 0
    result = None
    while time.monotonic() < deadline:
        result = torch_module.nn.functional.silu(
            torch_module.nn.functional.conv2d(x, weight, padding=1)
        )
        torch_module.cuda.synchronize()
        iterations += 1
    return iterations, _checksum(result) if result is not None else 0.0


def _run_norm(
    torch_module: Any,
    x: Any,
    residual: Any,
    duration_sec: float,
) -> tuple[int, float]:
    deadline = time.monotonic() + duration_sec
    iterations = 0
    result = None
    normalized_shape = (x.shape[-1],)
    while time.monotonic() < deadline:
        result = torch_module.nn.functional.layer_norm(x + residual, normalized_shape)
        result = result.mul(1.0001)
        torch_module.cuda.synchronize()
        iterations += 1
    return iterations, _checksum(result) if result is not None else 0.0


def _run_bursted(
    runner: Any,
    *,
    duration_sec: float,
    burst_sec: float,
    burst_idle_sec: float,
) -> tuple[int, float, int]:
    if burst_sec <= 0 or burst_sec >= duration_sec:
        iterations, checksum = runner(duration_sec)
        return iterations, checksum, 1

    remaining_active_sec = duration_sec
    total_iterations = 0
    checksum = 0.0
    burst_count = 0
    while remaining_active_sec > 1e-9:
        active_sec = min(burst_sec, remaining_active_sec)
        iterations, checksum = runner(active_sec)
        total_iterations += iterations
        burst_count += 1
        remaining_active_sec -= active_sec
        if remaining_active_sec > 1e-9 and burst_idle_sec > 0:
            time.sleep(burst_idle_sec)
    return total_iterations, checksum, burst_count


def _positive(value: int | float, name: str) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one external PyTorch model-kernel job.")
    parser.add_argument("--mode", choices=["attention", "mlp", "conv", "norm"], default="attention")
    parser.add_argument("--duration-sec", type=float, default=1.0)
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp16")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--hidden-size", type=int, default=1024)
    parser.add_argument("--intermediate-size", type=int, default=4096)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument(
        "--burst-sec",
        type=float,
        default=0.0,
        help="Run active GPU work in bursts of this many seconds; 0 disables bursting.",
    )
    parser.add_argument(
        "--burst-idle-sec",
        type=float,
        default=0.0,
        help="CPU sleep between bursts; duration-sec remains total active GPU work.",
    )
    args = parser.parse_args()

    _positive(args.duration_sec, "--duration-sec")
    _positive(args.batch_size, "--batch-size")
    _positive(args.seq_len, "--seq-len")
    _positive(args.hidden_size, "--hidden-size")
    _positive(args.intermediate_size, "--intermediate-size")
    _positive(args.num_heads, "--num-heads")
    _positive(args.image_size, "--image-size")
    _positive(args.channels, "--channels")
    if args.burst_sec < 0:
        raise ValueError("--burst-sec must be non-negative")
    if args.burst_idle_sec < 0:
        raise ValueError("--burst-idle-sec must be non-negative")
    if args.hidden_size % args.num_heads != 0:
        raise ValueError("--hidden-size must be divisible by --num-heads")

    torch = importlib.import_module("torch")
    if not torch.cuda.is_available():
        print(json.dumps({"success": False, "error": "CUDA is not available"}), file=sys.stderr)
        return 2

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    dtype = _torch_dtype(torch, args.precision)
    torch.backends.cuda.matmul.allow_tf32 = True

    head_dim = args.hidden_size // args.num_heads
    with torch.no_grad():
        if args.mode == "attention":
            q = torch.randn(
                (args.batch_size, args.num_heads, args.seq_len, head_dim),
                device=device,
                dtype=dtype,
            )
            k = torch.randn_like(q)
            v = torch.randn_like(q)
            torch.cuda.synchronize()
            started = time.monotonic()
            iterations, checksum, burst_count = _run_bursted(
                lambda duration_sec: _run_attention(torch, q, k, v, duration_sec),
                duration_sec=args.duration_sec,
                burst_sec=args.burst_sec,
                burst_idle_sec=args.burst_idle_sec,
            )
        elif args.mode == "mlp":
            token_count = args.batch_size * args.seq_len
            x = torch.randn((token_count, args.hidden_size), device=device, dtype=dtype)
            w1 = torch.randn(
                (args.hidden_size, args.intermediate_size),
                device=device,
                dtype=dtype,
            )
            w2 = torch.randn(
                (args.intermediate_size, args.hidden_size),
                device=device,
                dtype=dtype,
            )
            torch.cuda.synchronize()
            started = time.monotonic()
            iterations, checksum, burst_count = _run_bursted(
                lambda duration_sec: _run_mlp(torch, x, w1, w2, duration_sec),
                duration_sec=args.duration_sec,
                burst_sec=args.burst_sec,
                burst_idle_sec=args.burst_idle_sec,
            )
        elif args.mode == "conv":
            x = torch.randn(
                (args.batch_size, args.channels, args.image_size, args.image_size),
                device=device,
                dtype=dtype,
            )
            weight = torch.randn(
                (args.channels, args.channels, 3, 3),
                device=device,
                dtype=dtype,
            )
            torch.cuda.synchronize()
            started = time.monotonic()
            iterations, checksum, burst_count = _run_bursted(
                lambda duration_sec: _run_conv(torch, x, weight, duration_sec),
                duration_sec=args.duration_sec,
                burst_sec=args.burst_sec,
                burst_idle_sec=args.burst_idle_sec,
            )
        else:
            x = torch.randn(
                (args.batch_size, args.seq_len, args.hidden_size),
                device=device,
                dtype=dtype,
            )
            residual = torch.randn_like(x)
            torch.cuda.synchronize()
            started = time.monotonic()
            iterations, checksum, burst_count = _run_bursted(
                lambda duration_sec: _run_norm(torch, x, residual, duration_sec),
                duration_sec=args.duration_sec,
                burst_sec=args.burst_sec,
                burst_idle_sec=args.burst_idle_sec,
            )
    elapsed_sec = time.monotonic() - started

    print(
        json.dumps(
            {
                "success": True,
                "mode": args.mode,
                "precision": args.precision,
                "duration_sec": args.duration_sec,
                "elapsed_sec": elapsed_sec,
                "burst_sec": args.burst_sec,
                "burst_idle_sec": args.burst_idle_sec,
                "burst_count": burst_count,
                "iterations": iterations,
                "iterations_per_sec": iterations / elapsed_sec if elapsed_sec > 0 else 0.0,
                "checksum": checksum,
                "device": torch.cuda.get_device_name(0),
                "batch_size": args.batch_size,
                "seq_len": args.seq_len,
                "hidden_size": args.hidden_size,
                "intermediate_size": args.intermediate_size,
                "num_heads": args.num_heads,
                "image_size": args.image_size,
                "channels": args.channels,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
