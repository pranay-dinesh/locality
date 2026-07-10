from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

import modal


APP_NAME = "gpualpha-qwen7b-sdpa-policy-probe"
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
MODEL_REVISION = "fe11104b620d588ccc049ff6631dd3ea002e3d98"
REMOTE_REPO_DIR = "/root/gpualpha"
REMOTE_SCRIPT = f"{REMOTE_REPO_DIR}/scripts/modal_qwen7b_sdpa_policy_probe.py"
MINUTES = 60
REMOTE_RUN_BUDGET_SECONDS = 18 * MINUTES

ARM_POLICIES: dict[str, list[str] | None] = {
    "upstream": None,
    # A forced backend is the simplest and strongest tuned Flash baseline. It
    # intentionally has no fallback: an unsupported call is a baseline failure.
    "flash_only_public": ["FLASH_ATTENTION"],
    "cudnn_first_manual": [
        "CUDNN_ATTENTION",
        "FLASH_ATTENTION",
        "EFFICIENT_ATTENTION",
        "MATH",
    ],
    "manual_flash_efficient_cudnn_math": [
        "FLASH_ATTENTION",
        "EFFICIENT_ATTENTION",
        "CUDNN_ATTENTION",
        "MATH",
    ],
}

LOWER_IS_BETTER = {
    "ttft_ms",
    "median_itl_ms",
    "p95_itl_ms",
    "e2e_ms",
    "ttft_gpu_ms",
    "median_itl_gpu_ms",
    "e2e_gpu_ms",
    "energy_mj",
}
HIGHER_IS_BETTER = {
    "input_throughput_tokens_per_sec",
    "output_throughput_tokens_per_sec",
    "request_output_throughput_tokens_per_sec",
}


hf_cache_vol = modal.Volume.from_name("locality-huggingface-cache", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(
        "torch==2.11.0",
        "transformers==5.13.0",
        "accelerate==1.12.0",
        "numpy==2.4.2",
        "nvidia-ml-py==13.590.48",
    )
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_file(
        "scripts/modal_qwen7b_sdpa_policy_probe.py",
        remote_path=REMOTE_SCRIPT,
    )
)

app = modal.App(APP_NAME)

GPU_REQUEST = os.environ.get("GPUALPHA_MODAL_GPU", "L4")
if GPU_REQUEST not in {"L4", "RTX-PRO-6000"}:
    raise ValueError("GPUALPHA_MODAL_GPU must be L4 or RTX-PRO-6000")
GPU_LABEL = "l4" if GPU_REQUEST == "L4" else "rtx_pro_6000"


def _percentile(values: list[float], probability: float) -> float:
    if not values:
        raise ValueError("cannot take a percentile of an empty sequence")
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _arm_context(torch: Any, arm: str) -> contextlib.AbstractContextManager[None]:
    policy = ARM_POLICIES[arm]
    if policy is None:
        return contextlib.nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel

    backends = [getattr(SDPBackend, name) for name in policy]
    return sdpa_kernel(backends, set_priority=True)


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for package in (
        "torch",
        "transformers",
        "accelerate",
        "numpy",
        "nvidia-ml-py",
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def _environment_record(torch: Any) -> dict[str, Any]:
    from torch.nn.attention import SDPBackend

    props = torch.cuda.get_device_properties(0)
    smi_query = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_commit": os.environ.get("GPUALPHA_GIT_COMMIT", "unknown"),
        "source_sha256": os.environ.get("GPUALPHA_SOURCE_SHA256", "unknown"),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": _package_versions(),
        "torch_version": torch.__version__,
        "torch_git_version": torch.version.git_version,
        "torch_cuda": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu_name": props.name,
        "compute_capability": [props.major, props.minor],
        "gpu_memory_bytes": props.total_memory,
        "multiprocessors": props.multi_processor_count,
        "nvidia_smi_query": smi_query,
        "sdpa_build_and_global_state": {
            "flash_attention_compiled": torch.backends.cuda.is_flash_attention_available(),
            "flash_enabled": torch.backends.cuda.flash_sdp_enabled(),
            "efficient_enabled": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "math_enabled": torch.backends.cuda.math_sdp_enabled(),
            "cudnn_enabled": torch.backends.cuda.cudnn_sdp_enabled(),
            "priority_order_backend_ids": list(torch._C._get_sdp_priority_order()),
            "backend_id_map": {
                name: int(getattr(SDPBackend, name))
                for name in (
                    "MATH",
                    "FLASH_ATTENTION",
                    "EFFICIENT_ATTENTION",
                    "CUDNN_ATTENTION",
                    "OVERRIDEABLE",
                )
            },
        },
    }


def _energy_reader() -> tuple[Callable[[], int] | None, str | None]:
    try:
        import pynvml  # type: ignore[import-untyped]

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        # Probe once because this counter is not exposed on every GPU/driver.
        pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
        return lambda: int(pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)), None
    except Exception as exc:  # noqa: BLE001 - NVML feature availability is runtime-specific.
        return None, f"{type(exc).__name__}: {exc}"


def _prompt_ids(tokenizer: Any, prompt_tokens: int, request_index: int, torch: Any) -> Any:
    text = (
        "A GPU inference runtime should select an attention kernel only when the "
        "choice is correct for the hardware, tensor shape, and workload. "
        "Measure latency, throughput, and numerical agreement before changing policy. "
    )
    pattern = tokenizer(text, add_special_tokens=False)["input_ids"]
    if not pattern:
        raise RuntimeError("tokenizer returned an empty prompt pattern")
    offset = (request_index * 17) % len(pattern)
    rotated = pattern[offset:] + pattern[:offset]
    repeats = (prompt_tokens + len(rotated) - 1) // len(rotated)
    ids = (rotated * repeats)[:prompt_tokens]
    return torch.tensor([ids], device="cuda", dtype=torch.long)


def _run_request(
    *,
    torch: Any,
    model: Any,
    tokenizer: Any,
    arm: str,
    request_index: int,
    prompt_tokens: int,
    output_tokens: int,
    ttft_slo_ms: float,
    itl_slo_ms: float,
    e2e_slo_ms: float,
    read_energy_mj: Callable[[], int] | None,
) -> dict[str, Any]:
    input_ids = _prompt_ids(tokenizer, prompt_tokens, request_index, torch)
    torch.cuda.synchronize()
    energy_before = read_energy_mj() if read_energy_mj is not None else None

    e2e_start_event = torch.cuda.Event(enable_timing=True)
    e2e_end_event = torch.cuda.Event(enable_timing=True)
    prefill_start_event = torch.cuda.Event(enable_timing=True)
    prefill_end_event = torch.cuda.Event(enable_timing=True)
    token_start_event = torch.cuda.Event(enable_timing=True)
    token_end_event = torch.cuda.Event(enable_timing=True)

    itl_ms: list[float] = []
    itl_gpu_ms: list[float] = []
    generated: list[int] = []
    first_token_topk_ids: list[int] = []
    first_token_topk_logits: list[float] = []

    with torch.inference_mode(), _arm_context(torch, arm):
        e2e_start_event.record()
        prefill_start_event.record()
        wall_start = time.perf_counter()
        prefill_wall_start = wall_start
        outputs = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
        first_logits = outputs.logits[:, -1, :]
        next_token = torch.argmax(first_logits, dim=-1, keepdim=True)
        prefill_end_event.record()
        torch.cuda.synchronize()
        ttft_ms = (time.perf_counter() - prefill_wall_start) * 1000.0
        ttft_gpu_ms = prefill_start_event.elapsed_time(prefill_end_event)
        generated.append(int(next_token.item()))
        cache = outputs.past_key_values

        for _ in range(1, output_tokens):
            token_start_event.record()
            token_wall_start = time.perf_counter()
            outputs = model(
                input_ids=next_token,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
            token_end_event.record()
            torch.cuda.synchronize()
            itl_ms.append((time.perf_counter() - token_wall_start) * 1000.0)
            itl_gpu_ms.append(token_start_event.elapsed_time(token_end_event))
            generated.append(int(next_token.item()))
            cache = outputs.past_key_values

        e2e_end_event.record()
        torch.cuda.synchronize()
        e2e_ms = (time.perf_counter() - wall_start) * 1000.0
        e2e_gpu_span_ms = e2e_start_event.elapsed_time(e2e_end_event)

    # Keep diagnostic top-k work outside all timed regions. `first_logits` is a
    # view of the first prefill result and remains valid after decode.
    topk_logits, topk_ids = torch.topk(first_logits, k=5, dim=-1)
    first_token_topk_ids = [int(value) for value in topk_ids[0].cpu().tolist()]
    first_token_topk_logits = [float(value) for value in topk_logits[0].float().cpu().tolist()]

    energy_after = read_energy_mj() if read_energy_mj is not None else None
    median_itl_ms = statistics.median(itl_ms)
    p95_itl_ms = _percentile(itl_ms, 0.95)
    median_itl_gpu_ms = statistics.median(itl_gpu_ms)
    e2e_gpu_ms = ttft_gpu_ms + sum(itl_gpu_ms)
    decode_seconds = sum(itl_ms) / 1000.0
    slo_pass = (
        ttft_ms <= ttft_slo_ms
        and p95_itl_ms <= itl_slo_ms
        and e2e_ms <= e2e_slo_ms
    )
    output_digest = hashlib.sha256(
        ",".join(str(token) for token in generated).encode("ascii")
    ).hexdigest()
    record = {
        "request_index": request_index,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "ttft_ms": ttft_ms,
        "median_itl_ms": median_itl_ms,
        "p95_itl_ms": p95_itl_ms,
        "e2e_ms": e2e_ms,
        "ttft_gpu_ms": ttft_gpu_ms,
        "median_itl_gpu_ms": median_itl_gpu_ms,
        "e2e_gpu_ms": e2e_gpu_ms,
        "e2e_gpu_span_ms": e2e_gpu_span_ms,
        "input_throughput_tokens_per_sec": prompt_tokens / (ttft_ms / 1000.0),
        "output_throughput_tokens_per_sec": (output_tokens - 1) / decode_seconds,
        "request_output_throughput_tokens_per_sec": output_tokens / (e2e_ms / 1000.0),
        "slo_pass": slo_pass,
        "slo": {
            "ttft_pass": ttft_ms <= ttft_slo_ms,
            "itl_p95_pass": p95_itl_ms <= itl_slo_ms,
            "e2e_pass": e2e_ms <= e2e_slo_ms,
        },
        "output_ids": generated,
        "output_sha256": output_digest,
        "first_token_topk_ids": first_token_topk_ids,
        "first_token_topk_logits": first_token_topk_logits,
        "all_timings_finite": all(
            value > 0.0
            for value in [ttft_ms, median_itl_ms, e2e_ms, ttft_gpu_ms, e2e_gpu_ms]
        ),
    }
    if energy_before is not None and energy_after is not None:
        record["energy_mj"] = float(max(0, energy_after - energy_before))
    return record


def _probe_backends(torch: Any) -> dict[str, Any]:
    import torch.nn.functional as functional
    from torch.nn.attention import SDPBackend, sdpa_kernel

    generator = torch.Generator(device="cuda")
    generator.manual_seed(20260709)
    shapes = {
        "gqa_decode_q1_k512": (1, 512, False),
        "gqa_prefill_q512_k512": (512, 512, True),
    }
    result: dict[str, Any] = {}
    for shape_name, (query_length, kv_length, causal) in shapes.items():
        query = torch.randn(
            1, 28, query_length, 128, generator=generator, device="cuda", dtype=torch.float16
        )
        key = torch.randn(
            1, 4, kv_length, 128, generator=generator, device="cuda", dtype=torch.float16
        )
        value = torch.randn(
            1, 4, kv_length, 128, generator=generator, device="cuda", dtype=torch.float16
        )
        result[shape_name] = {}
        for name in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH"):
            try:
                with sdpa_kernel(getattr(SDPBackend, name), set_priority=True):
                    output = functional.scaled_dot_product_attention(
                        query,
                        key,
                        value,
                        dropout_p=0.0,
                        is_causal=causal,
                        enable_gqa=True,
                    )
                    torch.cuda.synchronize()
                result[shape_name][name] = {
                    "supported": True,
                    "finite": bool(torch.isfinite(output).all().item()),
                }
            except Exception as exc:  # noqa: BLE001 - support failures are probe results.
                result[shape_name][name] = {
                    "supported": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
    return result


def _profile_one_request(
    *,
    torch: Any,
    model: Any,
    tokenizer: Any,
    arm: str,
    prompt_tokens: int,
    output_tokens: int,
    ttft_slo_ms: float,
    itl_slo_ms: float,
    e2e_slo_ms: float,
) -> dict[str, Any]:
    try:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as profile:
            _run_request(
                torch=torch,
                model=model,
                tokenizer=tokenizer,
                arm=arm,
                request_index=900_000,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                ttft_slo_ms=ttft_slo_ms,
                itl_slo_ms=itl_slo_ms,
                e2e_slo_ms=e2e_slo_ms,
                read_energy_mj=None,
            )
        kernels = []
        for event in profile.key_averages():
            cuda_time = float(getattr(event, "self_device_time_total", 0.0))
            if cuda_time > 0.0:
                kernels.append(
                    {
                        "name": event.key,
                        "self_device_time_us": cuda_time,
                        "count": int(event.count),
                    }
                )
        kernels.sort(key=lambda item: item["self_device_time_us"], reverse=True)
        return {"status": "ok", "top_cuda_kernels": kernels[:30]}
    except Exception as exc:  # noqa: BLE001 - CUPTI availability is runtime-specific.
        return {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}"}


def _run_child(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.__version__.split("+")[0] != "2.11.0":
        raise RuntimeError(f"expected torch 2.11.0, got {torch.__version__}")
    if transformers.__version__ != "5.13.0":
        raise RuntimeError(f"expected transformers 5.13.0, got {transformers.__version__}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    seed = args.seed + args.start_index * 10_000
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    environment = _environment_record(torch)
    read_energy_mj, energy_error = _energy_reader()

    load_started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
        trust_remote_code=False,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
        dtype=torch.float16,
        device_map={"": "cuda:0"},
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        trust_remote_code=False,
    )
    model.eval()  # type: ignore[no-untyped-call]
    torch.cuda.synchronize()
    model_load_seconds = time.perf_counter() - load_started
    model_memory_allocated_bytes = torch.cuda.memory_allocated()
    model_memory_reserved_bytes = torch.cuda.memory_reserved()

    warmup_records = []
    for warmup_index in range(args.warmups):
        warmup_records.append(
            _run_request(
                torch=torch,
                model=model,
                tokenizer=tokenizer,
                arm=args.arm,
                request_index=800_000 + warmup_index,
                prompt_tokens=args.prompt_tokens,
                output_tokens=args.output_tokens,
                ttft_slo_ms=args.ttft_slo_ms,
                itl_slo_ms=args.itl_slo_ms,
                e2e_slo_ms=args.e2e_slo_ms,
                read_energy_mj=read_energy_mj,
            )
        )

    torch.cuda.reset_peak_memory_stats()
    records = []
    for request_index in range(args.samples):
        records.append(
            _run_request(
                torch=torch,
                model=model,
                tokenizer=tokenizer,
                arm=args.arm,
                request_index=request_index,
                prompt_tokens=args.prompt_tokens,
                output_tokens=args.output_tokens,
                ttft_slo_ms=args.ttft_slo_ms,
                itl_slo_ms=args.itl_slo_ms,
                e2e_slo_ms=args.e2e_slo_ms,
                read_energy_mj=read_energy_mj,
            )
        )
    peak_memory_allocated_bytes = torch.cuda.max_memory_allocated()
    peak_memory_reserved_bytes = torch.cuda.max_memory_reserved()

    profiler = None
    backend_probe = None
    if args.start_index == 0:
        profiler = _profile_one_request(
            torch=torch,
            model=model,
            tokenizer=tokenizer,
            arm=args.arm,
            prompt_tokens=args.prompt_tokens,
            output_tokens=args.output_tokens,
            ttft_slo_ms=args.ttft_slo_ms,
            itl_slo_ms=args.itl_slo_ms,
            e2e_slo_ms=args.e2e_slo_ms,
        )
        if args.arm == "upstream":
            backend_probe = _probe_backends(torch)

    return {
        "schema": "gpualpha-qwen7b-sdpa-process-v1",
        "status": "ok",
        "arm": args.arm,
        "arm_policy": ARM_POLICIES[args.arm],
        "start_index": args.start_index,
        "seed": seed,
        "model": MODEL_NAME,
        "requested_model_revision": MODEL_REVISION,
        "resolved_model_revision": getattr(model.config, "_commit_hash", None),
        "attention_implementation": getattr(model.config, "_attn_implementation", None),
        "model_config": {
            "model_type": model.config.model_type,
            "hidden_size": model.config.hidden_size,
            "num_hidden_layers": model.config.num_hidden_layers,
            "num_attention_heads": model.config.num_attention_heads,
            "num_key_value_heads": model.config.num_key_value_heads,
            "vocab_size": model.config.vocab_size,
            "max_position_embeddings": model.config.max_position_embeddings,
        },
        "environment": environment,
        "energy_counter_error": energy_error,
        "model_load_seconds": model_load_seconds,
        "model_memory_allocated_bytes": model_memory_allocated_bytes,
        "model_memory_reserved_bytes": model_memory_reserved_bytes,
        "peak_measured_memory_allocated_bytes": peak_memory_allocated_bytes,
        "peak_measured_memory_reserved_bytes": peak_memory_reserved_bytes,
        "warmup_records": warmup_records,
        "records": records,
        "profiler": profiler,
        "backend_probe": backend_probe,
    }


def _child_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Internal Qwen 7B SDPA policy child process")
    parser.add_argument("--child-output", type=Path, required=True)
    parser.add_argument("--arm", choices=tuple(ARM_POLICIES), required=True)
    parser.add_argument("--start-index", type=int, required=True)
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--warmups", type=int, required=True)
    parser.add_argument("--prompt-tokens", type=int, required=True)
    parser.add_argument("--output-tokens", type=int, required=True)
    parser.add_argument("--ttft-slo-ms", type=float, required=True)
    parser.add_argument("--itl-slo-ms", type=float, required=True)
    parser.add_argument("--e2e-slo-ms", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    return parser


def _child_entrypoint() -> int:
    args = _child_parser().parse_args()
    try:
        result = _run_child(args)
    except BaseException as exc:  # noqa: BLE001 - persist a complete failed-arm artifact.
        result = {
            "schema": "gpualpha-qwen7b-sdpa-process-v1",
            "status": "error",
            "arm": args.arm,
            "arm_policy": ARM_POLICIES[args.arm],
            "start_index": args.start_index,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "packages": _package_versions(),
        }
    args.child_output.parent.mkdir(parents=True, exist_ok=True)
    args.child_output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0 if result["status"] == "ok" else 1


def _records_by_arm(processes: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    records: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARM_POLICIES}
    for process in processes:
        if process.get("status") != "ok":
            continue
        for record in process["records"]:
            records[process["arm"]].append(
                {**record, "start_index": int(process["start_index"])}
            )
    return records


def _paired_records(
    baseline: list[dict[str, Any]], candidate: list[dict[str, Any]]
) -> dict[int, list[tuple[dict[str, Any], dict[str, Any]]]]:
    baseline_map = {
        (int(record["start_index"]), int(record["request_index"])): record
        for record in baseline
    }
    candidate_map = {
        (int(record["start_index"]), int(record["request_index"])): record
        for record in candidate
    }
    common = sorted(set(baseline_map) & set(candidate_map))
    pairs: dict[int, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for key in common:
        pairs.setdefault(key[0], []).append((baseline_map[key], candidate_map[key]))
    return pairs


def _improvement_percent(baseline: float, candidate: float, *, lower_is_better: bool) -> float:
    if baseline == 0.0:
        return 0.0
    if lower_is_better:
        return 100.0 * (baseline - candidate) / baseline
    return 100.0 * (candidate - baseline) / baseline


def _paired_bootstrap_improvement(
    pairs_by_start: dict[int, list[tuple[dict[str, Any], dict[str, Any]]]],
    *,
    metric: str,
    lower_is_better: bool,
    resamples: int,
    seed: int,
) -> dict[str, Any] | None:
    starts = sorted(pairs_by_start)
    if not starts or any(not pairs_by_start[start] for start in starts):
        return None
    flat_pairs = [pair for start in starts for pair in pairs_by_start[start]]
    point = _improvement_percent(
        statistics.median(float(pair[0][metric]) for pair in flat_pairs),
        statistics.median(float(pair[1][metric]) for pair in flat_pairs),
        lower_is_better=lower_is_better,
    )
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(resamples):
        selected_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for _ in starts:
            selected_start = rng.choice(starts)
            source = pairs_by_start[selected_start]
            selected_pairs.extend(rng.choice(source) for _ in source)
        baseline_value = statistics.median(float(pair[0][metric]) for pair in selected_pairs)
        candidate_value = statistics.median(float(pair[1][metric]) for pair in selected_pairs)
        draws.append(
            _improvement_percent(
                baseline_value,
                candidate_value,
                lower_is_better=lower_is_better,
            )
        )
    low = _percentile(draws, 0.025)
    high = _percentile(draws, 0.975)
    return {
        "estimate_percent": point,
        "ci95_percent": [low, high],
        "ci_excludes_zero": low > 0.0 or high < 0.0,
        "paired_requests": len(flat_pairs),
        "independent_process_starts": len(starts),
        "bootstrap_resamples": resamples,
    }


def _paired_bootstrap_goodput(
    pairs_by_start: dict[int, list[tuple[dict[str, Any], dict[str, Any]]]],
    *,
    resamples: int,
    seed: int,
) -> dict[str, Any] | None:
    starts = sorted(pairs_by_start)
    if not starts:
        return None

    def goodput(records: list[dict[str, Any]]) -> float:
        total_seconds = sum(float(record["e2e_ms"]) for record in records) / 1000.0
        passing_tokens = sum(
            int(record["output_tokens"]) for record in records if record["slo_pass"]
        )
        return passing_tokens / total_seconds if total_seconds else 0.0

    flat_pairs = [pair for start in starts for pair in pairs_by_start[start]]
    point = _improvement_percent(
        goodput([pair[0] for pair in flat_pairs]),
        goodput([pair[1] for pair in flat_pairs]),
        lower_is_better=False,
    )
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(resamples):
        selected_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for _ in starts:
            selected_start = rng.choice(starts)
            source = pairs_by_start[selected_start]
            selected_pairs.extend(rng.choice(source) for _ in source)
        draws.append(
            _improvement_percent(
                goodput([pair[0] for pair in selected_pairs]),
                goodput([pair[1] for pair in selected_pairs]),
                lower_is_better=False,
            )
        )
    low = _percentile(draws, 0.025)
    high = _percentile(draws, 0.975)
    return {
        "estimate_percent": point,
        "ci95_percent": [low, high],
        "ci_excludes_zero": low > 0.0 or high < 0.0,
        "paired_requests": len(flat_pairs),
        "independent_process_starts": len(starts),
        "bootstrap_resamples": resamples,
    }


def _correctness_summary(
    baseline: list[dict[str, Any]], candidate: list[dict[str, Any]]
) -> dict[str, Any]:
    pairs_by_start = _paired_records(baseline, candidate)
    pairs = [pair for start in sorted(pairs_by_start) for pair in pairs_by_start[start]]
    exact = sum(pair[0]["output_ids"] == pair[1]["output_ids"] for pair in pairs)
    topk_matches = sum(
        pair[0]["first_token_topk_ids"] == pair[1]["first_token_topk_ids"] for pair in pairs
    )
    comparable_logit_diffs = []
    for baseline_record, candidate_record in pairs:
        if baseline_record["first_token_topk_ids"] == candidate_record["first_token_topk_ids"]:
            comparable_logit_diffs.append(
                max(
                    abs(float(left) - float(right))
                    for left, right in zip(
                        baseline_record["first_token_topk_logits"],
                        candidate_record["first_token_topk_logits"],
                        strict=True,
                    )
                )
            )
    return {
        "paired_requests": len(pairs),
        "exact_greedy_output_count": exact,
        "exact_greedy_output_rate": exact / len(pairs) if pairs else None,
        "first_token_top5_id_match_count": topk_matches,
        "first_token_top5_id_match_rate": topk_matches / len(pairs) if pairs else None,
        "max_abs_top5_logit_diff_when_ids_match": (
            max(comparable_logit_diffs) if comparable_logit_diffs else None
        ),
    }


def _summarize(
    *,
    processes: list[dict[str, Any]],
    config: dict[str, Any],
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    records_by_arm = _records_by_arm(processes)
    arm_summaries: dict[str, Any] = {}
    metric_names = sorted(LOWER_IS_BETTER | HIGHER_IS_BETTER)
    for arm, records in records_by_arm.items():
        metrics: dict[str, Any] = {}
        for metric in metric_names:
            values = [float(record[metric]) for record in records if metric in record]
            if values:
                metrics[metric] = {
                    "median": statistics.median(values),
                    "p05": _percentile(values, 0.05),
                    "p95": _percentile(values, 0.95),
                }
        duration_seconds = sum(float(record["e2e_ms"]) for record in records) / 1000.0
        passing_tokens = sum(
            int(record["output_tokens"]) for record in records if record["slo_pass"]
        )
        matching_processes = [
            process
            for process in processes
            if process.get("status") == "ok" and process.get("arm") == arm
        ]
        arm_summaries[arm] = {
            "measured_requests": len(records),
            "independent_process_starts": len(matching_processes),
            "metrics": metrics,
            "slo_pass_count": sum(bool(record["slo_pass"]) for record in records),
            "slo_pass_rate": (
                sum(bool(record["slo_pass"]) for record in records) / len(records)
                if records
                else None
            ),
            "slo_goodput_output_tokens_per_sec": (
                passing_tokens / duration_seconds if duration_seconds else 0.0
            ),
            "median_model_load_seconds": (
                statistics.median(float(process["model_load_seconds"]) for process in matching_processes)
                if matching_processes
                else None
            ),
            "median_peak_memory_allocated_bytes": (
                statistics.median(
                    float(process["peak_measured_memory_allocated_bytes"])
                    for process in matching_processes
                )
                if matching_processes
                else None
            ),
            "cold_first_warmup_e2e_ms": [
                float(process["warmup_records"][0]["e2e_ms"])
                for process in matching_processes
                if process["warmup_records"]
            ],
        }

    comparisons: dict[str, Any] = {}
    baseline = records_by_arm["upstream"]
    for arm in ARM_POLICIES:
        if arm == "upstream":
            continue
        candidate = records_by_arm[arm]
        pairs = _paired_records(baseline, candidate)
        metric_comparisons = {}
        for metric in metric_names:
            if not all(metric in pair_record for group in pairs.values() for pair in group for pair_record in pair):
                continue
            metric_comparisons[metric] = _paired_bootstrap_improvement(
                pairs,
                metric=metric,
                lower_is_better=metric in LOWER_IS_BETTER,
                resamples=resamples,
                seed=seed + sum(ord(character) for character in f"{arm}:{metric}"),
            )
        comparisons[arm] = {
            "relative_to": "upstream",
            "metrics": metric_comparisons,
            "slo_goodput_output_tokens_per_sec": _paired_bootstrap_goodput(
                pairs,
                resamples=resamples,
                seed=seed + sum(ord(character) for character in f"{arm}:goodput"),
            ),
            "correctness": _correctness_summary(baseline, candidate),
        }

    failures = [
        {
            "arm": process.get("arm"),
            "start_index": process.get("start_index"),
            "status": process.get("status"),
            "error": process.get("error"),
        }
        for process in processes
        if process.get("status") != "ok"
    ]
    return {
        "schema": "gpualpha-qwen7b-sdpa-summary-v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "config": config,
        "arm_policies": ARM_POLICIES,
        "arm_summaries": arm_summaries,
        "comparisons": comparisons,
        "failed_or_skipped_jobs": failures,
        "definitions": {
            "ttft": "Synchronized wall time for prefill, final-token logits, greedy selection, and the first output token.",
            "itl": "Synchronized wall time for each cached one-token decode after the first output token.",
            "e2e": "Synchronized wall time from prefill start through the final greedy output token.",
            "input_throughput": "Prompt tokens divided by TTFT; this is a per-request prefill rate, not server throughput.",
            "output_throughput": "Output tokens after the first divided by the sum of their ITLs.",
            "slo_goodput": "Output tokens from requests passing all three SLOs divided by total measured E2E time.",
            "uncertainty": "Paired hierarchical bootstrap over process starts, then matched requests within starts.",
        },
    }


def _summary_markdown(summary: dict[str, Any]) -> str:
    config = summary["config"]
    lines = [
        "# Qwen2.5-7B SDPA policy probe",
        "",
        f"Model: `{config['model']}@{config['model_revision']}`  ",
        f"GPU request: `{config['gpu_request']}`  ",
        f"Design: {config['starts']} independent process starts, "
        f"{config['samples']} measured requests per arm, randomized arm/start order.",
        "",
        "| Arm | Requests | TTFT median (ms) | ITL median (ms) | E2E median (ms) | Output tok/s | SLO pass | Exact vs upstream |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    baseline_records = summary["arm_summaries"].get("upstream", {}).get("measured_requests", 0)
    for arm in ARM_POLICIES:
        arm_summary = summary["arm_summaries"].get(arm, {})
        metrics = arm_summary.get("metrics", {})
        requests = int(arm_summary.get("measured_requests", 0))
        if arm == "upstream":
            exact = "100%" if baseline_records else "n/a"
        else:
            rate = summary["comparisons"].get(arm, {}).get("correctness", {}).get(
                "exact_greedy_output_rate"
            )
            exact = f"{100.0 * rate:.1f}%" if rate is not None else "n/a"
        def median(metric: str) -> str:
            value = metrics.get(metric, {}).get("median")
            return f"{value:.3f}" if value is not None else "n/a"

        slo_rate = arm_summary.get("slo_pass_rate")
        slo = f"{100.0 * slo_rate:.1f}%" if slo_rate is not None else "n/a"
        lines.append(
            f"| {arm} | {requests} | {median('ttft_ms')} | {median('median_itl_ms')} | "
            f"{median('e2e_ms')} | {median('output_throughput_tokens_per_sec')} | {slo} | {exact} |"
        )

    lines.extend(
        [
            "",
            "## Paired improvements versus upstream",
            "",
            "Positive means the candidate is better. Intervals are 95% paired hierarchical bootstrap intervals.",
            "",
            "| Arm | TTFT | ITL | E2E | SLO goodput |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for arm, comparison in summary["comparisons"].items():
        def interval(metric: str) -> str:
            result = comparison["metrics"].get(metric)
            if result is None:
                return "n/a"
            low, high = result["ci95_percent"]
            return f"{result['estimate_percent']:.2f}% [{low:.2f}, {high:.2f}]"

        goodput = comparison.get("slo_goodput_output_tokens_per_sec")
        if goodput is None:
            goodput_text = "n/a"
        else:
            low, high = goodput["ci95_percent"]
            goodput_text = f"{goodput['estimate_percent']:.2f}% [{low:.2f}, {high:.2f}]"
        lines.append(
            f"| {arm} | {interval('ttft_ms')} | {interval('median_itl_ms')} | "
            f"{interval('e2e_ms')} | {goodput_text} |"
        )

    failures = summary["failed_or_skipped_jobs"]
    lines.extend(["", "## Run integrity", ""])
    if failures:
        lines.append(f"Failed or skipped jobs: {len(failures)}. See `summary.json` for details.")
    else:
        lines.append("All randomized arm/start jobs completed.")
    lines.extend(
        [
            "",
            "TTFT includes prefill and first-token selection. ITL excludes the first token. "
            "This is direct Hugging Face inference, not a continuous-batching serving benchmark.",
        ]
    )
    return "\n".join(lines) + "\n"


def _run_remote_probe(
    *,
    gpu_label: str,
    git_commit: str,
    git_worktree_dirty: bool,
    source_sha256: str,
    starts: int,
    samples: int,
    warmups: int,
    prompt_tokens: int,
    output_tokens: int,
    ttft_slo_ms: float,
    itl_slo_ms: float,
    e2e_slo_ms: float,
    bootstrap_resamples: int,
    seed: int,
) -> bytes:
    import io
    import shutil
    import zipfile

    started = time.perf_counter()
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output_dir = Path(REMOTE_REPO_DIR) / "runs" / f"modal_qwen7b_sdpa_{gpu_label}_{timestamp}"
    children_dir = output_dir / "processes"
    children_dir.mkdir(parents=True, exist_ok=True)

    jobs = [
        {"arm": arm, "start_index": start_index}
        for start_index in range(starts)
        for arm in ARM_POLICIES
    ]
    random.Random(seed).shuffle(jobs)
    environment = dict(os.environ)
    environment["GPUALPHA_GIT_COMMIT"] = git_commit
    environment["GPUALPHA_SOURCE_SHA256"] = source_sha256
    processes: list[dict[str, Any]] = []

    for job_index, job in enumerate(jobs):
        elapsed = time.perf_counter() - started
        remaining = REMOTE_RUN_BUDGET_SECONDS - elapsed
        child_output = children_dir / f"{job_index:02d}_{job['arm']}_start{job['start_index']}.json"
        if remaining < 30.0:
            skipped = {
                "schema": "gpualpha-qwen7b-sdpa-process-v1",
                "status": "skipped_time_budget",
                **job,
                "error": f"remote run budget exhausted after {elapsed:.1f} seconds",
            }
            child_output.write_text(json.dumps(skipped, indent=2), encoding="utf-8")
            processes.append(skipped)
            continue
        command = [
            sys.executable,
            REMOTE_SCRIPT,
            "--child-output",
            str(child_output),
            "--arm",
            str(job["arm"]),
            "--start-index",
            str(job["start_index"]),
            "--samples",
            str(samples),
            "--warmups",
            str(warmups),
            "--prompt-tokens",
            str(prompt_tokens),
            "--output-tokens",
            str(output_tokens),
            "--ttft-slo-ms",
            str(ttft_slo_ms),
            "--itl-slo-ms",
            str(itl_slo_ms),
            "--e2e-slo-ms",
            str(e2e_slo_ms),
            "--seed",
            str(seed),
        ]
        print(
            f"[{job_index + 1}/{len(jobs)}] arm={job['arm']} start={job['start_index']}",
            flush=True,
        )
        try:
            completed = subprocess.run(
                command,
                cwd=REMOTE_REPO_DIR,
                env=environment,
                timeout=min(5 * MINUTES, max(1.0, remaining)),
                check=False,
            )
            if child_output.exists():
                process = json.loads(child_output.read_text(encoding="utf-8"))
            else:
                process = {
                    "schema": "gpualpha-qwen7b-sdpa-process-v1",
                    "status": "error",
                    **job,
                    "error": f"child exited {completed.returncode} without an artifact",
                }
                child_output.write_text(json.dumps(process, indent=2), encoding="utf-8")
        except subprocess.TimeoutExpired as exc:
            process = {
                "schema": "gpualpha-qwen7b-sdpa-process-v1",
                "status": "timeout",
                **job,
                "error": f"child timed out after {exc.timeout} seconds",
            }
            child_output.write_text(json.dumps(process, indent=2), encoding="utf-8")
        processes.append(process)

    config = {
        "model": MODEL_NAME,
        "model_revision": MODEL_REVISION,
        "gpu_request": gpu_label,
        "starts": starts,
        "samples": samples,
        "warmups": warmups,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "ttft_slo_ms": ttft_slo_ms,
        "itl_slo_ms": itl_slo_ms,
        "e2e_slo_ms": e2e_slo_ms,
        "bootstrap_resamples": bootstrap_resamples,
        "seed": seed,
        "randomized_job_order": jobs,
    }
    raw = {
        "schema": "gpualpha-qwen7b-sdpa-raw-v1",
        "config": config,
        "processes": processes,
    }
    summary = _summarize(
        processes=processes,
        config=config,
        resamples=bootstrap_resamples,
        seed=seed,
    )
    (output_dir / "raw.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(_summary_markdown(summary), encoding="utf-8")

    duration_seconds = time.perf_counter() - started
    gpu_rate_per_second = {
        "l4": 0.000222,
        "rtx_pro_6000": 0.000842,
    }[gpu_label]
    provenance = {
        "schema": "gpualpha-modal-qwen7b-provenance-v2",
        "git_commit": git_commit,
        "git_worktree_was_dirty_at_submission": git_worktree_dirty,
        "source_sha256": source_sha256,
        "gpu_request": gpu_label,
        "duration_seconds": duration_seconds,
        "estimated_gpu_cost_usd": duration_seconds * gpu_rate_per_second,
        "gpu_price_usd_per_second": gpu_rate_per_second,
        "gpu_price_snapshot_utc": "2026-07-09",
        "gpu_price_source": "https://modal.com/pricing",
        "modal_image_base": "nvidia/cuda:12.9.0-devel-ubuntu22.04",
        "python": "3.12",
        "dependencies": {
            "torch": "2.11.0",
            "transformers": "5.13.0",
            "accelerate": "1.12.0",
            "numpy": "2.4.2",
            "nvidia-ml-py": "13.590.48",
        },
        "model": MODEL_NAME,
        "model_revision": MODEL_REVISION,
        "nvidia_smi_query": subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,power.limit",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout,
    }
    (output_dir / "modal_provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in output_dir.rglob("*"):
            if path.is_file():
                archive.write(path, arcname=path.relative_to(Path(REMOTE_REPO_DIR)))
    shutil.rmtree(output_dir)
    return buffer.getvalue()


@app.function(
    image=image,
    gpu=GPU_REQUEST,
    timeout=20 * MINUTES,
    scaledown_window=60,
    volumes={"/root/.cache/huggingface": hf_cache_vol},
)
def run_gpu(
    gpu_label: str,
    git_commit: str,
    git_worktree_dirty: bool,
    source_sha256: str,
    starts: int,
    samples: int,
    warmups: int,
    prompt_tokens: int,
    output_tokens: int,
    ttft_slo_ms: float,
    itl_slo_ms: float,
    e2e_slo_ms: float,
    bootstrap_resamples: int,
    seed: int,
) -> bytes:
    if gpu_label not in {"l4", "rtx_pro_6000"}:
        raise ValueError("gpu_label must be l4 or rtx_pro_6000")
    return _run_remote_probe(
        gpu_label=gpu_label,
        git_commit=git_commit,
        git_worktree_dirty=git_worktree_dirty,
        source_sha256=source_sha256,
        starts=starts,
        samples=samples,
        warmups=warmups,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        ttft_slo_ms=ttft_slo_ms,
        itl_slo_ms=itl_slo_ms,
        e2e_slo_ms=e2e_slo_ms,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )


def _git_state() -> tuple[str, bool]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"], check=True, capture_output=True, text=True
    ).stdout
    return commit, bool(status.strip())


def _source_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@app.local_entrypoint()
def main(
    gpu: str = "l4",
    starts: int = 3,
    samples: int = 30,
    warmups: int = 2,
    prompt_tokens: int = 512,
    output_tokens: int = 16,
    ttft_slo_ms: float = 500.0,
    itl_slo_ms: float = 80.0,
    e2e_slo_ms: float = 2500.0,
    bootstrap_resamples: int = 2000,
    seed: int = 20260709,
) -> None:
    if gpu not in {"rtx-pro-6000", "l4"}:
        raise ValueError("gpu must be rtx-pro-6000 or l4")
    if starts < 3:
        raise ValueError("starts must be at least 3")
    if samples < 30:
        raise ValueError("samples must be at least 30")
    if warmups < 1:
        raise ValueError("warmups must be positive so cold policy overhead is recorded")
    if prompt_tokens < 1:
        raise ValueError("prompt_tokens must be positive")
    if output_tokens < 2:
        raise ValueError("output_tokens must be at least 2 to measure ITL")
    if bootstrap_resamples < 100:
        raise ValueError("bootstrap_resamples must be at least 100")

    expected_gpu = "l4" if GPU_REQUEST == "L4" else "rtx-pro-6000"
    if gpu != expected_gpu:
        raise ValueError(
            f"--gpu {gpu!r} does not match GPUALPHA_MODAL_GPU={GPU_REQUEST!r}"
        )

    git_commit, git_worktree_dirty = _git_state()
    zip_bytes = run_gpu.remote(
        gpu_label=GPU_LABEL,
        git_commit=git_commit,
        git_worktree_dirty=git_worktree_dirty,
        source_sha256=_source_sha256(),
        starts=starts,
        samples=samples,
        warmups=warmups,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        ttft_slo_ms=ttft_slo_ms,
        itl_slo_ms=itl_slo_ms,
        e2e_slo_ms=e2e_slo_ms,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )
    output_dir = Path("runs")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"modal_qwen7b_sdpa_{gpu.replace('-', '_')}_{int(time.time())}.zip"
    output_path.write_bytes(zip_bytes)
    print(f"Wrote {output_path}")


if __name__ == "__main__" and "--child-output" in sys.argv:
    raise SystemExit(_child_entrypoint())
