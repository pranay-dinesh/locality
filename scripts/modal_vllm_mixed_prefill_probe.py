from __future__ import annotations

import time
from pathlib import Path

import modal


APP_NAME = "locality-vllm-mixed-prefill-probe"
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
REMOTE_REPO_DIR = "/root/locality"
VLLM_PORT = 8000
MINUTES = 60

hf_cache_vol = modal.Volume.from_name("locality-huggingface-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("locality-vllm-cache", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(
        "vllm==0.21.0",
        "fastapi>=0.121.0,<0.130",
        "starlette>=0.49.1,<1.0",
        "prometheus-fastapi-instrumentator>=7.1.0,<8.0",
        "typer>=0.12",
        "rich>=13.7",
        "pydantic>=2.7",
        "pydantic-settings>=2.3",
        "pyyaml>=6.0",
        "matplotlib>=3.8",
    )
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "VLLM_LOG_STATS_INTERVAL": "1",
            "PYTHONPATH": f"{REMOTE_REPO_DIR}/src",
        }
    )
    .add_local_dir(
        ".",
        remote_path=REMOTE_REPO_DIR,
        ignore=[
            ".git",
            ".mypy_cache",
            ".pytest_cache",
            ".ruff_cache",
            ".tmp",
            ".venv",
            "__pycache__",
            "reports",
            "runs",
            "*.pyc",
        ],
    )
)

app = modal.App(APP_NAME)


@app.function(
    image=image,
    gpu="L4",
    timeout=45 * MINUTES,
    scaledown_window=5 * MINUTES,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
    },
)
def run_cloud_mixed_prefill_probe(
    model: str = MODEL_NAME,
    scheduler_mode: str = "chunked-small",
    dispatch_policy: str = "long-first",
    long_requests: int = 4,
    short_requests: int = 8,
    short_delay_sec: float = 0.05,
    long_max_tokens: int = 64,
    short_max_tokens: int = 32,
    max_model_len: int = 8192,
    gpu_memory_utilization: float = 0.80,
    static_context_repetitions: int = 64,
    max_num_batched_tokens: int = 512,
    max_num_seqs: int = 16,
    warmup_calls: int = 1,
    prefix_caching: bool = False,
    startup_timeout_sec: int = 900,
) -> bytes:
    import io
    import json
    import shutil
    import subprocess
    import zipfile
    from datetime import UTC, datetime

    supported_modes = {"default", "chunked-off", "chunked-small"}
    if scheduler_mode not in supported_modes:
        raise ValueError(
            "scheduler_mode must be one of: " + ", ".join(sorted(supported_modes))
        )
    supported_dispatch_policies = {"long-first", "short-priority"}
    if dispatch_policy not in supported_dispatch_policies:
        raise ValueError(
            "dispatch_policy must be one of: "
            + ", ".join(sorted(supported_dispatch_policies))
        )
    repo_dir = Path(REMOTE_REPO_DIR)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    mode_label = scheduler_mode.replace("-", "_")
    policy_label = dispatch_policy.replace("-", "_")
    packet_dir = (
        repo_dir / "runs" / f"modal_vllm_mixed_prefill_{timestamp}_{mode_label}_{policy_label}"
    )
    report_dir = repo_dir / "reports" / f"{packet_dir.name}_import"
    vllm_log = repo_dir / "runs" / f"{packet_dir.name}_vllm.log"
    packet_dir.parent.mkdir(parents=True, exist_ok=True)
    report_dir.parent.mkdir(parents=True, exist_ok=True)

    help_text = _vllm_serve_help()
    vllm_cmd = [
        "vllm",
        "serve",
        model,
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        "--served-model-name",
        model,
        "--generation-config",
        "vllm",
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
    ]
    _append_optional_bool_flag(
        vllm_cmd,
        help_text=help_text,
        enabled=prefix_caching,
        enable_flag="--enable-prefix-caching",
        disable_flag="--no-enable-prefix-caching",
    )
    if scheduler_mode == "chunked-off":
        _append_required_flag(
            vllm_cmd,
            help_text=help_text,
            flag="--no-enable-chunked-prefill",
        )
    elif scheduler_mode == "chunked-small":
        _append_required_flag(
            vllm_cmd,
            help_text=help_text,
            flag="--enable-chunked-prefill",
        )
        _append_required_flag(
            vllm_cmd,
            help_text=help_text,
            flag="--max-num-batched-tokens",
            value=str(max_num_batched_tokens),
        )
    if max_num_seqs > 0:
        _append_required_flag(
            vllm_cmd,
            help_text=help_text,
            flag="--max-num-seqs",
            value=str(max_num_seqs),
        )

    print("Starting vLLM:", " ".join(vllm_cmd))
    with vllm_log.open("w", encoding="utf-8") as log_handle:
        vllm_process = subprocess.Popen(
            vllm_cmd,
            cwd=repo_dir,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            _wait_for_health(
                url=f"http://127.0.0.1:{VLLM_PORT}/health",
                process=vllm_process,
                log_path=vllm_log,
                timeout_sec=startup_timeout_sec,
            )
            probe_cmd = [
                "python",
                "scripts/run_mixed_prefill_probe.py",
                "--engine",
                "vllm",
                "--base-url",
                f"http://127.0.0.1:{VLLM_PORT}/v1",
                "--model",
                model,
                "--scheduler-variant",
                scheduler_mode,
                "--dispatch-policy",
                dispatch_policy,
                "--long-requests",
                str(long_requests),
                "--short-requests",
                str(short_requests),
                "--short-delay-sec",
                str(short_delay_sec),
                "--long-max-tokens",
                str(long_max_tokens),
                "--short-max-tokens",
                str(short_max_tokens),
                "--warmup-calls",
                str(warmup_calls),
                "--static-context-repetitions",
                str(static_context_repetitions),
                "--capture-nvidia-smi",
                "--out-dir",
                str(packet_dir),
            ]
            print("Running mixed-prefill probe:", " ".join(probe_cmd))
            subprocess.run(probe_cmd, cwd=repo_dir, check=True)
            (packet_dir / "probe_variant.json").write_text(
                json.dumps(
                    {
                        "scheduler_mode": scheduler_mode,
                        "dispatch_policy": dispatch_policy,
                        "model": model,
                        "long_requests": long_requests,
                        "short_requests": short_requests,
                        "short_delay_sec": short_delay_sec,
                        "long_max_tokens": long_max_tokens,
                        "short_max_tokens": short_max_tokens,
                        "max_model_len": max_model_len,
                        "gpu_memory_utilization": gpu_memory_utilization,
                        "static_context_repetitions": static_context_repetitions,
                        "max_num_batched_tokens": (
                            max_num_batched_tokens
                            if scheduler_mode == "chunked-small"
                            else None
                        ),
                        "max_num_seqs": max_num_seqs,
                        "warmup_calls": warmup_calls,
                        "prefix_caching": prefix_caching,
                        "vllm_command": vllm_cmd,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            import_cmd = [
                "python",
                "-m",
                "locality.cli",
                "advisor",
                "import-check",
                "--source",
                str(packet_dir),
                "--strict-readiness",
                "--out",
                str(report_dir),
            ]
            print("Validating packet:", " ".join(import_cmd))
            subprocess.run(import_cmd, cwd=repo_dir, check=True)
        finally:
            vllm_process.terminate()
            try:
                vllm_process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                vllm_process.kill()
                vllm_process.wait(timeout=20)

    shutil.copy2(vllm_log, packet_dir / "vllm_server.log")
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for root in (packet_dir, report_dir):
            for path in root.rglob("*"):
                if path.is_file():
                    archive.write(path, arcname=path.relative_to(repo_dir))
    return zip_buffer.getvalue()


def _vllm_serve_help() -> str:
    import subprocess

    completed = subprocess.run(
        ["vllm", "serve", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout + "\n" + completed.stderr


def _append_optional_bool_flag(
    command: list[str],
    *,
    help_text: str,
    enabled: bool,
    enable_flag: str,
    disable_flag: str,
) -> None:
    flag = enable_flag if enabled else disable_flag
    if flag not in help_text:
        print(f"Warning: vLLM help did not list {flag}; attempting it anyway.")
    command.append(flag)


def _append_required_flag(
    command: list[str],
    *,
    help_text: str,
    flag: str,
    value: str | None = None,
) -> None:
    if flag not in help_text:
        print(f"Warning: vLLM help did not list {flag}; attempting it anyway.")
    command.append(flag)
    if value is not None:
        command.append(value)


def _wait_for_health(
    *,
    url: str,
    process: object,
    log_path: Path,
    timeout_sec: int,
) -> None:
    import subprocess
    import urllib.error
    import urllib.request

    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if isinstance(process, subprocess.Popen) and process.poll() is not None:
            raise RuntimeError(f"vLLM exited before health check passed:\n{_log_tail(log_path)}")
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                if response.status == 200:
                    print("vLLM health check passed.")
                    return
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(5)
    raise TimeoutError(f"Timed out waiting for vLLM health check.\n{_log_tail(log_path)}")


def _log_tail(path: Path, *, line_count: int = 120) -> str:
    if not path.exists():
        return "<log file not found>"
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-line_count:])


@app.local_entrypoint()
def main(
    model: str = MODEL_NAME,
    scheduler_mode: str = "chunked-small",
    dispatch_policy: str = "long-first",
    long_requests: int = 4,
    short_requests: int = 8,
    short_delay_sec: float = 0.05,
    long_max_tokens: int = 64,
    short_max_tokens: int = 32,
    max_model_len: int = 8192,
    gpu_memory_utilization: float = 0.80,
    static_context_repetitions: int = 64,
    max_num_batched_tokens: int = 512,
    max_num_seqs: int = 16,
    warmup_calls: int = 1,
    prefix_caching: bool = False,
) -> None:
    zip_bytes = run_cloud_mixed_prefill_probe.remote(
        model=model,
        scheduler_mode=scheduler_mode,
        dispatch_policy=dispatch_policy,
        long_requests=long_requests,
        short_requests=short_requests,
        short_delay_sec=short_delay_sec,
        long_max_tokens=long_max_tokens,
        short_max_tokens=short_max_tokens,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        static_context_repetitions=static_context_repetitions,
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=max_num_seqs,
        warmup_calls=warmup_calls,
        prefix_caching=prefix_caching,
    )
    output_dir = Path("runs")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = (
        output_dir
        / (
            f"modal_vllm_mixed_prefill_{scheduler_mode}_"
            f"{dispatch_policy}_{int(time.time())}.zip"
        )
    )
    output_path.write_bytes(zip_bytes)
    print(f"Wrote {output_path}")
