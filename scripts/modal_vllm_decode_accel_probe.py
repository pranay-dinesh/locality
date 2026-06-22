from __future__ import annotations

import time
from pathlib import Path

import modal


APP_NAME = "locality-vllm-decode-accel-probe"
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DRAFT_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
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
def run_cloud_decode_accel_probe(
    model: str = MODEL_NAME,
    variant: str = "baseline",
    draft_model: str = DRAFT_MODEL_NAME,
    num_speculative_tokens: int = 4,
    calls: int = 8,
    max_tokens: int = 192,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.80,
    tool_wait_sec: float = 0.25,
    startup_timeout_sec: int = 900,
) -> bytes:
    import io
    import json
    import shutil
    import subprocess
    import zipfile
    from datetime import UTC, datetime

    if variant not in {"baseline", "speculative"}:
        raise ValueError("variant must be one of: baseline, speculative")
    if num_speculative_tokens <= 0:
        raise ValueError("num_speculative_tokens must be positive")
    repo_dir = Path(REMOTE_REPO_DIR)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    packet_dir = repo_dir / "runs" / f"modal_vllm_decode_accel_{timestamp}_{variant}"
    report_dir = repo_dir / "reports" / f"{packet_dir.name}_import"
    vllm_log = repo_dir / "runs" / f"{packet_dir.name}_vllm.log"
    packet_dir.parent.mkdir(parents=True, exist_ok=True)
    report_dir.parent.mkdir(parents=True, exist_ok=True)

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
        "--enable-prefix-caching",
    ]
    speculative_config: dict[str, object] | None = None
    if variant == "speculative":
        speculative_config = {
            "method": "draft_model",
            "model": draft_model,
            "num_speculative_tokens": num_speculative_tokens,
        }
        vllm_cmd.extend(["--speculative-config", json.dumps(speculative_config)])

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
                "scripts/run_decode_accel_probe.py",
                "--engine",
                "vllm",
                "--base-url",
                f"http://127.0.0.1:{VLLM_PORT}/v1",
                "--model",
                model,
                "--variant",
                variant,
                "--calls",
                str(calls),
                "--max-tokens",
                str(max_tokens),
                "--tool-wait-sec",
                str(tool_wait_sec),
                "--capture-nvidia-smi",
                "--out-dir",
                str(packet_dir),
            ]
            print("Running decode acceleration probe:", " ".join(probe_cmd))
            subprocess.run(probe_cmd, cwd=repo_dir, check=True)
            (packet_dir / "probe_variant.json").write_text(
                json.dumps(
                    {
                        "variant": variant,
                        "model": model,
                        "draft_model": draft_model if variant == "speculative" else None,
                        "num_speculative_tokens": (
                            num_speculative_tokens if variant == "speculative" else None
                        ),
                        "speculative_config": speculative_config,
                        "calls": calls,
                        "max_tokens": max_tokens,
                        "max_model_len": max_model_len,
                        "gpu_memory_utilization": gpu_memory_utilization,
                        "tool_wait_sec": tool_wait_sec,
                        "prefix_caching": True,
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
    variant: str = "baseline",
    draft_model: str = DRAFT_MODEL_NAME,
    num_speculative_tokens: int = 4,
    calls: int = 8,
    max_tokens: int = 192,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.80,
    tool_wait_sec: float = 0.25,
) -> None:
    zip_bytes = run_cloud_decode_accel_probe.remote(
        model=model,
        variant=variant,
        draft_model=draft_model,
        num_speculative_tokens=num_speculative_tokens,
        calls=calls,
        max_tokens=max_tokens,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        tool_wait_sec=tool_wait_sec,
    )
    output_dir = Path("runs")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"modal_vllm_decode_accel_{variant}_{int(time.time())}.zip"
    output_path.write_bytes(zip_bytes)
    print(f"Wrote {output_path}")
