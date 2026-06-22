from __future__ import annotations

import time
from pathlib import Path

import modal


APP_NAME = "locality-vllm-packet-probe"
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
        # Keep vLLM's FastAPI app off the breaking Starlette 1.x route
        # internals while still satisfying vLLM's >=0.49.1 requirement.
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
def run_cloud_vllm_probe(
    model: str = MODEL_NAME,
    calls: int = 24,
    max_tokens: int = 256,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.80,
    prefix_caching: bool = True,
    static_context_repetitions: int = 0,
    static_context_position: str = "stable-prefix",
    tool_wait_sec: float = 2.0,
    wait_every: int = 4,
    startup_timeout_sec: int = 900,
) -> bytes:
    import io
    import json
    import shutil
    import subprocess
    import zipfile
    from datetime import UTC, datetime

    repo_dir = Path(REMOTE_REPO_DIR)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    variant_label = "prefix_on" if prefix_caching else "prefix_off"
    context_label = (
        f"ctx{static_context_repetitions}" if static_context_repetitions > 0 else "ctx0"
    )
    layout_label = (
        "stable"
        if static_context_position == "stable-prefix"
        else static_context_position.replace("-", "_")
    )
    packet_dir = (
        repo_dir
        / "runs"
        / f"modal_vllm_packet_probe_{timestamp}_{variant_label}_{context_label}_{layout_label}"
    )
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
    ]
    if prefix_caching:
        vllm_cmd.append("--enable-prefix-caching")
    else:
        vllm_cmd.append("--no-enable-prefix-caching")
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
                "scripts/run_agent_packet_probe.py",
                "--engine",
                "vllm",
                "--base-url",
                f"http://127.0.0.1:{VLLM_PORT}/v1",
                "--model",
                model,
                "--scenario",
                "coding-agent",
                "--calls",
                str(calls),
                "--max-tokens",
                str(max_tokens),
                "--tool-wait-sec",
                str(tool_wait_sec),
                "--wait-every",
                str(wait_every),
                "--repeat-prefix-heavy",
                "--static-context-repetitions",
                str(static_context_repetitions),
                "--static-context-position",
                static_context_position,
                "--capture-nvidia-smi",
                "--out-dir",
                str(packet_dir),
            ]
            print("Running Locality probe:", " ".join(probe_cmd))
            subprocess.run(probe_cmd, cwd=repo_dir, check=True)
            (packet_dir / "probe_variant.json").write_text(
                json.dumps(
                    {
                        "variant": variant_label,
                        "model": model,
                        "prefix_caching": prefix_caching,
                        "calls": calls,
                        "max_tokens": max_tokens,
                        "max_model_len": max_model_len,
                        "gpu_memory_utilization": gpu_memory_utilization,
                        "static_context_repetitions": static_context_repetitions,
                        "static_context_position": static_context_position,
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
            log_tail = _log_tail(log_path)
            raise RuntimeError(f"vLLM exited before health check passed:\n{log_tail}")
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


def _prefix_caching_enabled(value: str) -> bool:
    normalized = value.strip().lower().replace("-", "_")
    if normalized in {"on", "true", "yes", "1", "enabled", "enable"}:
        return True
    if normalized in {"off", "false", "no", "0", "disabled", "disable"}:
        return False
    raise ValueError("prefix_caching must be one of: on, off")


@app.local_entrypoint()
def main(
    model: str = MODEL_NAME,
    calls: int = 24,
    max_tokens: int = 256,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.80,
    prefix_caching: str = "on",
    static_context_repetitions: int = 0,
    static_context_position: str = "stable-prefix",
    tool_wait_sec: float = 2.0,
    wait_every: int = 4,
) -> None:
    prefix_caching_enabled = _prefix_caching_enabled(prefix_caching)
    if static_context_repetitions < 0:
        raise ValueError("static_context_repetitions must be 0 or greater")
    zip_bytes = run_cloud_vllm_probe.remote(
        model=model,
        calls=calls,
        max_tokens=max_tokens,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        prefix_caching=prefix_caching_enabled,
        static_context_repetitions=static_context_repetitions,
        static_context_position=static_context_position,
        tool_wait_sec=tool_wait_sec,
        wait_every=wait_every,
    )
    output_dir = Path("runs")
    output_dir.mkdir(parents=True, exist_ok=True)
    variant_label = "prefix_on" if prefix_caching_enabled else "prefix_off"
    context_label = (
        f"ctx{static_context_repetitions}" if static_context_repetitions > 0 else "ctx0"
    )
    layout_label = (
        "stable"
        if static_context_position == "stable-prefix"
        else static_context_position.replace("-", "_")
    )
    output_path = (
        output_dir
        / f"modal_vllm_packet_{variant_label}_{context_label}_{layout_label}_{int(time.time())}.zip"
    )
    output_path.write_bytes(zip_bytes)
    print(f"Wrote {output_path}")
