from __future__ import annotations

import time
from pathlib import Path

import modal


APP_NAME = "locality-vllm-session-affinity-probe"
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
REMOTE_REPO_DIR = "/root/locality"
VLLM_PORTS = (8000, 8001)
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
def run_cloud_session_affinity_probe(
    model: str = MODEL_NAME,
    policy: str = "affinity",
    sessions: int = 8,
    turns: int = 3,
    max_tokens: int = 128,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.40,
    static_context_repetitions: int = 48,
    tool_wait_sec: float = 0.25,
    startup_timeout_sec: int = 900,
) -> bytes:
    import io
    import json
    import shutil
    import subprocess
    import zipfile
    from datetime import UTC, datetime

    if policy not in {"affinity", "round-robin"}:
        raise ValueError("policy must be one of: affinity, round-robin")
    repo_dir = Path(REMOTE_REPO_DIR)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    policy_label = policy.replace("-", "_")
    packet_dir = (
        repo_dir / "runs" / f"modal_vllm_session_affinity_{timestamp}_{policy_label}"
    )
    report_dir = repo_dir / "reports" / f"{packet_dir.name}_import"
    packet_dir.parent.mkdir(parents=True, exist_ok=True)
    report_dir.parent.mkdir(parents=True, exist_ok=True)

    processes: list[subprocess.Popen[str]] = []
    log_paths: list[Path] = []
    try:
        for index, port in enumerate(VLLM_PORTS):
            log_path = repo_dir / "runs" / f"{packet_dir.name}_worker_{index:02d}.log"
            log_paths.append(log_path)
            vllm_cmd = [
                "vllm",
                "serve",
                model,
                "--host",
                "0.0.0.0",
                "--port",
                str(port),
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
            print(f"Starting vLLM worker {index}:", " ".join(vllm_cmd))
            log_handle = log_path.open("w", encoding="utf-8")
            process = subprocess.Popen(
                vllm_cmd,
                cwd=repo_dir,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
            # Keep the handle alive via the child process, then let Python close
            # our duplicate descriptor in the parent.
            log_handle.close()
            processes.append(process)
            _wait_for_health(
                url=f"http://127.0.0.1:{port}/health",
                process=process,
                log_path=log_path,
                timeout_sec=startup_timeout_sec,
                label=f"worker {index}",
            )

        base_urls = ",".join(f"http://127.0.0.1:{port}/v1" for port in VLLM_PORTS)
        probe_cmd = [
            "python",
            "scripts/run_session_affinity_probe.py",
            "--engine",
            "vllm",
            "--base-urls",
            base_urls,
            "--model",
            model,
            "--policy",
            policy,
            "--sessions",
            str(sessions),
            "--turns",
            str(turns),
            "--max-tokens",
            str(max_tokens),
            "--static-context-repetitions",
            str(static_context_repetitions),
            "--tool-wait-sec",
            str(tool_wait_sec),
            "--capture-nvidia-smi",
            "--out-dir",
            str(packet_dir),
        ]
        print("Running session-affinity probe:", " ".join(probe_cmd))
        subprocess.run(probe_cmd, cwd=repo_dir, check=True)

        (packet_dir / "probe_variant.json").write_text(
            json.dumps(
                {
                    "variant": policy,
                    "model": model,
                    "sessions": sessions,
                    "turns": turns,
                    "max_tokens": max_tokens,
                    "max_model_len": max_model_len,
                    "gpu_memory_utilization_per_worker": gpu_memory_utilization,
                    "static_context_repetitions": static_context_repetitions,
                    "ports": list(VLLM_PORTS),
                    "prefix_caching": True,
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
        for process in processes:
            process.terminate()
        for process in processes:
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=20)

    for index, log_path in enumerate(log_paths):
        if log_path.exists():
            shutil.copy2(log_path, packet_dir / f"vllm_worker_{index:02d}.log")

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
    label: str,
) -> None:
    import subprocess
    import urllib.error
    import urllib.request

    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if isinstance(process, subprocess.Popen) and process.poll() is not None:
            raise RuntimeError(
                f"vLLM {label} exited before health check passed:\n{_log_tail(log_path)}"
            )
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                if response.status == 200:
                    print(f"vLLM {label} health check passed.")
                    return
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(5)
    raise TimeoutError(f"Timed out waiting for vLLM {label}.\n{_log_tail(log_path)}")


def _log_tail(path: Path, *, line_count: int = 120) -> str:
    if not path.exists():
        return "<log file not found>"
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-line_count:])


@app.local_entrypoint()
def main(
    model: str = MODEL_NAME,
    policy: str = "affinity",
    sessions: int = 8,
    turns: int = 3,
    max_tokens: int = 128,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.40,
    static_context_repetitions: int = 48,
    tool_wait_sec: float = 0.25,
) -> None:
    zip_bytes = run_cloud_session_affinity_probe.remote(
        model=model,
        policy=policy,
        sessions=sessions,
        turns=turns,
        max_tokens=max_tokens,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        static_context_repetitions=static_context_repetitions,
        tool_wait_sec=tool_wait_sec,
    )
    output_dir = Path("runs")
    output_dir.mkdir(parents=True, exist_ok=True)
    policy_label = policy.replace("-", "_")
    output_path = output_dir / f"modal_vllm_session_affinity_{policy_label}_{int(time.time())}.zip"
    output_path.write_bytes(zip_bytes)
    print(f"Wrote {output_path}")
