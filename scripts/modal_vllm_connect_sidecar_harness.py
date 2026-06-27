from __future__ import annotations

import time
from pathlib import Path

import modal


APP_NAME = "locality-vllm-connect-sidecar-harness"
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
REMOTE_REPO_DIR = "/root/locality"
VLLM_PORT = 8000
CONNECT_PORT = 8088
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
            "data/agent_trace_examples/agent_locality_skewed_proof",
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
def run_cloud_connect_sidecar_harness(
    model: str = MODEL_NAME,
    calls: int = 12,
    max_tokens: int = 96,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.70,
    static_context_repetitions: int = 48,
    tool_wait_sec: float = 0.25,
    wait_every: int = 4,
    min_requests: int = 4,
    lease_ms: int = 250,
    min_prefix_tokens: int = 1600,
    analysis_interval_sec: float = 2.0,
    analysis_wait_sec: float = 5.0,
    poll_samples: int = 2,
    sidecar_iterations: int = 2,
    startup_timeout_sec: int = 900,
) -> bytes:
    import io
    import subprocess
    import zipfile
    from datetime import UTC, datetime

    from locality.live_connect_modal_harness import (
        build_modal_connector_sidecar_harness_manifest,
        write_modal_connector_sidecar_harness_manifest,
    )
    from locality.live_connect_harness_plan import (
        build_connector_sidecar_harness_plan,
        write_connector_sidecar_harness_plan,
    )

    repo_dir = Path(REMOTE_REPO_DIR)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_label = f"modal_vllm_connect_sidecar_{timestamp}"
    run_root = repo_dir / "runs" / run_label
    connect_dir = run_root / "connect"
    probe_dir = run_root / "packet_probe"
    connect_check_dir = repo_dir / "reports" / f"{run_label}_connect_check"
    poll_dir = repo_dir / "reports" / f"{run_label}_poll"
    sidecar_dir = repo_dir / "reports" / f"{run_label}_sidecar"
    sidecar_plan_dir = repo_dir / "reports" / f"{run_label}_sidecar_plan"
    sidecar_run_check_dir = repo_dir / "reports" / f"{run_label}_sidecar_run_check"
    sidecar_run_archive_path = repo_dir / "reports" / f"{run_label}_sidecar_run.zip"
    sidecar_run_archive_check_dir = (
        repo_dir / "reports" / f"{run_label}_sidecar_run_archive_check"
    )
    vllm_log = run_root / "vllm_server.log"
    connect_log = run_root / "locality_connect.log"
    run_root.mkdir(parents=True, exist_ok=True)
    connect_check_dir.parent.mkdir(parents=True, exist_ok=True)

    vllm_process: subprocess.Popen[str] | None = None
    connect_process: subprocess.Popen[str] | None = None
    command_steps: list[dict[str, str]] = []
    try:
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
        command_steps.append({"name": "start_vllm", "command": _command_text(vllm_cmd)})
        print("Starting vLLM:", " ".join(vllm_cmd))
        with vllm_log.open("w", encoding="utf-8") as log_handle:
            vllm_process = subprocess.Popen(
                vllm_cmd,
                cwd=repo_dir,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
        _wait_for_health(
            url=f"http://127.0.0.1:{VLLM_PORT}/health",
            process=vllm_process,
            log_path=vllm_log,
            timeout_sec=startup_timeout_sec,
            label="vLLM",
        )

        connect_cmd = [
            "python",
            "-m",
            "locality.cli",
            "connect",
            "--target",
            f"http://127.0.0.1:{VLLM_PORT}/v1",
            "--host",
            "127.0.0.1",
            "--port",
            str(CONNECT_PORT),
            "--out",
            _remote_label(connect_dir),
            "--provider-label",
            "modal",
            "--accelerator-label",
            "l4",
            "--deployment-label",
            "modal-vllm-connect-sidecar",
            "--analysis-interval-sec",
            str(analysis_interval_sec),
            "--analysis-window-sec",
            "0",
            "--min-requests",
            str(min_requests),
            "--lease-ms",
            str(lease_ms),
            "--min-prefix-tokens",
            str(min_prefix_tokens),
        ]
        command_steps.append({"name": "start_locality_connect", "command": _command_text(connect_cmd)})
        print("Starting Locality Connect:", " ".join(connect_cmd))
        with connect_log.open("w", encoding="utf-8") as log_handle:
            connect_process = subprocess.Popen(
                connect_cmd,
                cwd=repo_dir,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
        _wait_for_health(
            url=f"http://127.0.0.1:{CONNECT_PORT}/locality/status",
            process=connect_process,
            log_path=connect_log,
            timeout_sec=startup_timeout_sec,
            label="Locality Connect",
        )

        probe_cmd = [
            "python",
            "scripts/run_agent_packet_probe.py",
            "--engine",
            "vllm",
            "--base-url",
            f"http://127.0.0.1:{CONNECT_PORT}/v1",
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
            "--capture-nvidia-smi",
            "--out-dir",
            _remote_label(probe_dir),
        ]
        command_steps.append({"name": "run_sanitized_probe", "command": _command_text(probe_cmd)})
        print("Running sanitized probe through Locality Connect:", " ".join(probe_cmd))
        subprocess.run(probe_cmd, cwd=repo_dir, check=True)
        if analysis_wait_sec > 0:
            time.sleep(analysis_wait_sec)

        check_cmd = [
            "python",
            "-m",
            "locality.cli",
            "connect-check",
            "--run",
            _remote_label(connect_dir),
            "--out",
            _remote_label(connect_check_dir),
        ]
        command_steps.append({"name": "connect_check", "command": _command_text(check_cmd)})
        print("Checking Locality Connect artifacts:", " ".join(check_cmd))
        subprocess.run(check_cmd, cwd=repo_dir, check=True)

        poll_cmd = [
            "python",
            "-m",
            "locality.cli",
            "connect-poll",
            "--connector",
            f"http://127.0.0.1:{CONNECT_PORT}",
            "--out",
            _remote_label(poll_dir),
            "--watch",
            "--interval-sec",
            "1",
            "--max-samples",
            str(poll_samples),
        ]
        command_steps.append({"name": "connect_poll", "command": _command_text(poll_cmd)})
        print("Polling connector:", " ".join(poll_cmd))
        subprocess.run(poll_cmd, cwd=repo_dir, check=True)

        poll_check_cmd = [
            "python",
            "-m",
            "locality.cli",
            "connect-poll-check",
            "--poll-dir",
            _remote_label(poll_dir),
            "--strict",
        ]
        command_steps.append({"name": "connect_poll_check", "command": _command_text(poll_check_cmd)})
        print("Checking connector poll artifacts:", " ".join(poll_check_cmd))
        subprocess.run(poll_check_cmd, cwd=repo_dir, check=True)

        sidecar_cmd = [
            "python",
            "-m",
            "locality.cli",
            "connect-sidecar",
            "--poll-dir",
            _remote_label(poll_dir),
            "--out",
            _remote_label(sidecar_dir),
            "--dry-run",
            "--watch",
            "--interval-sec",
            "1",
            "--max-samples",
            str(sidecar_iterations),
        ]
        command_steps.append({"name": "connect_sidecar", "command": _command_text(sidecar_cmd)})
        print("Running connector sidecar:", " ".join(sidecar_cmd))
        subprocess.run(sidecar_cmd, cwd=repo_dir, check=True)

        sidecar_check_cmd = [
            "python",
            "-m",
            "locality.cli",
            "connect-sidecar-check",
            "--sidecar-dir",
            _remote_label(sidecar_dir),
            "--strict",
        ]
        command_steps.append(
            {"name": "connect_sidecar_check", "command": _command_text(sidecar_check_cmd)}
        )
        print("Checking connector sidecar artifacts:", " ".join(sidecar_check_cmd))
        subprocess.run(sidecar_check_cmd, cwd=repo_dir, check=True)

        sidecar_plan = build_connector_sidecar_harness_plan(
            target_url=f"http://127.0.0.1:{VLLM_PORT}/v1",
            model=model,
            provider_label="modal",
            accelerator_label="l4",
            deployment_label="modal-vllm-connect-sidecar",
            plan_dir=Path("reports") / f"{run_label}_sidecar_plan",
            out_root=Path("runs") / run_label,
            calls=calls,
            max_tokens=max_tokens,
            static_context_repetitions=static_context_repetitions,
            min_requests=min_requests,
            lease_ms=lease_ms,
            min_prefix_tokens=min_prefix_tokens,
            poll_samples=poll_samples,
            sidecar_iterations=sidecar_iterations,
            connect_port=CONNECT_PORT,
        )
        sidecar_plan["artifacts"].update(
            {
                "connect_dir": _remote_label(connect_dir),
                "packet_probe_dir": _remote_label(probe_dir),
                "connect_check_dir": _remote_label(connect_check_dir),
                "poll_dir": _remote_label(poll_dir),
                "sidecar_dir": _remote_label(sidecar_dir),
                "run_archive": _remote_label(sidecar_run_archive_path),
            }
        )
        write_connector_sidecar_harness_plan(
            out_dir=sidecar_plan_dir,
            plan=sidecar_plan,
        )

        sidecar_plan_check_cmd = [
            "python",
            "-m",
            "locality.cli",
            "connect-sidecar-plan-check",
            "--plan",
            _remote_label(sidecar_plan_dir),
            "--strict",
        ]
        command_steps.append(
            {"name": "connect_sidecar_plan_check", "command": _command_text(sidecar_plan_check_cmd)}
        )
        print("Checking connector sidecar harness plan:", " ".join(sidecar_plan_check_cmd))
        subprocess.run(sidecar_plan_check_cmd, cwd=repo_dir, check=True)

        sidecar_run_check_cmd = [
            "python",
            "-m",
            "locality.cli",
            "connect-sidecar-run-check",
            "--plan",
            _remote_label(sidecar_plan_dir),
            "--workspace",
            ".",
            "--out",
            _remote_label(sidecar_run_check_dir),
            "--strict",
        ]
        command_steps.append(
            {"name": "connect_sidecar_run_check", "command": _command_text(sidecar_run_check_cmd)}
        )
        print("Checking full sidecar harness run:", " ".join(sidecar_run_check_cmd))
        subprocess.run(sidecar_run_check_cmd, cwd=repo_dir, check=True)

        sidecar_run_archive_cmd = [
            "python",
            "-m",
            "locality.cli",
            "connect-sidecar-run-archive",
            "--plan",
            _remote_label(sidecar_plan_dir),
            "--workspace",
            ".",
            "--out",
            _remote_label(sidecar_run_archive_path),
            "--strict",
        ]
        command_steps.append(
            {"name": "connect_sidecar_run_archive", "command": _command_text(sidecar_run_archive_cmd)}
        )
        print("Packaging sidecar harness run:", " ".join(sidecar_run_archive_cmd))
        subprocess.run(sidecar_run_archive_cmd, cwd=repo_dir, check=True)

        sidecar_run_archive_check_cmd = [
            "python",
            "-m",
            "locality.cli",
            "connect-sidecar-run-archive-check",
            "--archive",
            _remote_label(sidecar_run_archive_path),
            "--out",
            _remote_label(sidecar_run_archive_check_dir),
            "--strict",
        ]
        command_steps.append(
            {
                "name": "connect_sidecar_run_archive_check",
                "command": _command_text(sidecar_run_archive_check_cmd),
            }
        )
        print("Checking sidecar harness run archive:", " ".join(sidecar_run_archive_check_cmd))
        subprocess.run(sidecar_run_archive_check_cmd, cwd=repo_dir, check=True)

        manifest = build_modal_connector_sidecar_harness_manifest(
            run_label=run_label,
            model=model,
            calls=calls,
            max_tokens=max_tokens,
            static_context_repetitions=static_context_repetitions,
            poll_samples=poll_samples,
            sidecar_iterations=sidecar_iterations,
            command_steps=command_steps,
            artifacts={
                "run_root": _remote_label(run_root),
                "connect_dir": _remote_label(connect_dir),
                "packet_probe_dir": _remote_label(probe_dir),
                "connect_check_dir": _remote_label(connect_check_dir),
                "poll_dir": _remote_label(poll_dir),
                "sidecar_dir": _remote_label(sidecar_dir),
                "sidecar_plan_dir": _remote_label(sidecar_plan_dir),
                "sidecar_run_check_dir": _remote_label(sidecar_run_check_dir),
                "sidecar_run_archive": _remote_label(sidecar_run_archive_path),
                "sidecar_run_archive_check_dir": _remote_label(
                    sidecar_run_archive_check_dir
                ),
                "vllm_log": _remote_label(vllm_log),
                "connect_log": _remote_label(connect_log),
            },
        )
        write_modal_connector_sidecar_harness_manifest(
            out_dir=run_root,
            manifest=manifest,
        )
    finally:
        _stop_process(connect_process)
        _stop_process(vllm_process)

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for root in (
            run_root,
            connect_check_dir,
            poll_dir,
            sidecar_dir,
            sidecar_plan_dir,
            sidecar_run_check_dir,
            sidecar_run_archive_path,
            sidecar_run_archive_check_dir,
        ):
            if not root.exists():
                continue
            if root.is_file():
                archive.write(root, arcname=root.relative_to(repo_dir))
                continue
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
            raise RuntimeError(f"{label} exited before health check passed:\n{_log_tail(log_path)}")
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                if response.status == 200:
                    print(f"{label} health check passed.")
                    return
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(5)
    raise TimeoutError(f"Timed out waiting for {label} health check.\n{_log_tail(log_path)}")


def _stop_process(process: object | None) -> None:
    import subprocess

    if not isinstance(process, subprocess.Popen):
        return
    process.terminate()
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=20)


def _log_tail(path: Path, *, line_count: int = 120) -> str:
    if not path.exists():
        return "<log file not found>"
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-line_count:])


def _command_text(parts: list[str]) -> str:
    return " ".join(parts)


def _remote_label(path: Path) -> str:
    try:
        return path.relative_to(REMOTE_REPO_DIR).as_posix()
    except ValueError:
        return path.name


@app.local_entrypoint()
def main(
    model: str = MODEL_NAME,
    calls: int = 12,
    max_tokens: int = 96,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.70,
    static_context_repetitions: int = 48,
    tool_wait_sec: float = 0.25,
    wait_every: int = 4,
    min_requests: int = 4,
    lease_ms: int = 250,
    min_prefix_tokens: int = 1600,
) -> None:
    zip_bytes = run_cloud_connect_sidecar_harness.remote(
        model=model,
        calls=calls,
        max_tokens=max_tokens,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        static_context_repetitions=static_context_repetitions,
        tool_wait_sec=tool_wait_sec,
        wait_every=wait_every,
        min_requests=min_requests,
        lease_ms=lease_ms,
        min_prefix_tokens=min_prefix_tokens,
    )
    output_dir = Path("runs")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"modal_vllm_connect_sidecar_{int(time.time())}.zip"
    output_path.write_bytes(zip_bytes)
    print(f"Wrote {output_path}")
