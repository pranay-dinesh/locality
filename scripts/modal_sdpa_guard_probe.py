from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import modal


APP_NAME = "gpualpha-sdpa-guard"
REMOTE_REPO_DIR = "/root/gpualpha"
MINUTES = 60

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(
        "torch==2.11.0",
        "numpy==2.4.2",
        "nvidia-ml-py==13.590.48",
    )
    .env({"PYTHONPATH": f"{REMOTE_REPO_DIR}/src"})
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

GPU_REQUEST = os.environ.get("GPUALPHA_MODAL_GPU", "L4")
if GPU_REQUEST not in {"L4", "RTX-PRO-6000"}:
    raise ValueError("GPUALPHA_MODAL_GPU must be L4 or RTX-PRO-6000")
GPU_LABEL = "l4" if GPU_REQUEST == "L4" else "rtx_pro_6000"


def _run_probe(
    *,
    gpu_label: str,
    git_commit: str,
    suite: str,
    samples: int,
    warmups: int,
    energy_seconds: float,
    seed: int,
) -> bytes:
    import hashlib
    import io
    import json
    import os
    import shutil
    import zipfile
    from datetime import UTC, datetime

    repo_dir = Path(REMOTE_REPO_DIR)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output_dir = repo_dir / "runs" / f"modal_sdpa_guard_{gpu_label}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        "python",
        "scripts/benchmark_sdpa_guard.py",
        "--suite",
        suite,
        "--starts",
        "3",
        "--samples",
        str(samples),
        "--warmups",
        str(warmups),
        "--profile",
        "--energy-seconds",
        str(energy_seconds),
        "--seed",
        str(seed),
        "--output-dir",
        str(output_dir),
    ]
    environment = dict(os.environ)
    environment["GPUALPHA_GIT_COMMIT"] = git_commit
    started = time.perf_counter()
    subprocess.run(
        command,
        cwd=repo_dir,
        env=environment,
        check=True,
        timeout=18 * MINUTES,
    )
    duration_sec = time.perf_counter() - started
    source_files = (
        "scripts/benchmark_sdpa_guard.py",
        "scripts/modal_sdpa_guard_probe.py",
        "src/locality/analysis/bootstrap.py",
        "src/locality/sdpa_guard.py",
    )
    source_sha256 = {
        relative: hashlib.sha256(repo_dir.joinpath(relative).read_bytes()).hexdigest()
        for relative in source_files
    }
    gpu_rate_per_second = {
        "l4": 0.000222,
        "rtx_pro_6000": 0.000842,
    }[gpu_label]
    provenance = {
        "schema": "gpualpha-modal-sdpa-provenance-v2",
        "gpu_request": gpu_label,
        "git_commit": git_commit,
        "command": command,
        "duration_sec": duration_sec,
        "estimated_gpu_cost_usd": duration_sec * gpu_rate_per_second,
        "gpu_price_usd_per_second": gpu_rate_per_second,
        "gpu_price_snapshot_utc": "2026-07-09",
        "gpu_price_source": "https://modal.com/pricing",
        "source_sha256": source_sha256,
        "modal_image_base": "nvidia/cuda:12.9.0-devel-ubuntu22.04",
        "python": "3.12",
        "dependencies": {
            "torch": "2.11.0",
            "numpy": "2.4.2",
            "nvidia-ml-py": "13.590.48",
            "modal_client": "1.5.0",
        },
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
                archive.write(path, arcname=path.relative_to(repo_dir))
    shutil.rmtree(output_dir)
    return buffer.getvalue()


@app.function(image=image, gpu=GPU_REQUEST, timeout=20 * MINUTES, scaledown_window=60)
def run_gpu(
    git_commit: str,
    suite: str,
    samples: int,
    warmups: int,
    energy_seconds: float,
    seed: int,
) -> bytes:
    return _run_probe(
        gpu_label=GPU_LABEL,
        git_commit=git_commit,
        suite=suite,
        samples=samples,
        warmups=warmups,
        energy_seconds=energy_seconds,
        seed=seed,
    )


def _git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@app.local_entrypoint()
def main(
    gpu: str = "l4",
    suite: str = "full",
    samples: int = 30,
    warmups: int = 5,
    energy_seconds: float = 0.5,
    seed: int = 20260709,
) -> None:
    if samples < 30:
        raise ValueError("samples must be at least 30")
    if gpu not in {"rtx-pro-6000", "l4"}:
        raise ValueError("gpu must be rtx-pro-6000 or l4")
    expected_gpu = "l4" if GPU_REQUEST == "L4" else "rtx-pro-6000"
    if gpu != expected_gpu:
        raise ValueError(
            f"--gpu {gpu!r} does not match GPUALPHA_MODAL_GPU={GPU_REQUEST!r}"
        )
    zip_bytes = run_gpu.remote(
        git_commit=_git_commit(),
        suite=suite,
        samples=samples,
        warmups=warmups,
        energy_seconds=energy_seconds,
        seed=seed,
    )
    output_dir = Path("runs")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"modal_sdpa_guard_{gpu.replace('-', '_')}_{int(time.time())}.zip"
    output_path.write_bytes(zip_bytes)
    print(f"Wrote {output_path}")
