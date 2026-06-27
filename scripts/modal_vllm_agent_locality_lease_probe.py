from __future__ import annotations

import time
from pathlib import Path

import modal


APP_NAME = "locality-vllm-agent-locality-lease-probe"
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
REMOTE_REPO_DIR = "/root/locality"
VLLM_PORTS = (8000, 8001)
MINUTES = 60
DEFAULT_POLICIES = "round-robin,session-affinity,agent-locality-lease"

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
def run_cloud_agent_locality_lease_probe(
    model: str = MODEL_NAME,
    policies: str = DEFAULT_POLICIES,
    sessions: int = 5,
    turns: int = 5,
    workload_shape: str = "uniform",
    max_tokens: int = 96,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.40,
    static_context_repetitions: int = 48,
    tool_wait_sec: float = 0.25,
    lease_ms: int = 300,
    lease_hot_burst_turns: int = 3,
    min_prefix_tokens: int = 0,
    startup_timeout_sec: int = 900,
) -> bytes:
    import io
    import json
    import shutil
    import subprocess
    import zipfile
    from datetime import UTC, datetime

    policy_names = _parse_policies(policies)
    repo_dir = Path(REMOTE_REPO_DIR)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_root = repo_dir / "runs" / f"modal_vllm_agent_locality_lease_{timestamp}"
    run_root.mkdir(parents=True, exist_ok=True)
    report_dirs: list[Path] = []
    summaries: dict[str, dict[str, object]] = {}

    for policy in policy_names:
        policy_label = policy.replace("-", "_")
        packet_dir = run_root / policy_label
        report_dir = repo_dir / "reports" / f"{run_root.name}_{policy_label}_import"
        report_dirs.append(report_dir)
        report_dir.parent.mkdir(parents=True, exist_ok=True)
        processes: list[subprocess.Popen[str]] = []
        log_paths: list[Path] = []
        try:
            processes, log_paths = _start_vllm_workers(
                repo_dir=repo_dir,
                run_root=run_root,
                policy_label=policy_label,
                model=model,
                max_model_len=max_model_len,
                gpu_memory_utilization=gpu_memory_utilization,
                startup_timeout_sec=startup_timeout_sec,
            )
            base_urls = ",".join(f"http://127.0.0.1:{port}/v1" for port in VLLM_PORTS)
            probe_cmd = [
                "python",
                "scripts/run_agent_locality_lease_vllm_probe.py",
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
                "--workload-shape",
                workload_shape,
                "--max-tokens",
                str(max_tokens),
                "--static-context-repetitions",
                str(static_context_repetitions),
                "--tool-wait-sec",
                str(tool_wait_sec),
                "--lease-ms",
                str(lease_ms),
                "--lease-hot-burst-turns",
                str(lease_hot_burst_turns),
                "--min-prefix-tokens",
                str(min_prefix_tokens),
                "--capture-nvidia-smi",
                "--out-dir",
                str(packet_dir),
            ]
            print("Running agent-locality lease probe:", " ".join(probe_cmd))
            subprocess.run(probe_cmd, cwd=repo_dir, check=True)
            (packet_dir / "probe_variant.json").write_text(
                json.dumps(
                    {
                        "variant": policy,
                        "model": model,
                        "sessions": sessions,
                        "turns": turns,
                        "workload_shape": workload_shape,
                        "max_tokens": max_tokens,
                        "max_model_len": max_model_len,
                        "gpu_memory_utilization_per_worker": gpu_memory_utilization,
                        "static_context_repetitions": static_context_repetitions,
                        "lease_ms": lease_ms,
                        "lease_hot_burst_turns": lease_hot_burst_turns,
                        "agent_locality_min_prefix_tokens": min_prefix_tokens,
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
            summaries[policy] = json.loads(
                (packet_dir / "agent_locality_lease_summary.json").read_text(
                    encoding="utf-8"
                )
            )
        finally:
            _stop_processes(processes)
            for index, log_path in enumerate(log_paths):
                if log_path.exists():
                    shutil.copy2(log_path, packet_dir / f"vllm_worker_{index:02d}.log")

    comparison = _build_comparison_summary(
        model=model,
        policies=policy_names,
        summaries=summaries,
        sessions=sessions,
        turns=turns,
        workload_shape=workload_shape,
        lease_ms=lease_ms,
        lease_hot_burst_turns=lease_hot_burst_turns,
        min_prefix_tokens=min_prefix_tokens,
        static_context_repetitions=static_context_repetitions,
    )
    comparison_path = run_root / "agent_locality_lease_comparison_summary.json"
    comparison_path.write_text(json.dumps(comparison, indent=2, sort_keys=True), encoding="utf-8")

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for root in [run_root, *report_dirs]:
            for path in root.rglob("*"):
                if path.is_file():
                    archive.write(path, arcname=path.relative_to(repo_dir))
    return zip_buffer.getvalue()


def _parse_policies(raw: str) -> list[str]:
    policies = [part.strip() for part in raw.split(",") if part.strip()]
    supported = {
        "round-robin",
        "session-affinity",
        "agent-locality-lease",
        "resume-aware-locality-lease",
    }
    if not policies:
        raise ValueError("policies must include at least one policy")
    unsupported = sorted(set(policies) - supported)
    if unsupported:
        raise ValueError(f"unsupported policies: {', '.join(unsupported)}")
    return policies


def _start_vllm_workers(
    *,
    repo_dir: Path,
    run_root: Path,
    policy_label: str,
    model: str,
    max_model_len: int,
    gpu_memory_utilization: float,
    startup_timeout_sec: int,
) -> tuple[list[object], list[Path]]:
    import subprocess

    processes: list[subprocess.Popen[str]] = []
    log_paths: list[Path] = []
    for index, port in enumerate(VLLM_PORTS):
        log_path = run_root / f"{policy_label}_worker_{index:02d}.log"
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
        print(f"Starting vLLM worker {index} for {policy_label}:", " ".join(vllm_cmd))
        log_handle = log_path.open("w", encoding="utf-8")
        process = subprocess.Popen(
            vllm_cmd,
            cwd=repo_dir,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
        log_handle.close()
        processes.append(process)
        _wait_for_health(
            url=f"http://127.0.0.1:{port}/health",
            process=process,
            log_path=log_path,
            timeout_sec=startup_timeout_sec,
            label=f"{policy_label} worker {index}",
        )
    return processes, log_paths


def _stop_processes(processes: list[object]) -> None:
    import subprocess

    for process in processes:
        if isinstance(process, subprocess.Popen):
            process.terminate()
    for process in processes:
        if not isinstance(process, subprocess.Popen):
            continue
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=20)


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


def _build_comparison_summary(
    *,
    model: str,
    policies: list[str],
    summaries: dict[str, dict[str, object]],
    sessions: int,
    turns: int,
    workload_shape: str,
    lease_ms: int,
    lease_hot_burst_turns: int,
    min_prefix_tokens: int,
    static_context_repetitions: int,
) -> dict[str, object]:
    baseline = summaries.get("round-robin", {})
    lease = summaries.get("agent-locality-lease", {})
    affinity = summaries.get("session-affinity", {})
    return {
        "schema": "locality-modal-agent-locality-lease-comparison-v1",
        "model": model,
        "policies": policies,
        "sessions": sessions,
        "turns": turns,
        "workload_shape": workload_shape,
        "lease_ms": lease_ms,
        "lease_hot_burst_turns": lease_hot_burst_turns,
        "agent_locality_min_prefix_tokens": min_prefix_tokens,
        "static_context_repetitions": static_context_repetitions,
        "summaries": summaries,
        "lease_vs_round_robin": _delta_block(lease, baseline),
        "lease_vs_session_affinity": _delta_block(lease, affinity),
        "caveat": (
            "This Modal runner starts two vLLM worker processes in one L4 container. "
            "Treat results as worker-local prefix-cache routing evidence, not a "
            "claim about physical multi-GPU placement."
        ),
    }


def _delta_block(candidate: dict[str, object], baseline: dict[str, object]) -> dict[str, object]:
    keys = [
        "expected_worker_prefix_hit_ratio",
        "session_worker_switch_count",
        "avg_workers_per_session",
        "worker_request_imbalance",
        "max_worker_request_share",
        "estimated_prefill_token_imbalance",
        "max_worker_prefill_token_share",
        "estimated_cold_prefix_recompute_tokens",
        "estimated_worker_prefix_cache_value_tokens",
        "ttft_p50_ms",
        "ttft_p95_ms",
        "warm_ttft_p50_ms",
        "latency_p50_ms",
        "latency_p95_ms",
        "duration_sec",
        "useful_tokens_per_sec",
    ]
    return {
        key: {
            "candidate": candidate.get(key),
            "baseline": baseline.get(key),
            "delta_pct": _pct_delta(candidate.get(key), baseline.get(key)),
        }
        for key in keys
    }


def _pct_delta(candidate: object, baseline: object) -> float | None:
    if not isinstance(candidate, int | float) or not isinstance(baseline, int | float):
        return None
    if baseline == 0:
        return None
    return ((float(candidate) - float(baseline)) / float(baseline)) * 100.0


@app.local_entrypoint()
def main(
    model: str = MODEL_NAME,
    policies: str = DEFAULT_POLICIES,
    sessions: int = 5,
    turns: int = 5,
    workload_shape: str = "uniform",
    max_tokens: int = 96,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.40,
    static_context_repetitions: int = 48,
    tool_wait_sec: float = 0.25,
    lease_ms: int = 300,
    lease_hot_burst_turns: int = 3,
    min_prefix_tokens: int = 0,
) -> None:
    zip_bytes = run_cloud_agent_locality_lease_probe.remote(
        model=model,
        policies=policies,
        sessions=sessions,
        turns=turns,
        workload_shape=workload_shape,
        max_tokens=max_tokens,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        static_context_repetitions=static_context_repetitions,
        tool_wait_sec=tool_wait_sec,
        lease_ms=lease_ms,
        lease_hot_burst_turns=lease_hot_burst_turns,
        min_prefix_tokens=min_prefix_tokens,
    )
    output_dir = Path("runs")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"modal_vllm_agent_locality_lease_{int(time.time())}.zip"
    output_path.write_bytes(zip_bytes)
    print(f"Wrote {output_path}")
