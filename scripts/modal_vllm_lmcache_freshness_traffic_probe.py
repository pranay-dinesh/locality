from __future__ import annotations

import time
from pathlib import Path

import modal


APP_NAME = "locality-vllm-lmcache-freshness-traffic-probe"
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
REMOTE_REPO_DIR = "/root/locality"
REMOTE_LMCACHE_DIR = "/root/LMCache"
LMCACHE_BASE_COMMIT = "495cc9a8"
LMCACHE_PATCH_SOURCE_COMMIT = "41acdd0a85e59022bde3ebbdacb39fbc9f1fd585"
VLLM_PORT = 8000
MINUTES = 60

hf_cache_vol = modal.Volume.from_name("locality-huggingface-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("locality-vllm-cache", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .apt_install("build-essential", "curl", "git", "redis-server")
    .uv_pip_install(
        "vllm==0.21.0",
        "requests>=2.32,<3",
        "pyyaml>=6.0",
        "ninja",
        "packaging>=24.2",
        "setuptools>=77.0.3,<81.0.0",
        "setuptools_scm>=8",
        "wheel",
    )
    .add_local_file(
        "patches/lmcache/0001-add-request-configs-hook-for-cache-keys.patch",
        remote_path="/tmp/locality_lmcache.patch",
        copy=True,
    )
    .run_commands(
        f"git clone https://github.com/LMCache/LMCache.git {REMOTE_LMCACHE_DIR}",
        f"cd {REMOTE_LMCACHE_DIR} && git checkout {LMCACHE_BASE_COMMIT}",
        f"cd {REMOTE_LMCACHE_DIR} && git apply /tmp/locality_lmcache.patch",
        (
            f"cd {REMOTE_LMCACHE_DIR} && "
            "CC=gcc CXX=g++ LMCACHE_CUDA_MAJOR=13 TORCH_CUDA_ARCH_LIST=8.9 "
            "python -m pip install -e . --no-build-isolation"
        ),
    )
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "VLLM_USE_V1": "1",
            "VLLM_LOG_STATS_INTERVAL": "1",
            "PYTHONPATH": f"{REMOTE_REPO_DIR}/src:{REMOTE_LMCACHE_DIR}",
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
def run_cloud_lmcache_freshness_probe(
    model: str = MODEL_NAME,
    fresh_requests: int = 24,
    stale_requests: int = 24,
    concurrency: int = 8,
    static_context_repetitions: int = 80,
    max_tokens: int = 32,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.72,
    startup_timeout_sec: int = 1200,
    restart_after_warm: bool = False,
    disk_flush_timeout_sec: int = 120,
    storage_backend: str = "disk",
    redis_port: int = 6379,
    enable_request_configs_hook: bool = True,
) -> bytes:
    import io
    import json
    import shutil
    import zipfile
    from datetime import UTC, datetime

    import yaml

    repo_dir = Path(REMOTE_REPO_DIR)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_root = repo_dir / "runs" / f"modal_vllm_lmcache_freshness_{timestamp}"
    run_root.mkdir(parents=True, exist_ok=True)
    storage_backend = storage_backend.lower()
    if storage_backend not in {"disk", "redis", "resp"}:
        raise ValueError("storage_backend must be 'disk', 'redis', or 'resp'")

    hook_path = run_root / "locality_lmcache_modal_hook.py"
    hook_path.write_text(_hook_source(), encoding="utf-8")
    config_path = run_root / "lmcache_config.yaml"
    redis_url = (
        f"{storage_backend}://127.0.0.1:{redis_port}"
        if storage_backend in {"redis", "resp"}
        else f"resp://127.0.0.1:{redis_port}"
    )
    config_path.write_text(
        yaml.safe_dump(
            _lmcache_config(storage_backend, run_root, redis_url),
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    vllm_logs: list[Path] = []
    server_events: list[dict[str, object]] = []
    redis_process = None
    if storage_backend in {"redis", "resp"}:
        redis_log = run_root / "redis.log"
        redis_process = _start_redis_server(
            log_path=redis_log,
            port=redis_port,
            working_dir=run_root,
        )
        server_events.append(
            {
                "event_type": "redis_start",
                "backend": storage_backend,
                "pid": getattr(redis_process, "pid", None),
                "port": redis_port,
                "log_file": redis_log.name,
            }
        )
    first_vllm_log = run_root / ("vllm_warm.log" if restart_after_warm else "vllm.log")
    vllm_logs.append(first_vllm_log)
    env = {
        **__import__("os").environ,
        "PYTHONPATH": (
            f"{run_root}:{REMOTE_REPO_DIR}/src:{REMOTE_LMCACHE_DIR}:"
            + __import__("os").environ.get("PYTHONPATH", "")
        ),
        "LMCACHE_CONFIG_FILE": str(config_path),
        "LMCACHE_TRACK_USAGE": "false",
    }
    if enable_request_configs_hook:
        env["LMCACHE_REQUEST_CONFIGS_HOOK"] = "locality_lmcache_modal_hook:inject"
    process = _start_vllm(
        model=model,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        log_path=first_vllm_log,
        env=env,
        startup_timeout_sec=startup_timeout_sec,
    )
    server_events.append(
        {
            "event_type": "vllm_start",
            "boundary": "warm",
            "pid": getattr(process, "pid", None),
            "log_file": first_vllm_log.name,
        }
    )

    base_url = f"http://127.0.0.1:{VLLM_PORT}"
    prompt = _build_prompt(static_context_repetitions)
    fresh_capability = "kvc-v1-modal-fresh"
    stale_capability = "kvc-v1-modal-stale"
    phase_results: dict[str, list[dict[str, object]]] = {}
    metrics: dict[str, dict[str, float]] = {}

    try:
        metrics["before_warm"] = _metrics_snapshot(base_url)
        phase_results["warm_fresh"] = _run_phase(
            base_url=base_url,
            model=model,
            prompt=prompt,
            phase="warm_fresh",
            capability=fresh_capability,
            count=1,
            concurrency=1,
            max_tokens=max_tokens,
            skip_save=False,
        )
        metrics["after_warm"] = _metrics_snapshot(base_url)
        if restart_after_warm:
            flush_observation = _wait_for_storage_artifacts(
                storage_backend,
                run_root=run_root,
                redis_port=redis_port,
                timeout_sec=disk_flush_timeout_sec,
            )
            server_events.append(
                {
                    "event_type": "lmcache_storage_flush_observed",
                    "storage_backend": storage_backend,
                    "boundary": "after_warm",
                    **flush_observation,
                }
            )
            if flush_observation.get("observed") is not True:
                raise RuntimeError(
                    "LMCache storage artifacts were not observed before restart: "
                    f"{flush_observation}"
                )
            _stop_process(process)
            server_events.append(
                {
                    "event_type": "vllm_stop",
                    "boundary": "after_warm",
                    "pid": getattr(process, "pid", None),
                }
            )
            restart_vllm_log = run_root / "vllm_after_restart.log"
            vllm_logs.append(restart_vllm_log)
            process = _start_vllm(
                model=model,
                max_model_len=max_model_len,
                gpu_memory_utilization=gpu_memory_utilization,
                log_path=restart_vllm_log,
                env=env,
                startup_timeout_sec=startup_timeout_sec,
            )
            server_events.append(
                {
                    "event_type": "vllm_start",
                    "boundary": "after_restart",
                    "pid": getattr(process, "pid", None),
                    "log_file": restart_vllm_log.name,
                }
            )
            metrics["after_restart_before_fresh_burst"] = _metrics_snapshot(base_url)
        phase_results["fresh_burst"] = _run_phase(
            base_url=base_url,
            model=model,
            prompt=prompt,
            phase="fresh_burst",
            capability=fresh_capability,
            count=fresh_requests,
            concurrency=concurrency,
            max_tokens=max_tokens,
            skip_save=False,
        )
        metrics["after_fresh_burst"] = _metrics_snapshot(base_url)
        phase_results["stale_burst_skip_save"] = _run_phase(
            base_url=base_url,
            model=model,
            prompt=prompt,
            phase="stale_burst_skip_save",
            capability=stale_capability,
            count=stale_requests,
            concurrency=concurrency,
            max_tokens=max_tokens,
            skip_save=True,
        )
        metrics["after_stale_burst"] = _metrics_snapshot(base_url)
        phase_results["fresh_after_stale"] = _run_phase(
            base_url=base_url,
            model=model,
            prompt=prompt,
            phase="fresh_after_stale",
            capability=fresh_capability,
            count=max(1, min(4, fresh_requests)),
            concurrency=min(4, concurrency),
            max_tokens=max_tokens,
            skip_save=False,
        )
        metrics["after_fresh_after_stale"] = _metrics_snapshot(base_url)
    finally:
        final_pid = getattr(process, "pid", None)
        _stop_process(process)
        server_events.append(
            {
                "event_type": "vllm_stop",
                "boundary": "final",
                "pid": final_pid,
            }
        )

    combined_vllm_log = _write_combined_vllm_log(run_root, vllm_logs)
    log_events = _parse_lmcache_log_events(combined_vllm_log)
    disk_artifacts = _summarize_disk_artifacts(run_root / "lmcache-disk")
    storage_artifacts = _summarize_storage_artifacts(
        storage_backend,
        run_root=run_root,
        redis_port=redis_port,
    )
    if redis_process is not None:
        redis_pid = getattr(redis_process, "pid", None)
        _stop_process(redis_process)
        server_events.append(
            {
                "event_type": "redis_stop",
                "backend": storage_backend,
                "pid": redis_pid,
            }
        )
    summary = {
        "schema": "locality-modal-vllm-lmcache-freshness-traffic-v1",
        "model": model,
        "lmcache_base_commit": LMCACHE_BASE_COMMIT,
        "lmcache_patch": "patches/lmcache/0001-add-request-configs-hook-for-cache-keys.patch",
        "lmcache_patch_source_commit": LMCACHE_PATCH_SOURCE_COMMIT,
        "gpu": "L4",
        "fresh_requests": fresh_requests,
        "stale_requests": stale_requests,
        "concurrency": concurrency,
        "static_context_repetitions": static_context_repetitions,
        "max_tokens": max_tokens,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
        "storage_backend": storage_backend,
        "restart_after_warm": restart_after_warm,
        "server_restart_count": 1 if restart_after_warm else 0,
        "request_configs_hook_enabled": enable_request_configs_hook,
        "server_events": server_events,
        "vllm_log_files": [path.name for path in vllm_logs if path.exists()],
        "phase_summaries": {
            phase: _summarize_phase(rows) for phase, rows in phase_results.items()
        },
        "lmcache_log_summary": _summarize_lmcache_log_events(log_events),
        "lmcache_disk_artifacts": disk_artifacts,
        "lmcache_storage_artifacts": storage_artifacts,
        "lmcache_redis_artifacts": (
            storage_artifacts if storage_backend in {"redis", "resp"} else {}
        ),
        "lmcache_metric_deltas": _metric_deltas(metrics),
        "lmcache_metric_snapshots": metrics,
        "capability_checks": {
            "fresh_capability": fresh_capability,
            "stale_capability": stale_capability,
            "stale_requests_used_skip_save": True,
            "request_config_key": "lmcache.locality.expected_capability",
            "injected_tag_key": "lmcache.tag.locality_capability",
        },
        "caveat": (
            "This is one bounded Modal L4 run using real vLLM HTTP traffic and "
            "LMCacheConnectorV1. Treat the latency numbers as exploratory until "
            "repeated on larger GPUs and longer runs."
        ),
    }
    (run_root / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    for phase, rows in phase_results.items():
        (run_root / f"{phase}.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
            encoding="utf-8",
        )
    (run_root / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (run_root / "lmcache_log_events.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in log_events),
        encoding="utf-8",
    )
    (run_root / "server_events.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in server_events),
        encoding="utf-8",
    )
    (run_root / "prompt.txt").write_text(prompt, encoding="utf-8")
    if combined_vllm_log.exists():
        shutil.copy2(combined_vllm_log, run_root / "vllm_final.log")

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in run_root.rglob("*"):
            if path.is_file():
                archive.write(path, arcname=path.relative_to(repo_dir))
    return zip_buffer.getvalue()


def _hook_source() -> str:
    return "\n".join(
        [
            'CAPABILITY_TAG_KEY = "lmcache.tag.locality_capability"',
            'LOCALITY_EXPECTED_KEY = "lmcache.locality.expected_capability"',
            "",
            "def inject(request_configs, context):",
            "    configs = dict(request_configs or {})",
            "    expected = configs.pop(LOCALITY_EXPECTED_KEY, None)",
            "    if expected:",
            "        configs[CAPABILITY_TAG_KEY] = expected",
            "    return configs",
            "",
        ]
    )


def _lmcache_config(storage_backend: str, run_root: Path, redis_url: str) -> dict[str, object]:
    if storage_backend == "disk":
        return {
            "chunk_size": 256,
            "local_cpu": True,
            "max_local_cpu_size": 16,
            "local_disk": str(run_root / "lmcache-disk"),
            "max_local_disk_size": 16,
        }
    if storage_backend in {"redis", "resp"}:
        config: dict[str, object] = {
            "chunk_size": 256,
            "local_cpu": True,
            "max_local_cpu_size": 16,
            "remote_url": redis_url,
            "remote_serde": "naive",
            "retrieve_locations": ["RemoteBackend"],
            "store_location": "RemoteBackend",
            "save_unfull_chunk": False,
        }
        if storage_backend == "resp":
            config["extra_config"] = {
                "save_chunk_meta": False,
                "resp_num_threads": 8,
            }
        return config
    raise ValueError("storage_backend must be 'disk', 'redis', or 'resp'")


def _start_redis_server(*, log_path: Path, port: int, working_dir: Path):
    import subprocess

    cmd = [
        "redis-server",
        "--bind",
        "127.0.0.1",
        "--port",
        str(port),
        "--save",
        "",
        "--appendonly",
        "no",
        "--protected-mode",
        "no",
        "--dir",
        str(working_dir),
    ]
    print("Starting Redis server:", " ".join(cmd))
    log_handle = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(
        cmd,
        cwd=working_dir,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
    )
    log_handle.close()
    _wait_for_redis(process=process, log_path=log_path, port=port)
    return process


def _wait_for_redis(*, process: object, log_path: Path, port: int) -> None:
    import subprocess

    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if isinstance(process, subprocess.Popen) and process.poll() is not None:
            raise RuntimeError(f"redis-server exited before ping passed:\n{_log_tail(log_path)}")
        ping = subprocess.run(
            ["redis-cli", "-p", str(port), "ping"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if ping.returncode == 0 and "PONG" in ping.stdout:
            print("Redis server ping passed.")
            return
        time.sleep(1)
    raise TimeoutError(f"Timed out waiting for redis-server.\n{_log_tail(log_path)}")


def _start_vllm(
    *,
    model: str,
    max_model_len: int,
    gpu_memory_utilization: float,
    log_path: Path,
    env: dict[str, str],
    startup_timeout_sec: int,
):
    import subprocess

    cmd = [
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
        "--no-enable-prefix-caching",
        "--kv-transfer-config",
        '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}',
    ]
    print("Starting vLLM with LMCache:", " ".join(cmd))
    log_handle = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(
        cmd,
        cwd=REMOTE_REPO_DIR,
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
    )
    log_handle.close()
    _wait_for_health(process=process, log_path=log_path, timeout_sec=startup_timeout_sec)
    return process


def _run_phase(
    *,
    base_url: str,
    model: str,
    prompt: str,
    phase: str,
    capability: str,
    count: int,
    concurrency: int,
    max_tokens: int,
    skip_save: bool,
) -> list[dict[str, object]]:
    import concurrent.futures

    rows: list[dict[str, object]] = []
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = [
            pool.submit(
                _send_completion,
                base_url=base_url,
                model=model,
                prompt=prompt,
                phase=phase,
                index=index,
                capability=capability,
                max_tokens=max_tokens,
                skip_save=skip_save,
            )
            for index in range(count)
        ]
        for future in concurrent.futures.as_completed(futures):
            rows.append(future.result())
    rows.sort(key=lambda row: int(row["index"]))
    elapsed = time.perf_counter() - started
    print(f"Completed phase {phase}: {len(rows)} requests in {elapsed:.2f}s")
    return rows


def _send_completion(
    *,
    base_url: str,
    model: str,
    prompt: str,
    phase: str,
    index: int,
    capability: str,
    max_tokens: int,
    skip_save: bool,
) -> dict[str, object]:
    import requests

    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "kv_transfer_params": {
            "lmcache.locality.expected_capability": capability,
            "lmcache.skip_save": skip_save,
        },
    }
    request_id = f"{phase}-{index:04d}"
    headers = {"Content-Type": "application/json", "X-Request-Id": request_id}
    start = time.perf_counter()
    first_chunk_at: float | None = None
    output_chunks = 0
    status_code = 0
    error = ""
    try:
        with requests.post(
            f"{base_url}/v1/completions",
            json=payload,
            headers=headers,
            stream=True,
            timeout=240,
        ) as response:
            status_code = response.status_code
            response.raise_for_status()
            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue
                if first_chunk_at is None:
                    first_chunk_at = time.perf_counter()
                if line.startswith("data: "):
                    data = line[len("data: ") :]
                    if data.strip() == "[DONE]":
                        continue
                    output_chunks += 1
    except Exception as exc:
        error = repr(exc)
    end = time.perf_counter()
    return {
        "phase": phase,
        "index": index,
        "request_id": request_id,
        "capability": capability,
        "skip_save": skip_save,
        "status_code": status_code,
        "ok": status_code == 200 and not error,
        "error": error,
        "ttft_ms": (
            (first_chunk_at - start) * 1000.0 if first_chunk_at is not None else None
        ),
        "latency_ms": (end - start) * 1000.0,
        "stream_chunks": output_chunks,
    }


def _metrics_snapshot(base_url: str) -> dict[str, float]:
    import re
    import requests

    try:
        text = requests.get(f"{base_url}/metrics", timeout=10).text
    except Exception as exc:
        return {"__scrape_error__": 1.0, "__scrape_error_repr_hash__": float(hash(repr(exc)))}
    values: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#") or not line.startswith("lmcache"):
            continue
        match = re.match(r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{[^}]*\})?\s+([-+0-9.eE]+)", line)
        if not match:
            continue
        name, raw_value = match.groups()
        values[name] = values.get(name, 0.0) + float(raw_value)
    return values


def _metric_deltas(snapshots: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    pairs = [
        ("warm", "before_warm", "after_warm"),
        ("fresh_burst", "after_warm", "after_fresh_burst"),
        ("stale_burst_skip_save", "after_fresh_burst", "after_stale_burst"),
        ("fresh_after_stale", "after_stale_burst", "after_fresh_after_stale"),
    ]
    deltas: dict[str, dict[str, float]] = {}
    for label, before_key, after_key in pairs:
        before = snapshots.get(before_key, {})
        after = snapshots.get(after_key, {})
        keys = sorted(set(before) | set(after))
        deltas[label] = {
            key: after.get(key, 0.0) - before.get(key, 0.0)
            for key in keys
            if key.startswith("lmcache")
        }
    return deltas


def _wait_for_storage_artifacts(
    storage_backend: str,
    *,
    run_root: Path,
    redis_port: int,
    timeout_sec: int,
) -> dict[str, object]:
    if storage_backend in {"redis", "resp"}:
        return _wait_for_redis_artifacts(
            redis_port=redis_port,
            storage_backend=storage_backend,
            timeout_sec=timeout_sec,
        )
    return _wait_for_disk_artifacts(run_root / "lmcache-disk", timeout_sec=timeout_sec)


def _wait_for_disk_artifacts(path: Path, *, timeout_sec: int) -> dict[str, object]:
    deadline = time.monotonic() + timeout_sec
    last_summary = _summarize_disk_artifacts(path)
    while time.monotonic() < deadline:
        last_summary = _summarize_disk_artifacts(path)
        if int(last_summary.get("metadata_files", 0)) > 0:
            return {
                "observed": True,
                "timeout_sec": timeout_sec,
                **last_summary,
            }
        time.sleep(1)
    return {
        "observed": False,
        "timeout_sec": timeout_sec,
        **last_summary,
    }


def _wait_for_redis_artifacts(
    *,
    redis_port: int,
    storage_backend: str,
    timeout_sec: int,
) -> dict[str, object]:
    deadline = time.monotonic() + timeout_sec
    last_summary = _summarize_redis_artifacts(
        redis_port,
        storage_backend=storage_backend,
    )
    while time.monotonic() < deadline:
        last_summary = _summarize_redis_artifacts(
            redis_port,
            storage_backend=storage_backend,
        )
        if int(last_summary.get("key_count", 0)) > 0:
            return {
                "observed": True,
                "timeout_sec": timeout_sec,
                **last_summary,
            }
        time.sleep(1)
    return {
        "observed": False,
        "timeout_sec": timeout_sec,
        **last_summary,
    }


def _write_combined_vllm_log(run_root: Path, log_paths: list[Path]) -> Path:
    combined_path = run_root / "vllm_combined.log"
    parts: list[str] = []
    for log_path in log_paths:
        if not log_path.exists():
            continue
        parts.append(f"\n===== {log_path.name} =====\n")
        parts.append(log_path.read_text(encoding="utf-8", errors="replace"))
    combined_path.write_text("".join(parts), encoding="utf-8")
    return combined_path


def _parse_lmcache_log_events(log_path: Path) -> list[dict[str, object]]:
    import re

    if not log_path.exists():
        return []
    text = log_path.read_text(encoding="utf-8", errors="replace")
    events: list[dict[str, object]] = []
    lookup_pattern = re.compile(
        r"Reqid: (?P<req_id>[^,]+), Total tokens (?P<total_tokens>\d+), "
        r"Inference Engine computed tokens: (?P<computed_tokens>\d+), "
        r"LMCache hit tokens: (?P<hit_tokens>\d+), "
        r"need to load: (?P<load_tokens>\d+)"
    )
    retrieve_pattern = re.compile(
        r"\[req_id=(?P<req_id>[^\]]+)\] Retrieved (?P<retrieved_tokens>\d+) "
        r"out of (?P<required_tokens>\d+) required tokens"
    )
    store_pattern = re.compile(
        r"\[req_id=(?P<req_id>[^\]]+)\] Stored (?P<stored_tokens>\d+) "
        r"out of total (?P<total_tokens>\d+) tokens"
    )
    for line in text.splitlines():
        for event_type, pattern in [
            ("lookup", lookup_pattern),
            ("retrieve", retrieve_pattern),
            ("store", store_pattern),
        ]:
            match = pattern.search(line)
            if match is None:
                continue
            row: dict[str, object] = {"event_type": event_type}
            row.update(match.groupdict())
            row["phase"] = _phase_from_vllm_req_id(str(row["req_id"]))
            for key, value in list(row.items()):
                if key.endswith("_tokens") and isinstance(value, str):
                    row[key] = int(value)
            events.append(row)
            break
    return events


def _phase_from_vllm_req_id(req_id: str) -> str:
    if req_id.startswith("cmpl-"):
        req_id = req_id[len("cmpl-") :]
    marker = "-0-"
    if marker in req_id:
        req_id = req_id.split(marker, 1)[0]
    if len(req_id) >= 5 and req_id[-5] == "-" and req_id[-4:].isdigit():
        return req_id[:-5]
    return "unknown"


def _summarize_lmcache_log_events(events: list[dict[str, object]]) -> dict[str, object]:
    phases = sorted(
        {
            str(event.get("phase"))
            for event in events
            if isinstance(event.get("phase"), str)
        }
    )
    summary: dict[str, object] = {}
    for phase in phases:
        phase_events = [event for event in events if event.get("phase") == phase]
        lookup_events = [event for event in phase_events if event["event_type"] == "lookup"]
        retrieve_events = [
            event for event in phase_events if event["event_type"] == "retrieve"
        ]
        store_events = [event for event in phase_events if event["event_type"] == "store"]
        hit_tokens = [
            int(event["hit_tokens"])
            for event in lookup_events
            if isinstance(event.get("hit_tokens"), int)
        ]
        retrieved_tokens = [
            int(event["retrieved_tokens"])
            for event in retrieve_events
            if isinstance(event.get("retrieved_tokens"), int)
        ]
        stored_tokens = [
            int(event["stored_tokens"])
            for event in store_events
            if isinstance(event.get("stored_tokens"), int)
        ]
        summary[phase] = {
            "lookup_events": len(lookup_events),
            "retrieve_events": len(retrieve_events),
            "store_events": len(store_events),
            "total_lmcache_hit_tokens": sum(hit_tokens),
            "total_retrieved_tokens": sum(retrieved_tokens),
            "total_stored_tokens": sum(stored_tokens),
            "hit_tokens_per_lookup_p50": _percentile([float(v) for v in hit_tokens], 50),
            "hit_tokens_per_lookup_p95": _percentile([float(v) for v in hit_tokens], 95),
        }
    return summary


def _summarize_disk_artifacts(path: Path) -> dict[str, object]:
    if not path.exists():
        return {"data_files": 0, "metadata_files": 0, "capability_tags": {}}
    capability_tags: dict[str, int] = {}
    data_files = 0
    metadata_files = 0
    for file_path in path.rglob("*"):
        if not file_path.is_file():
            continue
        if file_path.name.endswith(".meta.json"):
            metadata_files += 1
            text = file_path.read_text(encoding="utf-8", errors="replace")
            tag = _extract_capability_tag(text)
            if tag:
                capability_tags[tag] = capability_tags.get(tag, 0) + 1
        elif file_path.name.endswith(".pt"):
            data_files += 1
            tag = _extract_capability_tag(file_path.name)
            if tag:
                capability_tags[tag] = capability_tags.get(tag, 0) + 1
    return {
        "data_files": data_files,
        "metadata_files": metadata_files,
        "capability_tags": capability_tags,
    }


def _summarize_storage_artifacts(
    storage_backend: str,
    *,
    run_root: Path,
    redis_port: int,
) -> dict[str, object]:
    if storage_backend in {"redis", "resp"}:
        return _summarize_redis_artifacts(redis_port, storage_backend=storage_backend)
    return _summarize_disk_artifacts(run_root / "lmcache-disk")


def _summarize_redis_artifacts(
    redis_port: int,
    *,
    storage_backend: str = "resp",
) -> dict[str, object]:
    import subprocess

    keys = subprocess.run(
        ["redis-cli", "-p", str(redis_port), "--raw", "keys", "*"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if keys.returncode != 0:
        return {
            "backend": storage_backend,
            "key_count": 0,
            "kv_bytes_keys": 0,
            "metadata_keys": 0,
            "raw_keys": [],
            "capability_tags": {},
            "redis_cli_error": keys.stderr.strip(),
        }
    raw_keys = sorted(line.strip() for line in keys.stdout.splitlines() if line.strip())
    capability_tags: dict[str, int] = {}
    kv_bytes_keys = 0
    metadata_keys = 0
    for key in raw_keys:
        if key.endswith("kv_bytes"):
            kv_bytes_keys += 1
        if key.endswith("metadata"):
            metadata_keys += 1
        tag = _extract_capability_tag(key)
        if tag:
            capability_tags[tag] = capability_tags.get(tag, 0) + 1
    return {
        "backend": storage_backend,
        "key_count": len(raw_keys),
        "kv_bytes_keys": kv_bytes_keys,
        "metadata_keys": metadata_keys,
        "raw_keys": raw_keys[:64],
        "capability_tags": capability_tags,
    }


def _extract_capability_tag(text: str) -> str | None:
    marker = "locality_capability%"
    if marker not in text:
        return None
    suffix = text.split(marker, 1)[1]
    for trailer in ("metadata", "kv_bytes", ".meta.json"):
        if suffix.endswith(trailer):
            suffix = suffix[: -len(trailer)]
    return suffix.split('"', 1)[0].split(".", 1)[0].split("@", 1)[0]


def _summarize_phase(rows: list[dict[str, object]]) -> dict[str, object]:
    ttfts = sorted(row["ttft_ms"] for row in rows if isinstance(row["ttft_ms"], float))
    latencies = sorted(
        row["latency_ms"] for row in rows if isinstance(row["latency_ms"], float)
    )
    ok_count = sum(1 for row in rows if row.get("ok") is True)
    return {
        "requests": len(rows),
        "ok": ok_count,
        "failed": len(rows) - ok_count,
        "ttft_p50_ms": _percentile(ttfts, 50),
        "ttft_p95_ms": _percentile(ttfts, 95),
        "latency_p50_ms": _percentile(latencies, 50),
        "latency_p95_ms": _percentile(latencies, 95),
    }


def _percentile(values: list[float], percentile: int) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    rank = (len(values) - 1) * (percentile / 100.0)
    lower = int(rank)
    upper = min(lower + 1, len(values) - 1)
    weight = rank - lower
    return values[lower] * (1.0 - weight) + values[upper] * weight


def _build_prompt(static_context_repetitions: int) -> str:
    base = (
        "Locality source freshness field report. "
        "The active document says account status is version one, "
        "and the cache may only be reused when the freshness capability matches. "
        "Repeat this context exactly for KV-cache pressure. "
    )
    return (base * static_context_repetitions) + "\nSummarize the active status in one sentence."


def _wait_for_health(*, process: object, log_path: Path, timeout_sec: int) -> None:
    import subprocess
    import urllib.error
    import urllib.request

    deadline = time.monotonic() + timeout_sec
    url = f"http://127.0.0.1:{VLLM_PORT}/health"
    while time.monotonic() < deadline:
        if isinstance(process, subprocess.Popen) and process.poll() is not None:
            raise RuntimeError(f"vLLM exited before health passed:\n{_log_tail(log_path)}")
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                if response.status == 200:
                    print("vLLM health check passed.")
                    return
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(5)
    raise TimeoutError(f"Timed out waiting for vLLM health.\n{_log_tail(log_path)}")


def _stop_process(process: object) -> None:
    import subprocess

    if not isinstance(process, subprocess.Popen):
        return
    process.terminate()
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=20)


def _log_tail(path: Path, *, line_count: int = 160) -> str:
    if not path.exists():
        return "<log file not found>"
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-line_count:])


@app.local_entrypoint()
def main(
    model: str = MODEL_NAME,
    fresh_requests: int = 24,
    stale_requests: int = 24,
    concurrency: int = 8,
    static_context_repetitions: int = 80,
    max_tokens: int = 32,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.72,
    restart_after_warm: bool = False,
    storage_backend: str = "disk",
    enable_request_configs_hook: bool = True,
) -> None:
    zip_bytes = run_cloud_lmcache_freshness_probe.remote(
        model=model,
        fresh_requests=fresh_requests,
        stale_requests=stale_requests,
        concurrency=concurrency,
        static_context_repetitions=static_context_repetitions,
        max_tokens=max_tokens,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        restart_after_warm=restart_after_warm,
        storage_backend=storage_backend,
        enable_request_configs_hook=enable_request_configs_hook,
    )
    output_dir = Path("runs")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"modal_vllm_lmcache_freshness_{int(time.time())}.zip"
    output_path.write_bytes(zip_bytes)
    print(f"Wrote {output_path}")
