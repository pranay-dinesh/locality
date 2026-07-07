from __future__ import annotations

import hashlib
import io
import json
import math
import os
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from locality.policy_replay import _shareable_path_label
from locality.stale_kv_bench import RAW_PATH_PATTERN, SECRET_PATTERN

STALE_KV_LMCACHE_PATCH_CANDIDATE_SCHEMA = (
    "locality-stale-kv-lmcache-patch-candidate-check-v1"
)
STALE_KV_LMCACHE_PATCH_CANDIDATE_MANIFEST_SCHEMA = (
    "locality-stale-kv-lmcache-patch-candidate-manifest-v1"
)

LmcachePatchCandidateStatus = Literal["pass", "fail"]


@dataclass(frozen=True)
class StaleKvLmcachePatchCandidateReport:
    generated_at_utc: str
    status: LmcachePatchCandidateStatus
    lmcache_path: Path
    lmcache_commit: str | None
    patch_path: Path
    patch_sha256: str
    results: dict[str, Any]
    constraints: dict[str, Any]
    evidence: dict[str, Any]
    outputs: dict[str, Path]


def default_lmcache_patch_candidate_path() -> Path:
    return (
        Path(__file__).resolve().parents[2]
        / "patches"
        / "lmcache"
        / "locality_request_configs_hook.patch"
    )


def run_stale_kv_lmcache_patch_candidate_check(
    *,
    lmcache_path: Path,
    out_dir: Path,
    patch_path: Path | None = None,
) -> StaleKvLmcachePatchCandidateReport:
    """Apply the LMCache patch candidate to a temp source tree and prove lookup behavior."""

    report = profile_stale_kv_lmcache_patch_candidate_check(
        lmcache_path=lmcache_path,
        out_dir=out_dir,
        patch_path=patch_path,
    )
    write_stale_kv_lmcache_patch_candidate_report(report)
    _assert_lmcache_patch_candidate_artifacts_safe(report)
    return report


def profile_stale_kv_lmcache_patch_candidate_check(
    *,
    lmcache_path: Path,
    out_dir: Path,
    patch_path: Path | None = None,
) -> StaleKvLmcachePatchCandidateReport:
    resolved_lmcache = lmcache_path.expanduser().resolve()
    resolved_patch = (patch_path or default_lmcache_patch_candidate_path()).expanduser().resolve()
    if not (resolved_lmcache / "lmcache" / "v1" / "token_database.py").exists():
        raise ValueError(f"LMCache source checkout not found: {lmcache_path}")
    if not resolved_patch.exists():
        raise ValueError(f"LMCache patch candidate not found: {resolved_patch}")

    out_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    lmcache_commit = _git_commit(resolved_lmcache)
    patch_sha = hashlib.sha256(resolved_patch.read_bytes()).hexdigest()
    _check_patch_applies(lmcache_path=resolved_lmcache, patch_path=resolved_patch)
    probe_results = _run_patched_lmcache_probe(
        lmcache_path=resolved_lmcache,
        patch_path=resolved_patch,
    )
    status: LmcachePatchCandidateStatus = "pass" if _patch_probe_passed(probe_results) else "fail"
    return StaleKvLmcachePatchCandidateReport(
        generated_at_utc=generated_at,
        status=status,
        lmcache_path=resolved_lmcache,
        lmcache_commit=lmcache_commit,
        patch_path=resolved_patch,
        patch_sha256=patch_sha,
        results=probe_results,
        constraints={
            "metadata_only": True,
            "uses_model_kv_tensors": False,
            "uses_gpu": False,
            "applies_patch_to_temporary_lmcache_archive": True,
            "modifies_source_checkout": False,
            "host_python": _host_python(),
        },
        evidence={
            "patch_boundary": (
                "The patch candidate adds an optional "
                "LMCACHE_REQUEST_CONFIGS_HOOK=module:callable at LMCache "
                "TokenDatabase.process_tokens, the shared key-construction boundary "
                "for store/lookup/retrieve flows."
            ),
            "runtime_boundary": (
                "The proof applies the patch to a temporary archive of upstream LMCache "
                "and runs real LMCacheEngine.lookup plus StorageManager.batched_contains "
                "without monkeypatching those methods."
            ),
            "claim_boundary": (
                "This is a PR-shaped patch candidate and repeatable proof, not a "
                "merged upstream LMCache change and not a full tensor allocator/store "
                "exercise."
            ),
        },
        outputs={
            "json": out_dir / "stale_kv_lmcache_patch_candidate_report.json",
            "markdown": out_dir / "stale_kv_lmcache_patch_candidate_report.md",
            "manifest_json": out_dir / "manifest.json",
        },
    )


def write_stale_kv_lmcache_patch_candidate_report(
    report: StaleKvLmcachePatchCandidateReport,
) -> None:
    report.outputs["json"].write_text(
        json.dumps(stale_kv_lmcache_patch_candidate_report_to_dict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report.outputs["markdown"].write_text(
        render_stale_kv_lmcache_patch_candidate_markdown(report),
        encoding="utf-8",
    )
    report.outputs["manifest_json"].write_text(
        json.dumps(_manifest_payload(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def stale_kv_lmcache_patch_candidate_report_to_dict(
    report: StaleKvLmcachePatchCandidateReport,
) -> dict[str, Any]:
    return {
        "schema": STALE_KV_LMCACHE_PATCH_CANDIDATE_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "status": report.status,
        "source": {
            "lmcache": {
                "source_label": (
                    f"LMCache@{report.lmcache_commit}"
                    if report.lmcache_commit is not None
                    else "LMCache"
                ),
                "commit": report.lmcache_commit,
                "path": _shareable_path_label(report.lmcache_path),
            },
            "patch": {
                "path": _shareable_path_label(report.patch_path),
                "sha256": report.patch_sha256,
            },
        },
        "summary": {
            "baseline_untagged_stale_hit_tokens": _safe_int(
                report.results.get("baseline_untagged_stale_hit_tokens")
            ),
            "patched_fresh_hit_tokens": _safe_int(
                report.results.get("patched_fresh_hit_tokens")
            ),
            "patched_stale_hit_tokens": _safe_int(
                report.results.get("patched_stale_hit_tokens")
            ),
            "stale_denied": report.results.get("patched_stale_hit_tokens") == 0,
            "lmcache_engine_lookup_monkeypatched": bool(
                report.results.get("lmcache_engine_lookup_monkeypatched")
            ),
            "storage_manager_batched_contains_real_method": bool(
                report.results.get("storage_manager_batched_contains_real_method")
            ),
            "token_database_hook_loaded": bool(report.results.get("token_database_hook_loaded")),
            "benchmark_iterations": _safe_int(report.results.get("benchmark_iterations")),
            "baseline_key_construction_us_per_key": _safe_float(
                report.results.get("baseline_key_construction_us_per_key")
            ),
            "hooked_key_construction_us_per_key": _safe_float(
                report.results.get("hooked_key_construction_us_per_key")
            ),
            "hook_overhead_us_per_key": _safe_float(
                report.results.get("hook_overhead_us_per_key")
            ),
            "hook_overhead_pct": _safe_float(report.results.get("hook_overhead_pct")),
        },
        "results": report.results,
        "constraints": report.constraints,
        "evidence": report.evidence,
        "outputs": {
            key: _shareable_path_label(path, placeholder="<redacted-report-output>")
            for key, path in report.outputs.items()
        },
    }


def render_stale_kv_lmcache_patch_candidate_markdown(
    report: StaleKvLmcachePatchCandidateReport,
) -> str:
    payload = stale_kv_lmcache_patch_candidate_report_to_dict(report)
    summary = payload["summary"]
    lines = [
        "# Locality Stale KV LMCache Patch Candidate Check",
        "",
        f"Status: `{report.status}`",
        f"LMCache: `LMCache@{report.lmcache_commit or 'unknown'}`",
        f"Patch SHA-256: `{report.patch_sha256}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Baseline untagged stale hit tokens | {summary['baseline_untagged_stale_hit_tokens']} |",
        f"| Patched fresh capability hit tokens | {summary['patched_fresh_hit_tokens']} |",
        f"| Patched stale capability hit tokens | {summary['patched_stale_hit_tokens']} |",
        f"| TokenDatabase hook loaded | {summary['token_database_hook_loaded']} |",
        f"| LMCacheEngine.lookup monkeypatched | {summary['lmcache_engine_lookup_monkeypatched']} |",
        f"| Real StorageManager.batched_contains | {summary['storage_manager_batched_contains_real_method']} |",
        f"| Benchmark iterations | {summary['benchmark_iterations']} |",
        (
            "| Baseline key construction us/key | "
            f"{summary['baseline_key_construction_us_per_key']:.3f} |"
        ),
        (
            "| Hooked key construction us/key | "
            f"{summary['hooked_key_construction_us_per_key']:.3f} |"
        ),
        f"| Hook overhead us/key | {summary['hook_overhead_us_per_key']:.3f} |",
        f"| Hook overhead pct | {summary['hook_overhead_pct']:.2f} |",
        "",
        "## Boundary",
        "",
        str(report.evidence["patch_boundary"]),
        "",
        str(report.evidence["runtime_boundary"]),
        "",
        str(report.evidence["claim_boundary"]),
        "",
    ]
    return "\n".join(lines)


def _check_patch_applies(*, lmcache_path: Path, patch_path: Path) -> None:
    subprocess.run(
        ["git", "-C", str(lmcache_path), "apply", "--check", str(patch_path)],
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )


def _run_patched_lmcache_probe(*, lmcache_path: Path, patch_path: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="locality-lmcache-patch-") as tmp:
        patched_root = Path(tmp) / "lmcache-patched"
        patched_root.mkdir()
        archive = subprocess.run(
            ["git", "-C", str(lmcache_path), "archive", "--format=tar", "HEAD"],
            check=True,
            capture_output=True,
            timeout=60,
        ).stdout
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
            tar.extractall(patched_root, filter="data")
        subprocess.run(
            ["git", "apply", str(patch_path)],
            cwd=patched_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=20,
        )
        _write_probe_hook_module(patched_root)
        env = os.environ.copy()
        env["LMCACHE_REQUEST_CONFIGS_HOOK"] = "locality_lmcache_capability_hook:inject"
        env["PYTHONPATH"] = str(patched_root) + os.pathsep + env.get("PYTHONPATH", "")
        result = subprocess.run(
            [sys.executable, "-c", _PATCHED_LMCACHE_PROBE],
            check=True,
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
        )
        payload = json.loads(result.stdout.splitlines()[-1])
        if not isinstance(payload, dict):
            raise ValueError("LMCache patch candidate probe did not emit a JSON object")
        return payload


def _write_probe_hook_module(root: Path) -> None:
    (root / "locality_lmcache_capability_hook.py").write_text(
        "\n".join(
            [
                'CAPABILITY_TAG_KEY = "lmcache.tag.locality_capability"',
                'LOCALITY_EXPECTED_KEY = "locality.expected_capability"',
                "",
                "def inject(request_configs, context):",
                "    configs = dict(request_configs or {})",
                "    expected = configs.pop(LOCALITY_EXPECTED_KEY, None)",
                "    if expected:",
                "        configs[CAPABILITY_TAG_KEY] = expected",
                "    return configs",
                "",
            ]
        ),
        encoding="utf-8",
    )


def _patch_probe_passed(results: dict[str, Any]) -> bool:
    return (
        results.get("lmcache_engine_lookup_monkeypatched") is False
        and results.get("token_database_hook_loaded") is True
        and results.get("storage_manager_batched_contains_real_method") is True
        and results.get("baseline_untagged_stale_hit_tokens") == 256
        and results.get("patched_fresh_hit_tokens") == 256
        and results.get("patched_stale_hit_tokens") == 0
        and results.get("stored_key_capability_tag_present") is True
        and results.get("stored_key_equals_stale_expected_key") is False
    )


def _manifest_payload(report: StaleKvLmcachePatchCandidateReport) -> dict[str, Any]:
    artifact_keys = ("json", "markdown")
    return {
        "schema": STALE_KV_LMCACHE_PATCH_CANDIDATE_MANIFEST_SCHEMA,
        "generated_at_utc": report.generated_at_utc,
        "lmcache": {
            "commit": report.lmcache_commit,
        },
        "patch": {
            "sha256": report.patch_sha256,
        },
        "artifacts": {
            report.outputs[key].name: _artifact_metadata(report.outputs[key])
            for key in artifact_keys
        },
        "privacy": {
            "contains_raw_lmcache_key": False,
            "contains_raw_kv_tensors": False,
            "contains_private_source_text": False,
            "contains_tool_results": False,
            "contains_local_absolute_paths": False,
            "contains_credentials": False,
        },
    }


def _artifact_metadata(path: Path) -> dict[str, Any]:
    payload = path.read_bytes()
    return {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "size_bytes": len(payload),
    }


def _git_commit(path: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return None
    commit = result.stdout.strip()
    return commit or None


def _safe_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(0, value)
    return 0


def _safe_float(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    as_float = float(value)
    if not math.isfinite(as_float):
        return 0.0
    return as_float


def _host_python() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"


def _assert_lmcache_patch_candidate_artifacts_safe(
    report: StaleKvLmcachePatchCandidateReport,
) -> None:
    serialized = "\n".join(
        path.read_text(encoding="utf-8")
        for path in report.outputs.values()
        if path.is_file()
    )
    if RAW_PATH_PATTERN.search(serialized):
        raise ValueError("LMCache patch candidate artifact contains a local absolute path")
    if SECRET_PATTERN.search(serialized):
        raise ValueError("LMCache patch candidate artifact contains a credential-looking value")


_PATCHED_LMCACHE_PROBE = r"""
import json
import os
import sys
import time
import types

numba = types.ModuleType("numba")

def njit(*args, **kwargs):
    if args and callable(args[0]) and len(args) == 1 and not kwargs:
        return args[0]
    def decorator(fn):
        return fn
    return decorator

numba.njit = njit
sys.modules["numba"] = numba

import torch
from lmcache.v1 import token_database as token_database_module
from lmcache.v1.cache_engine import LMCacheEngine
from lmcache.v1.metadata import LMCacheMetadata
from lmcache.v1.storage_backend.storage_manager import StorageManager
from lmcache.v1.token_database import ChunkedTokenDatabase, _load_request_configs_hook

CAPABILITY_TAG_KEY = "lmcache.tag.locality_capability"
LOCALITY_EXPECTED_KEY = "locality.expected_capability"
FRESH_CAPABILITY = "kvc-v1-111111111111111111111111"
STALE_CAPABILITY = "kvc-v1-222222222222222222222222"
TOKENS = 256
HASHES = [0x2B763DD00AFA89C8]
OFFSETS = [TOKENS]

metadata = LMCacheMetadata(
    model_name="qwen-coder",
    world_size=1,
    local_world_size=1,
    worker_id=0,
    local_worker_id=0,
    kv_dtype=torch.bfloat16,
    kv_shape=(1, 2, TOKENS, 1, 64),
    use_mla=False,
    role="worker",
    chunk_size=TOKENS,
)

def key_for(request_configs):
    db = ChunkedTokenDatabase(None, metadata)
    return list(
        db.process_tokens(
            hashes=HASHES,
            offsets=OFFSETS,
            request_configs=request_configs,
        )
    )[0][2]

class Backend:
    def __init__(self, keys):
        self.keys = set(keys)

    def batched_contains(self, keys, pin=False):
        hit_count = 0
        for key in keys:
            if key not in self.keys:
                break
            hit_count += 1
        return hit_count

class SyntheticStorage:
    def __init__(self, backend):
        self.backend = backend

    def get_active_storage_backends(self, search_range=None):
        if search_range is not None and "LocalCPUBackend" not in search_range:
            return []
        return [("LocalCPUBackend", self.backend)]

    def batched_contains(self, keys, search_range=None, pin=False):
        return StorageManager.batched_contains(self, keys, search_range, pin)

    def touch_cache(self):
        pass

class Stats:
    def on_lookup_request(self, tokens):
        return "lookup"

    def on_lookup_finished(self, handle, hit_tokens):
        pass

class Engine:
    def __init__(self, stored_keys):
        self.token_database = ChunkedTokenDatabase(None, metadata)
        self.storage_manager = SyntheticStorage(Backend(stored_keys))
        self.stats_monitor = Stats()
        self.retrieve_locations = ["LocalCPUBackend"]
        self.use_layerwise = False
        self.num_layers = 1
        self.lookup_pins = {}

    def is_healthy(self):
        return True

def has_capability_tag(key):
    tags = getattr(key, "tags", None)
    return isinstance(tags, tuple) and any(
        isinstance(item, tuple)
        and item[0] == "locality_capability"
        for item in tags
    )

def reset_request_configs_hook(hook_path):
    if hook_path is None:
        os.environ.pop("LMCACHE_REQUEST_CONFIGS_HOOK", None)
    else:
        os.environ["LMCACHE_REQUEST_CONFIGS_HOOK"] = hook_path
    token_database_module._REQUEST_CONFIGS_HOOK = None
    token_database_module._REQUEST_CONFIGS_HOOK_LOADED = False

def bench_key_construction(request_configs, hook_path, iterations):
    reset_request_configs_hook(hook_path)
    db = ChunkedTokenDatabase(None, metadata)
    for _ in range(50):
        list(
            db.process_tokens(
                hashes=HASHES,
                offsets=OFFSETS,
                request_configs=request_configs,
            )
        )
    start = time.perf_counter()
    last_key = None
    for _ in range(iterations):
        last_key = list(
            db.process_tokens(
                hashes=HASHES,
                offsets=OFFSETS,
                request_configs=request_configs,
            )
        )[0][2]
    elapsed = time.perf_counter() - start
    return (elapsed * 1_000_000.0 / iterations), last_key

untagged_key = key_for(None)
baseline_tokens = LMCacheEngine.lookup(
    Engine([type(untagged_key).from_string(untagged_key.to_string())]),
    hashes=HASHES,
    offsets=OFFSETS,
    request_configs=None,
)

stored_key = key_for({LOCALITY_EXPECTED_KEY: FRESH_CAPABILITY})
restored_key = type(stored_key).from_string(stored_key.to_string())
fresh_tokens = LMCacheEngine.lookup(
    Engine([restored_key]),
    hashes=HASHES,
    offsets=OFFSETS,
    request_configs={LOCALITY_EXPECTED_KEY: FRESH_CAPABILITY},
)
stale_tokens = LMCacheEngine.lookup(
    Engine([restored_key]),
    hashes=HASHES,
    offsets=OFFSETS,
    request_configs={
        LOCALITY_EXPECTED_KEY: STALE_CAPABILITY,
        CAPABILITY_TAG_KEY: FRESH_CAPABILITY,
    },
)
stale_expected_key = key_for({LOCALITY_EXPECTED_KEY: STALE_CAPABILITY})

hook_path = os.environ["LMCACHE_REQUEST_CONFIGS_HOOK"]
benchmark_iterations = 2000
baseline_key_us, baseline_bench_key = bench_key_construction(
    None,
    None,
    benchmark_iterations,
)
hooked_key_us, hooked_bench_key = bench_key_construction(
    {LOCALITY_EXPECTED_KEY: FRESH_CAPABILITY},
    hook_path,
    benchmark_iterations,
)
reset_request_configs_hook(hook_path)
hook_overhead_us = hooked_key_us - baseline_key_us
hook_overhead_pct = (
    hook_overhead_us / baseline_key_us * 100.0
    if baseline_key_us > 0.0
    else 0.0
)

print(json.dumps({
    "lmcache_engine_lookup_monkeypatched": LMCacheEngine.lookup.__module__ != "lmcache.v1.cache_engine",
    "token_database_hook_loaded": _load_request_configs_hook() is not None,
    "storage_manager_batched_contains_real_method": StorageManager.batched_contains.__module__ == "lmcache.v1.storage_backend.storage_manager",
    "baseline_untagged_stale_hit_tokens": int(baseline_tokens),
    "patched_fresh_hit_tokens": int(fresh_tokens),
    "patched_stale_hit_tokens": int(stale_tokens),
    "stored_key_capability_tag_present": has_capability_tag(stored_key),
    "stale_expected_key_capability_tag_present": has_capability_tag(stale_expected_key),
    "stored_key_equals_stale_expected_key": stored_key == stale_expected_key,
    "benchmark_iterations": benchmark_iterations,
    "baseline_key_construction_us_per_key": round(baseline_key_us, 6),
    "hooked_key_construction_us_per_key": round(hooked_key_us, 6),
    "hook_overhead_us_per_key": round(hook_overhead_us, 6),
    "hook_overhead_pct": round(hook_overhead_pct, 6),
    "baseline_benchmark_key_capability_tag_present": has_capability_tag(baseline_bench_key),
    "hooked_benchmark_key_capability_tag_present": has_capability_tag(hooked_bench_key),
}))
"""
