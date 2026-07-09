from __future__ import annotations

import io
import json
import os
import subprocess
import tarfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from locality.cli import app
from locality.stale_kv_lmcache_patch_candidate import (
    run_stale_kv_lmcache_patch_candidate_check,
)

PATCH_PATH = Path("patches") / "lmcache" / "locality_request_configs_hook.patch"
PR_PATCH_PATH = (
    Path("patches")
    / "lmcache"
    / "0001-add-request-configs-hook-for-cache-keys.patch"
)


def test_lmcache_request_configs_hook_patch_blocks_stale_lookup_without_monkeypatch(
    tmp_path: Path,
) -> None:
    lmcache_path = _lmcache_source_or_skip()
    patched_root = _export_patched_lmcache(lmcache_path, tmp_path)
    _write_locality_hook(patched_root)

    env = os.environ.copy()
    env["LMCACHE_REQUEST_CONFIGS_HOOK"] = "locality_lmcache_capability_hook:inject"
    env["PYTHONPATH"] = str(patched_root) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        ["python", "-c", _PATCHED_LMCACHE_PROBE],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    payload = json.loads(result.stdout.splitlines()[-1])

    assert payload["lmcache_engine_lookup_monkeypatched"] is False
    assert payload["token_database_hook_loaded"] is True
    assert payload["baseline_untagged_stale_hit_tokens"] == 256
    assert payload["patched_fresh_hit_tokens"] == 256
    assert payload["patched_stale_hit_tokens"] == 0
    assert payload["stored_key_capability_tag_present"] is True
    assert payload["stored_key_equals_stale_expected_key"] is False
    assert payload["storage_manager_batched_contains_real_method"] is True


def test_lmcache_request_configs_hook_patch_applies_to_upstream_checkout(tmp_path: Path) -> None:
    lmcache_path = _lmcache_source_or_skip()
    _assert_patch_applies_to_lmcache_base(lmcache_path, PATCH_PATH, tmp_path)


def test_lmcache_pr_patch_applies_to_upstream_checkout(tmp_path: Path) -> None:
    lmcache_path = _lmcache_source_or_skip()
    patch_text = PR_PATCH_PATH.read_text(encoding="utf-8")
    _assert_patch_applies_to_lmcache_base(lmcache_path, PR_PATCH_PATH, tmp_path)
    assert "test_request_configs_hook_blocks_stale_local_cpu_storage" in patch_text
    assert "test_request_configs_hook_blocks_stale_local_disk_restart" in patch_text
    assert "test_request_configs_hook_is_opt_in" in patch_text
    assert "LMCacheEngineBuilder" in patch_text
    assert "LocalCPUBackend" in patch_text
    assert "LocalDiskBackend" in patch_text
    assert "_LOCAL_DISK_METADATA_SCHEMA" in patch_text
    assert "_load_metadata_sidecars" in patch_text
    assert "RedisConnector" in patch_text
    assert "test_redis_connector_exposes_sync_batched_contains_prefix_path" in patch_text
    assert "test_redis_connector_sync_batched_contains_after_put" in patch_text
    assert "PinMemoryAllocator" in patch_text
    assert "def is_pinned" in patch_text
    assert "def unpin" in patch_text
    assert "sync_batched_contains" in patch_text


def test_lmcache_patch_candidate_report_writes_repeatable_evidence(tmp_path: Path) -> None:
    lmcache_path = _lmcache_source_or_skip()

    report = run_stale_kv_lmcache_patch_candidate_check(
        lmcache_path=lmcache_path,
        out_dir=tmp_path / "patch-candidate",
    )
    payload = json.loads(
        (tmp_path / "patch-candidate" / "stale_kv_lmcache_patch_candidate_report.json").read_text(
            encoding="utf-8"
        )
    )
    manifest = json.loads((tmp_path / "patch-candidate" / "manifest.json").read_text(encoding="utf-8"))

    assert report.status == "pass"
    assert payload["summary"]["baseline_untagged_stale_hit_tokens"] == 256
    assert payload["summary"]["patched_fresh_hit_tokens"] == 256
    assert payload["summary"]["patched_stale_hit_tokens"] == 0
    assert payload["summary"]["lmcache_engine_lookup_monkeypatched"] is False
    assert payload["summary"]["lmcache_engine_store_monkeypatched"] is False
    assert payload["summary"]["storage_manager_batched_contains_real_method"] is True
    assert payload["summary"]["store_path_stored_key_capability_tag_present"] is True
    assert payload["summary"]["store_path_fresh_lookup_hit_tokens"] == 256
    assert payload["summary"]["store_path_stale_lookup_hit_tokens"] == 0
    assert payload["summary"]["store_path_fresh_retrieve_tokens"] == 256
    assert payload["summary"]["store_path_stale_retrieve_tokens"] == 0
    assert payload["summary"]["benchmark_iterations"] == 2000
    assert payload["summary"]["baseline_key_construction_us_per_key"] > 0.0
    assert payload["summary"]["hooked_key_construction_us_per_key"] > 0.0
    assert payload["results"]["baseline_benchmark_key_capability_tag_present"] is False
    assert payload["results"]["hooked_benchmark_key_capability_tag_present"] is True
    assert payload["results"]["lmcache_engine_retrieve_monkeypatched"] is False
    assert payload["results"]["store_path_stored_key_count"] == 1
    assert payload["results"]["store_path_batched_put_count"] == 1
    assert payload["results"]["store_path_from_gpu_calls"] == 1
    assert payload["results"]["store_path_to_gpu_calls"] == 1
    assert payload["constraints"]["modifies_source_checkout"] is False
    assert payload["source"]["patch"]["sha256"]
    assert payload["source"]["lmcache"]["commit"]
    assert payload["source"]["lmcache"]["ref"] is None
    assert manifest["privacy"]["contains_raw_kv_tensors"] is False
    assert not (lmcache_path / "locality_lmcache_capability_hook.py").exists()


def test_lmcache_patch_candidate_cli_writes_report(tmp_path: Path) -> None:
    lmcache_path = _lmcache_source_or_skip()
    base_ref = _lmcache_patch_base_ref(lmcache_path, PATCH_PATH)
    out = tmp_path / "cli-patch-candidate"

    result = CliRunner().invoke(
        app,
        [
            "stale-kv-lmcache-patch-candidate-check",
            "--lmcache-path",
            str(lmcache_path),
            "--lmcache-ref",
            base_ref,
            "--out",
            str(out),
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "LMCache Patch Candidate Proof" in result.output
    assert "LMCache Ref" in result.output
    assert "Patched Stale Hit Tokens" in result.output
    payload = json.loads(
        (out / "stale_kv_lmcache_patch_candidate_report.json").read_text(
            encoding="utf-8"
        )
    )
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert payload["source"]["lmcache"]["ref"] == base_ref
    assert payload["constraints"]["requested_lmcache_ref"] == base_ref
    assert manifest["lmcache"]["ref"] == base_ref
    assert (out / "stale_kv_lmcache_patch_candidate_report.json").exists()
    assert (out / "manifest.json").exists()


def _export_patched_lmcache(lmcache_path: Path, tmp_path: Path) -> Path:
    base_ref = _lmcache_patch_base_ref(lmcache_path, PATCH_PATH)
    archive = subprocess.run(
        ["git", "-C", str(lmcache_path), "archive", "--format=tar", base_ref],
        check=True,
        capture_output=True,
        timeout=60,
    ).stdout
    patched_root = tmp_path / "lmcache-patched"
    patched_root.mkdir()
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
        tar.extractall(patched_root, filter="data")
    subprocess.run(
        ["git", "apply", str(PATCH_PATH.resolve())],
        cwd=patched_root,
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    return patched_root


def _assert_patch_applies_to_lmcache_base(
    lmcache_path: Path,
    patch_path: Path,
    tmp_path: Path,
) -> None:
    base_ref = _lmcache_patch_base_ref(lmcache_path, patch_path)
    check_root = tmp_path / "p"
    check_root.mkdir()
    archive = subprocess.run(
        [
            "git",
            "-C",
            str(lmcache_path),
            "archive",
            "--format=tar",
            base_ref,
            "lmcache/v1/token_database.py",
            "lmcache/v1/storage_backend/local_disk_backend.py",
            "lmcache/v1/storage_backend/connector/redis_connector.py",
        ],
        check=True,
        capture_output=True,
        timeout=60,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
        tar.extractall(check_root, filter="data")
    (check_root / "tests" / "v1").mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        ["git", "apply", "--check", str(patch_path.resolve())],
        cwd=check_root,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr


def _lmcache_patch_base_ref(lmcache_path: Path, patch_path: Path) -> str:
    direct = subprocess.run(
        ["git", "-C", str(lmcache_path), "apply", "--check", str(patch_path.resolve())],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if direct.returncode == 0:
        return "HEAD"
    reverse = subprocess.run(
        [
            "git",
            "-C",
            str(lmcache_path),
            "apply",
            "--reverse",
            "--check",
            str(patch_path.resolve()),
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if reverse.returncode == 0:
        parent = subprocess.run(
            ["git", "-C", str(lmcache_path), "rev-parse", "--verify", "HEAD^"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        if parent:
            return parent
    raise AssertionError(direct.stderr)


def _write_locality_hook(patched_root: Path) -> None:
    (patched_root / "locality_lmcache_capability_hook.py").write_text(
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


def _lmcache_source_or_skip() -> Path:
    env_path = os.environ.get("LOCALITY_LMCACHE_UPSTREAM_PATH")
    candidates = []
    if env_path:
        candidates.append(Path(env_path))
    candidates.append(Path.cwd().parent / "external" / "LMCache")
    candidates.append(Path.cwd().parent.parent / "external" / "LMCache")
    for candidate in candidates:
        if (candidate / "lmcache" / "v1" / "token_database.py").exists():
            return candidate
    pytest.skip("upstream LMCache checkout not available")
    raise AssertionError("unreachable after pytest.skip")


_PATCHED_LMCACHE_PROBE = r"""
import json
import sys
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
}))
"""
