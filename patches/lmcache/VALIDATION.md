# LMCache Request Configs Hook Validation

This directory carries two forms of the same LMCache patch candidate:

- `locality_request_configs_hook.patch` is the source-only hook patch used by
  Locality's repeatable patch-candidate proof.
- `0001-add-request-configs-hook-for-cache-keys.patch` is the PR-shaped
  `git format-patch` export from external LMCache branch
  `codex/locality-request-configs-hook` at commit `a433f057`.

The patch adds optional `LMCACHE_REQUEST_CONFIGS_HOOK=module:callable` support at
`lmcache.v1.token_database.ChunkedTokenDatabase.process_tokens`, the shared
cache-key construction boundary reached by store/lookup/retrieve paths. The
Locality hook injects a source-freshness capability into `request_configs`, which
LMCache already folds into `CacheEngineKey` identity and serialization.

Current correctness metrics:

- Untagged baseline stale lookup: `256` tokens reused.
- Patched fresh capability lookup: `256` tokens reused.
- Patched stale capability lookup: `0` tokens reused.
- Real `LMCacheEngine.store` path stored one capability-tagged key.
- Store-path fresh lookup: `256` tokens reused.
- Store-path stale lookup: `0` tokens reused.
- Store-path fresh retrieve: `256` tokens reused.
- Store-path stale retrieve: `0` tokens reused.
- `LMCacheEngine.lookup` monkeypatching in the patch-candidate proof: `False`.
- `LMCacheEngine.store` monkeypatching in the patch-candidate proof: `False`.
- `LMCacheEngine.retrieve` monkeypatching in the patch-candidate proof: `False`.
- `StorageManager.batched_contains` real-method path exercised: `True`.
- GPU/model KV tensors used: `False`.

Current local key-boundary overhead sample, measured by
`locality stale-kv-lmcache-patch-candidate-check` against upstream LMCache
commit `2ef005d9` on this Windows host:

- Benchmark iterations: `2000`.
- Baseline key construction: `1.5163` us/key.
- Hooked capability key construction: `3.32685` us/key.
- Added hook overhead: `1.81055` us/key.
- Relative hook overhead at this synthetic one-chunk boundary: `119.40579%`.

These are microbenchmarks for `ChunkedTokenDatabase.process_tokens` key
construction only. They are useful because this is the exact boundary touched by
the patch, but they are not prefill/decode throughput or end-to-end serving
latency metrics.

Supported-Python upstream test validation:

```powershell
$old=$env:PYTHONPATH; $env:PYTHONPATH="$PWD;$old"; try {
  python -m uv run --no-project --python 3.12 `
    --with pytest --with torch --with numba --with redis --with requests `
    --with prometheus-client --with py-cpuinfo --with sortedcontainers `
    --with aiohttp --with aiofile --with aiofiles --with pyzmq --with msgspec `
    --with transformers --with pyyaml --with numpy --with psutil `
    python -m pytest tests\v1\test_request_configs_hook.py -q
} finally { $env:PYTHONPATH=$old }
```

Result on July 7, 2026:

```text
Python 3.12.13
numba 0.66.0
tests/v1/test_request_configs_hook.py::test_request_configs_hook_blocks_stale_lookup_without_engine_monkeypatch PASSED
1 passed in 0.87s
```

Host caveat: a normal editable LMCache project install was not used on this
Windows machine because the native storage extension failed to compile on
POSIX/GCC-specific C/C++ symbols (`unistd.h`, `__builtin_popcount`,
`__builtin_ctz`, and `__builtin_clz`). The validation therefore uses
`uv run --no-project` with `PYTHONPATH=$PWD` to exercise the upstream pure-Python
key, store, lookup, and retrieve boundaries without building that extension.
This is not a throughput benchmark and not an end-to-end model-serving run.
