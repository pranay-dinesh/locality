# Add request-configs hook support for freshness-tagged cache keys

## Summary

This patch adds an optional `LMCACHE_REQUEST_CONFIGS_HOOK=module:callable`
extension point at LMCache cache-key construction time. The hook receives
per-request `request_configs` plus key-construction context and returns updated
configs before LMCache converts `lmcache.tag.*` entries into `CacheEngineKey`
tags.

The motivating use case is source-freshness metadata for KV cache reuse:
applications can attach a freshness capability to a request, have that
capability become part of the LMCache key identity, and prevent stale source
data from reusing persisted KV blocks.

## Patch Contents

- Adds request-config hook loading and invocation in
  `lmcache.v1.token_database.ChunkedTokenDatabase.process_tokens`.
- Preserves existing key behavior when the hook env var is unset.
- Persists and reloads local disk key metadata sidecars so tagged cache keys
  survive LMCache restart/reload boundaries.
- Adds a sync `RedisConnector.batched_contains()` surface matching
  `RemoteBackend.batched_contains()` expectations, implemented on the existing
  async Redis metadata-prefix path.
- Adds upstream-shaped tests covering:
  - opt-in behavior when `LMCACHE_REQUEST_CONFIGS_HOOK` is unset,
  - no engine monkeypatching for lookup/store/retrieve,
  - real `LocalCPUBackend`,
  - real `LocalDiskBackend` restart/reload under `LRU` and `LFU`,
  - Redis connector sync batched-prefix contains behavior,
  - mocked-Redis `RedisConnector.put()` plus fresh/stale sync contains.

## Local Validation

```powershell
$old=$env:PYTHONPATH; $env:PYTHONPATH="$PWD;$old"; try {
  python -m uv run --no-project --python 3.12 `
    --with-requirements requirements\common.txt `
    --with-requirements requirements\test.txt `
    python -m pytest tests\v1\test_request_configs_hook.py -q
} finally { $env:PYTHONPATH=$old }
```

Result:

```text
7 passed in 8.61s
```

Latest upstream compatibility:

- Fetched `LMCache/LMCache` `origin/dev` at `495cc9a8` on July 8, 2026.
- Re-exported this patch from external LMCache branch
  `codex/locality-request-configs-hook-origin-dev` at commit `d5e9ab65`, whose
  parent is `495cc9a8`.
- This patch applies cleanly to that commit through Locality's ref-targeted
  archive checker.
- Locality's checker now supports ref-targeted validation:
  `locality stale-kv-lmcache-patch-candidate-check --lmcache-path ..\external\LMCache --lmcache-ref origin/dev --patch patches\lmcache\0001-add-request-configs-hook-for-cache-keys.patch --strict`.
- That ref-targeted check passed with `LMCache@495cc9a8`, patched fresh/stale
  lookup tokens `256/0`, patched fresh/stale retrieve tokens `256/0`, and
  store-path fresh/stale retrieve tokens `256/0`.
- The same request-config hook test file passes there: `7 passed in 8.61s`.
- The test shim includes `is_pinned=False` and `unpin()` on its synthetic memory
  object to match the current LMCache retrieve cleanup interface.

The Locality patch-candidate proof also applies this patch to a temporary
archive of upstream LMCache and verifies fresh-vs-stale behavior without
monkeypatching `LMCacheEngine.lookup`, `LMCacheEngine.store`,
`LMCacheEngine.retrieve`, or `StorageManager.batched_contains`.

Current synthetic key-boundary sample from the ref-targeted checker:

- Baseline key construction: `1.03225` us/key.
- Hooked capability key construction: `1.8066` us/key.
- Added hook overhead: `0.77435` us/key.

These are key-construction microbenchmarks only, not serving throughput claims.

## Modal vLLM/LMCache Evidence

The patch has also been exercised under real vLLM + LMCache traffic on Modal L4
with `Qwen/Qwen2.5-1.5B-Instruct`.

These Modal artifacts were generated from the runtime-equivalent
`41acdd0a85e59022bde3ebbdacb39fbc9f1fd585` patch source; the current
`d5e9ab65` re-export adds the opt-in regression test only.

Direct Redis restart heavy run:

- Modal run: `https://modal.com/apps/lootcopper/main/ap-mmoU14bYc3uxGJ9A8KJBCl`
- Storage backend: `redis://127.0.0.1:6379`
- Restart boundary: stop vLLM after warm store, keep Redis alive, restart vLLM
- Fresh requests: `256/256` OK
- Stale requests with `lmcache.skip_save=true`: `256/256` OK
- Concurrency: `32`
- Fresh LMCache hit tokens: `786432`
- Stale LMCache hit tokens: `0`
- Fresh-after-stale hit tokens: `12288`
- Redis artifacts: `12` `kv_bytes` keys and `12` `metadata` keys, all under
  `locality_capability%kvc-v1-modal-fresh`; no stale-capability Redis key
  created.

Direct Redis restart long-context run:

- Modal run: `https://modal.com/apps/lootcopper/main/ap-tkXsUx0MNnHFBF4qLBvDEc`
- Storage backend: `redis://127.0.0.1:6379`
- Restart boundary: stop vLLM after warm store, keep Redis alive, restart vLLM
- Static context repetitions: `160`
- Max model length: `8192`
- Fresh requests: `64/64` OK
- Stale requests with `lmcache.skip_save=true`: `64/64` OK
- Concurrency: `16`
- Fresh LMCache hit tokens: `393216`
- Stale LMCache hit tokens: `0`
- Fresh-after-stale hit tokens: `24576`
- Redis artifacts: `24` `kv_bytes` keys and `24` `metadata` keys, all under
  `locality_capability%kvc-v1-modal-fresh`; no stale-capability Redis key
  created.

Direct Redis restart current-upstream heavy run:

- Modal run: `https://modal.com/apps/lootcopper/main/ap-ZDVX73VwIpbPobrSQIU8I4`
- LMCache base: upstream `origin/dev` commit `495cc9a8`
- Patch source: `41acdd0a85e59022bde3ebbdacb39fbc9f1fd585`
- Storage backend: `redis://127.0.0.1:6379`
- Restart boundary: stop vLLM after warm store, keep Redis alive, restart vLLM
- Fresh requests: `256/256` OK
- Stale requests with `lmcache.skip_save=true`: `256/256` OK
- Concurrency: `32`
- Fresh LMCache hit tokens: `786432`
- Stale LMCache hit tokens: `0`
- Fresh-after-stale hit tokens: `12288`
- Redis artifacts: `12` `kv_bytes` keys and `12` `metadata` keys, all under
  `locality_capability%kvc-v1-modal-fresh`; no stale-capability Redis key
  created.

Direct Redis restart current-upstream long-context run:

- Modal run: `https://modal.com/apps/lootcopper/main/ap-mb8mo4mQRlbwuxX2Wlsp1q`
- LMCache base: upstream `origin/dev` commit `495cc9a8`
- Patch source: `41acdd0a85e59022bde3ebbdacb39fbc9f1fd585`
- Storage backend: `redis://127.0.0.1:6379`
- Restart boundary: stop vLLM after warm store, keep Redis alive, restart vLLM
- Static context repetitions: `160`
- Max model length: `8192`
- Fresh requests: `128/128` OK
- Stale requests with `lmcache.skip_save=true`: `128/128` OK
- Concurrency: `16`
- Fresh LMCache hit tokens: `786432`
- Stale LMCache hit tokens: `0`
- Fresh-after-stale hit tokens: `24576`
- Redis artifacts: `24` `kv_bytes` keys and `24` `metadata` keys, all under
  `locality_capability%kvc-v1-modal-fresh`; no stale-capability Redis key
  created.

Hook-disabled negative control:

- Modal run: `https://modal.com/apps/lootcopper/main/ap-LvzE7M7P0O8HqucffALLoB`
- LMCache base: upstream `origin/dev` commit `495cc9a8`
- Patch source: `41acdd0a85e59022bde3ebbdacb39fbc9f1fd585`
- Storage backend: `redis://127.0.0.1:6379`
- Restart boundary: stop vLLM after warm store, keep Redis alive, restart vLLM
- Request-config hook: disabled
- Fresh requests: `16/16` OK
- Stale requests with `lmcache.skip_save=true`: `16/16` OK
- Concurrency: `8`
- Fresh LMCache hit tokens: `49152`
- Stale LMCache hit tokens: `49152`
- Redis artifacts: `12` `kv_bytes` keys and `12` `metadata` keys, with no
  `locality_capability%...` tag in the Redis keys.

The hook-disabled control intentionally reproduces unsafe stale reuse. The
normal freshness verifier fails that artifact on stale blocking; the Locality
dossier treats it as a negative control proving the hook is carrying the safety
condition.

Matched hook-effect control pair:

- Hook-enabled run: `https://modal.com/apps/lootcopper/main/ap-kRzGvqH7ZWkjb51DtH2gi7`
- Hook-enabled artifact: `runs/modal_vllm_lmcache_freshness_1783563713.zip`
- Hook-disabled run: `https://modal.com/apps/lootcopper/main/ap-LvzE7M7P0O8HqucffALLoB`
- Hook-disabled artifact: `runs/modal_vllm_lmcache_freshness_1783562493.zip`
- Matched workload: direct Redis restart, 16 fresh requests, 16 stale requests,
  concurrency `8`, static context repetitions `80`, max model length `4096`.
- Hook enabled: fresh/stale LMCache hit tokens `49152/0`.
- Hook disabled: fresh/stale LMCache hit tokens `49152/49152`.
- Stale-hit delta isolated by the hook: `49152` tokens.

Machine-check command:

```powershell
locality stale-kv-lmcache-modal-negative-control-check `
  --evidence runs\modal_vllm_lmcache_freshness_1783562493.zip `
  --out reports\stale_kv_lmcache_modal_negative_control_redis `
  --require-restart `
  --min-fresh-requests 16 `
  --min-stale-requests 16 `
  --min-concurrency 8 `
  --min-stale-hit-tokens 49152 `
  --strict

locality stale-kv-lmcache-modal-hook-effect-check `
  --hook-enabled-evidence runs\modal_vllm_lmcache_freshness_1783563713.zip `
  --hook-disabled-evidence runs\modal_vllm_lmcache_freshness_1783562493.zip `
  --out reports\stale_kv_lmcache_modal_hook_effect_redis `
  --require-restart `
  --min-fresh-requests 16 `
  --min-stale-requests 16 `
  --min-concurrency 8 `
  --min-hook-disabled-stale-hit-tokens 49152 `
  --strict

locality stale-kv-lmcache-modal-evidence-check `
  --evidence runs\modal_vllm_lmcache_freshness_1783553265.zip `
  --out reports\stale_kv_lmcache_modal_evidence_redis_heavy `
  --require-restart `
  --min-fresh-requests 256 `
  --min-stale-requests 256 `
  --min-concurrency 32 `
  --strict

locality stale-kv-lmcache-modal-evidence-check `
  --evidence runs\modal_vllm_lmcache_freshness_1783555556.zip `
  --out reports\stale_kv_lmcache_modal_evidence_redis_long_context `
  --require-restart `
  --min-fresh-requests 64 `
  --min-stale-requests 64 `
  --min-concurrency 16 `
  --strict

locality stale-kv-lmcache-modal-evidence-check `
  --evidence runs\modal_vllm_lmcache_freshness_1783559538.zip `
  --out reports\stale_kv_lmcache_modal_evidence_redis_current_dev_medium `
  --require-restart `
  --min-fresh-requests 64 `
  --min-stale-requests 64 `
  --min-concurrency 16 `
  --strict

locality stale-kv-lmcache-modal-evidence-check `
  --evidence runs\modal_vllm_lmcache_freshness_1783560519.zip `
  --out reports\stale_kv_lmcache_modal_evidence_redis_current_dev_heavy `
  --require-restart `
  --min-fresh-requests 256 `
  --min-stale-requests 256 `
  --min-concurrency 32 `
  --strict

locality stale-kv-lmcache-modal-evidence-check `
  --evidence runs\modal_vllm_lmcache_freshness_1783561384.zip `
  --out reports\stale_kv_lmcache_modal_evidence_redis_current_dev_long_context `
  --require-restart `
  --min-fresh-requests 128 `
  --min-stale-requests 128 `
  --min-concurrency 16 `
  --strict
```

Cross-backend evidence matrix:

```powershell
locality stale-kv-lmcache-modal-evidence-matrix `
  --evidence runs\modal_vllm_lmcache_freshness_1783536981.zip `
  --evidence runs\modal_vllm_lmcache_freshness_1783537516.zip `
  --evidence runs\modal_vllm_lmcache_freshness_1783539077.zip `
  --evidence runs\modal_vllm_lmcache_freshness_1783540432.zip `
  --evidence runs\modal_vllm_lmcache_freshness_1783550758.zip `
  --evidence runs\modal_vllm_lmcache_freshness_1783553265.zip `
  --evidence runs\modal_vllm_lmcache_freshness_1783555556.zip `
  --evidence runs\modal_vllm_lmcache_freshness_1783559538.zip `
  --evidence runs\modal_vllm_lmcache_freshness_1783560519.zip `
  --evidence runs\modal_vllm_lmcache_freshness_1783561384.zip `
  --out reports\stale_kv_lmcache_modal_evidence_matrix `
  --require-restart `
  --min-fresh-requests 16 `
  --min-stale-requests 16 `
  --min-concurrency 8 `
  --strict
```

Matrix result: all ten restart artifacts pass; disk, RESP, and direct Redis
all show fresh LMCache hits and `0` stale hit tokens. Aggregate matrix total:
`3833856` fresh hit tokens, `0` stale hit tokens.

## Non-Claims

- This is not merged upstream.
- This is not a production-scale multi-GPU benchmark.
- The Modal runs are bounded correctness evidence, not statistically repeated
  throughput studies.
- The hook is opt-in; unset deployments keep existing key-construction behavior.
