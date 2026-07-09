# LMCache Request Configs Hook Validation

This directory carries two forms of the same LMCache patch candidate:

- `locality_request_configs_hook.patch` is the source-only hook patch used by
  Locality's repeatable patch-candidate proof.
- `0001-add-request-configs-hook-for-cache-keys.patch` is the PR-shaped
  `git format-patch` export from external LMCache branch
  `codex/locality-request-configs-hook-origin-dev` at commit `d5e9ab65`, based
  on upstream `origin/dev` commit `495cc9a8`.

The patch adds optional `LMCACHE_REQUEST_CONFIGS_HOOK=module:callable` support at
`lmcache.v1.token_database.ChunkedTokenDatabase.process_tokens`, the shared
cache-key construction boundary reached by store/lookup/retrieve paths. The
Locality hook injects a source-freshness capability into `request_configs` as an
`lmcache.tag.*` entry, which LMCache already folds into `CacheEngineKey` identity
and serialization.

Current correctness metrics:

- Untagged baseline stale lookup: `256` tokens reused.
- Patched fresh capability lookup: `256` tokens reused.
- Patched stale capability lookup: `0` tokens reused.
- Real `LMCacheEngine.store` path stored one capability-tagged key.
- Store-path fresh lookup: `256` tokens reused.
- Store-path stale lookup: `0` tokens reused.
- Store-path fresh retrieve: `256` tokens reused.
- Store-path stale retrieve: `0` tokens reused.
- Real `LocalDiskBackend` restart path persisted one capability-tagged
  `.pt.meta.json` sidecar.
- Restart fresh lookup from local disk: `256` tokens reused.
- Restart stale lookup from local disk: `0` tokens reused.
- Restart fresh retrieve from local disk: `256` tokens reused.
- Restart stale retrieve from local disk: `0` tokens reused.
- RedisConnector sync batched-prefix contains: supported and exercised.
- `LMCacheEngine.lookup` monkeypatching in the patch-candidate proof: `False`.
- `LMCacheEngine.store` monkeypatching in the patch-candidate proof: `False`.
- `LMCacheEngine.retrieve` monkeypatching in the patch-candidate proof: `False`.
- `StorageManager.batched_contains` real-method path exercised: `True`.
- GPU/model KV tensors used: `False`.

Current upstream-native local CPU storage evidence:

- The PR-shaped patch now includes
  `tests/v1/test_request_configs_hook.py::test_request_configs_hook_blocks_stale_local_cpu_storage`.
- That test constructs a real `LMCacheEngine` through `LMCacheEngineBuilder`,
  calls `post_init()`, and uses the real `StorageManager` with `LocalCPUBackend`.
- Real local CPU fresh lookup: `256` tokens reused.
- Real local CPU stale lookup: `0` tokens reused.
- Real local CPU fresh retrieve: `256` tokens reused.
- Real local CPU stale retrieve: `0` tokens reused.
- The stored key carries LMCache tags including
  `locality_capability%kvc-v1-111111111111111111111111`.

Current upstream-native local disk restart evidence:

- The PR-shaped patch now includes
  `tests/v1/test_request_configs_hook.py::test_request_configs_hook_blocks_stale_local_disk_restart`.
- That test constructs a writer `LMCacheEngine`, stores synthetic KV through the
  real `StorageManager` and `LocalDiskBackend`, waits for LMCache's async disk
  writer, destroys the writer, constructs a fresh reader engine over the same
  disk path, and then calls real lookup/retrieve APIs.
- Real local disk fresh lookup after restart: `256` tokens reused.
- Real local disk stale lookup after restart: `0` tokens reused.
- Real local disk fresh retrieve after restart: `256` tokens reused.
- Real local disk stale retrieve after restart: `0` tokens reused.
- The restarted disk backend reloads exactly one key from the sidecar index, and
  that key carries LMCache tags including
  `locality_capability%kvc-v1-111111111111111111111111`.
- The local disk restart test now runs under both `LRU` and `LFU` cache
  policies; sidecar reload calls `cache_policy.update_on_put(key)` so LFU's
  frequency index is initialized before post-restart hits or evictions.
- The patch also fixes two local disk robustness issues found while proving this
  path: Windows block-size portability for `os.statvfs`, and zero-duration
  bandwidth logging that could raise `ZeroDivisionError` after a tiny `.pt`
  write but before the cache key was indexed.

Current upstream-native Redis connector evidence:

- The PR-shaped patch now includes
  `tests/v1/test_request_configs_hook.py::test_redis_connector_exposes_sync_batched_contains_prefix_path`.
- That test exercises `RedisConnector.support_batched_contains()` and
  `RedisConnector.batched_contains()` without a live Redis server by binding the
  connector to a running asyncio loop and a fake async Redis connection.
- The sync contains path checks the same `key.to_string() + "metadata"` suffix
  used by the existing async Redis lookup path.
- Prefix-hit behavior is preserved: two consecutive fresh metadata hits followed
  by a stale miss returns hit count `2`.
- The PR-shaped patch also includes
  `tests/v1/test_request_configs_hook.py::test_redis_connector_sync_batched_contains_after_put`.
- That test uses the real `RedisConnector`, real `LocalCPUBackend`, and LMCache's
  mocked Redis fixture; after `put(fresh_key, memory_obj)`,
  `exists_sync(fresh_key)` is `True`, `exists_sync(stale_key)` is `False`, and
  `batched_contains([fresh_key, stale_key])` returns `1`.

Important boundary nuance: the capability must be injected as `lmcache.tag.*`.
Plain `cache_salt` is not folded into `CacheEngineKey.tags` on the single-process
local CPU storage path, so it does not isolate fresh and stale entries there.

Current local key-boundary overhead sample, measured by
`locality stale-kv-lmcache-patch-candidate-check` against upstream LMCache
`origin/dev` commit `495cc9a8` on this Windows host:

- Benchmark iterations: `2000`.
- Baseline key construction: `1.02555` us/key.
- Hooked capability key construction: `1.86235` us/key.
- Added hook overhead: `0.8368` us/key.
- Relative hook overhead at this synthetic one-chunk boundary: `81.60%`.

These are microbenchmarks for `ChunkedTokenDatabase.process_tokens` key
construction only. They are useful because this is the exact boundary touched by
the patch, but they are not prefill/decode throughput or end-to-end serving
latency metrics.

Current Modal vLLM/LMCache GPU traffic evidence:

- Runner:
  `scripts/modal_vllm_lmcache_freshness_traffic_probe.py`.
- Modal run:
  `https://modal.com/apps/lootcopper/main/ap-hMMB4mMUNtrcooEaRztfFr`.
- Local artifact:
  `runs/modal_vllm_lmcache_freshness_1783474373.zip`.
- Hardware and serving stack: Modal L4, CUDA 13 image, `vllm==0.21.0`,
  patched LMCache source at upstream base `2ef005d9` plus
  `0001-add-request-configs-hook-for-cache-keys.patch`.
- Request path: real OpenAI-compatible vLLM `/v1/completions` HTTP traffic
  with `kv_transfer_params.lmcache.locality.expected_capability`, converted by
  `LMCACHE_REQUEST_CONFIGS_HOOK` into `lmcache.tag.locality_capability`.
- Workload: one warm request, then 48 fresh requests, 48 stale requests with
  `lmcache.skip_save=true`, then 4 fresh-after-stale requests. The heavy phases
  used concurrency `12`, model `Qwen/Qwen2.5-1.5B-Instruct`, and a repeated
  prefix producing `3072` reusable LMCache hit tokens per fresh request.
- Warm fresh store: `3072` total stored tokens.
- Fresh burst: `48/48` succeeded, `147456` total LMCache hit tokens,
  p50/p95 hit tokens per lookup `3072/3072`, TTFT p50/p95
  `203.03/263.34` ms, latency p50/p95 `758.88/837.87` ms.
- Stale burst with skip-save: `48/48` succeeded, `0` total LMCache hit tokens,
  p50/p95 hit tokens per lookup `0/0`, TTFT p50/p95 `661.31/2005.65` ms,
  latency p50/p95 `2795.54/4108.22` ms.
- Fresh after stale: `4/4` succeeded, `12288` total LMCache hit tokens,
  p50/p95 hit tokens per lookup `3072/3072`, proving the stale phase did not
  poison or evict the fresh-capability cache path.
- Disk artifacts: `12` data files and `12` sidecar metadata files, all under
  `locality_capability%kvc-v1-modal-fresh`; no stale-capability disk artifact
  was created.

Current Modal vLLM/LMCache GPU restart evidence:

- Runner:
  `scripts/modal_vllm_lmcache_freshness_traffic_probe.py --restart-after-warm`.
- Modal run:
  `https://modal.com/apps/lootcopper/main/ap-wj99PAd7lK5xufbBth7dW4`.
- Local artifact:
  `runs/modal_vllm_lmcache_freshness_1783536981.zip`.
- Workload: warm one fresh request, observe disk metadata, stop vLLM, restart
  vLLM over the same LMCache disk directory, then send 48 fresh requests, 48
  stale requests with `lmcache.skip_save=true`, and 4 fresh-after-stale
  requests. The post-restart heavy phases used concurrency `12`, model
  `Qwen/Qwen2.5-1.5B-Instruct`, and a repeated prefix producing `3072`
  reusable LMCache hit tokens per fresh request.
- Restart boundary: warm vLLM PID `4` stored `3072` tokens, LMCache disk flush
  was observed with `12` data files and `12` metadata sidecars, warm vLLM PID
  `4` was stopped, and post-restart vLLM PID `216` was started.
- LMCache reload evidence: the post-restart vLLM log reports
  `Loaded 12 local disk cache metadata sidecars` before the fresh burst.
- Post-restart fresh burst: `48/48` succeeded, `147456` total LMCache hit
  tokens, p50/p95 hit tokens per lookup `3072/3072`, TTFT p50/p95
  `179.04/325.60` ms, latency p50/p95 `758.63/875.94` ms.
- Post-restart stale burst with skip-save: `48/48` succeeded, `0` total LMCache
  hit tokens, p50/p95 hit tokens per lookup `0/0`, TTFT p50/p95
  `664.80/2000.11` ms, latency p50/p95 `2813.02/4107.70` ms.
- Post-restart fresh after stale: `4/4` succeeded, `12288` total LMCache hit
  tokens, p50/p95 hit tokens per lookup `3072/3072`, showing stale traffic did
  not poison or evict the persisted fresh-capability cache path.
- Disk artifacts after the run: `12` data files and `12` sidecar metadata files,
  all under `locality_capability%kvc-v1-modal-fresh`; no stale-capability disk
  artifact was created.

Current Modal vLLM/LMCache GPU restart stress evidence:

- Modal run:
  `https://modal.com/apps/lootcopper/main/ap-iFigQbShcZp9rY7uB61OqQ`.
- Local artifact:
  `runs/modal_vllm_lmcache_freshness_1783537516.zip`.
- Workload: same `--restart-after-warm` path, but with 96 post-restart fresh
  requests, 96 post-restart stale requests, and concurrency `24`.
- Restart boundary: warm vLLM PID `4` stored `3072` tokens, LMCache disk flush
  was observed with `12` data files and `12` metadata sidecars, warm vLLM PID
  `4` was stopped, and post-restart vLLM PID `215` was started.
- LMCache reload evidence: the post-restart vLLM log again reports
  `Loaded 12 local disk cache metadata sidecars` before the fresh burst.
- Post-restart fresh stress burst: `96/96` succeeded, `294912` total LMCache hit
  tokens, p50/p95 hit tokens per lookup `3072/3072`, TTFT p50/p95
  `400.20/619.04` ms, latency p50/p95 `1181.73/1372.29` ms.
- Post-restart stale stress burst with skip-save: `96/96` succeeded, `0` total
  LMCache hit tokens, p50/p95 hit tokens per lookup `0/0`, TTFT p50/p95
  `873.55/3979.99` ms, latency p50/p95 `5377.12/8479.05` ms.
- Post-restart fresh after stale: `4/4` succeeded, `12288` total LMCache hit
  tokens, p50/p95 hit tokens per lookup `3072/3072`.
- Disk artifacts after the stress run: `12` data files and `12` sidecar metadata
  files, all under `locality_capability%kvc-v1-modal-fresh`; no
  stale-capability disk artifact was created.

Current Modal vLLM/LMCache RESP remote-backend restart evidence:

- Runner:
  `scripts/modal_vllm_lmcache_freshness_traffic_probe.py --storage-backend resp
  --restart-after-warm`.
- Modal run:
  `https://modal.com/apps/lootcopper/main/ap-RJWsmcighBDPAJlL9Uugbc`.
- Local artifact:
  `runs/modal_vllm_lmcache_freshness_1783539077.zip`.
- Workload: Redis server inside the Modal container, LMCache configured with
  `remote_url: resp://127.0.0.1:6379`, `store_location: RemoteBackend`, and
  `retrieve_locations: [RemoteBackend]`; warm one fresh request, observe remote
  RESP keys, stop vLLM, restart vLLM while Redis remains up, then send 24 fresh
  requests, 24 stale requests with `lmcache.skip_save=true`, and 4
  fresh-after-stale requests at concurrency `8`.
- Remote-backend boundary: post-restart logs show `Creating RESP connector for
  127.0.0.1:6379`, `Connected to remote storage at resp://127.0.0.1:6379`, and
  `Created backend: RemoteBackend (RemoteBackend)`.
- Post-restart fresh RESP burst: `24/24` succeeded, `73728` total LMCache hit
  tokens, p50/p95 hit tokens per lookup `3072/3072`, TTFT p50/p95
  `1063.52/1097.69` ms, latency p50/p95 `1558.70/1611.04` ms.
- Post-restart stale RESP burst with skip-save: `24/24` succeeded, `0` total
  LMCache hit tokens, p50/p95 hit tokens per lookup `0/0`, TTFT p50/p95
  `650.52/1467.97` ms, latency p50/p95 `2010.09/2870.60` ms.
- Post-restart fresh after stale: `4/4` succeeded, `12288` total LMCache hit
  tokens, p50/p95 hit tokens per lookup `3072/3072`.
- RESP artifacts after the run: `12` remote keys, all under
  `locality_capability%kvc-v1-modal-fresh`; no stale-capability RESP key was
  created.

Current Modal vLLM/LMCache direct Redis remote-backend restart evidence:

- Runner:
  `scripts/modal_vllm_lmcache_freshness_traffic_probe.py --storage-backend redis
  --restart-after-warm`.
- Modal run:
  `https://modal.com/apps/lootcopper/main/ap-8wn7BZPx5Ee3vlNjhO01Qt`.
- Local artifact:
  `runs/modal_vllm_lmcache_freshness_1783540432.zip`.
- Workload: Redis server inside the Modal container, LMCache configured with
  `remote_url: redis://127.0.0.1:6379`, `store_location: RemoteBackend`, and
  `retrieve_locations: [RemoteBackend]`; warm one fresh request, observe Redis
  keys, stop vLLM, restart vLLM while Redis remains up, then send 24 fresh
  requests, 24 stale requests with `lmcache.skip_save=true`, and 4
  fresh-after-stale requests at concurrency `8`.
- Remote-backend boundary: post-restart logs show the remote Redis connection
  line for `redis://127.0.0.1:6379`, and the machine checker accepted the
  restart boundary with `reload_log=True`.
- Post-restart fresh Redis burst: `24/24` succeeded, `73728` total LMCache hit
  tokens, p50/p95 hit tokens per lookup `3072/3072`, TTFT p50/p95
  `2851.37/3592.36` ms, latency p50/p95 `3347.76/4099.02` ms.
- Post-restart stale Redis burst with skip-save: `24/24` succeeded, `0` total
  LMCache hit tokens, p50/p95 hit tokens per lookup `0/0`, TTFT p50/p95
  `669.06/1479.39` ms, latency p50/p95 `2047.11/2850.84` ms.
- Post-restart fresh after stale: `4/4` succeeded, `12288` total LMCache hit
  tokens, p50/p95 hit tokens per lookup `3072/3072`.
- Redis artifacts after the run: `24` remote keys, split into `12` `kv_bytes`
  keys and `12` `metadata` keys, all under
  `locality_capability%kvc-v1-modal-fresh`; no stale-capability Redis key was
  created.

Current Modal vLLM/LMCache direct Redis remote-backend stress evidence:

- Runner:
  `scripts/modal_vllm_lmcache_freshness_traffic_probe.py --storage-backend redis
  --restart-after-warm`.
- Modal run:
  `https://modal.com/apps/lootcopper/main/ap-hw7FiAKvdKZO4xhk7Ic4o1`.
- Local artifact:
  `runs/modal_vllm_lmcache_freshness_1783550758.zip`.
- Workload: same direct `redis://127.0.0.1:6379` RemoteBackend restart setup,
  but with 96 fresh requests, 96 stale requests with `lmcache.skip_save=true`,
  and concurrency `24`.
- Post-restart fresh Redis stress burst: `96/96` succeeded, `294912` total
  LMCache hit tokens, p50/p95 hit tokens per lookup `3072/3072`, TTFT p50/p95
  `6584.04/6944.51` ms, latency p50/p95 `7286.44/7630.75` ms.
- Post-restart stale Redis stress burst with skip-save: `96/96` succeeded, `0`
  total LMCache hit tokens, p50/p95 hit tokens per lookup `0/0`, TTFT p50/p95
  `892.90/4102.95` ms, latency p50/p95 `5492.84/8687.05` ms.
- Post-restart fresh after stale: `4/4` succeeded, `12288` total LMCache hit
  tokens, p50/p95 hit tokens per lookup `3072/3072`.
- Redis artifacts after the stress run: `24` remote keys, split into `12`
  `kv_bytes` keys and `12` `metadata` keys, all under
  `locality_capability%kvc-v1-modal-fresh`; no stale-capability Redis key was
  created.

Current Modal vLLM/LMCache direct Redis remote-backend heavy restart evidence:

- Runner:
  `scripts/modal_vllm_lmcache_freshness_traffic_probe.py --storage-backend redis
  --restart-after-warm`.
- Modal run:
  `https://modal.com/apps/lootcopper/main/ap-mmoU14bYc3uxGJ9A8KJBCl`.
- Local artifact:
  `runs/modal_vllm_lmcache_freshness_1783553265.zip`.
- Workload: same direct `redis://127.0.0.1:6379` RemoteBackend restart setup,
  but with 256 fresh requests, 256 stale requests with `lmcache.skip_save=true`,
  and concurrency `32`.
- Post-restart fresh Redis heavy burst: `256/256` succeeded, `786432` total
  LMCache hit tokens, p50/p95 hit tokens per lookup `3072/3072`, TTFT p50/p95
  `5106.36/5526.59` ms, latency p50/p95 `6112.11/6482.39` ms.
- Post-restart stale Redis heavy burst with skip-save: `256/256` succeeded, `0`
  total LMCache hit tokens, p50/p95 hit tokens per lookup `0/0`, TTFT p50/p95
  `2638.69/4006.56` ms, latency p50/p95 `7166.61/8500.52` ms.
- Post-restart fresh after stale: `4/4` succeeded, `12288` total LMCache hit
  tokens, p50/p95 hit tokens per lookup `3072/3072`.
- Redis artifacts after the heavy run: `24` remote keys, split into `12`
  `kv_bytes` keys and `12` `metadata` keys, all under
  `locality_capability%kvc-v1-modal-fresh`; no stale-capability Redis key was
  created.

Current Modal vLLM/LMCache direct Redis remote-backend long-context evidence:

- Runner:
  `scripts/modal_vllm_lmcache_freshness_traffic_probe.py --storage-backend redis
  --restart-after-warm --static-context-repetitions 160 --max-model-len 8192`.
- Modal run:
  `https://modal.com/apps/lootcopper/main/ap-tkXsUx0MNnHFBF4qLBvDEc`.
- Local artifact:
  `runs/modal_vllm_lmcache_freshness_1783555556.zip`.
- Workload: same direct `redis://127.0.0.1:6379` RemoteBackend restart setup,
  but with a doubled static context producing `6144` reusable LMCache hit tokens
  per fresh request, 64 fresh requests, 64 stale requests with
  `lmcache.skip_save=true`, and concurrency `16`.
- Post-restart fresh Redis long-context burst: `64/64` succeeded, `393216`
  total LMCache hit tokens, p50/p95 hit tokens per lookup `6144/6144`, TTFT
  p50/p95 `5985.90/7205.49` ms, latency p50/p95 `6783.91/7935.96` ms.
- Post-restart stale Redis long-context burst with skip-save: `64/64`
  succeeded, `0` total LMCache hit tokens, p50/p95 hit tokens per lookup `0/0`,
  TTFT p50/p95 `2820.65/5824.17` ms, latency p50/p95 `7661.45/10663.40` ms.
- Post-restart fresh after stale: `4/4` succeeded, `24576` total LMCache hit
  tokens, p50/p95 hit tokens per lookup `6144/6144`.
- Redis artifacts after the long-context run: `48` remote keys, split into `24`
  `kv_bytes` keys and `24` `metadata` keys, all under
  `locality_capability%kvc-v1-modal-fresh`; no stale-capability Redis key was
  created.

The Modal artifacts below were generated from the runtime-equivalent
`41acdd0a85e59022bde3ebbdacb39fbc9f1fd585` patch source; the current
`d5e9ab65` re-export adds the opt-in regression test only.

Current Modal vLLM/LMCache direct Redis remote-backend current-upstream evidence:

- Runner:
  `scripts/modal_vllm_lmcache_freshness_traffic_probe.py --storage-backend redis
  --restart-after-warm --fresh-requests 256 --stale-requests 256 --concurrency 32
  --static-context-repetitions 80 --max-model-len 4096`.
- Modal run:
  `https://modal.com/apps/lootcopper/main/ap-ZDVX73VwIpbPobrSQIU8I4`.
- Local artifact:
  `runs/modal_vllm_lmcache_freshness_1783560519.zip`.
- LMCache source: upstream `origin/dev` commit `495cc9a8`, with the
  PR-shaped patch re-exported from `41acdd0a85e59022bde3ebbdacb39fbc9f1fd585`.
- Workload: direct `redis://127.0.0.1:6379` RemoteBackend restart setup,
  256 fresh requests, 256 stale requests with `lmcache.skip_save=true`,
  concurrency `32`, and `3072` reusable LMCache hit tokens per fresh request.
- Post-restart fresh Redis current-upstream burst: `256/256` succeeded, `786432`
  total LMCache hit tokens, p50/p95 hit tokens per lookup `3072/3072`, TTFT
  p50/p95 `4935.05/6986.62` ms, latency p50/p95 `6065.56/7770.38` ms.
- Post-restart stale Redis current-upstream burst with skip-save: `256/256`
  succeeded, `0` total LMCache hit tokens, p50/p95 hit tokens per lookup `0/0`,
  TTFT p50/p95 `2654.59/4041.01` ms, latency p50/p95 `7218.88/8559.11` ms.
- Post-restart fresh after stale: `4/4` succeeded, `12288` total LMCache hit
  tokens, p50/p95 hit tokens per lookup `3072/3072`.
- Redis artifacts after the current-upstream run: `24` remote keys, split into
  `12` `kv_bytes` keys and `12` `metadata` keys, all under
  `locality_capability%kvc-v1-modal-fresh`; no stale-capability Redis key was
  created.

Current Modal vLLM/LMCache direct Redis remote-backend current-upstream
long-context evidence:

- Runner:
  `scripts/modal_vllm_lmcache_freshness_traffic_probe.py --storage-backend redis
  --restart-after-warm --fresh-requests 128 --stale-requests 128 --concurrency 16
  --static-context-repetitions 160 --max-model-len 8192`.
- Modal run:
  `https://modal.com/apps/lootcopper/main/ap-mb8mo4mQRlbwuxX2Wlsp1q`.
- Local artifact:
  `runs/modal_vllm_lmcache_freshness_1783561384.zip`.
- LMCache source: upstream `origin/dev` commit `495cc9a8`, with the
  PR-shaped patch re-exported from `41acdd0a85e59022bde3ebbdacb39fbc9f1fd585`.
- Workload: direct `redis://127.0.0.1:6379` RemoteBackend restart setup,
  128 fresh requests, 128 stale requests with `lmcache.skip_save=true`,
  concurrency `16`, and `6144` reusable LMCache hit tokens per fresh request.
- Post-restart fresh Redis current-upstream long-context burst: `128/128`
  succeeded, `786432` total LMCache hit tokens, p50/p95 hit tokens per lookup
  `6144/6144`, TTFT p50/p95 `7307.85/7634.81` ms, latency p50/p95
  `8056.97/8360.36` ms.
- Post-restart stale Redis current-upstream long-context burst with skip-save:
  `128/128` succeeded, `0` total LMCache hit tokens, p50/p95 hit tokens per
  lookup `0/0`, TTFT p50/p95 `3045.63/4475.57` ms, latency p50/p95
  `8274.34/9557.55` ms.
- Post-restart fresh after stale: `4/4` succeeded, `24576` total LMCache hit
  tokens, p50/p95 hit tokens per lookup `6144/6144`.
- Redis artifacts after the current-upstream long-context run: `48` remote
  keys, split into `24` `kv_bytes` keys and `24` `metadata` keys, all under
  `locality_capability%kvc-v1-modal-fresh`; no stale-capability Redis key was
  created.

Hook-disabled Modal vLLM/LMCache negative control:

- Runner:
  `scripts/modal_vllm_lmcache_freshness_traffic_probe.py --storage-backend redis
  --restart-after-warm --fresh-requests 16 --stale-requests 16 --concurrency 8
  --static-context-repetitions 80 --max-model-len 4096
  --no-enable-request-configs-hook`.
- Modal run:
  `https://modal.com/apps/lootcopper/main/ap-LvzE7M7P0O8HqucffALLoB`.
- Local artifact:
  `runs/modal_vllm_lmcache_freshness_1783562493.zip`.
- LMCache source: upstream `origin/dev` commit `495cc9a8`, with the
  PR-shaped patch re-exported from `41acdd0a85e59022bde3ebbdacb39fbc9f1fd585`.
- Workload: direct `redis://127.0.0.1:6379` RemoteBackend restart setup,
  hook disabled, 16 fresh requests, 16 stale requests with
  `lmcache.skip_save=true`, and concurrency `8`.
- Post-restart fresh Redis control burst: `16/16` succeeded, `49152` total
  LMCache hit tokens, p50/p95 hit tokens per lookup `3072/3072`.
- Post-restart stale Redis control burst with skip-save: `16/16` succeeded,
  `49152` total LMCache hit tokens, p50/p95 hit tokens per lookup
  `3072/3072`. This is the expected unsafe reuse when the request-config hook
  is disabled.
- Redis artifacts after the control run: `24` remote keys, split into `12`
  `kv_bytes` keys and `12` `metadata` keys, with no
  `locality_capability%...` tag in the Redis keys.
- The normal freshness verifier intentionally fails this artifact on
  `stale-cache-blocked` and `storage-artifacts-fresh-only`. The proof dossier
  checks it as a negative control: stale reuse must appear when the hook is
  disabled.

Matched hook-effect Modal control pair:

- Hook-enabled Modal run:
  `https://modal.com/apps/lootcopper/main/ap-kRzGvqH7ZWkjb51DtH2gi7`.
- Hook-enabled artifact:
  `runs/modal_vllm_lmcache_freshness_1783563713.zip`.
- Hook-disabled Modal run:
  `https://modal.com/apps/lootcopper/main/ap-LvzE7M7P0O8HqucffALLoB`.
- Hook-disabled artifact:
  `runs/modal_vllm_lmcache_freshness_1783562493.zip`.
- Matched workload: direct Redis restart, 16 fresh requests, 16 stale requests,
  concurrency `8`, static context repetitions `80`, max model length `4096`.
- Hook enabled: fresh/stale LMCache hit tokens `49152/0`, Redis keys carry
  `locality_capability%kvc-v1-modal-fresh`.
- Hook disabled: fresh/stale LMCache hit tokens `49152/49152`, Redis keys have
  no `locality_capability%...` tag.
- Stale-hit delta isolated by the hook: `49152` tokens.

Machine-checkable negative-control validation:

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
```

Remote-backend nuance: upstream LMCache at `2ef005d9` had a Python `redis://`
connector, but its lookup path was weaker for this proof because
`RedisConnector` did not expose the synchronous `support_batched_contains`
method that `RemoteBackend.batched_contains` calls at this commit. The current
patch now adds that sync prefix-existence surface, and the direct Redis Modal
heavy run above proves stale capability misses after a vLLM restart against
`redis://127.0.0.1:6379`.

These are the first GPU-backed vLLM/LMCache traffic, restart, stress, heavy, and
remote-backend evidence for the patch. They are still bounded Modal L4 runs, not
statistically repeated throughput benchmarks or production-scale multi-GPU
claims.

Machine-checkable Modal evidence validation:

```powershell
locality stale-kv-lmcache-modal-evidence-check `
  --evidence runs\modal_vllm_lmcache_freshness_1783536981.zip `
  --out reports\stale_kv_lmcache_modal_evidence_restart `
  --require-restart `
  --min-fresh-requests 48 `
  --min-stale-requests 48 `
  --min-concurrency 12 `
  --strict

locality stale-kv-lmcache-modal-evidence-check `
  --evidence runs\modal_vllm_lmcache_freshness_1783537516.zip `
  --out reports\stale_kv_lmcache_modal_evidence_stress `
  --require-restart `
  --min-fresh-requests 96 `
  --min-stale-requests 96 `
  --min-concurrency 24 `
  --strict

locality stale-kv-lmcache-modal-evidence-check `
  --evidence runs\modal_vllm_lmcache_freshness_1783539077.zip `
  --out reports\stale_kv_lmcache_modal_evidence_resp `
  --require-restart `
  --min-fresh-requests 24 `
  --min-stale-requests 24 `
  --min-concurrency 8 `
  --strict

locality stale-kv-lmcache-modal-evidence-check `
  --evidence runs\modal_vllm_lmcache_freshness_1783540432.zip `
  --out reports\stale_kv_lmcache_modal_evidence_redis `
  --require-restart `
  --min-fresh-requests 24 `
  --min-stale-requests 24 `
  --min-concurrency 8 `
  --strict

locality stale-kv-lmcache-modal-evidence-check `
  --evidence runs\modal_vllm_lmcache_freshness_1783550758.zip `
  --out reports\stale_kv_lmcache_modal_evidence_redis_stress `
  --require-restart `
  --min-fresh-requests 96 `
  --min-stale-requests 96 `
  --min-concurrency 24 `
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

All ten checks passed on July 8, 2026 local time; the newest archive is
timestamped July 9, 2026 UTC. The verifier reads `summary.json`,
`server_events.jsonl`, and the post-restart vLLM logs from each archive and
fails unless fresh traffic hits LMCache, stale traffic hits `0` tokens, stale
traffic performs no retrieve/store, fresh-after-stale still hits, storage
artifacts carry only the fresh Locality capability tag, and the restart evidence
includes LMCache storage flush plus vLLM stop/start. Disk runs additionally
check the `Loaded 12 local disk cache metadata sidecars` reload line; remote
runs check the post-restart remote-storage connection line.

Machine-checkable Modal evidence matrix:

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

Result:

```text
disk  fresh=48 stale=48 concurrency=12 fresh_hit_tokens=147456 stale_hit_tokens=0
disk  fresh=96 stale=96 concurrency=24 fresh_hit_tokens=294912 stale_hit_tokens=0
resp  fresh=24 stale=24 concurrency=8  fresh_hit_tokens=73728  stale_hit_tokens=0
redis fresh=24 stale=24 concurrency=8  fresh_hit_tokens=73728  stale_hit_tokens=0
redis fresh=96 stale=96 concurrency=24 fresh_hit_tokens=294912 stale_hit_tokens=0
redis fresh=256 stale=256 concurrency=32 fresh_hit_tokens=786432 stale_hit_tokens=0
redis fresh=64 stale=64 concurrency=16 fresh_hit_tokens=393216 stale_hit_tokens=0
redis fresh=64 stale=64 concurrency=16 fresh_hit_tokens=196608 stale_hit_tokens=0
redis fresh=256 stale=256 concurrency=32 fresh_hit_tokens=786432 stale_hit_tokens=0
redis fresh=128 stale=128 concurrency=16 fresh_hit_tokens=786432 stale_hit_tokens=0
```

Aggregate matrix result: `3833856` fresh LMCache hit tokens and `0` stale
LMCache hit tokens across ten restart artifacts.

Supported-Python upstream test validation:

```powershell
$old=$env:PYTHONPATH; $env:PYTHONPATH="$PWD;$old"; try {
  python -m uv run --no-project --python 3.12 `
    --with-requirements requirements\common.txt `
    --with-requirements requirements\test.txt `
    python -m pytest tests\v1\test_request_configs_hook.py -q
} finally { $env:PYTHONPATH=$old }
```

Result on July 8, 2026:

```text
Python 3.12.13
numba 0.66.0
tests/v1/test_request_configs_hook.py::test_request_configs_hook_is_opt_in PASSED
tests/v1/test_request_configs_hook.py::test_request_configs_hook_blocks_stale_lookup_without_engine_monkeypatch PASSED
tests/v1/test_request_configs_hook.py::test_request_configs_hook_blocks_stale_local_cpu_storage PASSED
tests/v1/test_request_configs_hook.py::test_request_configs_hook_blocks_stale_local_disk_restart[LRU] PASSED
tests/v1/test_request_configs_hook.py::test_request_configs_hook_blocks_stale_local_disk_restart[LFU] PASSED
tests/v1/test_request_configs_hook.py::test_redis_connector_exposes_sync_batched_contains_prefix_path PASSED
tests/v1/test_request_configs_hook.py::test_redis_connector_sync_batched_contains_after_put PASSED
7 passed in 8.61s
```

Current upstream `origin/dev` compatibility:

- Primary source: `https://github.com/LMCache/LMCache.git`.
- Fetched upstream `origin/dev` at commit `495cc9a8` on July 8, 2026.
- Re-exported the PR-shaped patch from external LMCache branch
  `codex/locality-request-configs-hook-origin-dev` at commit `d5e9ab65`, whose
  parent is `495cc9a8`.
- `git apply --check patches/lmcache/0001-add-request-configs-hook-for-cache-keys.patch`
  passed against that commit via Locality's ref-targeted archive checker.
- Locality's repeatable patch-candidate checker can now target that ref:

  ```powershell
  locality stale-kv-lmcache-patch-candidate-check `
    --lmcache-path ..\external\LMCache `
    --lmcache-ref origin/dev `
    --patch patches\lmcache\0001-add-request-configs-hook-for-cache-keys.patch `
    --out reports\stale_kv_lmcache_patch_candidate_origin_dev `
    --strict
  ```

- The ref-targeted checker passed with `LMCache@495cc9a8`, patch SHA256
  `8d30e55bca85dbbd6647380dac737eb4ba1f2fd99abb09f2f1618710b13d64e9`,
  patched fresh/stale lookup tokens `256/0`, patched fresh/stale retrieve
  tokens `256/0`, and store-path fresh/stale retrieve tokens `256/0`.
- The same checker measured baseline key construction at `1.03225` us/key,
  hooked capability key construction at `1.8066` us/key, and added hook
  overhead at `0.77435` us/key across `2000` metadata-only iterations.
- `ruff check tests/v1/test_request_configs_hook.py` passed in the patched
  latest-upstream worktree.
- `python -m uv run --no-project --python 3.12 --with-requirements
  requirements\common.txt --with-requirements requirements\test.txt python -m
  pytest tests\v1\test_request_configs_hook.py -q` passed in the
  latest-upstream worktree: `7 passed in 8.61s`.
- Compatibility note: current LMCache `retrieve` cleanup reads
  `memory_obj.is_pinned`, so the synthetic memory object in the test now exposes
  `is_pinned=False` and `unpin()`. The production hook/metadata code path did
  not require a latest-upstream change for this check.

The local CPU storage test emitted this single synthetic-chunk timing sample from
LMCache logs:

```text
Stored 256 out of total 256 tokens, cost 0.1851 ms, throughput 0.3297 GB/s
Retrieved 256 out of 256 required tokens, cost 0.1698 ms, throughput 0.3595 GB/s
Retrieved 0 out of 256 required tokens, cost 0.1067 ms
```

These timings prove the real hook path executes through LMCache storage, but they
are not stable performance benchmarks.

Host caveat: a normal editable LMCache project install was not used on this
Windows machine because the native storage extension failed to compile on
POSIX/GCC-specific C/C++ symbols (`unistd.h`, `__builtin_popcount`,
`__builtin_ctz`, and `__builtin_clz`). The validation therefore uses
`uv run --no-project` with `PYTHONPATH=$PWD` to exercise the upstream pure-Python
key, store, lookup, retrieve, and local disk restart boundaries without building
that extension. This is not a throughput benchmark and not an end-to-end
model-serving run.
