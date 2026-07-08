# LMCache Request Configs Hook Validation

This directory carries two forms of the same LMCache patch candidate:

- `locality_request_configs_hook.patch` is the source-only hook patch used by
  Locality's repeatable patch-candidate proof.
- `0001-add-request-configs-hook-for-cache-keys.patch` is the PR-shaped
  `git format-patch` export from external LMCache branch
  `codex/locality-request-configs-hook` at commit `37bd14b1`.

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
- The patch also fixes two local disk robustness issues found while proving this
  path: Windows block-size portability for `os.statvfs`, and zero-duration
  bandwidth logging that could raise `ZeroDivisionError` after a tiny `.pt`
  write but before the cache key was indexed.

Important boundary nuance: the capability must be injected as `lmcache.tag.*`.
Plain `cache_salt` is not folded into `CacheEngineKey.tags` on the single-process
local CPU storage path, so it does not isolate fresh and stale entries there.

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

Remote-backend nuance: upstream LMCache at `2ef005d9` also has a Python
`redis://` connector, but its lookup path is weaker for this proof because
`RedisConnector` does not expose the synchronous `support_batched_contains`
method that `RemoteBackend.batched_contains` calls at this commit. The RESP
connector does expose that method and is backed by the same Redis server, so the
remote proof uses `resp://127.0.0.1:6379` as the stable Redis-compatible
RemoteBackend path.

These are the first GPU-backed vLLM/LMCache traffic, restart, stress, and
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
```

All three checks passed on July 8, 2026. The verifier reads `summary.json`,
`server_events.jsonl`, and the post-restart vLLM logs from each archive and
fails unless fresh traffic hits LMCache, stale traffic hits `0` tokens, stale
traffic performs no retrieve/store, fresh-after-stale still hits, storage
artifacts carry only the fresh Locality capability tag, and the restart evidence
includes LMCache storage flush plus vLLM stop/start. Disk runs additionally
check the `Loaded 12 local disk cache metadata sidecars` reload line; RESP runs
check the post-restart remote-storage connection line.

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
tests/v1/test_request_configs_hook.py::test_request_configs_hook_blocks_stale_local_cpu_storage PASSED
tests/v1/test_request_configs_hook.py::test_request_configs_hook_blocks_stale_local_disk_restart PASSED
3 passed in 5.67s
```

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
