# LMCache progressive key boundaries: claim matrix

Snapshot date: 2026-07-15. Research used primary project source, documentation,
issues, and papers. Exact repository heads are recorded in
`reports/lmcache_key_boundaries/environment.json` after the experiment.

## Audit of the 5138116 starting point

The durable core was one fact: LMCache already folds `lmcache.tag.*` request
configs into `CacheEngineKey`, so a changed tag prevents reuse at the key
boundary. The original patch added an environment-loaded arbitrary Python hook
around that fact. The PR export was not narrow: 1,037 insertions across a
92-line hook, local-disk restart indexing, a Redis sync lookup method, and an
808-line test file. The branch then added about 12,000 repository lines plus
seven archived Modal bundles. Those proofs established that tags propagated,
but did not establish novelty beyond key versioning.

The old patch does not apply to LMCache dev head `668a1fd6` (the local-disk
hunks conflict), and the hook is no longer the right API shape. Current LMCache
documents direct `lmcache.tag.*` request configs; current MP mode carries
`cache_salt` as key identity. A caller can therefore implement the original
whole-request freshness behavior without a hook.

## Primary-source matrix

| Mechanism | Current primary-source evidence | Status versus this work |
|---|---|---|
| LMCache per-request key tags | LMCache `examples/cache_with_configs/README.md` documents `lmcache.tag.*`; `lmcache/utils.py` extracts those fields into `CacheEngineKey.tags`. | Known/native. Kills the generic hook claim. |
| LMCache MP tenant salt | LMCache MP `ObjectKey` and connector paths carry `cache_salt`; design/tests cover key identity and per-tenant isolation. | Known/native whole-request isolation. |
| vLLM cache salt | vLLM `generate_block_hash_extra_keys` injects one salt into the first block; chained block hashes isolate all later blocks. | Strongest native/manual baseline. |
| vLLM multi-barrier salt | vLLM RFC #16016 explicitly proposed a message-indexed `cache_salt_map`, but current source and API expose one `cache_salt`. | Prior art for the idea; current implementation gap remains. |
| SGLang namespace | `RadixKey.extra_key` (examples: LoRA ID, cache salt) namespaces the entire radix key. | Known whole-request isolation. |
| TensorRT-LLM salt | Executor `Request.cacheSalt` limits block reuse to matching requests. | Known whole-request isolation. |
| TensorRT-LLM position-specific extra identity | Prompt-tuning `inputTokenExtraIds` distinguishes identical fake token IDs backed by different embeddings. | Prior art for position-aware correctness identity. |
| Fine-grained privacy-aware sharing | CachePrune (arXiv:2605.23640) studies token-level sensitivity-aware sharing. | Strong academic prior art; forbids a novelty claim. |

Primary URLs:

- https://github.com/LMCache/LMCache/tree/668a1fd6ae4988a60fd7ea1a7cbd9f06db054b52
- https://github.com/vllm-project/vllm/blob/0becb7486b3e368bb9c0e56b1ca3ccf8ee53911a/vllm/v1/core/kv_cache_utils.py
- https://github.com/vllm-project/vllm/issues/16016
- https://github.com/sgl-project/sglang/blob/b0b2dfbda1173e15f4707d63c9f4a7263971f41c/python/sglang/srt/mem_cache/radix_cache.py
- https://github.com/NVIDIA/TensorRT-LLM/blob/47ded3ff4f59262d3d62851db731d49888a3889b/docs/source/features/kvcache.md
- https://arxiv.org/abs/2605.23640

## Candidate advances and falsifiers

| Candidate | User pain and strongest baseline | Decision | Falsifier |
|---|---|---|---|
| Generic request-config hook | Apps want automatic tags; direct `lmcache.tag.*` and `cache_salt` already work. | Killed. | Native/manual tag blocks stale reuse with no patch. |
| Automatic whole-request provenance digest | Operators forget release/source versions; a deploy system can already set one opaque salt/tag. | Killed as a standalone contribution. | No measurable correctness or utility gain over one manual tag. |
| Server-side signed provenance | Untrusted clients can choose/omit salts. It needs an authenticated identity and secret lifecycle outside LMCache. | Deferred/killed for this bounded patch. | A safe implementation requires new auth or secret authority in LMCache. |
| Progressive chunk-aligned key boundaries | Whole-request salt protects a private suffix but prevents reuse of an earlier public prefix. Manual LMCache tags cannot vary by chunk within one request. | Selected. | Current LMCache can already express per-chunk cumulative isolation, protected suffixes cross-hit, or overhead exceeds the preregistered threshold. |

## Claim boundaries

Known mechanism: cache-key salting/versioning and multi-barrier privacy are known.

Implementation contribution under test: a small LMCache-side request-config
schedule that validates chunk-aligned boundaries once, derives cumulative
domain-separated SHA-256 tags, preserves pre-boundary reuse, and applies the
active tag to every chunk from each boundary onward.

Unresolved novelty: none claimed. The best possible verdict is a useful,
upstream-shaped LMCache contribution.

Falsifiers: any protected cross-tenant suffix hit, non-determinism across
restarts/concurrency, ambiguous non-aligned behavior, failure to preserve the
public prefix, or unacceptable end-to-end key-generation overhead.
