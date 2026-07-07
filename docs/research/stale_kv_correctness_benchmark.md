# Stale KV Correctness Benchmark

Locality's current breakthrough candidate is not "KV caching is new." It is a
benchmark and evidence contract for a narrower failure mode:

```text
When agent sources mutate, cached KV may still point at old source versions.
The benchmark measures whether that stale reuse becomes a wrong answer, a
fail-closed recompute, or an auditable miss.
```

## Prior-Art Boundary

Active adjacent work already covers large parts of the space:

- vLLM Automatic Prefix Caching reuses KV blocks for identical prompt prefixes:
  <https://docs.vllm.ai/en/latest/design/prefix_caching/>.
- SGLang RadixAttention keeps reusable KV in a radix tree across generation
  calls: <https://arxiv.org/pdf/2312.07104>.
- LMCache turns KV cache into a persistent, multi-tier reuse layer:
  <https://docs.lmcache.ai/>.
- KVShare explores semantic-aware KV sharing and partial recomputation:
  <https://arxiv.org/html/2503.16525v1>.
- SideQuest targets stale tool-response eviction for long-horizon agents:
  <https://arxiv.org/html/2602.22603v1>.
- GroundedCache frames unsafe served rate and false-hit rate for RAG answer
  reuse under document drift: <https://arxiv.org/html/2605.27494v1>.
- TensorRT-LLM's semantic KV-cache RFC lists namespace, stale-donor, and
  fail-closed safety rules: <https://github.com/NVIDIA/TensorRT-LLM/issues/14918>.
- AgentKV-style lifecycle-control work directly overlaps with semantic KV
  provenance and fail-closed freshness contracts:
  <https://openreview.net/forum?id=7QxNireqPQ>.

So the open wedge should stay precise: agent/source mutation traces, stale-KV
failure measurement, conditional false-hit rate, and fail-closed recompute
evidence. Runtime claims only come after real serving traces show the problem.

## Current Metrics

`locality stale-kv-bench` reports per-scenario metrics:

- `stale_answer_rate_percent`: wrong/stale answers over all answer events.
- `conditional_false_hit_rate_percent`: stale cached answers over answer events
  that reported cache hits or used KV blocks.
- `stale_kv_read_count`: cached KV reads whose source versions lagged the
  current source-version table.
- `tokens_at_risk`: cached tokens attached to stale reads.
- `fail_closed_event_count`: runtime outcomes that refused, invalidated, or
  recomputed instead of trusting stale cache.
- `recompute_fraction_percent`: observed repair recompute tokens divided by the
  full-prefill baseline when that evidence exists.

`locality stale-kv-suite` aggregates a directory of scenarios and adds:

- `scenario_failure_rate_percent`
- `suite_stale_answer_rate_percent`
- `suite_conditional_false_hit_rate_percent`
- `suite_tokens_at_risk`
- `suite_fail_closed_event_count`

`locality stale-kv-evidence` checks whether a live trace can support those
metrics before we trust them. It reports coverage for:

- answer provenance;
- cache-hit evidence;
- cache-outcome evidence;
- KV provenance;
- KV token counts;
- recompute evidence;
- timing evidence.

`locality stale-kv-contract` validates the fail-closed freshness contract in
`configs/stale_kv/freshness_contract.yaml`. The contract requires:

- namespace fields that bind reuse to model, tokenizer, adapter, tenant,
  cache generation, source version, position, attention mask, and KV layout;
- source-version, source-mutation, KV-write, and answer events;
- KV write source refs and token counts;
- expected and observed answer source refs;
- cache-hit or cache-outcome evidence;
- fail-closed outcomes for stale, unknown, or incompatible reuse;
- falsifiable kill/prototype thresholds;
- no raw prompt, completion, source, or tool payloads in reports.

`locality stale-kv-workflow` runs evidence readiness, contract validation, and
the benchmark suite together. Its decision field is the current gate:

- `instrument_more` when the trace cannot support correctness claims;
- `fix_contract` when the contract itself is too weak;
- `prototype_fail_closed_runtime_contract` when stale-answer or false-hit rates
  cross the double-digit prototype threshold;
- `kill_or_narrow_runtime_idea` when both rates are below the 2% kill threshold;
- `collect_more_live_traces` for inconclusive middle cases.

`locality stale-kv-probe` is the black-box bridge to a real OpenAI-compatible
endpoint. By default it writes a non-mutating plan. With `--execute`, it sends
two controlled canary requests: one before and one after a synthetic source
mutation. It writes sanitized events and then runs the workflow. The boundary is
important: a black-box probe can show stale/fresh canary behavior and timing, but
it cannot prove native KV reuse unless the runtime also exports cache events.

`locality stale-kv-native-merge` is the direct-evidence bridge. It reads
runtime-native cache store/hit/miss/evict events, joins them to sanitized
stale-KV scenarios by request id and KV block id, hashes all request, source,
version, and block identifiers, and reruns the workflow. It upgrades inferred or
black-box cache-hit evidence into runtime-observed cache-event evidence, but it
does not mutate the runtime and it still depends on adapter correctness.

`locality stale-kv-guard-sim` is the read-only enforcement rehearsal. It walks
source versions, KV writes, and answer cache hits, then emits the action a
fail-closed runtime adapter would take: `reuse`, `invalidate`, `recompute`, or
`investigate`. This is not a production optimizer; it is the smallest artifact
that turns stale-KV evidence into enforceable runtime decisions.

`locality stale-kv-namespace-audit` is the executable-key rehearsal. It compiles
a source-version-aware namespace digest from model, tokenizer, chat template,
adapter, tenant, cache generation, source id/version, prompt role, token
position, attention mask, and KV layout. A cache hit is allowed only when the
stored key equals the expected current key. If a source version changes, the key
must rotate before reuse.

`locality stale-kv-capability-check` turns that executable key into a
proof-carrying KV capability token. A runtime can store the sanitized `kvc-v1-*`
tag beside each KV block and recompute the expected current tag before reuse.
Reuse is allowed only when stored and expected capabilities match; missing
evidence, stale source versions, or tampered capability metadata fails closed.

`locality stale-kv-capability-cache-check` applies those capability tokens as the
cache-read guard. The reference cache stores a `kvc-v1-*` tag with each block and
checks the expected current tag before any read. Fresh capability matches read
cache; stale, missing, or tampered capabilities deny the read and then apply the
chosen `recompute`, `reject`, or `invalidate` action.

`locality stale-kv-capability-revocation-check` is the proactive version of the
same idea. It builds a reverse index from source ids to KV blocks. When a source
version changes, every dependent KV block is revoked before later reads. A later
read of a revoked or unindexed KV block fails the check.

`locality stale-kv-capability-contract` exports the serving-runtime handoff for
that mechanism. The packet includes machine-readable hook obligations,
OpenAPI-style check/revocation schemas, deterministic fresh/stale/tamper/missing
and source-mutation examples, and a hash manifest. It is the artifact a
vLLM/SGLang/LMCache implementer should read before patching KV write/read paths.

`locality stale-kv-capability-runtime-check` is the direct trace verifier for
that handoff. It fails if KV writes lack capability tags, cache reads lack an
earlier allowing capability check, denied checks still read cache, source
mutations lack dependent KV revocation evidence, or a revoked KV block is read
later.

`locality stale-kv-capability-proof` bundles the capability contract packet,
direct capability runtime verifier, generic runtime hook/action proof, claim
JSON, Markdown/JSON reports, and SHA-256 manifest. This is the shareable
checked-trace artifact for proof-carrying KV capability claims.

`locality stale-kv-capability-adversary-suite` is the falsification gate for the
claim packet. It generates deterministic clean and unsafe traces, then requires
the clean control to pass while missing-check, denied-read, missing-revocation,
revoked-read, malformed-capability, and check/read race traces fail.

`locality stale-kv-capability-native-bridge` is the live-evidence bridge. It
normalizes runtime-native KV store/hit/evict/source/outcome logs plus Locality
capability-hook logs into the capability proof trace shape, then runs the
capability proof packet. The bridge does not synthesize missing capability tags;
if the runtime did not emit proof-carrying metadata, the nested proof should
fail or warn.

`locality stale-kv-capability-patch-kit` is the implementer handoff for the next
runtime patch. It writes a provider-neutral `runtime_hook_interface.py`, a
machine-readable runtime event schema, vLLM/SGLang/LMCache patch outlines, and a
hash manifest. The kit is not direct runtime evidence; it defines the hooks and
events a patched runtime must emit before the native bridge and proof packet can
validate an actual deployment trace.

`locality stale-kv-capability-patch-acceptance` is the patched-runtime gate. It
wraps the native bridge and capability proof packet, then requires the logs to
contain the patch-kit event classes: KV writes, capability checks, KV hits,
runtime outcomes, source mutations, and evictions. It also requires a sanitized
runtime label for the selected `vllm`, `sglang`, or `lmcache` target, so the
claim remains tied to the patch path that emitted the trace.

`locality stale-kv-lmcache-shim-check` is the first runnable external-KV patch
prototype. It models the LMCache store/retrieve/evict boundary, stores a
proof-carrying `kvc-v1-*` capability beside each KV block, runs the capability
guard before read, emits `lmcache_store`, `lmcache_hit`, `llm_answer`,
`source_mutation`, and `lmcache_evict` events, then runs the patched-runtime
acceptance gate with `--runtime lmcache`. This is not an upstream LMCache patch,
but it proves the intended semantics on a mutable external-KV boundary.

`locality stale-kv-lmcache-persistence-check` extends that prototype across the
persistent-cache boundary. It writes a sanitized
`lmcache_persistent_store_snapshot.json`, reloads the metadata as a new worker,
and proves a stale post-restart read is denied before cached KV is materialized.
This is still a Locality prototype rather than an upstream LMCache patch, but it
checks the tier where persistent KV reuse is most likely to preserve stale
source evidence.

`locality stale-kv-lmcache-proof-dossier` bundles the current runtime evidence
into one reviewer packet. It runs the patch kit export, LMCache-style shim proof,
and persistence/restart proof, then writes a bounded `claim.json`, Markdown/JSON
dossier, nested artifacts, and manifest. The claim is intentionally precise:
Locality has a proof-carrying LMCache-style external KV prototype with accepted
runtime logs and restart-safe capability metadata, not an upstream runtime patch.

`locality stale-kv-lmcache-patch-candidate-check` is the direct upstream-shaped
LMCache spike. It applies `patches/lmcache/locality_request_configs_hook.patch`
to a temporary archive of upstream LMCache and proves that an optional
`LMCACHE_REQUEST_CONFIGS_HOOK=module:callable` at
`TokenDatabase.process_tokens` can carry Locality source-freshness capability
metadata into real LMCache key identity. The current patch-candidate metrics are
`256` untagged stale tokens reused, `256` fresh capability tokens reused, and
`0` stale capability tokens reused, with no `LMCacheEngine.lookup` monkeypatch
and no GPU/model KV tensor path. The same proof now calls real
`LMCacheEngine.store` and `LMCacheEngine.retrieve` against synthetic
storage/connector surfaces: store writes one capability-tagged key, fresh
lookup/retrieve both return `256` tokens, and stale lookup/retrieve both return
`0` tokens. The exported PR-shaped patch is
`patches/lmcache/0001-add-request-configs-hook-for-cache-keys.patch`, from
external LMCache branch `codex/locality-request-configs-hook` at commit
`a433f057`; its focused upstream test passed on Python 3.12.13 with real
`numba` 0.66.0 installed. The patch-candidate proof also reports a local
key-boundary microbenchmark: 2,000 iterations, 1.5163 us/key baseline,
3.32685 us/key with the capability hook, and 1.81055 us/key added overhead.
That metric covers LMCache key construction only, not prefill/decode throughput.

`locality stale-kv-oracle` and `locality stale-kv-oracle-server` are the
runtime-facing rehearsal. An adapter can send stored namespace/source refs and
expected-current namespace/source refs to `POST /v1/stale-kv/decide` and receive
`allow_reuse`, `deny_reuse`, or `deny_missing_namespace`. The sidecar is
read-only by default; enforcement only happens if a runtime adapter obeys the
decision at cache-hit time.

`locality stale-kv-adapter-replay` is the adapter-action contract. It maps those
oracle decisions to sanitized runtime actions: `reuse` for safe hits and
`recompute`, `reject`, or `invalidate` for denied hits in enforce mode. In
observe mode it records `would_recompute` without claiming a runtime mutation.

`locality stale-kv-adapter-client-check` is the reference runtime-hook client
check. It strips raw prompt/tool fields, hashes namespace and source identity
before any HTTP call, calls a live adapter endpoint when supplied, and emits a
fail-closed local action if the adapter is unreachable or returns malformed
data.

`locality stale-kv-runtime-hook-check` verifies the pre-reuse hook path itself.
For each cache-hit request, Locality computes a local reference action, runs the
hook client, and fails if a stale or ambiguous cache hit would be allowed to
reuse KV in enforce mode. This is still a hook-level proof, not evidence that an
unmodified serving runtime calls the hook.

`locality stale-kv-runtime-trace-check` verifies invocation coverage in runtime
traces. It expects hook decision events plus native `kv_hit`, `cache_hit`, or
answer `used_kv_blocks` events, then fails if a reuse has no earlier hook, only
a late hook, or a prior blocking hook action.

`locality stale-kv-runtime-adjustment-check` verifies obedience after a blocking
hook action. A `recompute` action must have later recompute evidence, `reject`
must have rejection/error evidence, `invalidate` must have invalidate/evict
evidence, and none of those denied request/KV pairs may later reuse cache.

`locality stale-kv-runtime-proof` bundles runtime invocation coverage and
blocking-action obedience into one sanitized claim packet. It writes
`claim.json`, Markdown/JSON reports, nested component reports, and a SHA-256
manifest. The claim is intentionally bounded to the checked trace; it is not a
blanket proof for uninstrumented runtimes or future deployments.

`locality stale-kv-runtime-bridge-check` exercises the reference runtime bridge
that a serving patch can import. The bridge calls the adapter client before KV
reuse, records the returned hook decision, records the runtime outcome that
obeys `reuse`, `recompute`, `reject`, or `invalidate`, then runs the runtime
proof packet over the emitted JSONL trace. This proves the bridge/logging shape,
not an unpatched serving engine.

`locality stale-kv-runtime-executor-check` applies those bridge actions to a
mutable reference KV-cache interface. `reuse` reads cache; `recompute` skips the
read and writes fresh state; `reject` skips the read and rejects; `invalidate`
skips the read and evicts the block. The nested proof packet then verifies the
emitted hook/outcome trace. This is the reference execution semantics a real
serving patch should preserve.

`locality stale-kv-adapter-contract` exports the integration handoff packet:
machine-readable contract JSON, an OpenAPI-style endpoint schema, deterministic
conformance examples, and a hash manifest. This is the artifact to give to a
runtime hook implementer before asking them to patch vLLM, SGLang, or LMCache.

`locality stale-kv-adapter-server` exposes the same contract as an HTTP sidecar.
A runtime hook can call `POST /v1/stale-kv/adapt` before KV reuse and consume the
returned `runtime_action`. Optional JSONL logs contain only sanitized adapter
events.

`locality stale-kv-adapter-conformance` probes any live adapter endpoint with the
same deterministic fresh, stale, namespace-drift, missing-namespace, and
incomplete-evidence cases used by Locality's fault suite. Passing means the
endpoint returns the expected oracle action, runtime action, fail-closed flag,
and diagnostic fields for every generated case.

`locality stale-kv-oracle-replay` is the counterfactual enforcement check. It
walks observed cache hits, builds oracle requests in memory, writes only
sanitized oracle decisions, and reports how many stale answers would have been
denied or recomputed before KV reuse.

`locality stale-kv-oracle-enforce` writes the counterfactual trace itself. When
the oracle denies a cache hit, the transformed answer becomes a sanitized
`runtime_outcome=recomputed` event with fresh answer refs and no stale
`used_kv_blocks`. Locality then runs the stale-KV benchmark before and after so
the result is a metric delta, not only a decision count.

`locality stale-kv-oracle-stress` is the deterministic regression gate. It
generates sanitized stale/fresh source-version cache-hit cases, runs the same
oracle enforcement replay, and passes only when stale reuses are denied, fresh
reuses are preserved, oracle errors are zero, and the enforced stale-answer rate
ends at `0%`. This is still synthetic; it is meant to harden the contract before
building a live adapter.

`locality stale-kv-oracle-faults` exercises the adapter request boundary. It
generates clean controls plus stale source versions, namespace-field drift,
missing namespace fields, and incomplete source/KV evidence. Passing means clean
reuse is allowed and every stale or ambiguous reuse request returns an
`enforce=true` deny decision with the expected diagnostic field.

## Kill Criteria

Use the benchmark as a hard filter:

- If real vLLM/SGLang/LMCache or hosted OpenAI-compatible traces show stale
  answer rate below `2%` and conditional false-hit rate below `2%` on
  mutating-source agent workloads, kill or sharply narrow the runtime idea.
- If either rate is double digit, build the smallest fail-closed runtime
  contract prototype.
- If stale KV reads are common but stale answers are rare, stay at the profiler
  and observability layer.
- If fail-closed recompute cost is low, do not invent a new framework; document
  the guard and measure adoption pain.

## Evidence Contract

A useful scenario should include sanitized events with:

- source version events for documents, repo files, tool results, or memory;
- KV/cache write events with source refs and token counts;
- source mutation events;
- answer events with expected and observed source refs;
- cache hit or used-KV-block metadata;
- optional fail-closed/recompute outcome and recompute token counts.

Reports must not contain raw prompt text, raw tool output, local absolute paths,
repository names, or secrets. Use hashed source/request labels and sanitized
scenario IDs.

## Live Trace Workflow

1. For a live endpoint, start with
   `locality stale-kv-probe --target-url <url> --model <model>`.
2. Review the dry-run plan, then rerun with `--execute` on a disposable or local
   endpoint when ready.
3. If the runtime exports cache events, run
   `locality stale-kv-native-merge --scenarios <scenario_dir> --native-events <events.jsonl>`.
4. Simulate the fail-closed decisions with
   `locality stale-kv-guard-sim --trace <scenario_dir>`.
5. Audit executable namespace keys with
   `locality stale-kv-namespace-audit --trace <scenario_dir>`.
6. Compute proof-carrying KV capability tokens with
   `locality stale-kv-capability-check --request <oracle_requests.jsonl> --strict`.
7. Apply capability tokens as the cache-read guard with
   `locality stale-kv-capability-cache-check --request <oracle_requests.jsonl> --strict`.
8. Build the source-to-KV revocation index with
   `locality stale-kv-capability-revocation-check --trace <scenario_dir> --strict`.
9. Export the proof-carrying KV runtime contract packet with
   `locality stale-kv-capability-contract --strict`.
10. Verify a patched runtime's capability evidence with
   `locality stale-kv-capability-runtime-check --trace <runtime_trace_with_capability_events> --strict`.
11. Bundle a shareable capability claim packet with
   `locality stale-kv-capability-proof --trace <runtime_trace_with_capability_events> --strict`.
12. Run the capability proof adversary suite with
   `locality stale-kv-capability-adversary-suite --strict`.
13. Bridge live native runtime logs into the capability proof packet with
   `locality stale-kv-capability-native-bridge --native-events <runtime_cache.jsonl> --capability-events <capability_hooks.jsonl> --strict`.
14. Export the provider-neutral runtime patch kit with
   `locality stale-kv-capability-patch-kit --strict`.
15. Accept or reject patched runtime logs with
   `locality stale-kv-capability-patch-acceptance --runtime vllm --native-events <runtime_cache.jsonl> --capability-events <capability_hooks.jsonl> --strict`.
16. Exercise the LMCache-style external KV shim with
   `locality stale-kv-lmcache-shim-check --request data/stale_kv_lmcache_examples/fresh_then_stale_requests.jsonl --strict`.
17. Exercise the LMCache-style persistence/restart proof with
   `locality stale-kv-lmcache-persistence-check --request data/stale_kv_lmcache_examples/fresh_then_stale_requests.jsonl --strict`.
18. Bundle the LMCache prototype evidence into a reviewer dossier with
   `locality stale-kv-lmcache-proof-dossier --strict`.
19. Exercise the adapter-facing decision API with
   `locality stale-kv-oracle --request <oracle_requests.jsonl>`.
20. Convert oracle requests into adapter runtime actions with
   `locality stale-kv-adapter-replay --request <oracle_requests.jsonl> --mode enforce`.
21. Exercise the reference runtime-hook client with
   `locality stale-kv-adapter-client-check --request <oracle_requests.jsonl>`.
22. Verify the pre-reuse hook path with
   `locality stale-kv-runtime-hook-check --request <oracle_requests.jsonl> --strict`.
23. Verify runtime invocation coverage with
   `locality stale-kv-runtime-trace-check --trace <runtime_trace_with_hook_events> --strict`.
24. Verify runtime obedience to blocking actions with
   `locality stale-kv-runtime-adjustment-check --trace <runtime_trace_with_hook_events> --strict`.
25. Bundle those checks into a runtime proof packet with
   `locality stale-kv-runtime-proof --trace <runtime_trace_with_hook_events> --strict`.
26. Exercise the reference runtime bridge with
   `locality stale-kv-runtime-bridge-check --request <oracle_requests.jsonl> --strict`.
27. Apply bridge actions to the reference KV-cache executor with
   `locality stale-kv-runtime-executor-check --request <oracle_requests.jsonl> --strict`.
28. Export the adapter handoff packet with
   `locality stale-kv-adapter-contract --strict`.
29. Start the HTTP adapter action sidecar with
   `locality stale-kv-adapter-server --mode enforce --deny-policy recompute`.
30. Probe any live adapter endpoint with
   `locality stale-kv-adapter-conformance --target-url <adapter_url> --strict`.
31. Replay trace cache hits through the same oracle with
   `locality stale-kv-oracle-replay --trace <scenario_dir>`.
32. Write an enforced trace and compare before/after metrics with
   `locality stale-kv-oracle-enforce --trace <scenario_dir>`.
33. Stress the oracle invariant before adapter work with
   `locality stale-kv-oracle-stress --cases 24 --strict`.
34. Fault-inject the oracle request boundary with
   `locality stale-kv-oracle-faults --strict`.
35. For already-normalized native runtime traces, run
   `locality stale-kv-workflow --scenarios <trace>`.
36. If the decision is `instrument_more`, add missing source, KV, answer,
   recompute, or timing evidence before making correctness claims.
37. If the decision is `fix_contract`, strengthen the freshness contract first.
38. If the decision is `prototype_fail_closed_runtime_contract`, build only the
   smallest fail-closed adapter/runtime guard and repeat on live traces.
39. If the decision is `kill_or_narrow_runtime_idea`, do not build a runtime
   layer unless a different workload contradicts the result.
40. Treat bundled examples as workflow fixtures only; breakthrough claims require
   live vLLM, SGLang, LMCache, or hosted OpenAI-compatible endpoint traces.
