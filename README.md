# Locality

[![CI](https://github.com/pranay-dinesh/locality/actions/workflows/ci.yml/badge.svg)](https://github.com/pranay-dinesh/locality/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Locality is a context profiler for self-hosted coding agents.
It finds repeated and stale context before it burns GPU.

Locality profiles coding-agent traces on self-hosted or rented
OpenAI-compatible endpoints and tells users what to cache, compact, clear, keep
sticky, or prewarm.

The narrow loop is:

```text
OpenAI-compatible coding-agent traffic
-> sanitized trace
-> context-waste profile
-> JSON + Markdown report
-> optional policy-pack or live validation when the evidence earns it
```

Locality is not an inference engine, GPU cloud, Kubernetes controller, model
server, custom CUDA project, generic GPU autopilot, or production optimizer. It
is an evidence and hint engine for context freshness, repeated repo/tool
context, duplicate requests, cache-hostile prompt structure, missed locality,
and tool-gap prewarm opportunities.

## Current Status

Locality is alpha-stage research software with a focused, reproducible proof
path. It is useful for local experiments, sanitized trace validation, and design
partner conversations. It is not ready to route production traffic.

The central claim today:

> Coding agents waste meaningful GPU prefill on repeated, stale, duplicate, and
> cache-hostile context before users notice it in latency or spend.

The latest checked-in skewed-agent Modal/vLLM proof:

| Policy | Worker split | Session switches | p95 latency | Duration |
|---|---:|---:|---:|---:|
| `round-robin` | 11 / 10 | 16 | 633.004 ms | 11.138 s |
| `session-affinity` | 15 / 6 | 0 | 830.100 ms | 14.283 s |
| `agent-locality-lease` | 9 / 12 | 1 | 617.199 ms | 10.662 s |

Interpretation:

- vs static affinity, leases reduced worker request imbalance by `66.7%`,
  estimated prefill-token imbalance by `66.7%`, p95 latency by `25.6%`, and
  duration by `25.4%`;
- vs round-robin, leases reduced session worker switches by `93.8%` and cold
  prefix recompute by `40.0%`, with p95 latency down `2.5%`;
- tradeoff: leases accepted `20.0%` more cold-prefix recompute than static
  affinity and retained `6.25%` less worker-local prefix cache value than static
  affinity in this run.

This proof starts two vLLM worker processes in one Modal L4 container. Treat it
as worker-local prefix-cache routing evidence that supports the profiler, not a
physical multi-GPU placement claim.

## Table Of Contents

- [Quickstart](#quickstart)
- [GPU And Serving Primer](#gpu-and-serving-primer)
- [What Locality Does](#what-locality-does)
- [Core Concepts](#core-concepts)
- [End-To-End Workflows](#end-to-end-workflows)
- [Command And Script Map](#command-and-script-map)
- [Input Data Formats](#input-data-formats)
- [Outputs And How To Read Them](#outputs-and-how-to-read-them)
- [Privacy And Security Model](#privacy-and-security-model)
- [Project Boundaries](#project-boundaries)
- [Development](#development)
- [Repository Map](#repository-map)
- [Roadmap](#roadmap)
- [License](#license)

## Quickstart

Requirements:

- Python `3.11+`
- Windows PowerShell, Linux shell, or macOS shell
- No GPU required for the first proof path

Set up a local environment:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

On Linux/macOS:

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"
```

Run the no-GPU context-waste scan:

```powershell
.venv\Scripts\locality.exe scan --trace data\agent_trace_examples\policy_replay_lab
```

It writes:

```text
reports/context_waste_scan/agent_trace_check.json
reports/context_waste_scan/agent_trace_check.md
reports/context_waste_scan/context_waste_report.json
reports/context_waste_scan/context_waste_report.md
```

The report answers the first product question:

```text
How much context is repeated, stale, duplicate, cacheable, cache-hostile,
or probably missing KV/prefix reuse?
```

Run the no-GPU stale-KV correctness smoke benchmark:

```powershell
.venv\Scripts\locality.exe stale-kv-bench --scenario data\stale_kv_bench_examples\mutating_rag.jsonl --out reports\stale_kv_bench_demo
```

Or run the bundled stale-KV suite:

```powershell
.venv\Scripts\locality.exe stale-kv-suite --scenarios data\stale_kv_bench_examples --out reports\stale_kv_suite_demo
```

Before trusting a live trace, check whether it has enough stale-KV evidence:

```powershell
.venv\Scripts\locality.exe stale-kv-evidence --trace data\stale_kv_bench_examples --out reports\stale_kv_evidence_demo
```

Then validate the fail-closed freshness contract that any future runtime layer
must satisfy:

```powershell
.venv\Scripts\locality.exe stale-kv-contract --contract configs\stale_kv\freshness_contract.yaml --evidence-check reports\stale_kv_evidence_demo\stale_kv_evidence_check.json --out reports\stale_kv_contract_demo
```

Or run the full stale-KV decision workflow in one command:

```powershell
.venv\Scripts\locality.exe stale-kv-workflow --scenarios data\stale_kv_bench_examples --contract configs\stale_kv\freshness_contract.yaml --out reports\stale_kv_workflow_demo
```

To prepare a black-box probe for a real OpenAI-compatible endpoint:

```powershell
.venv\Scripts\locality.exe stale-kv-probe --target-url http://127.0.0.1:8000/v1 --model <model_name> --out reports\stale_kv_probe_plan
```

Add `--execute` only when you are ready to send two controlled canary requests
to that endpoint.

If your runtime or cache layer can export native cache events, join them to the
same sanitized stale-KV scenarios:

```powershell
.venv\Scripts\locality.exe stale-kv-native-merge --scenarios data\stale_kv_bench_examples\mutating_rag.jsonl --native-events data\stale_kv_native_events_examples\vllm_cache_events.jsonl --contract configs\stale_kv\freshness_contract.yaml --out reports\stale_kv_native_merge_demo
```

This upgrades inferred or black-box cache-hit evidence into direct
runtime-observed cache-hit evidence when request ids and KV block ids line up.
It still does not mutate the serving runtime.

To see the concrete fail-closed decisions a runtime adapter would need to
enforce:

```powershell
.venv\Scripts\locality.exe stale-kv-guard-sim --trace data\stale_kv_bench_examples\mutating_rag.jsonl --out reports\stale_kv_guard_sim_demo
```

This emits read-only `reuse`, `invalidate`, `recompute`, or `investigate`
decisions for observed cache hits.

To audit the executable freshness namespace a runtime adapter would key on:

```powershell
.venv\Scripts\locality.exe stale-kv-namespace-audit --trace data\stale_kv_namespace_examples\source_version_rotation.jsonl --contract configs\stale_kv\freshness_contract.yaml --out reports\stale_kv_namespace_audit_demo
```

This compiles source-version-aware namespace digests and shows whether a source
mutation rotates the expected cache key before reuse.

To compute proof-carrying KV freshness capabilities:

```powershell
.venv\Scripts\locality.exe stale-kv-capability-check --request data\stale_kv_oracle_examples\runtime_bridge_requests.jsonl --contract configs\stale_kv\freshness_contract.yaml --out reports\stale_kv_capability_demo --strict
```

This emits sanitized `kvc-v1-*` capability tags that a runtime can store beside
KV blocks. Reuse is allowed only when the stored capability equals the current
expected capability; missing evidence, stale context, or tampered capability
metadata fails closed.

To apply those capabilities as the cache-read guard:

```powershell
.venv\Scripts\locality.exe stale-kv-capability-cache-check --request data\stale_kv_oracle_examples\runtime_bridge_requests.jsonl --contract configs\stale_kv\freshness_contract.yaml --deny-policy recompute --out reports\stale_kv_capability_cache_demo --strict
```

This reference cache stores a `kvc-v1-*` capability beside each KV block and
checks the expected current capability before any read. Fresh capability matches
read cache; stale, missing, or tampered capabilities deny the read and apply the
chosen `recompute`, `reject`, or `invalidate` action.

To revoke KV blocks proactively when their source evidence changes:

```powershell
.venv\Scripts\locality.exe stale-kv-capability-revocation-check --trace data\stale_kv_namespace_examples\capability_revocation.jsonl --out reports\stale_kv_capability_revocation_demo --strict
```

This builds a reverse index from source ids to KV blocks. When a source version
changes, dependent KV blocks are revoked before later reads; a later read of a
revoked or unknown block fails the check.

To export the runtime contract a vLLM/SGLang/LMCache patch would implement:

```powershell
.venv\Scripts\locality.exe stale-kv-capability-contract --contract configs\stale_kv\freshness_contract.yaml --out reports\stale_kv_capability_contract_demo --strict
```

This writes a shareable `capability_contract.json`, OpenAPI-style schemas,
deterministic fresh/stale/tamper/missing/revocation examples, and a hash
manifest. The contract spells out the required hooks: store the capability on
KV write, check it before every KV read, fail closed on missing or invalid
evidence, revoke dependent KV blocks on source mutation, and emit proof events.

To verify a patched runtime emitted those proof-carrying capability events:

```powershell
.venv\Scripts\locality.exe stale-kv-capability-runtime-check --trace data\stale_kv_runtime_trace_examples\capability_runtime_contract.jsonl --out reports\stale_kv_capability_runtime_demo --strict
```

This checks the direct runtime trace: KV writes must carry valid `kvc-v1-*`
capabilities, cache reads must have an earlier allowing capability check, denied
checks must not read cache, and source mutations must revoke dependent KV blocks
before later reads.

To bundle the capability contract and runtime evidence into a shareable claim:

```powershell
.venv\Scripts\locality.exe stale-kv-capability-proof --trace data\stale_kv_runtime_trace_examples\capability_runtime_contract.jsonl --contract configs\stale_kv\freshness_contract.yaml --out reports\stale_kv_capability_proof_demo --strict
```

This writes `claim.json`, a Markdown/JSON proof packet, nested capability
contract/runtime reports, a nested generic runtime proof, and a hash manifest.
The claim is intentionally narrow: it proves only the checked trace satisfied
the proof-carrying KV contract.

To run deterministic adversarial traces against that proof packet:

```powershell
.venv\Scripts\locality.exe stale-kv-capability-adversary-suite --contract configs\stale_kv\freshness_contract.yaml --out reports\stale_kv_capability_adversary_demo --strict
```

This generates clean and unsafe capability traces, then asserts the clean control
passes while missing-check, denied-read, missing-revocation, revoked-read,
malformed-capability, and check/read race traces fail.

To bridge live runtime-native cache logs into that proof packet:

```powershell
.venv\Scripts\locality.exe stale-kv-capability-native-bridge --native-events runtime_native_cache.jsonl --capability-events locality_capability_hooks.jsonl --contract configs\stale_kv\freshness_contract.yaml --out reports\stale_kv_capability_native_demo --strict
```

This normalizes vLLM/SGLang/LMCache-style KV store/hit/evict/source/outcome
events plus Locality capability-hook events into
`stale_kv_capability_native_trace.jsonl`, then runs the capability proof packet
over the normalized trace. It does not invent missing capability tags.

To export the provider-neutral patch kit for a runtime implementer:

```powershell
.venv\Scripts\locality.exe stale-kv-capability-patch-kit --contract configs\stale_kv\freshness_contract.yaml --out reports\stale_kv_capability_patch_kit_demo --strict
```

This writes a compilable `runtime_hook_interface.py`, a
`runtime_event_schema.json`, vLLM/SGLang/LMCache patch outlines, and a hash
manifest. The kit is not a runtime patch by itself; it is the concrete
implementation contract for storing capability metadata on KV write, checking it
before KV read, revoking source-stale blocks, emitting proof events, and then
validating the resulting traces with the native bridge and proof packet.

To accept or reject logs from a patched runtime path:

```powershell
.venv\Scripts\locality.exe stale-kv-capability-patch-acceptance --runtime vllm --native-events runtime_native_cache.jsonl --capability-events locality_capability_hooks.jsonl --contract configs\stale_kv\freshness_contract.yaml --out reports\stale_kv_capability_patch_acceptance_demo --strict
```

This wraps the native bridge and capability proof packet, then requires the
runtime trace to include the implementation event classes from the patch kit:
KV writes, capability checks, KV hits, runtime outcomes, source mutations, and
evictions. It also requires a sanitized runtime label for `vllm`, `sglang`, or
`lmcache`, so a passing report is tied to the patched path that emitted it.

To exercise a runnable LMCache-style external KV patch prototype:

```powershell
.venv\Scripts\locality.exe stale-kv-lmcache-shim-check --request data\stale_kv_lmcache_examples\fresh_then_stale_requests.jsonl --contract configs\stale_kv\freshness_contract.yaml --out reports\stale_kv_lmcache_shim_demo --strict
```

This shim stores a proof-carrying `kvc-v1-*` capability beside an external KV
block, runs the capability guard before an LMCache-style read, emits
`lmcache_store`/`lmcache_hit`/`lmcache_evict` native events plus capability hook
events, and then runs the patch acceptance gate with `--runtime lmcache`. It is
still a prototype shim, not an upstream LMCache patch, but it proves the
store/retrieve/evict semantics end to end on a mutable external-KV boundary.

To prove the same capability metadata survives an LMCache-style persistence
and worker-restart boundary:

```powershell
.venv\Scripts\locality.exe stale-kv-lmcache-persistence-check --request data\stale_kv_lmcache_examples\fresh_then_stale_requests.jsonl --contract configs\stale_kv\freshness_contract.yaml --out reports\stale_kv_lmcache_persistence_demo --strict
```

This writes a sanitized `lmcache_persistent_store_snapshot.json`, reloads it as
a new worker, denies the stale post-restart read before cache materialization,
emits proof-compatible LMCache native/capability logs, and then runs patch
acceptance with `--runtime lmcache`. The claim is still bounded to the prototype
trace, but it now exercises the persistence tier where stale KV metadata is most
dangerous.

To exercise the current upstream LMCache key metadata boundary directly:

```powershell
.venv\Scripts\locality.exe stale-kv-lmcache-upstream-check --lmcache-path ..\external\LMCache --request data\stale_kv_lmcache_examples\fresh_then_stale_requests.jsonl --contract configs\stale_kv\freshness_contract.yaml --out reports\stale_kv_lmcache_upstream_demo --strict
```

This imports upstream LMCache and uses its real `CacheEngineKey`,
`ChunkedTokenDatabase.process_tokens`, `StorageManager.batched_contains`, and
`LMCacheEngine.lookup` behavior. Locality stores the capability in
`request_configs["lmcache.tag.locality_capability"]`, which LMCache folds into
cache-key identity and serializes through `CacheEngineKey.to_string()`. The
check snapshots the sanitized upstream key metadata, reloads it, installs a
metadata-only method patch, and proves the upstream lookup path has the shape we
need: an untagged baseline admits a stale persisted hit, a fresh capability hit
still returns 256 tokens, and the stale capability returns 0 tokens before KV
materialization. It is direct upstream API and method-hook evidence, not a
merged LMCache patch.

The repo also carries a minimal upstream patch candidate:

```text
patches/lmcache/locality_request_configs_hook.patch
patches/lmcache/0001-add-request-configs-hook-for-cache-keys.patch
```

That patch adds `LMCACHE_REQUEST_CONFIGS_HOOK=module:callable` at LMCache's
`TokenDatabase.process_tokens` boundary. In the focused proof test, the patch is
applied to a temporary archive of upstream LMCache, then real
`LMCacheEngine.lookup` runs without monkeypatching: the untagged stale baseline
hits 256 tokens, the fresh capability hits 256 tokens, and the stale capability
hits 0 tokens. The proof also calls real `LMCacheEngine.store` and
`LMCacheEngine.retrieve` with synthetic storage/connector surfaces: store writes
one capability-tagged key, fresh lookup/retrieve both return 256 tokens, and
stale lookup/retrieve both return 0 tokens. The same proof emits a key-boundary
microbenchmark for
`ChunkedTokenDatabase.process_tokens`; the current local sample is 2,000
iterations, 1.02555 us/key baseline, 1.86235 us/key with the capability hook, and
0.8368 us/key added overhead. This is key-construction overhead only, not an
end-to-end serving throughput metric.

To emit that patch-candidate proof as a repeatable artifact:

```powershell
.venv\Scripts\locality.exe stale-kv-lmcache-patch-candidate-check --lmcache-path ..\external\LMCache --out reports\stale_kv_lmcache_patch_candidate_demo --strict
```

The external LMCache checkout also has a PR-shaped branch,
`codex/locality-request-configs-hook-origin-dev`, with commit `d5e9ab65` based
on upstream `origin/dev` commit `495cc9a8`. That commit adds the hook plus
upstream regression tests at `tests/v1/test_request_configs_hook.py`; the
exported `0001-...patch` file is the format-patch version of that branch commit.
The upstream test file was validated under Python 3.12.13 with LMCache's
`requirements/common.txt` and `requirements/test.txt` via `uv run --no-project`:
`7 passed in 8.61s`. A native editable LMCache install was not used on this
Windows host because the current LMCache storage extension build fails on
POSIX/GCC-specific C/C++ symbols (`unistd.h`, `__builtin_*`); the hook proof
exercises the pure-Python key, store, lookup, and retrieve boundaries without
GPU or raw KV tensor artifacts in Locality reports.

To bundle the patch kit, LMCache shim proof, and persistence proof into one
shareable claim packet:

```powershell
.venv\Scripts\locality.exe stale-kv-lmcache-proof-dossier --out reports\stale_kv_lmcache_dossier_demo --strict
```

This writes `claim.json`, a Markdown/JSON dossier, nested patch-kit/shim/
persistence artifacts, and a hash manifest. It is the clean reviewer packet for
the current prototype claim: Locality has a proof-carrying LMCache-style
external KV mechanism with accepted runtime logs and restart-safe capability
metadata, but not yet an upstream LMCache patch.

To call the same decision logic as a runtime-facing oracle:

```powershell
.venv\Scripts\locality.exe stale-kv-oracle --request data\stale_kv_oracle_examples\deny_stale_reuse_request.jsonl --contract configs\stale_kv\freshness_contract.yaml --out reports\stale_kv_oracle_demo
```

To map oracle decisions into concrete adapter actions:

```powershell
.venv\Scripts\locality.exe stale-kv-adapter-replay --request data\stale_kv_oracle_examples\deny_stale_reuse_request.jsonl --contract configs\stale_kv\freshness_contract.yaml --mode enforce --deny-policy recompute --out reports\stale_kv_adapter_replay_demo --strict
```

This writes sanitized adapter events where `allow_reuse` becomes `reuse` and
oracle-denied cache hits become `recompute`, `reject`, or `invalidate` according
to the selected deny policy. It is still a harness, not a vLLM/SGLang patch.

To exercise the reference runtime-hook client:

```powershell
.venv\Scripts\locality.exe stale-kv-adapter-client-check --request data\stale_kv_oracle_examples\deny_stale_reuse_request.jsonl --contract configs\stale_kv\freshness_contract.yaml --mode enforce --deny-policy recompute --out reports\stale_kv_adapter_client_check_demo --strict
```

Add `--target-url http://127.0.0.1:8092` to call a live adapter sidecar. The
client strips raw prompt/tool fields, hashes namespace/source identity before
HTTP calls, and fails closed locally if the adapter is unreachable or malformed.

To verify the runtime-hook decision path itself:

```powershell
.venv\Scripts\locality.exe stale-kv-runtime-hook-check --request data\stale_kv_oracle_examples\deny_stale_reuse_request.jsonl --contract configs\stale_kv\freshness_contract.yaml --mode enforce --deny-policy recompute --out reports\stale_kv_runtime_hook_demo --strict
```

This computes a local reference action, runs the hook client, and reports
`unsafe_reuse_count`, `stale_reuse_prevented_count`, and contract mismatches
before you patch a real vLLM/SGLang/LMCache cache-hit path.

To verify a runtime trace proves the hook ran before KV reuse:

```powershell
.venv\Scripts\locality.exe stale-kv-runtime-trace-check --trace data\stale_kv_runtime_trace_examples\hook_coverage.jsonl --out reports\stale_kv_runtime_trace_demo --strict
```

Use this on traces that contain both hook decisions and native `kv_hit`,
`cache_hit`, or answer `used_kv_blocks` events. It reports hook coverage,
missing hooks, late hooks, denied-reuse violations, protected tokens, and
unprotected tokens.

To verify the runtime obeyed blocking hook actions:

```powershell
.venv\Scripts\locality.exe stale-kv-runtime-adjustment-check --trace data\stale_kv_runtime_trace_examples\adjustment_evidence.jsonl --out reports\stale_kv_runtime_adjustment_demo --strict
```

This requires concrete recompute, reject, or invalidate/evict evidence after
blocking hook actions, and fails if a denied request/KV pair later reuses cache.

To bundle invocation coverage and adjustment obedience into one claim packet:

```powershell
.venv\Scripts\locality.exe stale-kv-runtime-proof --trace data\stale_kv_runtime_trace_examples\runtime_proof.jsonl --out reports\stale_kv_runtime_proof_demo --strict
```

This writes a sanitized `claim.json`, Markdown/JSON proof packet, nested
runtime trace and adjustment reports, and a hash manifest. The claim is explicit:
it proves only the checked trace, not an uninstrumented or future runtime.

To exercise the reference runtime bridge that a serving patch would call:

```powershell
.venv\Scripts\locality.exe stale-kv-runtime-bridge-check --request data\stale_kv_oracle_examples\runtime_bridge_requests.jsonl --contract configs\stale_kv\freshness_contract.yaml --mode enforce --deny-policy recompute --out reports\stale_kv_runtime_bridge_demo --strict
```

The bridge calls the adapter client before reuse, emits the hook decision,
records the runtime outcome that obeyed `reuse`, `recompute`, `reject`, or
`invalidate`, then runs the runtime proof packet over that emitted trace. This
still does not patch vLLM/SGLang/LMCache by itself; it is the smallest reference
surface a real patch can import.

To execute those actions against a mutable reference KV cache:

```powershell
.venv\Scripts\locality.exe stale-kv-runtime-executor-check --request data\stale_kv_oracle_examples\runtime_bridge_requests.jsonl --contract configs\stale_kv\freshness_contract.yaml --mode enforce --deny-policy recompute --out reports\stale_kv_runtime_executor_demo --strict
```

The executor applies `reuse` as a cache read, `recompute` as a skipped cache read
plus fresh write, `reject` as a skipped cache read plus request rejection, and
`invalidate` as a skipped cache read plus cache eviction. It then runs the
runtime proof packet over the emitted trace.

To export a shareable adapter integration contract packet:

```powershell
.venv\Scripts\locality.exe stale-kv-adapter-contract --contract configs\stale_kv\freshness_contract.yaml --out reports\stale_kv_adapter_contract_demo --strict
```

This writes `adapter_contract.json`, `adapter_openapi.json`, deterministic
conformance examples, and a hash manifest that an adapter implementer can use
without reading Locality internals.

To expose the same adapter action contract over HTTP:

```powershell
.venv\Scripts\locality.exe stale-kv-adapter-server --host 127.0.0.1 --port 8092 --mode enforce --deny-policy recompute --event-log reports\stale_kv_adapter_events.jsonl
```

Adapters can `POST /v1/stale-kv/adapt` before KV reuse and consume a concrete
`runtime_action`: `reuse`, `recompute`, `reject`, or `invalidate`.

To test any live adapter endpoint against Locality's contract:

```powershell
.venv\Scripts\locality.exe stale-kv-adapter-conformance --target-url http://127.0.0.1:8092 --mode enforce --deny-policy recompute --out reports\stale_kv_adapter_conformance_demo --strict
```

This sends deterministic fresh, stale, namespace-drift, missing-namespace, and
incomplete-evidence probes to `POST /v1/stale-kv/adapt` and fails unless the live
endpoint returns the expected fail-closed runtime actions.

To replay a trace counterfactually through that oracle:

```powershell
.venv\Scripts\locality.exe stale-kv-oracle-replay --trace data\stale_kv_namespace_examples\source_version_rotation.jsonl --contract configs\stale_kv\freshness_contract.yaml --out reports\stale_kv_oracle_replay_demo
```

This reports how many stale answers the oracle would have denied or recomputed
before KV reuse.

To write the oracle-enforced counterfactual trace and compare stale-KV metrics
before and after:

```powershell
.venv\Scripts\locality.exe stale-kv-oracle-enforce --trace data\stale_kv_namespace_examples\source_version_rotation.jsonl --contract configs\stale_kv\freshness_contract.yaml --out reports\stale_kv_oracle_enforce_demo
```

This produces an enforced sanitized trace plus original/enforced benchmark
reports.

To stress that oracle across generated stale/fresh source-version cases:

```powershell
.venv\Scripts\locality.exe stale-kv-oracle-stress --cases 24 --contract configs\stale_kv\freshness_contract.yaml --out reports\stale_kv_oracle_stress_demo --strict
```

This passes only when every generated stale KV reuse is denied, every generated
fresh reuse is preserved, oracle errors are zero, and the enforced stale-answer
rate is `0%`.

To fault-inject the oracle request boundary adapters will call:

```powershell
.venv\Scripts\locality.exe stale-kv-oracle-faults --contract configs\stale_kv\freshness_contract.yaml --out reports\stale_kv_oracle_faults_demo --strict
```

This generates clean, stale, namespace-drift, missing-namespace, and incomplete
source/KV-evidence requests. It passes only when clean reuse is allowed and every
ambiguous or stale reuse fails closed with `enforce=true`.

For adapter experiments, run the read-only HTTP sidecar:

```powershell
.venv\Scripts\locality.exe stale-kv-oracle-server --host 127.0.0.1 --port 8091 --decision-log reports\stale_kv_oracle_decisions.jsonl
```

Adapters can `POST /v1/stale-kv/decide` before KV reuse and enforce
`deny_reuse` or `deny_missing_namespace`.

That report answers the narrower research question behind a possible runtime
breakthrough:

```text
When documents or tool results mutate, did cached KV make the answer reflect
an old source version?
```

For your own sanitized trace:

```powershell
.venv\Scripts\locality.exe scan --trace <sanitized_trace_dir_or_jsonl> --out reports\my_context_waste
```

To watch live local traffic, put Locality in front of a self-hosted or rented
OpenAI-compatible endpoint:

```powershell
.venv\Scripts\locality.exe gateway --target-url http://localhost:8000/v1 --watch
```

Point your coding agent at:

```text
http://127.0.0.1:8088/v1
```

Then summarize the newest gateway trace from the last hour:

```powershell
.venv\Scripts\locality.exe report --last 1h
```

`gateway` records sanitized counters, hashes, token counts, cache flags, and
timing metadata. It should not record prompts, completions, raw tool outputs,
secrets, local absolute paths, or repository names. If it does, treat that as a
security bug.

When you want the older validation path, run the bundled no-GPU proof:

```powershell
.venv\Scripts\locality.exe demo
```

The demo uses bundled sanitized fixtures, so it also works when Locality is run
from outside the repository root after installation. It writes a report-only
policy pack:

```text
.locality/demo/profile.json
.locality/demo/agent_trace_check.json
.locality/demo/agent_trace_check.md
.locality/demo/policy.yaml
.locality/demo/manifest.json
.locality/demo/replay_results.csv
.locality/demo/report.md
.locality/demo/policy_pack_check.json
.locality/demo/policy_pack_check.md
```

For lower-level privacy preflight, `trace-check` verifies that a trace is
readable, useful, and does not appear to contain raw prompts, completions, tool
outputs, or common secret patterns:

```powershell
.venv\Scripts\locality.exe trace-check --trace data\agent_trace_examples\policy_replay_lab
```

`trace-check` also reports `context_phase_evidence`: sanitized inferred context
phases, same-session phase shifts, cache-hot follow-up prefix tokens,
prefill/decode proxy rows, response-cache duplicate tokens, and compaction
opportunity tokens. Treat this as a preflight for AutoLocality policy discovery,
not proof of exact engine KV-cache events. Use `--strict` here too when trace
warnings should fail CI.

Generate a report-only policy pack when you need a routing/locality validation
artifact:

```powershell
.venv\Scripts\locality.exe policy-pack --trace data\agent_trace_examples\policy_replay_lab --out reports\my_policy_pack
```

Before sharing the pack or using it to plan a live validation run, check it:

```powershell
.venv\Scripts\locality.exe policy-pack-check --pack reports\my_policy_pack
```

The pack check keeps the source trace phase evidence visible as
`source_context_phase_evidence`, so a reviewer can tell whether the policy
recommendation is backed by phase/prefix/decode waste signals or only by a thin
replayable trace.

For CI or partner handoff gates, add `--strict` so warnings fail non-zero:

```powershell
.venv\Scripts\locality.exe policy-pack-check --pack reports\my_policy_pack --strict
```

Then create a shareable archive. The archive command reruns the same validation
and refuses to write a zip if a manifest-covered evidence file was changed after
pack generation:

```powershell
.venv\Scripts\locality.exe policy-pack-archive --pack reports\my_policy_pack --out reports\my_policy_pack.zip --strict
```

Anyone who receives the archive can verify the zip directly:

```powershell
.venv\Scripts\locality.exe policy-pack-check --pack reports\my_policy_pack.zip --strict
```

For zip inputs, `policy-pack-check` writes a sidecar check directory named
`<zip-stem>_policy_pack_check` unless `--out` is provided. That directory
contains the check JSON/Markdown and a safely extracted copy of the exact
archive contents under a content-hash folder.

For the underlying commands, run the no-GPU proof path manually:

```powershell
.venv\Scripts\locality.exe policy-replay-lab --trace data\agent_trace_examples\policy_replay_lab --out reports\policy_replay_lab_demo
.venv\Scripts\locality.exe policy-autotune --trace data\agent_trace_examples\policy_replay_lab --out reports\policy_autotune_demo
.venv\Scripts\locality.exe pause-resume-lab --trace data\agent_trace_examples\pause_resume_lab --out reports\pause_resume_lab_demo
.venv\Scripts\locality.exe agent-locality-proof --evidence data\agent_trace_examples\agent_locality_skewed_proof\agent_locality_lease_comparison_summary.json --out reports\agent_locality_skewed_proof
```

`policy-autotune` also writes `results.tsv`, `progress.json`, and
`best_policy.json`, so the offline AutoLocality winner and its baseline deltas
can be inspected without parsing the Markdown report.

`pause-resume-lab` compares the real pause timing in an agent trace against a
compressed-pause counterfactual, then checks whether a resume-aware locality
candidate recovers warm-prefix tokens that an ordinary short lease would
recompute.

Read:

```text
reports/agent_locality_skewed_proof/agent_locality_skewed_proof.md
```

Check local readiness before using a real backend:

```powershell
.venv\Scripts\locality.exe doctor
```

`doctor` checks Python, SQLite, NVIDIA and AMD/ROCm tooling, optional serving
modules, Modal, Ollama, and local OpenAI-compatible `/v1/models` endpoints. Use
`--skip-endpoints` when you only want static environment checks:

```powershell
.venv\Scripts\locality.exe doctor --skip-endpoints
.venv\Scripts\locality.exe doctor --skip-endpoints --json
```

`doctor --json` redacts the local hostname by default so the output is safe to
paste into a public issue. Use `--include-hostname` only for private/internal
debugging.

Run the full local test suite:

```powershell
.venv\Scripts\ruff.exe check
.venv\Scripts\mypy.exe src
.venv\Scripts\pytest.exe -q
```

The current suite passes without an NVIDIA GPU.

## GPU And Serving Primer

This section is for ML/software engineers who are new to GPU serving.
For a deeper glossary of routing, cache, and latency terms, see
[Locality Concepts](docs/concepts.md).

### GPU

A GPU is an accelerator built for doing many numeric operations in parallel.
LLM inference spends most of its time doing matrix multiplications and attention
operations, which map well to GPUs.

In Locality, "GPU" usually means the accelerator that runs an LLM serving
worker such as vLLM or SGLang. Locality itself does not implement kernels or
serve model weights.

### Model Server

A model server accepts API requests and runs the model on a GPU. Examples:

- `vLLM`
- `SGLang`
- `Ollama`
- any OpenAI-compatible `/v1/chat/completions` endpoint

Locality can sit in front of these servers as a thin gateway, or it can read
their exported request traces after the fact.

### Worker

A worker is a serving process or instance that handles model requests. In a
single machine, you might run two vLLM worker processes on different ports. In
a real fleet, workers may map to different GPUs or hosts.

Locality records worker labels such as `worker-00`, not raw topology secrets.

### Prefill

Prefill is the first part of an LLM request, where the model reads the prompt
tokens and builds internal attention state. Long prompts make prefill expensive.

Agent workloads often have long repeated system/developer/tool/workspace
prefixes, so prefill can dominate cost and latency.

### Decode

Decode is the part after prefill where the model generates output tokens one by
one. Decode is often measured by per-output-token time.

### TTFT

TTFT means "time to first token." It is the user-visible delay before streaming
starts. Long prompts, cold prefix cache, queueing, or overloaded workers can
raise TTFT.

### TPOT

TPOT means "time per output token." It measures decode speed once generation
has started.

### KV Cache

Transformer inference stores intermediate attention state in a key/value cache,
usually called the KV cache. If a future request repeats the same prefix on the
same worker, the server may reuse cached state instead of recomputing it.

That is why locality matters: the same session on the same worker can be
faster, but pinning every session forever can overload one worker.

### Prefix Cache

Prefix caching is a common KV-cache optimization. If two requests share the
same beginning of the prompt, the server can reuse work for that stable prefix.

Locality treats prefix identity as a hash or token count, not as raw prompt
text.

### Round-Robin

Round-robin routing sends each request to the next worker in order. It balances
request counts, but it can destroy locality because related turns bounce across
workers.

### Session Affinity

Session affinity keeps a session on one worker. It preserves locality, but it
can be too sticky when one long-running "whale" agent keeps one worker busy
while others are idle.

### Locality Lease

A locality lease keeps a session on a worker only while a safe locality signal
is hot. After the lease expires, the route can be released and reassigned.

This is Locality's current wedge: bounded locality rather than permanent
affinity.

### GPU Telemetry

Telemetry is hardware observation: temperature, power draw, energy counters,
throttle flags, utilization, and memory use. Locality can ingest GPU telemetry
when available, but the locality-lease proof does not require physical GPU
telemetry.

### Modal

Modal is a cloud runtime used here to launch reproducible vLLM probes on an L4
GPU. Modal credits are only needed for live validation packets. The first
offline proof path runs locally without cloud spend.

## What Locality Does

Locality has five main surfaces.

### 1. Agent Gateway

The gateway accepts OpenAI-compatible chat-completion requests and forwards
them to one or more local upstreams.

It can:

- canonicalize stable system/developer context;
- map `developer` messages to `system` for local engine compatibility;
- deduplicate deterministic repeated calls when `temperature=0`;
- route across workers with `round-robin`, `session-affinity`,
  `agent-locality-lease`, or the experimental
  `resume-aware-locality-lease`;
- write sanitized packet files under `runs/locality_gateway_<timestamp>/`.

It should not record prompts, completions, raw tool output, secrets, or
customer data in packet metadata.

### 2. Live Connect

`locality connect` wraps the gateway in a live advisory loop. It proxies
OpenAI-compatible traffic, writes sanitized packet traces, optionally samples an
aggregate Prometheus metrics endpoint, and periodically emits a current
AutoLocality recommendation.

It writes:

- `live_window_report.json`
- `live_window_report.md`
- `current_recommendation.json`
- `experiment_plan.json` and `.md` with the candidate, baselines, success
  metrics, and dry-run validation guardrails
- `validation_handoff.json` and `.md` with the controlled-comparison checklist
  and per-policy probe command templates
- validation-readiness checks that label windows as `validation-ready`,
  `smoke-only`, or `not-ready`
- timestamped `windows/<timestamp>/` snapshots
- AutoLocality `results.tsv`, `progress.json`, and `best_policy.json` once the
  current window has enough replayable rows.
- pause/resume sidecar evidence when real agent pauses may change the live
  validation policy set.

It is dry-run advisory by default: `observe-only` routing, no connector response
cache, no production mutation claim. Exact per-request KV-cache attribution
requires engine instrumentation.

### 3. Offline Policy Lab

The policy lab reads sanitized traces and simulates routing policies without a
live model server.

It can:

- replay `round-robin`, `session-affinity`,
  `prefix-aware-load-fallback`, and `agent-locality-lease`;
- sweep lease durations;
- run a multi-scenario discovery suite;
- autotune `lease_ms` and `min_prefix_tokens`;
- run an AutoLocality suite that aggregates scenario winners and refusal cases;
- write deterministic JSON/Markdown reports plus AutoLocality
  `results.tsv`, `progress.json`, and `best_policy.json` artifacts.

AutoLocality artifacts include `context_phase_signals` so the winner is tied to
sanitized phase shifts, phase-entry prefix tokens, cache-hot follow-up tokens,
prefill/decode proxy rows, response-cache opportunities, and compaction
opportunity tokens.
They also include `pause_resume_validation`; when that block finds real-pause
sensitivity, Connect adds `resume-aware-locality-lease` as an extra validation
arm rather than treating the offline winner as final.

This is the fastest way to test whether a trace contains useful locality
signal.

### 4. Live Validation Packets

The live probe scripts run real OpenAI-compatible model calls against vLLM,
SGLang, Ollama, or Modal-hosted vLLM.

They produce packet directories with:

- `agent_trace.jsonl`
- `cache_events.jsonl`
- request dumps such as `vllm_request_dump.json`
- summary JSON files
- optional `nvidia_smi.csv`

The goal is to confirm, partially confirm, reject, or qualify an offline
recommendation.

### 5. Advisor And Import Checks

The advisor reads local evidence files and produces human-readable reports and
CSV matrices.

It can join:

- agent workflow spans;
- serving request traces;
- cache/session events;
- live-engine benchmark summaries;
- GPU telemetry files or SQLite telemetry runs.

This path is useful for design partners who can export sanitized evidence but
do not want to run Locality in front of production traffic.

## Core Concepts

### Sanitized Trace

A sanitized trace is a JSON/JSONL file that keeps safe metadata:

- workflow/session IDs or hashes;
- span kind;
- timestamps;
- token counts;
- model/engine/worker labels;
- prefix/cache hashes;
- cache hit/miss counters;
- routing labels.

It does not contain prompts, completions, customer text, tool outputs, secrets,
raw logs, raw code, raw KV tensors, or model weights.

### Workflow Family

A workflow family is a coarse label such as `coding-agent`, `research-agent`,
or `support-agent`. It lets Locality compare behavior by kind of agent work
rather than by individual user or customer.

### Stable Prefix

A stable prefix is repeated prompt context: system instructions, developer
messages, tool schemas, workspace summaries, or other safe repeated context.
Locality estimates how much stable prefix exists without storing the text.

### `min_prefix_tokens`

`min_prefix_tokens` is a threshold used by phase-locality leases. If a request
does not have enough reusable prefix, Locality should not create a lease.

The checked-in autotune proof discovers:

```text
phase-locality-lease@250ms/min_prefix=1600
```

### Whale Agent

A whale agent is a session that runs longer or heavier than the rest of the
workload. Static affinity can overload the worker holding that whale.

The skewed proof creates one whale agent and four normal agents to expose this
risk.

### Evidence Packet

An evidence packet is the output of a Locality run: traces, summaries, reports,
and CSVs that explain a recommendation. It is a decision aid, not an automatic
config change.

## End-To-End Workflows

### Workflow 1: Five-Minute No-GPU Lease Proof

Use this when someone wants to understand the core idea quickly.

```powershell
.venv\Scripts\locality.exe policy-replay-lab --trace data\agent_trace_examples\policy_replay_lab --out reports\policy_replay_lab_demo
.venv\Scripts\locality.exe policy-autotune --trace data\agent_trace_examples\policy_replay_lab --out reports\policy_autotune_demo
.venv\Scripts\locality.exe pause-resume-lab --trace data\agent_trace_examples\pause_resume_lab --out reports\pause_resume_lab_demo
.venv\Scripts\locality.exe agent-locality-proof --evidence data\agent_trace_examples\agent_locality_skewed_proof\agent_locality_lease_comparison_summary.json --out reports\agent_locality_skewed_proof
.venv\Scripts\locality.exe agent-locality-repeat-summary --expect-negative-control --evidence data\agent_trace_examples\agent_locality_negative_control\run_1\agent_locality_lease_comparison_summary.json --evidence data\agent_trace_examples\agent_locality_negative_control\run_2\agent_locality_lease_comparison_summary.json --out reports\agent_locality_negative_control
```

What happens:

1. `policy-replay-lab` replays the bundled trace across routing policies,
   including a prefix-aware load-fallback prior-art baseline.
2. `policy-autotune` searches the phase-locality lease parameter space.
3. `pause-resume-lab` falsifies the compressed-pause assumption by comparing
   real pause timing with a pause-compressed counterfactual.
4. `agent-locality-proof` packages checked-in live Modal/vLLM evidence into a
   concise report.
5. `agent-locality-repeat-summary --expect-negative-control` verifies that a
   no-locality holdout does not promote the lease policy.

Main output:

```text
reports/agent_locality_skewed_proof/agent_locality_skewed_proof.md
reports/agent_locality_negative_control/agent_locality_repeat_summary.md
reports/pause_resume_lab_demo/pause_resume_lab.md
```

### Workflow 2: Run The Agent Gateway Locally

Use this when you have an OpenAI-compatible local model server.

Start vLLM:

```powershell
vllm serve Qwen/Qwen2.5-1.5B-Instruct --host 0.0.0.0 --port 8000 --generation-config vllm --enable-prefix-caching
```

Start Locality in front of it:

```powershell
.venv\Scripts\locality.exe agent-gateway --upstream-base-url http://127.0.0.1:8000/v1 --port 8088
```

Point an agent SDK at:

```text
http://127.0.0.1:8088/v1
```

For two upstream workers:

```powershell
.venv\Scripts\locality.exe agent-gateway --upstream worker-a=http://127.0.0.1:8000/v1 --upstream worker-b=http://127.0.0.1:8001/v1 --affinity-policy agent-locality-lease --port 8088
```

Useful request metadata:

```json
{
  "metadata": {
    "locality": {
      "session_id": "sess-123",
      "step_id": "edit-04",
      "affinity_lease_ms": 250,
      "min_prefix_tokens": 1600,
      "tool_wait_expected_ms": 600
    }
  }
}
```

What gets written:

```text
runs/locality_gateway_<timestamp>/agent_trace.jsonl
runs/locality_gateway_<timestamp>/request_dump.jsonl
```

### Workflow 3: Run Live Connect

Use this when you want the live advisory loop instead of only packet capture.

```powershell
.venv\Scripts\locality.exe connect --target http://127.0.0.1:8000/v1 --metrics http://127.0.0.1:8000/metrics --port 8088
```

Point the agent SDK at:

```text
http://127.0.0.1:8088/v1
```

Main outputs:

```text
runs/locality_connect_<timestamp>/live_window_report.md
runs/locality_connect_<timestamp>/current_recommendation.json
runs/locality_connect_<timestamp>/experiment_plan.md
runs/locality_connect_<timestamp>/runtime_control_state.md
runs/locality_connect_<timestamp>/connector_contract.md
runs/locality_connect_<timestamp>/validation_handoff.md
runs/locality_connect_<timestamp>/window_history.tsv
runs/locality_connect_<timestamp>/window_history_summary.md
runs/locality_connect_<timestamp>/validation_history.tsv
runs/locality_connect_<timestamp>/validation_history_summary.md
runs/locality_connect_<timestamp>/autolocality/best_policy.json
```

`live_window_report.json`, `current_recommendation.json`, and
`/locality/status` include `claim_readiness`. Treat `validation-ready` as the
point where a controlled live comparison is justified, not as proof that a
policy should be adopted. `window_history.tsv` and
`window_history_summary.json` keep the same readiness signal across refreshes;
`experiment_plan.json` names the candidate, round-robin/session-affinity
baselines, success metrics, promotion gate, and guardrails for the next
controlled run. `runtime_control_state.json` is the external-wrapper polling
contract: it summarizes whether the sandbox should keep observing, collect a
controlled comparison, hold for follow-up validation, prepare operator review,
or revert an externally applied candidate. `connector_contract.json` is the
provider-sandbox integration contract: it names the endpoints, wrapper action
mapping, required artifacts, and command templates a Modal/Brev/local wrapper
would poll without Locality becoming an automatic production scheduler.
`validation_handoff.json` adds a stricter stability flag before stronger claims.
`live_window_report.json` also includes `context_phase_signals`: sanitized
phase-shift, phase-entry prefix-token, cache-hot follow-up, prefill/decode proxy,
response-cache, and compaction opportunity counters for reviewing where agent
context is wasting serving work.
`autolocality/pause_resume_lab/` records whether real pauses make an ordinary
lease look too optimistic and whether `resume-aware-locality-lease` should be
tested as an additional live arm.

Before sharing or trusting a connector run:

```powershell
.venv\Scripts\locality.exe connect-check --run runs\locality_connect_<timestamp> --strict
```

After running the handoff's policy comparison commands, join the observed
summary back to the live prediction:

```powershell
.venv\Scripts\locality.exe connect-validate --run runs\locality_connect_<timestamp> --validation reports\agent_locality_compare\agent_locality_lease_comparison_summary.json --out reports\locality_live_validation_ledger
```

That output includes `connect_check/`, `policy_validation_ledger.json/.md`, and
`live_connect_validation_summary.json/.md`. The live summary repeats the
validated `experiment_plan` so reviewers can connect the verdict to a specific
candidate, baseline set, success metric set, and promotion gate. It also adds a
`plan_evaluation` that marks primary metric comparisons as pass, tie, fail, or
unknown across baselines. Each successful `connect-validate` appends the compact
outcome to `validation_history.jsonl/.tsv` and refreshes
`validation_history_summary.json/.md` on the connector run. When the
pause/resume sidecar planned a `resume-aware-locality-lease` arm and live
evidence selects it, the summary records `confirmed_refinement`, keeps the
original plan candidate, and exposes the selected refinement for operator
review.

Package the checked run, sanitized current-window trace, connector checks, and
validation ledger into a single review packet:

```powershell
.venv\Scripts\locality.exe connect-archive --run runs\locality_connect_<timestamp> --validation-dir reports\locality_live_validation_ledger --out reports\locality_live_validation_packet.zip
```

The archive is allowlisted; it includes the evidence needed to reproduce the
claim review and excludes raw request dumps or unrelated sandbox files. Its
manifest repeats the plan evaluation, planned refinement, observed winner, and
selected validation subject for quick provider-wrapper review.
Recipients can verify the packet without extracting it manually:

```powershell
.venv\Scripts\locality.exe connect-archive-check --archive reports\locality_live_validation_packet.zip --out reports\locality_live_validation_packet_check --strict
```

The archive check validates manifest hashes, privacy boundaries, payload
consistency, and replayed connector/trace validator results from the bundled
artifacts so stale embedded reports cannot make edited evidence look clean.

While it is running, inspect the live loop at:

```text
http://127.0.0.1:8088/locality/status
http://127.0.0.1:8088/locality/recommendation
http://127.0.0.1:8088/locality/experiment-plan
http://127.0.0.1:8088/locality/control-state
http://127.0.0.1:8088/locality/connector-contract
http://127.0.0.1:8088/locality/live-window
http://127.0.0.1:8088/locality/history-summary
http://127.0.0.1:8088/locality/validation-history
http://127.0.0.1:8088/locality/validation-handoff
```

Or capture the current connector contract/control-state pair as a provider
sandbox snapshot:

```powershell
.venv\Scripts\locality.exe connect-poll --connector http://127.0.0.1:8088 --out reports\locality_connector_poll
```

Use `--watch` to keep appending `connector_poll_history.jsonl/.tsv` and
refreshing `connector_poll_summary.json/.md` while the connector is running.
Each poll carries a deterministic `decision_fingerprint`; the history marks
`decision_changed` events when the wrapper action or candidate-relevant state
changes, including a live-selected planned refinement. The snapshot also
includes an `automation_hint` so sidecars can dedupe operator notifications,
validation jobs, and sandbox rollback actions by the fingerprint. The hint also
contains a `locality-connector-action-plan-v1` payload with symbolic required
artifacts and Locality command templates for the next evidence step; it remains
read-only with `runtime_mutation_allowed: false`.

Before trusting sidecar automation hints:

```powershell
.venv\Scripts\locality.exe connect-poll-check --poll-dir reports\locality_connector_poll --strict
```

The poll check verifies fingerprints, history rollups, dry-run boundaries, and
action-plan boundaries, plus candidate/selected-policy consistency, before a
wrapper acts on an automation hint. Action-plan commands must stay inside the
approved Locality connector/check/archive surface, keep provider/runtime
mutation disabled, avoid credential-bearing URLs, and use a boolean
operator-review flag.

For an existing local, Ollama, SGLang, vLLM, or provider sandbox endpoint, write
a portable dry-run harness plan first:

```powershell
.venv\Scripts\locality.exe connect-sidecar-plan --target http://127.0.0.1:8000/v1 --provider-label local --out reports\locality_connector_sidecar_harness_plan
```

The plan emits `connector_sidecar_harness_plan.json/.md` with relative command
steps for `connect`, a sanitized packet probe, `connect-check`, `connect-poll`,
`connect-poll-check`, `connect-sidecar --dry-run`, and
`connect-sidecar-check`, `connect-sidecar-run-check`, and the run archive
create/check commands. It rejects target URLs with embedded credentials and
does not authorize provider/runtime mutation. `connect-sidecar-plan-check`
also requires the exact expected command step set and rejects duplicate,
unknown, shell-chained, or credential-like command manifests before an operator
runs the harness.

Check the plan before running it:

```powershell
.venv\Scripts\locality.exe connect-sidecar-plan-check --plan reports\locality_connector_sidecar_harness_plan --strict
```

After following the plan, verify the produced connect/poll/sidecar evidence:

```powershell
.venv\Scripts\locality.exe connect-sidecar-run-check --plan reports\locality_connector_sidecar_harness_plan --strict
```

The run check requires plan artifact labels to be relative paths inside the
declared workspace, then reruns the sidecar validator against
`sidecar_events.jsonl/.tsv` and `sidecar_summary.json/.md`, so stale
sidecar-check reports cannot hide changed sidecar evidence.

Then package the checked dry-run evidence for review:

```powershell
.venv\Scripts\locality.exe connect-sidecar-run-archive --plan reports\locality_connector_sidecar_harness_plan --out reports\locality_connector_sidecar_harness_run.zip
```

Verify the packet before sharing or trusting it:

```powershell
.venv\Scripts\locality.exe connect-sidecar-run-archive-check --archive reports\locality_connector_sidecar_harness_run.zip --strict
```

The archive contains the plan, run-check report, connect check, poll check and
summary, plus sidecar check, summary, JSONL, and TSV artifacts. Its manifest
records hashes and repeats the non-mutating dry-run boundary; the archive check
validates manifest privacy flags, the exact allowed member set, checks those
hashes, and rescans payloads for raw text, local paths, and secret-like
strings. It also replays the embedded sidecar and sidecar-run validation so
stale check reports cannot hide changed connect, poll, or sidecar evidence.

To run the first Locality sidecar loop over those hints:

```powershell
.venv\Scripts\locality.exe connect-sidecar --poll-dir reports\locality_connector_poll --out reports\locality_connector_sidecar
```

`connect-sidecar` is dry-run by default. It validates poll artifacts, dedupes by
`decision_fingerprint`, inspects `automation_hint.action_plan`, and writes
`sidecar_events.jsonl/.tsv` plus `sidecar_summary.json/.md` with every planned or
skipped action and the reason. With `--connector`, it polls the running Locality
connector before processing the action plan. `--execute` is explicit and only
considers concrete, placeholder-free `locality ...` evidence commands from the
approved connector/check/archive surface; provider/runtime mutation remains
disabled. Executed command artifacts retain return codes and output byte counts,
but redact stdout/stderr text before persistence.

Validate the sidecar artifacts before sharing automation evidence:

```powershell
.venv\Scripts\locality.exe connect-sidecar-check --sidecar-dir reports\locality_connector_sidecar --strict
```

Read [Locality Connect](docs/live_connect.md) for the exact evidence boundary:
this is a dry-run recommendation loop, not an automatic production optimizer.

### Workflow 4: Build A Partner Policy Pack

Use this when an external team gives you a sanitized agent trace. The trace can
come from Locality Gateway, `locality-packet-probe`, OpenInference-style spans,
or another exporter that preserves routing and token metadata without raw text.

Expected shape:

```text
partner_source/
  agent_trace.jsonl
  request_dump.jsonl        optional engine request dump
  nvidia_smi.csv            optional local GPU telemetry
```

Run:

```powershell
.venv\Scripts\locality.exe trace-check --trace partner_source --out reports\partner_trace_check
.venv\Scripts\locality.exe policy-pack --trace partner_source --out reports\partner_policy_pack
.venv\Scripts\locality.exe policy-pack-check --pack reports\partner_policy_pack
.venv\Scripts\locality.exe policy-pack-archive --pack reports\partner_policy_pack --out reports\partner_policy_pack.zip --strict
.venv\Scripts\locality.exe policy-pack-check --pack reports\partner_policy_pack.zip --out reports\partner_policy_pack_zip_check --strict
```

Primary outputs:

```text
reports/partner_trace_check/agent_trace_check.md
reports/partner_policy_pack/report.md
reports/partner_policy_pack/policy.yaml
reports/partner_policy_pack/manifest.json
reports/partner_policy_pack_zip_check/policy_pack_check.md
```

### Workflow 5: Create A Local Packet From A Model Server

Use this when you want fresh local evidence from vLLM, SGLang, Ollama, or a
generic OpenAI-compatible endpoint.

Generic local vLLM:

```powershell
.venv\Scripts\locality-packet-probe.exe --engine vllm --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen2.5-1.5B-Instruct
```

Windows/Ollama smoke:

```powershell
ollama pull qwen2.5-coder:1.5b
.venv\Scripts\locality-packet-probe.exe --engine ollama --capture-nvidia-smi
```

Longer agent-shaped run:

```powershell
.venv\Scripts\locality-packet-probe.exe --engine ollama --scenario coding-agent --calls 24 --max-tokens 256 --tool-wait-sec 2 --wait-every 4 --repeat-prefix-heavy --capture-nvidia-smi
```

The script prints the exact trace-check, policy-pack, archive, and archive-check
commands for the packet it writes. If the packet only observed one logical
worker, it also explains why the policy pack should warn and recommend
`no-routing-change` while still validating capture, sanitization, latency, and
telemetry.

It also writes an `agent_trace.jsonl` file. Feed the run directory back through
the trace and policy-pack checks:

```text
runs\<agent_packet_probe_dir>\packet_summary.json
runs\<agent_packet_probe_dir>\agent_trace.jsonl
runs\<agent_packet_probe_dir>\request_dump.jsonl
```

```powershell
.venv\Scripts\locality.exe trace-check --trace runs\<agent_packet_probe_dir>
.venv\Scripts\locality.exe policy-pack --trace runs\<agent_packet_probe_dir> --out reports\local_probe_policy_pack
.venv\Scripts\locality.exe policy-pack-check --pack reports\local_probe_policy_pack
.venv\Scripts\locality.exe policy-pack-archive --pack reports\local_probe_policy_pack --out reports\local_probe_policy_pack.zip
.venv\Scripts\locality.exe policy-pack-check --pack reports\local_probe_policy_pack.zip
```

A single Ollama or single vLLM endpoint can still validate trace capture,
sanitization, latency, and GPU telemetry. Expect `trace-check` and
`policy-pack-check` to warn about routing strength until the trace includes at
least two workers or upstream labels. In that case the generated pack should
say `routing.policy: no-routing-change`; use it as trace/telemetry evidence,
not as a routing recommendation.

When you have two OpenAI-compatible endpoints, run the same workload once per
policy and compare the generated summaries:

```powershell
.venv\Scripts\python.exe scripts\run_agent_locality_lease_vllm_probe.py --policy round-robin --base-urls http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1 --model Qwen/Qwen2.5-1.5B-Instruct --workload-shape skewed-agent --out-dir runs\agent_locality_round_robin
.venv\Scripts\python.exe scripts\run_agent_locality_lease_vllm_probe.py --policy session-affinity --base-urls http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1 --model Qwen/Qwen2.5-1.5B-Instruct --workload-shape skewed-agent --out-dir runs\agent_locality_session_affinity
.venv\Scripts\python.exe scripts\run_agent_locality_lease_vllm_probe.py --policy agent-locality-lease --base-urls http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1 --model Qwen/Qwen2.5-1.5B-Instruct --workload-shape skewed-agent --lease-ms 250 --min-prefix-tokens 1600 --out-dir runs\agent_locality_lease
.venv\Scripts\locality.exe agent-locality-compare --summary runs\agent_locality_round_robin --summary runs\agent_locality_session_affinity --summary runs\agent_locality_lease --out reports\agent_locality_compare
```

To validate the pause/resume candidate, run the same probe with
`--policy resume-aware-locality-lease` and compare it as an additional policy.
The default Modal runner does not include it unless `policies` is set
explicitly, to avoid surprise GPU spend.

The comparison report writes `agent_locality_probe_comparison.md` plus a
proof-compatible `agent_locality_lease_comparison_summary.json`.

### Workflow 6: Run Fresh Modal/vLLM Validation

Use this when offline evidence is specific enough to justify cloud spend.

Install cloud dependencies:

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev,cloud]"
.venv\Scripts\modal.exe setup
```

Run the skewed-agent lease validation:

```powershell
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONUTF8='1'
.venv\Scripts\modal.exe run scripts\modal_vllm_agent_locality_lease_probe.py --workload-shape skewed-agent --sessions 5 --turns 9 --lease-ms 250 --min-prefix-tokens 1600
```

The UTF-8 environment variables avoid Windows console encoding issues when
Modal prints Unicode status characters.

Run the connector/sidecar harness when you want to validate the external
connector loop itself:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_connect_sidecar_harness.py --calls 12 --static-context-repetitions 48
```

This starts a temporary Modal L4 vLLM endpoint, runs `locality connect` as the
OpenAI-compatible advisory proxy, sends a sanitized packet probe through it,
then runs `connect-check`, `connect-poll`, `connect-poll-check`,
`connect-sidecar`, `connect-sidecar-check`, `connect-sidecar-run-check`,
`connect-sidecar-run-archive`, and `connect-sidecar-run-archive-check`. The
sidecar stays in dry-run mode and the downloaded zip includes
`modal_connector_sidecar_harness_manifest`, the provider-neutral sidecar plan,
the nested sidecar run archive, the archive check report, plus connect, poll,
sidecar, check, and log artifacts. Treat it as evidence that the external
connector loop can run against a cloud GPU sandbox, not as production policy
automation.

Check the downloaded harness zip before sharing it:

```powershell
.venv\Scripts\locality.exe connect-sidecar-harness-check --evidence runs\<downloaded_zip>.zip --out reports\modal_connector_sidecar_harness_check --strict
```

The harness check verifies manifest artifact labels against the exact
run/report paths implied by the run label, including the real connect/probe
directories and vLLM/connect logs,
revalidates the embedded sidecar plan, replays the sidecar run validation,
checks manifest/plan provider context, rejects duplicate, unknown,
shell-chained, or credential-like command manifests, and revalidates the nested
sidecar run archive directly, so stale manifest labels, plan-check reports,
run-check reports, or archive-check reports cannot hide a tampered sidecar
packet. It also bounds the outer packet to text evidence plus the single nested
sidecar zip, and scans text, CSV, and log packet members for local paths and
secret-like strings.

Package the downloaded zip:

```powershell
.venv\Scripts\locality.exe agent-locality-proof --evidence runs\<downloaded_zip>.zip --out reports\agent_locality_skewed_proof_live --run-url <modal_run_url>
```

When you have two or more validation zips, aggregate them before making a
claim:

```powershell
.venv\Scripts\locality.exe agent-locality-repeat-summary --evidence runs\<first_zip>.zip --evidence runs\<second_zip>.zip --out reports\agent_locality_repeat_summary
```

The repeat summary writes JSON, Markdown, and TSV artifacts that separate
stable routing/cache mechanics from noisy latency or duration outcomes.
Pass `--expect-negative-control` for weak/no-locality holdout packets; the
command exits nonzero if the lease is promoted or reusable prefix locality is
present.

### Workflow 7: Generate Public Demo Material

Use this before posting or sending screenshots.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\create_public_demo_packet.ps1
```

Cross-platform:

```bash
python scripts/create_public_demo_packet.py
```

It writes:

```text
reports/public_demo_packet/public_demo_packet.md
reports/public_demo_packet/linkedin_post_draft.md
reports/public_demo_packet/public_readiness_check.md
reports/public_demo_packet/assets/01_import_readiness.png
reports/public_demo_packet/assets/02_trace_import_diagnostics.png
reports/public_demo_packet/assets/03_workflow_signals.png
```

Readiness gate:

```powershell
.venv\Scripts\python.exe scripts\check_public_readiness.py
```

Post only when the readiness report says `pass`.

### Workflow 8: Optional Evidence Imports

Use the public trace and policy-pack path first. Advanced advisor and telemetry
imports still exist for deeper investigations, but they are not the front door
for Locality and they are hidden from default CLI help.

Useful references:

- [Design-Partner Import Guide](docs/design_partner_import_guide.md)
- [Agent Trace Advisor Source](docs/agent_trace_advisor_source.md)
- [Locality Connect](docs/live_connect.md)
- [Repository Settings](docs/repository_settings.md)
- [Archived Research Notes](docs/archive/README.md)

Treat older thermal/control simulator output as background evidence only. The
current OSS claim should come from sanitized traces, replay/autotune, policy
packs, and live validation packets.

## Command And Script Map

### Top-Level CLI Commands

| Command | Purpose |
|---|---|
| `locality demo` | Run the no-GPU OSS demo and write `.locality/demo/profile.json`, trace check, `policy.yaml`, `manifest.json`, replay CSV, report, and pack check. |
| `locality scan` | Profile a sanitized coding-agent trace for repeated, stale, duplicate, cache-hostile, and probably missed-reuse context. |
| `locality report` | Summarize an existing context-waste report or scan the newest recent gateway trace, for example `--last 1h`. |
| `locality stale-kv-bench` | Run a sanitized mutating-source KV correctness scenario and report stale answers, stale KV reads, tokens at risk, and fail-closed recompute evidence. |
| `locality stale-kv-suite` | Aggregate stale-KV scenarios into suite-level unsafe served, false-hit, tokens-at-risk, and kill-criteria metrics. |
| `locality stale-kv-evidence` | Check whether a trace has enough source-version, KV/cache, answer-provenance, recompute, and timing evidence to support stale-KV claims. |
| `locality stale-kv-contract` | Validate the fail-closed freshness contract a runtime or adapter must satisfy before stale-KV results can support runtime claims. |
| `locality stale-kv-workflow` | Run evidence, contract, and suite checks together and emit a single kill/prototype/collect-more decision packet. |
| `locality stale-kv-probe` | Prepare or execute a black-box OpenAI-compatible canary probe that writes sanitized stale-KV workflow evidence. |
| `locality stale-kv-native-merge` | Join native runtime cache store/hit/miss events to sanitized stale-KV scenarios, hash identifiers, and rerun the decision workflow with direct cache-event evidence. |
| `locality stale-kv-guard-sim` | Simulate read-only fail-closed `reuse`, `invalidate`, `recompute`, or `investigate` decisions for cache hits before building a runtime adapter. |
| `locality stale-kv-namespace-audit` | Compile source-version-aware cache namespace digests and audit whether cache hits would be allowed, denied, or fail-closed by an adapter. |
| `locality stale-kv-capability-check` | Compute proof-carrying KV freshness capabilities and fail closed on stale, missing, or tampered capability evidence. |
| `locality stale-kv-capability-cache-check` | Apply proof-carrying KV capabilities as the cache-read guard and prove stale/tampered capabilities deny reads. |
| `locality stale-kv-capability-revocation-check` | Build a source-to-KV revocation index and fail when later reads use revoked or unindexed KV blocks. |
| `locality stale-kv-capability-contract` | Export the runtime hook contract for proof-carrying KV capabilities with schemas, examples, and a hash manifest. |
| `locality stale-kv-capability-runtime-check` | Verify runtime traces satisfy the proof-carrying KV capability contract before claiming direct evidence. |
| `locality stale-kv-capability-proof` | Bundle the capability contract, runtime verifier, generic runtime proof, claim JSON, and hash manifest. |
| `locality stale-kv-capability-adversary-suite` | Generate adversarial capability traces and verify the proof packet rejects unsafe runtime behavior. |
| `locality stale-kv-capability-native-bridge` | Normalize native runtime KV logs and capability hook logs into a shareable capability proof packet. |
| `locality stale-kv-capability-patch-kit` | Export a provider-neutral vLLM/SGLang/LMCache patch kit with hook interface, event schema, outlines, and manifest. |
| `locality stale-kv-capability-patch-acceptance` | Run the native bridge/proof packet plus patch-kit event coverage checks on logs from a patched runtime. |
| `locality stale-kv-lmcache-shim-check` | Exercise a runnable LMCache-style external KV capability shim and prove its emitted logs pass patch acceptance. |
| `locality stale-kv-lmcache-persistence-check` | Persist LMCache-style KV capability metadata, reload it after restart, and prove stale reuse is denied. |
| `locality stale-kv-lmcache-upstream-check` | Import upstream LMCache and prove its real key, token database, storage lookup, and `LMCacheEngine.lookup` method path can carry stale-KV capability metadata. |
| `locality stale-kv-lmcache-patch-candidate-check` | Apply the LMCache request-config hook patch candidate to a temporary upstream archive and prove stale lookup is denied without monkeypatching LMCache methods. |
| `locality stale-kv-lmcache-proof-dossier` | Bundle the patch kit, LMCache shim proof, persistence proof, claim JSON, and manifest into one reviewer packet. |
| `locality stale-kv-oracle` | Evaluate runtime cache-hit reuse requests with the same namespace decision logic and emit sanitized allow/deny decisions. |
| `locality stale-kv-adapter-replay` | Map oracle decisions to sanitized adapter runtime actions such as `reuse`, `recompute`, `reject`, or `invalidate`. |
| `locality stale-kv-adapter-client-check` | Exercise the reference runtime-hook client, including sanitized outbound payloads and fail-closed fallback actions. |
| `locality stale-kv-runtime-hook-check` | Verify the pre-reuse hook path prevents stale/ambiguous KV reuse and reports unsafe reuse as a hard failure. |
| `locality stale-kv-runtime-trace-check` | Verify runtime traces prove every observed KV/cache reuse had a prior hook decision and no denied block was reused. |
| `locality stale-kv-runtime-adjustment-check` | Verify blocking hook actions were obeyed with recompute, reject, or invalidate/evict runtime evidence. |
| `locality stale-kv-runtime-proof` | Bundle runtime invocation coverage and blocking-action obedience into a sanitized claim packet with a hash manifest. |
| `locality stale-kv-runtime-bridge-check` | Exercise the reference runtime bridge that emits proof-compatible hook and outcome events before real serving-runtime patching. |
| `locality stale-kv-runtime-executor-check` | Apply bridge actions to a mutable reference KV cache and prove blocked actions skipped unsafe cache reads. |
| `locality stale-kv-adapter-contract` | Export a shareable adapter contract packet with OpenAPI schema, deterministic examples, and hash manifest. |
| `locality stale-kv-adapter-server` | Run a local HTTP sidecar exposing `POST /v1/stale-kv/adapt` for runtime adapters to fetch concrete fail-closed actions. |
| `locality stale-kv-adapter-conformance` | Probe a live adapter endpoint with deterministic stale/fresh/missing-evidence cases and fail unless runtime actions match the contract. |
| `locality stale-kv-oracle-replay` | Counterfactually replay trace cache hits through the oracle and count stale answers enforcement would prevent. |
| `locality stale-kv-oracle-enforce` | Write an oracle-enforced sanitized trace and compare original versus enforced stale-KV benchmark metrics. |
| `locality stale-kv-oracle-stress` | Generate deterministic stale/fresh source-version cache-hit cases and fail unless oracle enforcement catches stale reuse without blocking fresh reuse. |
| `locality stale-kv-oracle-faults` | Fault-inject the oracle request boundary and fail unless stale, drifted, missing, or incomplete reuse requests fail closed. |
| `locality stale-kv-oracle-server` | Run a local read-only HTTP oracle sidecar exposing `POST /v1/stale-kv/decide` for adapter experiments. |
| `locality trace-check` | Preflight an agent trace for privacy, replayability, worker context, and locality signal. |
| `locality policy-pack` | Generate a report-only runtime policy pack from a sanitized trace. |
| `locality policy-pack-check` | Validate a policy pack's schema, guardrails, and evidence files. |
| `locality policy-pack-archive` | Validate a policy pack and zip its manifest-covered evidence files for sharing. |
| `locality doctor` | Check local environment basics such as Python modules, SQLite writeability, NVIDIA/AMD tooling, GPU/DCGM reachability, and local endpoints. |
| `locality gateway` | Start the context-profiler gateway in front of an OpenAI-compatible target URL and write sanitized traces. |
| `locality agent-gateway` | Start the OpenAI-compatible gateway in front of local upstreams. |
| `locality connect` | Start the live advisory connector and refresh rolling AutoLocality recommendation artifacts. |
| `locality connect-poll` | Poll a running connector and write a provider-sandbox control snapshot. |
| `locality connect-poll-check` | Validate connector-poll history, fingerprints, and automation hints before trusting them. |
| `locality connect-sidecar-plan` | Write a provider-neutral dry-run harness plan for a sandbox endpoint and sidecar loop. |
| `locality connect-sidecar-plan-check` | Validate a connector sidecar harness plan before an operator runs it. |
| `locality connect-sidecar-run-check` | Validate artifacts produced by running a connector sidecar harness plan. |
| `locality connect-sidecar-run-archive` | Package a checked dry-run connector sidecar harness run for review. |
| `locality connect-sidecar-run-archive-check` | Verify a connector sidecar harness run packet before trusting it. |
| `locality connect-sidecar` | Dedupe connector poll action plans and write dry-run sidecar event/summary artifacts. |
| `locality connect-sidecar-check` | Validate sidecar logs for Locality-only commands, privacy, and non-mutating boundaries. |
| `locality connect-sidecar-harness-check` | Validate a Modal connector-sidecar harness zip or extracted directory. |
| `locality connect-check` | Validate a Locality Connect run before sharing or trusting policy claims. |
| `locality connect-validate` | Join a checked Locality Connect prediction to live comparison evidence. |
| `locality connect-archive` | Zip a checked Locality Connect validation packet for review. |
| `locality connect-archive-check` | Verify a live validation packet zip before trusting it. |

### Policy Lab Commands

| Command | Purpose |
|---|---|
| `locality policy-replay-lab` | Replay a sanitized trace across `round-robin`, `session-affinity`, `prefix-aware-load-fallback`, and `agent-locality-lease`. |
| `locality pause-resume-lab` | Compare real pause timing against compressed-pause replay, then test a resume-aware locality candidate for post-pause warm-prefix recovery. |
| `locality policy-sweep` | Sweep lease durations against non-lease baselines to find the shortest useful bounded lease. |
| `locality policy-discovery-suite` | Run replay/sweep across multiple scenario directories. |
| `locality policy-autotune` | Run the offline AutoLocality search over `lease_ms` and `min_prefix_tokens`, then write ranked TSV/progress/best-policy artifacts. |
| `locality autolocality-suite` | Run policy autotune across scenario directories and write suite results plus failure modes. |
| `locality policy-validation-ledger` | Join an offline prediction to live or recorded validation evidence. |
| `locality agent-locality-proof` | Package skewed validation evidence into a concise proof report. |
| `locality agent-locality-repeat-summary` | Aggregate repeated skewed validation packets into JSON/Markdown/TSV evidence that separates stable routing mechanics from latency variance. |
| `locality agent-locality-compare` | Combine single-policy live probe summaries into a side-by-side locality, balance, and latency report. |

### Archived/Internal Commands

Locality still contains older advisor, telemetry, workload, experiment,
thermal-control, comparison, and simulator commands. They remain callable for
research continuity, but they are hidden from default help and should not be
used as the public product path unless a new evidence-backed section promotes
them again.

Examples include `locality advisor ...`, `locality collect`, `locality analyze`,
`locality workload ...`, `locality experiment ...`, `locality calibrate-mpc`,
`locality replay-control`, `locality compare-runs`, and
`locality summarize-comparisons`.

See [Archived Research Notes](docs/archive/README.md).

### Local Probe Scripts

| Script | Purpose |
|---|---|
| `locality-packet-probe` / `scripts/run_agent_packet_probe.py` | Create a sanitized packet from a real OpenAI-compatible model endpoint. |
| `scripts/run_agent_gateway_smoke.py` | Smoke test the gateway and validate the packet. |
| `scripts/run_agent_gateway_routing_probe.py` | Compare local round-robin vs session-affinity routing labels. |
| `scripts/run_agent_gateway_lease_probe.py` | Compare local round-robin, static affinity, and locality leases. |
| `scripts/run_agent_locality_lease_vllm_probe.py` | Stream real calls against vLLM/SGLang/Ollama endpoints for one lease or resume-aware locality policy. |
| `scripts/validate_design_partner_import.ps1` | Windows wrapper for strict design-partner import checks. |
| `scripts/create_public_demo_packet.ps1` | Build the public demo packet and readiness report. |

Other probe scripts remain in the repository as archived research harnesses.
Do not treat them as public Locality claims until they have a trace-to-policy
pack story and a bounded validation packet.

### Modal Probe Scripts

These run vLLM on Modal and may spend cloud credits.

| Script | Purpose |
|---|---|
| `scripts/modal_vllm_connect_sidecar_harness.py` | Run vLLM behind Locality Connect on Modal, then poll and dry-run the connector sidecar loop. |
| `scripts/modal_vllm_agent_locality_lease_probe.py` | Compare round-robin, static affinity, locality leases, and opt-in resume-aware leases on Modal/vLLM. |
| `scripts/modal_vllm_packet_probe.py` | Run a general Modal/vLLM packet probe. |

Additional Modal probes are retained for research continuity, but the checked-in
public proof is the skewed agent-locality lease comparison.

## Input Data Formats

### `agent_trace.jsonl`

One JSON object per span/event. Useful fields:

```json
{
  "workflow_id": "wf-hash",
  "session_id": "sess-hash",
  "step_id": "step-001",
  "span_kind": "llm",
  "workflow_family": "coding-agent",
  "engine": "vllm",
  "model": "example-7b",
  "gpu_pool": "pool-a",
  "start_time": "2026-06-17T00:00:00Z",
  "end_time": "2026-06-17T00:00:02.400Z",
  "prompt_tokens": 1800,
  "output_tokens": 140,
  "prefix_hash": "hash-system-tools-v1",
  "prefix_cache_hits": 1
}
```

OpenTelemetry/OpenInference-style nested `attributes` are accepted. See:

```text
data/agent_trace_examples/openinference_trace.json
```

### `serving_requests.jsonl`

One JSON object per model-server request. Useful fields:

```json
{
  "request_id": "req-hash",
  "engine": "vllm",
  "model_id": "example-7b",
  "gpu_pool": "pool-a",
  "workload_label": "coding-agent",
  "start_time": "2026-06-17T00:00:00Z",
  "end_time": "2026-06-17T00:00:02.400Z",
  "ttft_ms": 96,
  "tpot_ms": 24,
  "prompt_tokens": 1800,
  "output_tokens": 140,
  "prefix_cache_hit": true
}
```

Locality also accepts native-ish vLLM/SGLang request dumps such as:

```text
vllm_request_dump.json
sglang_request_dump.jsonl
request_dump.jsonl
```

### `cache_events.jsonl`

Cache/session metadata events. Useful event types:

```text
SessionOpened
SessionBound
ArtifactStored
ArtifactMatched
ArtifactEvicted
ArtifactTransferred
ArtifactRestored
ArtifactPinned
ArtifactUnpinned
```

Locality does not import raw KV tensors. It imports cache/session metadata so a
report can discuss locality, eviction pressure, restore cost, and session
spread.

### GPU Telemetry Files

Accepted telemetry artifacts include:

```text
dcgm_telemetry.csv
gpu_telemetry.csv
gpu_metrics.csv
nvml_telemetry.csv
nvidia_smi.csv
dcgm_metrics.prom
dcgm_metrics.openmetrics
dcgm_exporter.prom
```

Useful fields:

- timestamp
- GPU UUID or coarse pool label
- GPU temperature
- power draw
- energy counter
- throttle reason
- utilization
- memory used/total

Timestamps are strongly preferred. Without timestamps, Locality can say
telemetry exists, but it cannot prove overlap with an agent workflow.

## Outputs And How To Read Them

### Policy Reports

Policy lab commands write JSON and Markdown reports under `reports/`.

Important fields:

- `session_worker_switch_count`: how often sessions move between workers;
- `worker_distribution_imbalance`: how uneven the worker request counts are;
- `estimated_locality_cache_value_tokens`: estimated useful worker-local prefix
  value;
- `estimated_cold_prefix_recompute_tokens`: tokens likely recomputed because
  locality was lost;
- `recommendation`: the chosen policy and reason.

### Agent Locality Proof

The proof report summarizes one validation packet:

```text
reports/agent_locality_skewed_proof/agent_locality_skewed_proof.md
```

Read this first when explaining the project to another infra engineer.

### Advisor Summary

`advisor_summary.md` is the narrative report. It explains top candidates,
recommendations, warnings, and evidence boundaries.

### Suitability Matrix

`suitability_matrix.csv` is the machine-readable table. Use it when integrating
Locality output into notebooks, dashboards, or downstream analysis.

### Evidence Bundle

`evidence_bundle.md` and `evidence_bundle.json` record import readiness,
recognized fields, missing evidence, and the exact artifacts used.

### Public Packet

`reports/public_demo_packet/` contains a claim-safe Markdown packet, LinkedIn
draft, readiness report, CSV tables, and PNG cards.

## Privacy And Security Model

Locality should not require or store:

- prompts;
- completions;
- tool arguments;
- tool outputs;
- customer text;
- customer names;
- tenant IDs;
- repository names;
- ticket IDs;
- secrets;
- credentials;
- raw logs;
- raw code;
- raw KV tensors;
- model weights.

Safe artifacts should use:

- stable hashes;
- coarse workflow labels;
- token counts;
- timestamps;
- routing labels;
- worker or GPU-pool labels;
- cache hit/miss counters;
- latency summaries;
- telemetry summaries.

If a gateway, advisor, or probe writes raw sensitive data into packet metadata,
treat it as a security bug. See [SECURITY.md](SECURITY.md).

## Project Boundaries

Locality should stay narrow.

In scope:

- coding-agent context-waste profiling;
- repeated/stale repo and tool-context detection from sanitized traces;
- duplicate request and response-cache opportunity detection;
- cache-hostile prompt layout and missed prefix/KV reuse hints;
- tool-gap prewarm opportunity hints;
- local OpenAI-compatible gateway experiments;
- sanitized trace replay;
- bounded locality lease policies;
- vLLM/SGLang/Ollama packet probes;
- import/readiness checks;
- evidence reports;
- GPU telemetry as supporting context;
- thermal research as a supporting signal.

Out of scope for now:

- production autopilot;
- Kubernetes controller;
- cluster-wide scheduler;
- GPU cloud;
- custom CUDA kernels;
- replacing vLLM/SGLang/Ollama;
- generic GPU scheduler or GPU autopilot;
- diffusion, robotics, training, or broad benchmark zoo claims;
- automatic power-cap actuation;
- claiming production cost/latency wins without partner validation.

## Development

Install dev dependencies:

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Optional extras:

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev,cloud]"
.venv\Scripts\python.exe -m pip install -e ".[dev,torch]"
```

Run checks:

```powershell
.venv\Scripts\ruff.exe check
.venv\Scripts\mypy.exe src
.venv\Scripts\pytest.exe -q
```

Run public readiness:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\create_public_demo_packet.ps1
.venv\Scripts\python.exe scripts\check_public_readiness.py
```

Contribution priorities:

- improve sanitized trace import coverage;
- make evidence packets easier to verify;
- add deterministic tests for routing policy behavior;
- improve docs for design partners;
- keep public claims falsifiable.

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Repository Map

```text
src/locality/
  agent_gateway.py           OpenAI-compatible gateway and routing logic
  context_waste.py           Context-waste profiler and scan/report artifacts
  stale_kv_bench.py          Stale-KV correctness benchmark and JSON/Markdown reports
  stale_kv_contract.py       Fail-closed stale-KV freshness contract validator
  stale_kv_workflow.py       End-to-end stale-KV evidence/contract/suite decision workflow
  stale_kv_probe.py          Black-box OpenAI-compatible stale-source canary probe
  stale_kv_native.py         Native runtime cache-event merge and workflow bridge
  stale_kv_guard.py          Read-only fail-closed reuse/invalidate/recompute simulator
  stale_kv_namespace.py      Executable source-version namespace key audit
  stale_kv_capability.py     Proof-carrying KV freshness capability check
  stale_kv_capability_cache.py Capability-bound KV cache read guard
  stale_kv_capability_revocation.py Source-to-KV capability revocation index
  stale_kv_capability_contract.py Capability runtime contract packet exporter
  stale_kv_capability_runtime.py Capability runtime trace contract verifier
  stale_kv_capability_proof.py Capability proof packet and claim exporter
  stale_kv_capability_adversary.py Capability proof adversary suite
  stale_kv_capability_native.py Native runtime/capability log bridge
  stale_kv_capability_patch_kit.py Runtime implementer patch kit exporter
  stale_kv_capability_patch_acceptance.py Patched runtime acceptance gate
  stale_kv_lmcache_shim.py  LMCache-style external KV capability shim
  stale_kv_lmcache_persistence.py LMCache-style persistent KV capability proof
  stale_kv_lmcache_upstream.py LMCache CacheEngineKey integration spike
  stale_kv_lmcache_dossier.py LMCache proof dossier and claim packet
  stale_kv_oracle.py         Runtime-facing freshness oracle and HTTP sidecar
  stale_kv_adapter.py        Oracle-to-runtime adapter action replay
  stale_kv_adapter_client.py Reference runtime-hook client and fail-closed fallback
  stale_kv_runtime_hook.py   Pre-reuse runtime hook guard and unsafe-reuse check
  stale_kv_runtime_trace.py  Runtime trace hook invocation coverage verifier
  stale_kv_runtime_adjustment.py Runtime recompute/reject/invalidate obedience verifier
  stale_kv_runtime_proof.py  Runtime proof packet and manifest exporter
  stale_kv_runtime_bridge.py Reference runtime bridge for proof-compatible event logs
  stale_kv_runtime_executor.py Reference mutable KV-cache action executor
  stale_kv_adapter_contract.py Shareable adapter contract packet export
  stale_kv_adapter_conformance.py Live adapter endpoint conformance probes
  stale_kv_oracle_replay.py  Counterfactual oracle enforcement replay
  stale_kv_oracle_enforce.py Before/after enforced trace transform
  stale_kv_oracle_stress.py  Deterministic stale/fresh oracle stress suite
  stale_kv_oracle_faults.py  Oracle request-boundary fault injection
  autolocality_suite.py      Multi-scenario AutoLocality suite and failure modes
  policy_replay.py           Offline replay, sweep, discovery suite
  policy_autotune.py         Phase-locality parameter search
  policy_pack.py             Report-only runtime policy pack validation
  policy_probe_compare.py    Compare single-policy live probe summaries
  policy_validation.py       Prediction vs validation ledger
  policy_proof.py            Skewed locality proof packager
  policy_repeat_summary.py   Repeat live validation aggregator
  trace_check.py             Sanitized trace privacy/replayability preflight
  cli.py                     Typer CLI exposed as locality
  advisor.py                 Advanced import/scoring/reporting substrate
  telemetry/                 Advanced mock/NVIDIA telemetry providers
  workloads/                 Archived workload research helpers
  experiments/               Archived experiment runners and simulators
  control/                   Archived thermal/reactive policy prototypes
  analysis/                  Advanced metrics, reports, comparisons

data/agent_trace_examples/
  policy_replay_lab/         Minimal replay/autotune trace
  pause_resume_lab/          Agent pause/resume trace for real-vs-compressed timing tests
  policy_discovery_suite/    Scenario traces for mixed policy outcomes
  policy_validation_ledger/  Recorded validation fixture
  agent_locality_skewed_proof/       Checked-in Modal/vLLM skewed proof summary
  agent_locality_negative_control/  No-locality holdout for control checks
  joined_context/            Advisor import demo with trace/serving/cache/telemetry
  openinference_trace.json   OpenInference-style import fixture

data/stale_kv_bench_examples/
  mutating_rag.jsonl         Mutating document/tool scenario for stale-KV smoke tests

data/stale_kv_native_events_examples/
  vllm_cache_events.jsonl    Native cache store/hit event fixture

data/stale_kv_namespace_examples/
  source_version_rotation.jsonl  Complete freshness namespace rotation fixture
  capability_revocation.jsonl    Source-to-KV revocation index fixture

data/stale_kv_lmcache_examples/
  fresh_then_stale_requests.jsonl LMCache shim fresh/stale fixture

data/stale_kv_oracle_examples/
  deny_stale_reuse_request.jsonl  Runtime oracle deny-reuse request fixture

data/stale_kv_runtime_trace_examples/
  capability_runtime_contract.jsonl Proof-carrying capability runtime fixture
  hook_coverage.jsonl               Runtime hook coverage fixture
  adjustment_evidence.jsonl         Runtime action obedience fixture
  runtime_proof.jsonl               Combined runtime proof fixture

docs/
  research/                  Prior-art ledger and claim evidence packet rules
  research/stale_kv_correctness_benchmark.md
  design_partner_quickstart.md
  design_partner_import_guide.md
  policies.md
  prior_art.md
  agent_locality_leases.md
  policy_replay_lab.md
  policy_autotune.md
  policy_validation_ledger.md
  modal_vllm_probe_runbook.md
  real_packet_probe.md
  architecture.md
  project_brief.md
  archive/                   Historical strategy and thermal-control notes

scripts/
  run_agent_*                Local agent/gateway/policy validation probes
  modal_vllm_agent_*         Modal/vLLM agent-locality validation probes
  run_*                      Additional archived research probes
  modal_vllm_*               Additional archived Modal/vLLM probes
  create_public_demo_packet.ps1
  check_public_readiness.py

reports/                     Generated reports; mostly ignored except proof artifacts
runs/                        Generated run data and downloaded zips; ignored
configs/                     Experiment, controller, and contract configs
  stale_kv/freshness_contract.yaml
tests/                       Unit and integration tests
```

## Roadmap

Immediate:

1. Make `locality scan` and `locality report --last 1h` the first workflow
   external coding-agent users try.
2. Collect sanitized traces from real self-hosted or rented OpenAI-compatible
   coding-agent endpoints.
3. Verify whether repeated/stale context, duplicate requests, cache-hostile
   prompt layout, missed locality, and tool-gap prewarm hints match real user
   pain.
4. Use policy packs and live vLLM packets only when the context profile shows
   enough evidence to justify routing/locality validation.

Later, only if the evidence loop earns trust:

- broader trace adapters;
- production shadow-mode validation;
- safer routing integrations;
- more robust multi-worker/multi-host validation;
- stronger telemetry and cost accounting.

## Related Docs

- [Locality Concepts](docs/concepts.md)
- [Design-Partner Quickstart](docs/design_partner_quickstart.md)
- [Architecture](docs/architecture.md)
- [Runtime Policies](docs/policies.md)
- [Prior Art And Boundaries](docs/prior_art.md)
- [Research Prior Art Ledger](docs/research/prior_art_ledger.md)
- [Agent Locality Leases](docs/agent_locality_leases.md)
- [Policy Replay Lab](docs/policy_replay_lab.md)
- [Policy Autotune](docs/policy_autotune.md)
- [AutoLocality Suite](docs/autolocality_suite.md)
- [Policy Validation Ledger](docs/policy_validation_ledger.md)
- [Design-Partner Import Guide](docs/design_partner_import_guide.md)
- [Modal vLLM Probe Runbook](docs/modal_vllm_probe_runbook.md)
- [Real Packet Probe](docs/real_packet_probe.md)
- [Security Policy](SECURITY.md)
- [Contributing](CONTRIBUTING.md)

## License

Locality is licensed under the [MIT License](LICENSE).
