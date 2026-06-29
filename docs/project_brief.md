# Locality Project Brief

## What It Is

Locality is a context profiler for self-hosted coding agents.
It finds repeated and stale context before it burns GPU on OpenAI-compatible
inference endpoints.

The current wedge is deliberately narrow:

```text
sanitized traces
-> context-waste profile
-> recommendations to cache, compact, clear, keep sticky, or prewarm
-> optional replay / autotune / live validation when the evidence earns it
```

Locality is not trying to become a GPU cloud, Kubernetes scheduler, serving
engine, benchmark zoo, kernel project, or production autopilot. The first useful
product is a falsifiable evidence loop for context waste and freshness.

## The Claim

Coding agents repeatedly send repo summaries, tool schemas, old tool outputs,
and stale workspace state back through self-hosted or rented endpoints.

The public wedge is to show users where that context is repeated, stale,
duplicate, cache-hostile, or missing obvious locality before they spend time
changing serving infrastructure.

Locality leases remain a validation mechanism when the trace shows hot repeated
prefixes, but they are not the public headline.

## What Works Today

The current repo can:

- accept OpenAI-compatible chat-completion traffic through a local gateway;
- emit sanitized packet files with hashes, counters, routing labels, worker
  labels, token counts, and fixed reason strings;
- profile sanitized traces with `locality scan` and `locality report --last 1h`
  for repeated context, stale context, duplicate requests, cacheable prefixes,
  cache-hostile layout, probable missed cache reuse, tool-gap prewarm windows,
  and estimated prefill/TTFT waste;
- replay sanitized agent traces offline across `round-robin`,
  `session-affinity`, and `agent-locality-lease`;
- sweep lease durations and autotune phase-locality parameters such as
  `lease_ms` and `min_prefix_tokens`, with ranked `results.tsv`,
  `progress.json`, and `best_policy.json` artifacts;
- run an AutoLocality suite across scenario traces to capture winners,
  negative controls, and failure modes;
- run `locality connect` as a live advisory proxy that writes rolling
  `live_window_report.json`, `current_recommendation.json`, and AutoLocality
  artifacts without applying production changes by default;
- validate an offline recommendation against local or Modal vLLM worker
  evidence;
- package skewed-agent validation evidence into a concise proof artifact;
- parse OpenInference-style JSON exports and normalized agent/serving/cache
  evidence for advisor reports;
- keep thermal and energy work as supporting evidence, not the product center.

## Current Proof

The checked-in skewed proof is:

```text
reports/agent_locality_skewed_proof/agent_locality_skewed_proof.md
```

It is generated from:

```text
data/agent_trace_examples/agent_locality_skewed_proof/agent_locality_lease_comparison_summary.json
```

Headline from the Modal L4 validation packet:

| Policy | Worker split | Switches | p95 latency | Duration |
|---|---:|---:|---:|---:|
| `round-robin` | 11 / 10 | 16 | 1116.619 ms | 16.723 s |
| `session-affinity` | 15 / 6 | 0 | 628.866 ms | 10.689 s |
| `agent-locality-lease` | 9 / 12 | 1 | 572.188 ms | 10.873 s |

Interpretation:

- vs static affinity, leases reduced worker request imbalance by `66.7%`,
  estimated prefill-token imbalance by `66.7%`, and p95 latency by `9.0%`;
- vs round-robin, leases reduced session worker switches by `93.8%` and cold
  prefix recompute by `40.0%`;
- tradeoff: leases accepted `20.0%` more cold-prefix recompute than static
  affinity and ran `1.7%` longer wall-clock than static affinity in this run
  because the whale agent can move after expiry.

This is worker-local prefix-cache routing evidence. The Modal runner starts two
vLLM worker processes in one L4 container, so it is not a physical multi-GPU
placement claim.

## Demo Path

For external engineers, start with:

```text
docs/design_partner_quickstart.md
```

The no-GPU proof path is:

```powershell
locality policy-replay-lab --trace data/agent_trace_examples/policy_replay_lab --out reports/policy_replay_lab_demo
locality policy-autotune --trace data/agent_trace_examples/policy_replay_lab --out reports/policy_autotune_demo
locality agent-locality-proof --evidence data/agent_trace_examples/agent_locality_skewed_proof/agent_locality_lease_comparison_summary.json --out reports/agent_locality_skewed_proof
```

The live validation path is:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_agent_locality_lease_probe.py --workload-shape skewed-agent --sessions 5 --turns 9 --lease-ms 250 --min-prefix-tokens 1600
```

## Privacy Contract

Safe Locality artifacts store:

- stable workflow/session IDs or hashes,
- prefix/cache hashes,
- timestamps,
- token counts,
- routing labels,
- worker or GPU-pool labels,
- TTFT/TPOT/latency summaries,
- cache hit/miss counters,
- GPU telemetry summaries when supplied.

They should not store:

- prompts or completions,
- tool arguments or tool outputs,
- customer text,
- secrets or credentials,
- private logs,
- raw KV tensors,
- model weights.

## Honest Claim Boundary

Safe to claim:

- Locality is a context profiler for self-hosted coding agents using
  OpenAI-compatible endpoints.
- It can report repeated context traffic, stale context, duplicate requests,
  cacheable repo/static prefix tokens, cache-hostile prompt layout, probable
  missed cache reuse, tool-gap prewarm opportunities, and timing waste when the
  trace contains enough evidence.
- It can suggest report-only actions: cache, compact, clear, keep sticky,
  prewarm, or investigate.
- It can compare round-robin, static session affinity, prefix-aware load
  fallback, and bounded locality leases on sanitized traces when the context
  profile justifies routing/locality validation.
- It can autotune a phase-locality lease from safe counters and validate that
  recommendation against local or Modal vLLM evidence as supporting proof.
- It can emit an offline AutoLocality evidence trail showing which candidate
  beat the best baseline and by how much.
- It can aggregate multiple scenario traces into a suite-level failure-mode
  report before live validation.
- It can run a dry-run live advisory connector for OpenAI-compatible endpoints
  and produce current-window policy hypotheses from sanitized proxy evidence.
- It can produce an evidence packet that explains context waste, locality,
  latency, and tradeoffs before production routing changes.

Not safe to claim yet:

- production autopilot,
- proven wins on real production fleets,
- superiority over vLLM, SGLang, Dynamo, or any serving engine,
- physical multi-GPU placement wins from the one-container Modal proof,
- automatic routing, scheduling, or power-cap actuation,
- exact per-request KV-cache attribution from an external proxy alone,
- a new inference engine.

## Next Engineering Bar

Do not add horizontal platform sprawl. The next bar is external validation:

1. design partners run `locality scan` or `locality report --last 1h` and
   inspect the claim boundary;
2. design partners export sanitized agent traces or OpenInference-style spans;
3. Locality verifies whether safe prefix/session/cache/freshness counters are
   enough to identify wasted context;
4. `locality connect` tests whether the same evidence loop remains useful while
   traffic is flowing;
5. live vLLM validation packets confirm, partially confirm, or reject that
   offline recommendation.

Only after that loop works on partner traces should Locality consider broader
routing integrations.
