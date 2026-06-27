# Policy Autotune

Policy Autotune is Locality's first offline AutoLocality experiment harness. It
searches a small, falsifiable agent-routing policy space from a sanitized trace.
It is the next step after `policy-sweep`: instead of only varying the lease
duration, it also searches when a request is worth leasing.

The first policy family is:

```text
phase-locality-lease:
  replay_policy: agent-locality-lease
  lease_ms: searched
  min_prefix_tokens: searched
```

`min_prefix_tokens` is a safe, text-free proxy for agent phase locality. A lease
is created or refreshed only when the trace says the request has at least that
many reusable prefix tokens.

## Demo

```powershell
locality policy-autotune --trace data/agent_trace_examples/policy_replay_lab --out reports/policy_autotune_demo
```

Expected recommendation:

```text
Recommended policy: phase-locality-lease@250ms/min_prefix=1600
Discovered phase-locality-lease parameters: lease_ms=250,
min_prefix_tokens=1600. This preserves 7200 estimated worker-local prefix tokens
while changing worker-count imbalance by -6 versus static session affinity.
```

The report writes:

- `policy_autotune_report.json`
- `policy_autotune_report.md`
- `results.tsv`
- `progress.json`
- `best_policy.json`
- `pause_resume_lab/`

`results.tsv` is the plot-and-diff surface: every baseline and candidate is
ranked with locality-token, missed-locality, imbalance, switch, lease-reuse, and
baseline-delta fields. `progress.json` records the completed search space and
candidate evaluations. `best_policy.json` is the concise policy hypothesis with
the winner, best baseline, deltas, phase evidence, and validation boundary.
`pause_resume_lab/` is a sidecar falsification harness: it compares real pause
timing with compressed-pause replay and marks whether a
`resume-aware-locality-lease` arm should be included in live validation.

`policy_autotune_report.json`, `progress.json`, and `best_policy.json` include
`context_phase_signals`: distinct sanitized locality phases, same-session phase
shifts, phase-entry prefix tokens, cache-hot follow-up tokens, prefill/decode
proxy row counts, response-cache token proxies, missed duplicate-response token
proxies, and context-compaction opportunity tokens. These fields explain why a
candidate is worth validating; they do not claim exact engine KV-cache events.
They also include `pause_resume_validation`, which is evidence for adding a
resume-aware validation arm, not for promoting that arm.

For multiple scenarios, run:

```powershell
locality autolocality-suite --trace-dir data/agent_trace_examples/policy_discovery_suite --out reports/autolocality_suite_demo
```

## What It Searches

By default, autotune evaluates:

- baseline `round-robin`
- baseline `session-affinity`
- baseline `prefix-aware-load-fallback`
- phase-locality leases across lease windows
- phase-locality leases across minimum reusable-prefix thresholds

The ranking is deterministic:

1. choose `round-robin` when there is no reusable locality signal,
2. otherwise maximize estimated worker-local prefix-cache value,
3. then minimize worker distribution imbalance,
4. then minimize session worker switches,
5. then prefer simpler baselines on exact ties.

## Why This Matters

Round-robin and session affinity are known policies. The useful Locality idea is
not that those exist; it is that agent workloads expose phase-local structure
through safe counters. Prefix-aware routing is known prior art too, so autotune
uses a prefix-aware load-fallback baseline to avoid strawman comparisons.
Autotune turns the remaining structure into a concrete policy proposal with
parameters only when the trace earns it.

The output is still an offline hypothesis generator. A winning candidate means
"try this first in validation," not "ship this routing policy."

For a live advisory window, run `locality connect`. It keeps the same
AutoLocality boundary but refreshes `current_recommendation.json` from proxy
traffic while the endpoint is running.

The claim is still incomplete until validation. Use the Policy Validation Ledger
to check the autotuned prediction against live or recorded serving evidence:

```powershell
locality policy-validation-ledger --prediction reports/policy_autotune_demo/best_policy.json --validation data/agent_trace_examples/policy_validation_ledger/agent_locality_lease_comparison_summary.json --out reports/policy_autotune_validation_demo
```

## Privacy

Autotune uses sanitized identifiers, prefix hashes, counts, token estimates, and
policy parameters. It does not write prompts, completions, tool outputs, code,
logs, secrets, or customer text.
