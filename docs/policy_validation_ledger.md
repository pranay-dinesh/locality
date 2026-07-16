# Policy Validation Ledger

The Policy Validation Ledger joins an offline replay prediction to live or
recorded serving evidence. It is the falsifiable step after replay:

1. Replay a sanitized trace and predict the policy.
2. Run or load a validation probe summary.
3. Compare predicted winner versus observed winner.
4. Emit `confirmed`, `confirmed_refinement`, `partially_confirmed`, `failed`,
   or `inconclusive`.

## Demo

First generate a replay prediction:

```powershell
locality policy-sweep --trace data/agent_trace_examples/policy_replay_lab --out reports/policy_validation_prediction_demo
```

Then join it to recorded validation evidence:

```powershell
locality policy-validation-ledger --prediction reports/policy_validation_prediction_demo/policy_sweep_report.json --validation data/agent_trace_examples/policy_validation_ledger/agent_locality_lease_comparison_summary.json --out reports/policy_validation_ledger_demo
```

Expected headline:

```text
Verdict: confirmed
Replay predicted `agent-locality-lease@250ms`, and validation selected
`agent-locality-lease@250ms` using locality hit ratio, warm TTFT, switches, and
balance.
```

The bundled recorded fixture keeps only aggregate routing and latency counters:

| Policy | Switches | Imbalance | Prefix hit ratio | Warm TTFT p50 |
|---|---:|---:|---:|---:|
| `agent-locality-lease@250ms` | 1 | 0 | 0.750 | 35.100 |
| `round-robin` | 12 | 0 | 0.500 | 44.800 |
| `session-affinity` | 0 | 8 | 0.750 | 38.700 |

The ledger also writes prediction-minus-baseline deltas for prefix-hit ratio,
warm TTFT, p95 TTFT, token rate, estimated cold-prefix recompute, estimated
worker prefix-cache value, switches, and worker imbalance. Positive is better
for prefix hit, token rate, and worker prefix-cache value; negative is better
for latency, cold recompute, switches, and imbalance.

When the prediction comes from AutoLocality, the ledger also preserves
`prediction_context_phase_signals`: the sanitized phase-shift, phase-entry
prefix-token, cache-hot follow-up, prefill/decode proxy, response-cache, and
compaction counters that made the policy worth validating.

If AutoLocality's pause/resume sidecar predeclares a
`resume-aware-locality-lease` validation arm and live evidence selects that arm,
the ledger emits `confirmed_refinement`. In that case validation deltas are
`selected_minus_baseline`, and the ledger also exposes
`resume_warm_prefix_tokens_delta` and
`resume_cold_prefix_recompute_tokens_delta` aliases derived from sanitized
prefix-cache value and cold-recompute counters when the comparison summary
contains them. That verdict means the offline replay winner was refined by a
planned live arm; it does not claim the original replay winner alone was
sufficient.

## Input

Prediction input can be:

- `policy_replay_report.json`
- `policy_sweep_report.json`
- `policy_autotune_report.json`
- `best_policy.json` from `policy-autotune`
- `autolocality_suite_report.json` from `autolocality-suite` with `--scenario`
- a single-scenario `policy_discovery_suite_report.json`

For a single AutoLocality run, prefer the concise best-policy artifact:

```powershell
locality policy-validation-ledger --prediction reports/policy_autotune_demo/best_policy.json --validation data/agent_trace_examples/policy_validation_ledger/agent_locality_lease_comparison_summary.json --out reports/policy_autotune_validation_demo
```

For a multi-scenario AutoLocality suite, choose the scenario being validated:

```powershell
locality policy-validation-ledger --prediction reports/autolocality_suite_demo/autolocality_suite_report.json --scenario lease_phase_shift --validation data/agent_trace_examples/policy_validation_ledger/agent_locality_lease_comparison_summary.json --out reports/autolocality_suite_validation_demo
```

Validation input can be a comparison summary with a `summaries` object keyed by
policy. The ledger accepts `round-robin`, `session-affinity`,
`agent-locality-lease`, `prefix-aware-load-fallback`, and the planned
`resume-aware-locality-lease` refinement arm. This matches the shape written by
the vLLM agent-locality lease probe:

- `agent_locality_lease_comparison_summary.json`
- per-policy `agent_locality_lease_summary.json` entries embedded under
  `summaries`

## Privacy

The ledger only records policy labels, routing counters, latency summaries,
prefix-hit ratios, token-rate summaries, and sanitized prediction phase counters.
It does not write prompts, completions, tool outputs, code, logs, secrets, or
customer text. Absolute local prediction and validation evidence paths are
redacted in the JSON and Markdown outputs so ledgers can be shared with the
evidence packet. Ledger creation also scans prediction and validation JSON for
raw-text field names and common secret-like strings before writing report
artifacts.

## Why This Matters

The replay lab is useful only if its predictions can be checked. The ledger is
the bridge from "offline simulator" to "systems evidence": every recommendation
can now be confirmed, refined by a planned live arm, partially confirmed, failed,
or marked inconclusive against live or recorded probe output.
