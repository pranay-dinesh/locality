# Policy Validation Ledger

The Policy Validation Ledger joins an offline replay prediction to live or
recorded serving evidence. It is the falsifiable step after replay:

1. Replay a sanitized trace and predict the policy.
2. Run or load a validation probe summary.
3. Compare predicted winner versus observed winner.
4. Emit `confirmed`, `partially_confirmed`, `failed`, or `inconclusive`.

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

## Input

Prediction input can be:

- `policy_replay_report.json`
- `policy_sweep_report.json`
- `policy_autotune_report.json`
- a single-scenario `policy_discovery_suite_report.json`

Validation input can be a comparison summary with a `summaries` object keyed by
policy. This matches the shape written by the vLLM agent-locality lease probe:

- `agent_locality_lease_comparison_summary.json`
- per-policy `agent_locality_lease_summary.json` entries embedded under
  `summaries`

## Privacy

The ledger only records policy labels, routing counters, latency summaries,
prefix-hit ratios, and token-rate summaries. It does not write prompts,
completions, tool outputs, code, logs, secrets, or customer text.

## Why This Matters

The replay lab is useful only if its predictions can be checked. The ledger is
the bridge from "offline simulator" to "systems evidence": every recommendation
can now be confirmed, partially confirmed, failed, or marked inconclusive against
live or recorded probe output.
