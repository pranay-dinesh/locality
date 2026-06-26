# AutoLocality Suite

`autolocality-suite` runs the single-trace AutoLocality search across a
directory of sanitized scenario traces. It is the fastest way to see where a
phase-locality lease wins, where a known baseline wins, and where Locality
should refuse to recommend routing complexity.

## Demo

```powershell
locality autolocality-suite --trace-dir data/agent_trace_examples/policy_discovery_suite --out reports/autolocality_suite_demo
```

The suite writes:

- `autolocality_suite_report.json`
- `autolocality_suite_report.md`
- `suite_results.tsv`
- `failure_modes.md`
- `scenarios/<name>/` with the full `policy-autotune` artifacts for each trace

## What It Answers

The suite is intentionally small. It asks:

- Which scenarios earn a `phase-locality-lease` candidate?
- Which scenarios are negative controls where `round-robin` should win?
- Which scenarios are better explained by `session-affinity` or
  `prefix-aware-load-fallback`?
- How much did the winner beat the best baseline by, and on which metric?

`failure_modes.md` is a first-class artifact. A good AutoLocality lab should
record when the searched lease family loses, ties, or needs live validation
before any claim is made.

## Claim Boundary

This is offline replay over sanitized counters. A suite winner is a hypothesis
for validation, not a production routing change. Use `policy-validation-ledger`
or a live packet probe before claiming latency, cold-prefix, or cost wins.
