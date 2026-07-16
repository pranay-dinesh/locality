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

The suite-level JSON and TSV keep each scenario's `context_phase_signals`:
phase shifts, phase-entry prefix tokens, cache-hot follow-up tokens,
prefill/decode proxy counts, response-cache token proxies, and compaction
opportunity tokens. This lets `policy-validation-ledger --scenario ...` preserve
the phase/waste rationale when a suite winner is validated later.

## What It Answers

The suite is intentionally small. It asks:

- Which scenarios earn a `phase-locality-lease` candidate?
- Which scenarios are negative controls where `round-robin` should win?
- Which scenarios are better explained by `session-affinity` or
  `prefix-aware-load-fallback`?
- How much did the winner beat the best baseline by, and on which metric?
- Which phase shifts and prefix-token patterns made a candidate worth validating?

`failure_modes.md` is a first-class artifact. A good AutoLocality lab should
record when the searched lease family loses, ties, or needs live validation
before any claim is made.

## Validation

When a scenario has live or recorded comparison evidence, validate the suite
winner directly:

```powershell
locality policy-validation-ledger --prediction reports/autolocality_suite_demo/autolocality_suite_report.json --scenario lease_phase_shift --validation data/agent_trace_examples/policy_validation_ledger/agent_locality_lease_comparison_summary.json --out reports/autolocality_suite_validation_demo
```

`--scenario` is required for multi-scenario suite reports so the ledger knows
which offline hypothesis is being checked.

## Claim Boundary

This is offline replay over sanitized counters. A suite winner is a hypothesis
for validation, not a production routing change. Use `policy-validation-ledger`
or a live packet probe before claiming latency, cold-prefix, or cost wins.
