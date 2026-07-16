# Runtime Policies

Locality compares small runtime policies for agent workloads. A policy decides
where the next LLM request should run, or which safe runtime behavior should be
recommended from a trace.

The first policy family is routing. Locality asks:

```text
Should this agent turn stay near worker-local cached context,
or should it move somewhere else to avoid imbalance?
```

## Workers

A worker is an inference process or replica, such as a vLLM server on one port
or a SGLang server on another. In a larger fleet, a worker may map to a process,
GPU, host, pod, or service endpoint.

Locality usually reasons about worker labels, not raw topology.

## Prefix And KV Locality

Agent requests often repeat a stable prompt prefix:

- system instructions
- developer instructions
- tool schemas
- workspace summaries
- long-lived session state

LLM engines can sometimes reuse the KV cache for that prefix when the next
request lands on the same cache-hot worker. Reusing a prefix can reduce prefill
work and improve time to first token.

The tradeoff is load balance. Keeping every session on one worker can overload
that worker when one session is much heavier than the rest.

## Round-Robin

Round-robin sends each request to the next worker in order.

```text
request 1 -> worker A
request 2 -> worker B
request 3 -> worker A
request 4 -> worker B
```

It is easy to understand and usually balances request counts. It is also
forgetful: a multi-turn agent can bounce between workers and lose useful
prefix-cache locality.

Use it as a baseline, not as the expected winner for prefix-heavy agent traces.

## Session Affinity

Session affinity keeps a session on the same worker.

```text
agent session 1 -> always worker A
agent session 2 -> always worker B
```

It preserves locality, but it can be too sticky. A long-running "whale" agent
can pin too much work to one worker while other workers are less busy.

Use it as the locality-maximizing baseline.

## Agent Locality Lease

An agent locality lease keeps a session on a worker for a bounded period while
there is reusable locality signal.

```text
turn 1 -> worker A
turn 2 -> worker A
turn 3 -> worker A

lease expires

turn 4 -> maybe worker B if worker A is overloaded
```

The policy tries to keep the useful part of session affinity without allowing a
session to remain sticky forever.

Locality reports:

- session worker switches
- worker-count imbalance
- estimated worker-local prefix value
- estimated missed prefix value
- estimated cold-prefix recompute

## Phase-Locality Lease

Phase-locality lease is the autotuned form used by the current demo. It adds a
minimum reusable-prefix threshold:

```yaml
routing:
  policy: phase-locality-lease
  lease_ms: 250
  min_prefix_tokens: 1600
```

If the stable prefix is below the threshold, the policy should not pay the
stickiness cost. If the stable prefix is large enough, the lease can preserve
worker-local cache value for the hot phase.

## Prefix-Aware Load Fallback

This is not yet the main Locality policy, but it is an important baseline to
add and compare against. The shape is:

```text
if workers are balanced:
    route to the worker with the best prefix match
else:
    route toward load balance
```

Ray Serve's `PrefixCacheAffinityRouter`, AIBrix prefix-cache routing, llm-d,
and vLLM production-stack routing all make this family important prior art.

Locality implements a deterministic offline version of this family as
`prefix-aware-load-fallback`. It is a replay/autotune baseline, not a live
gateway mode. It keeps a request on a worker that has already seen the same
sanitized locality key when doing so does not exceed the configured imbalance
guard; otherwise it falls back to the least-loaded worker. This gives the lease
policy a fairer comparison than plain round-robin without widening Locality into
a production scheduler.

## Runtime Policy Pack

`locality demo` writes a report-only policy pack:

```text
.locality/demo/
  profile.json
  agent_trace_check.json
  agent_trace_check.md
  policy.yaml
  manifest.json
  replay_results.csv
  report.md
  policy_pack_check.json
  policy_pack_check.md
```

The pack is not a production config. It is an evidence-backed starting point
for what to try first on a self-hosted OpenAI-compatible backend.
`manifest.json` records SHA-256 hashes for generated pack artifacts, and
`locality policy-pack-check` verifies those hashes before the pack is shared or
used as validation input. The check also surfaces
`source_context_phase_evidence` from the bundled trace preflight, so reviewers
can see whether the source trace actually contains phase shifts, cache-hot
prefix follow-ups, prefill/decode proxy rows, response-cache duplicate tokens,
or compaction opportunity tokens before trusting the recommended policy.

Use `--strict` when a CI job or partner handoff should fail on warnings as well
as hard failures. A single-worker smoke packet can still be useful evidence, but
strict mode correctly rejects it as routing-proof evidence until the trace has
stronger worker context.

For a one-file handoff, run:

```powershell
.venv\Scripts\locality.exe policy-pack-archive --pack reports\my_policy_pack --out reports\my_policy_pack.zip --strict
```

The archive command reruns policy-pack validation and includes only
`manifest.json` plus manifest-covered evidence artifacts. If someone edits an
evidence file after generation, the manifest hash check fails and no archive is
written.

Recipients can verify the archive without manually extracting it:

```powershell
.venv\Scripts\locality.exe policy-pack-check --pack reports\my_policy_pack.zip --strict
```

For zip inputs, the check command writes a sidecar check directory named
`<zip-stem>_policy_pack_check` unless `--out` is provided. The directory includes
the check JSON/Markdown plus a safely extracted copy of the archive under a
content-hash folder, so the verifier can inspect exactly what was checked.

## What To Build Next

The highest-value policy extensions are:

- least-loaded / power-of-two routing baselines
- tool-gap-aware lease expiry
- context-compaction-aware lease release
- deterministic duplicate-response suppression
- offline-to-live prediction error metrics

Each new policy should include:

- a deterministic offline replay test
- a clear metric it tries to improve
- a failure case where it should lose
- a short explanation in this document

