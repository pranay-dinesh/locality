# Policy Replay Lab

Locality's Policy Replay Lab replays a sanitized `agent_trace.jsonl` file
offline and asks a narrow question before anyone changes production routing:
which routing/cache policy would have preserved the most worker-local agent
context without creating sticky worker imbalance?

It compares:

- `round-robin`
- `session-affinity`
- `prefix-aware-load-fallback`
- `agent-locality-lease`

The lab does not need vLLM, SGLang, Ollama, Kubernetes, cloud credentials, raw
prompts, completions, tool outputs, code, logs, secrets, or customer text.

## One-command proof

Run the bundled sanitized fixture:

```powershell
locality policy-replay-lab --trace data/agent_trace_examples/policy_replay_lab --out reports/policy_replay_lab_demo
```

Expected headline:

```text
Recommendation: agent-locality-lease
Prefer agent-locality-lease: it preserves 7200 estimated worker-local prefix
tokens (2.00x round-robin) while recording a session worker switch count of 1
and 0 worker-count imbalance. Runner-up session-affinity preserves 7200 tokens.
```

The fixture models one sanitized agent session with two stable-prefix phases.
Static session affinity keeps every turn on one worker, preserving cache value
but creating sticky imbalance. The bounded lease preserves the same estimated
worker-local prefix value, releases after the first phase, and balances the
second phase onto the other worker.

Key expected metrics:

| Policy | Switches | Worker imbalance | Lease reuse | Locality/cache tokens |
|---|---:|---:|---:|---:|
| `round-robin` | 3 | 0 | 0 | 3600 |
| `session-affinity` | 0 | 6 | 0 | 7200 |
| `prefix-aware-load-fallback` | 2 | 0 | 0 | 3600 |
| `agent-locality-lease` | 1 | 0 | 4 | 7200 |

## Input contract

The replay works best when each LLM row includes:

- `session_id` or `session_affinity_key`
- `start_time` or `agent_locality_routing_time_ms`
- `upstream_id`, `observed_worker_id`, or `preferred_worker_id`
- `upstream_count` when not every worker appears in the trace
- `prefix_hash` or `response_cache_key`
- `cacheable_prefix_tokens_estimated`, `prompt_tokens`, and `output_tokens`
- optional `response_cache_hit`, `gpu_call_required`, and compaction token fields
- optional `agent_locality_lease_ms` and `agent_locality_tool_wait_expected_ms`

Reports only carry sanitized identifiers, hashes, counts, and token estimates.
They intentionally omit raw prompts, completions, tool outputs, code, logs,
secrets, and customer text.

The replay path also accepts JSON exports with top-level `spans`, `events`,
`traces`, or `records` arrays. Nested OpenTelemetry/OpenInference-style fields
such as `attributes.openinference.span.kind`, `attributes.session.id`,
`attributes.llm.token_count.prompt`, `attributes.llm.token_count.completion`,
and `attributes.prefix.hash` are normalized into the same sanitized replay
schema.

## Output

The command writes:

- `policy_replay_report.json` for automation and regression testing
- `policy_replay_report.md` for a human-readable recommendation

The recommendation is deterministic: maximize estimated worker-local prefix
reuse, then minimize worker distribution imbalance, then minimize session worker
switches, then prefer simpler baselines on exact ties. That last step is
intentional: Locality should recommend the lease only when the trace shows a
measurable reason to pay for lease behavior.

## Policy sweep

The replay lab can also run a deterministic lease-duration sweep:

```powershell
locality policy-sweep --trace data/agent_trace_examples/policy_replay_lab --out reports/policy_sweep_demo
```

Expected discovery:

```text
Discovered lease: 250 ms
Discovered 250 ms agent-locality lease: it preserves 7200 estimated
worker-local prefix tokens (2.00x round-robin), records 1 session worker
switches, and changes worker-count imbalance by -6 versus static session
affinity.
```

The point is not to invent a complex scheduler. The point is to find the
smallest safe lease window that keeps useful locality without turning into
static stickiness:

The sweep report also includes the non-lease baselines:

| Policy | Switches | Worker counts | Imbalance | Locality/cache tokens |
|---|---:|---|---:|---:|
| `round-robin` | 3 | worker-a=4, worker-b=4 | 0 | 3600 |
| `session-affinity` | 0 | worker-a=7, worker-b=1 | 6 | 7200 |
| `prefix-aware-load-fallback` | 2 | worker-a=4, worker-b=4 | 0 | 3600 |

| Lease ms | Switches | Worker counts | Imbalance | Lease reuse | Locality/cache tokens |
|---:|---:|---|---:|---:|---:|
| 0 | 3 | worker-a=4, worker-b=4 | 0 | 0 | 3600 |
| 50 | 3 | worker-a=4, worker-b=4 | 0 | 0 | 3600 |
| 100 | 3 | worker-a=4, worker-b=4 | 0 | 0 | 3600 |
| 250 | 1 | worker-a=4, worker-b=4 | 0 | 4 | 7200 |
| 400 | 1 | worker-a=4, worker-b=4 | 0 | 4 | 7200 |
| 500 | 0 | worker-a=7, worker-b=1 | 6 | 5 | 7200 |
| 1000 | 0 | worker-a=7, worker-b=1 | 6 | 5 | 7200 |

The command writes `policy_sweep_report.json` and `policy_sweep_report.md`.
Use repeated `--lease-ms` flags to provide a custom grid.

## Discovery suite

The strongest offline proof is the multi-scenario discovery suite:

```powershell
locality policy-discovery-suite --trace-dir data/agent_trace_examples/policy_discovery_suite --out reports/policy_discovery_suite_demo
```

Expected headline:

```text
Evaluated 4 sanitized agent workload scenarios: agent-locality-lease won 1,
round-robin won 2, prefix-aware-load-fallback won 0, and session-affinity won 1.
```

The bundled scenarios are intentionally different:

| Scenario | Expected winner | Why |
|---|---|---|
| `lease_phase_shift` | `agent-locality-lease@250ms` | Bounded leases keep both hot phases worker-local while avoiding static affinity's imbalance. |
| `no_locality_many_sessions` | `round-robin` | There is no reusable prefix/cache signal, so balance wins. |
| `response_cache_heavy` | `round-robin` | Most calls are response-cache hits and do not need a GPU route. |
| `sticky_single_session` | `session-affinity` | Static affinity preserves locality and the lease sweep gives no balance improvement. |

This is the point of the lab: it can recommend the boring policy when the trace
does not support a cache/locality intervention.

For the next step, join a replay or sweep prediction to live/recorded probe
evidence with the [Policy Validation Ledger](policy_validation_ledger.md).
