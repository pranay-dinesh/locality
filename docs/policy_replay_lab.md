# Policy Replay Lab

Locality's Policy Replay Lab replays a sanitized `agent_trace.jsonl` file
offline and asks a narrow question before anyone changes production routing:
which routing/cache policy would have preserved the most worker-local agent
context without creating sticky worker imbalance?

It compares:

- `round-robin`
- `session-affinity`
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

## Output

The command writes:

- `policy_replay_report.json` for automation and regression testing
- `policy_replay_report.md` for a human-readable recommendation

The recommendation is deterministic: maximize estimated worker-local prefix
reuse, then minimize worker distribution imbalance, then minimize session worker
switches.
