# Agent Locality Leases

Locality's `agent-locality-lease` policy is a thin OpenAI-compatible gateway
experiment for cache/locality-aware agent routing. It is intentionally local and
deterministic: it does not inspect backend KV cache state, schedule GPUs, change
power limits, or replace vLLM/SGLang/Ollama.

The policy sits between two simpler baselines:

- `round-robin`: every uncached request advances to the next upstream.
- `session-affinity`: the first upstream picked for a session is reused forever.
- `agent-locality-lease`: a session reuses an upstream while its lease is valid,
  then falls back to round-robin and may create a new lease.
- `resume-aware-locality-lease`: an experimental validation candidate that
  behaves like a bounded lease, but after expiry can route the same
  session/prefix back to a previously seen upstream for post-pause testing.

## Locality Score

The v1 score is deliberately explainable and based only on safe gateway-visible
counters:

- stable system/developer prefix token estimate,
- safe context-compaction savings estimate,
- caller-declared expected tool wait time.

If the score is positive, the gateway creates or refreshes a lease. If the score
is zero, the gateway does normal round-robin routing and records
`no_positive_locality_signal`.

`min_prefix_tokens` makes the lease selective: if it is set and the safe
stable-prefix estimate is below the threshold, the gateway does normal
round-robin routing and records `below_min_prefix_tokens`. This is how an
offline autotune result can be replayed live without exposing prompt text.

Callers can set these optional fields under `metadata.locality`:

```json
{
  "affinity_lease_ms": 300,
  "min_prefix_tokens": 1600,
  "tool_wait_expected_ms": 600,
  "routing_time_ms": 700
}
```

`routing_time_ms` is mainly for deterministic probes and tests. Without it, the
gateway uses wall-clock milliseconds.

## Trace Fields

Both packet files remain sanitized. Lease traces include only numeric counters,
worker labels, and fixed reason strings:

- `agent_locality_lease_active`
- `agent_locality_lease_reused`
- `agent_locality_lease_ms`
- `agent_locality_lease_expires_at_ms`
- `agent_locality_lease_score`
- `agent_locality_lease_reason`
- `agent_locality_resume_aware_route`
- `agent_locality_resume_aware_reason`
- `agent_locality_min_prefix_tokens`
- `agent_locality_tool_wait_expected_ms`
- `agent_locality_routing_time_ms`
- `agent_locality_context_compaction_saved_tokens`

Raw prompts, completions, tool outputs, secrets, logs, code, and customer data
are not added to packet metadata.

## Advisor Recommendation

When an agent trace includes safe lease counters or worker-switch evidence for
a locality-heavy workflow, the advisor can emit
`agent_locality_lease_routing`. Treat it as a benchmarking recommendation: run
bounded leases against `round-robin` and static `session-affinity`, then compare
session switches, TTFT, lease reuse, and expiry behavior before changing
routing defaults.

## Probe

For fast gateway routing evidence, run:

```powershell
.venv\Scripts\python.exe scripts\run_agent_gateway_lease_probe.py
```

By default, the script points two logical workers at the local Ollama
OpenAI-compatible endpoint and disables the gateway response cache so every call
shows a routing decision. To point at two real local OpenAI-compatible servers:

```powershell
.venv\Scripts\python.exe scripts\run_agent_gateway_lease_probe.py --upstream-a-base-url http://127.0.0.1:8000/v1 --upstream-b-base-url http://127.0.0.1:8001/v1 --engine vllm --model Qwen/Qwen2.5-1.5B-Instruct --min-prefix-tokens 1600
```

The output summary compares `round-robin`, `session-affinity`, and
`agent-locality-lease` using per-session worker switches, upstream counts, lease
reuse counts, and lease reason counts.

If both upstream URLs point to one local server, the result proves gateway
routing behavior and sanitized packet evidence only. It should not be presented
as physical multi-GPU performance.

## Streamed vLLM Benchmark

For real TTFT and request latency measurements, use the streamed vLLM benchmark:

```powershell
.venv\Scripts\python.exe scripts\run_agent_locality_lease_vllm_probe.py --policy agent-locality-lease --base-urls http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1 --model Qwen/Qwen2.5-1.5B-Instruct --sessions 5 --turns 5 --static-context-repetitions 48 --max-tokens 96 --lease-ms 250 --lease-hot-burst-turns 3 --min-prefix-tokens 1600
```

To run the benchmark on Modal L4 and compare all three policies with fresh
worker-local prefix caches for each policy:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_agent_locality_lease_probe.py --sessions 5 --turns 5 --static-context-repetitions 48 --max-tokens 96 --gpu-memory-utilization 0.40 --lease-ms 250 --lease-hot-burst-turns 3 --min-prefix-tokens 1600
```

To include the experimental pause/resume candidate, pass an explicit policy
list:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_agent_locality_lease_probe.py --policies round-robin,session-affinity,agent-locality-lease,resume-aware-locality-lease --sessions 5 --turns 5 --static-context-repetitions 48 --max-tokens 96 --gpu-memory-utilization 0.40 --lease-ms 250 --lease-hot-burst-turns 3 --min-prefix-tokens 1600
```

The Modal runner starts two vLLM worker processes in one remote container,
restarts them between policies, validates every packet with strict readiness,
and downloads a zip containing:

- `agent_locality_lease_summary.json` for each policy,
- `agent_locality_lease_comparison_summary.json`,
- `agent_trace.jsonl`, `cache_events.jsonl`, `vllm_request_dump.json`,
- `nvidia_smi.csv`, worker logs, and advisor import reports.

The default workload uses five sessions and five turns. Each session has a
three-turn hot burst inside the lease window, then a synthetic expiry gap, then a
two-turn renewed burst. That shape shows the intended behavior: reuse while hot,
release after expiry, and avoid permanent stickiness.

To stress the cost/risk difference between static affinity and leases, use the
skewed agent workload:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_agent_locality_lease_probe.py --workload-shape skewed-agent --sessions 5 --turns 9 --static-context-repetitions 48 --max-tokens 96 --gpu-memory-utilization 0.40 --lease-ms 250 --lease-hot-burst-turns 3 --min-prefix-tokens 1600
```

In this mode, one long-running whale agent continues after the normal sessions
finish their hot burst. Static session affinity keeps that whale pinned to its
first worker; `agent-locality-lease` can move it after expiry and then keep the
resumed phase local. The summary adds cost-facing counters:

- `worker_request_imbalance`
- `max_worker_request_share`
- `estimated_prefill_token_imbalance`
- `max_worker_prefill_token_share`
- `estimated_cold_prefix_recompute_tokens`
- `estimated_worker_prefix_cache_value_tokens`

To turn the checked-in skewed Modal evidence summary into a shareable proof artifact:

```powershell
locality agent-locality-proof --evidence data\agent_trace_examples\agent_locality_skewed_proof\agent_locality_lease_comparison_summary.json --out reports\agent_locality_skewed_proof
```

When you run multiple Modal packets, summarize the repeats before making a
performance claim:

```powershell
locality agent-locality-repeat-summary --evidence runs\<first_zip>.zip --evidence runs\<second_zip>.zip --out reports\agent_locality_repeat_summary
```

The repeat summary writes `agent_locality_repeat_summary.json`,
`agent_locality_repeat_summary.md`, and `agent_locality_repeat_results.tsv`.
Use it to distinguish stable routing/cache mechanics from latency variance;
winners are policy candidates that still need provider-specific validation.

Run a no-locality holdout with the negative-control expectation before turning
repeat results into a claim:

```powershell
locality agent-locality-repeat-summary --expect-negative-control --evidence data\agent_trace_examples\agent_locality_negative_control\run_1\agent_locality_lease_comparison_summary.json --evidence data\agent_trace_examples\agent_locality_negative_control\run_2\agent_locality_lease_comparison_summary.json --out reports\agent_locality_negative_control
```

This should pass only when observed reusable prefix/cache signal is weak or
absent and the lease policy is not promoted.

To check whether long agent pauses make an ordinary short lease look too good in
offline replay, run the pause/resume lab:

```powershell
locality pause-resume-lab --trace data\agent_trace_examples\pause_resume_lab --out reports\pause_resume_lab_demo
```

This writes `pause_resume_lab.json`, `pause_resume_lab.md`, and
`pause_resume_results.tsv`. It compares the real trace timeline against a
compressed-pause counterfactual, then tests a resume-aware locality candidate
that can return a post-pause request to a worker with the same session/prefix
already warm. Treat the result as a hypothesis for live validation, not a
production routing claim.

The current proof report is
`reports/agent_locality_skewed_proof/agent_locality_skewed_proof.md`. It records
only aggregate routing counters, latency summaries, token counts, and worker id
sequences from `agent_locality_lease_comparison_summary.json`.

Observed on Modal L4 with two vLLM worker processes,
`Qwen/Qwen2.5-1.5B-Instruct`, 5 sessions, 5 turns/session, context repetitions
48, and a 300 ms lease:

| Metric | Round-robin | Session affinity | Agent locality lease |
|---|---:|---:|---:|
| Worker-local prefix hit ratio | 60.0% | 80.0% | 60.0% |
| Session worker switches | 20 | 0 | 5 |
| Avg workers/session | 2.0 | 1.0 | 2.0 |
| Lease new/reused/expired | 0 / 0 / 0 | 0 / 0 / 0 | 10 / 15 / 5 |
| p50 TTFT | 43.0 ms | 38.0 ms | 37.2 ms |
| p95 TTFT | 254.2 ms | 237.4 ms | 230.6 ms |
| p50 latency | 507.3 ms | 389.6 ms | 415.8 ms |
| p95 latency | 646.3 ms | 568.7 ms | 574.7 ms |
| Workflow duration | 14.567 s | 11.858 s | 11.585 s |

The clean mechanism result is the routing shape: round-robin alternated each
session every turn, static affinity never moved, and leases reused each session
for the hot burst, released after expiry, then renewed on the other worker.
Output token counts differed across policies (`759`, `686`, and `613`), so
throughput and wall-clock duration are directional. TTFT and switch counts are
the better evidence for the lease mechanism.
