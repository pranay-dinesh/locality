# Agent Locality Leases

GPUalpha's `agent-locality-lease` policy is a thin OpenAI-compatible gateway
experiment for cache/locality-aware agent routing. It is intentionally local and
deterministic: it does not inspect backend KV cache state, schedule GPUs, change
power limits, or replace vLLM/SGLang/Ollama.

The policy sits between two simpler baselines:

- `round-robin`: every uncached request advances to the next upstream.
- `session-affinity`: the first upstream picked for a session is reused forever.
- `agent-locality-lease`: a session reuses an upstream while its lease is valid,
  then falls back to round-robin and may create a new lease.

## Locality Score

The v1 score is deliberately explainable and based only on safe gateway-visible
counters:

- stable system/developer prefix token estimate,
- safe context-compaction savings estimate,
- caller-declared expected tool wait time.

If the score is positive, the gateway creates or refreshes a lease. If the score
is zero, the gateway does normal round-robin routing and records
`no_positive_locality_signal`.

Callers can set these optional fields under `metadata.gpualpha`:

```json
{
  "affinity_lease_ms": 300,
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
- `agent_locality_tool_wait_expected_ms`
- `agent_locality_routing_time_ms`
- `agent_locality_context_compaction_saved_tokens`

Raw prompts, completions, tool outputs, secrets, logs, code, and customer data
are not added to packet metadata.

## Probe

Run:

```powershell
.venv\Scripts\python.exe scripts\run_agent_gateway_lease_probe.py
```

By default, the script points two logical workers at the local Ollama
OpenAI-compatible endpoint and disables the gateway response cache so every call
shows a routing decision. To point at two real local OpenAI-compatible servers:

```powershell
.venv\Scripts\python.exe scripts\run_agent_gateway_lease_probe.py --upstream-a-base-url http://127.0.0.1:8000/v1 --upstream-b-base-url http://127.0.0.1:8001/v1 --engine vllm --model Qwen/Qwen2.5-1.5B-Instruct
```

The output summary compares `round-robin`, `session-affinity`, and
`agent-locality-lease` using per-session worker switches, upstream counts, lease
reuse counts, and lease reason counts.

If both upstream URLs point to one local server, the result proves gateway
routing behavior and sanitized packet evidence only. It should not be presented
as physical multi-GPU performance.
