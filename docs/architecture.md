# GPUalpha Architecture

GPUalpha is a local-first, OpenAI-compatible gateway plus an offline advisor for
agent-aware LLM serving evidence. It is not an inference engine, Kubernetes
stack, GPU cloud, or production autopilot.

```mermaid
flowchart LR
    Agent["Agent SDK or workflow runner"] --> Gateway["Agent Gateway<br/>OpenAI-compatible /v1/chat/completions"]
    Gateway --> BackendA["Local backend A<br/>vLLM / SGLang / Ollama / generic"]
    Gateway --> BackendB["Local backend B<br/>optional second worker"]
    Gateway --> Trace["Sanitized packet files<br/>agent_trace.jsonl<br/>request_dump.jsonl"]
    Probe["Probe scripts<br/>local or Modal"] --> Gateway
    Trace --> Advisor["Offline Advisor"]
    Cache["Cache/session events"] --> Advisor
    Serving["Serving metrics<br/>TTFT / TPOT / latency / cache hits"] --> Advisor
    Telemetry["GPU telemetry<br/>NVML / DCGM / Prometheus"] --> Advisor
    Advisor --> Report["Evidence packet<br/>suitability_matrix.csv<br/>advisor_summary.md<br/>recommendations"]
```

## Runtime Path

The gateway accepts OpenAI-compatible chat-completion requests and forwards them
to one or more local OpenAI-compatible upstreams. It can canonicalize stable
system/developer context, map `developer` messages to `system` for local-engine
compatibility, deduplicate deterministic repeated calls, and test routing
policies such as `round-robin`, `session-affinity`, and
`agent-locality-lease`.

Gateway packet metadata is intentionally sanitized. It records counters, hashes,
policy labels, routing labels, and fixed reason strings. It should not record
raw prompts, completions, tool outputs, secrets, logs, code, customer data, or
raw KV tensors.

## Advisor Path

The advisor reads local files and writes local reports. It combines:

- agent workflow shape: sessions, LLM turns, tool waits, fanout, repeated
  prefixes,
- serving shape: TTFT, TPOT, latency, throughput, cache hit/miss evidence,
- cache/locality shape: session binds, worker switches, artifact movement,
- GPU shape: temperature, power, throttle context, energy estimates.

The output is a ranked suitability matrix plus claim-bounded recommendations. A
recommendation is a prompt for a human to inspect or benchmark, not an automatic
control action.

## Current Policy Experiments

GPUalpha currently carries small reproducible probes for:

- prompt layout canonicalization,
- session affinity,
- Agent Locality Leases,
- prefix prewarm during tool waits,
- short-priority dispatch for mixed prefill interference,
- deterministic response-cache deduplication,
- context compaction,
- fanout release for independent post-tool branches.

These probes are designed to produce evidence packets. When they use logical
workers on one physical server, they prove routing and packet behavior only.
Physical multi-GPU claims require distinct hardware evidence.

## Non-Goals

GPUalpha should stay thin at this stage:

- no custom CUDA kernels,
- no replacement scheduler inside vLLM/SGLang,
- no Kubernetes controller,
- no cloud control plane,
- no automatic power-cap changes,
- no production autopilot claims.
