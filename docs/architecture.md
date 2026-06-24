# Locality Architecture

Locality is a local-first, OpenAI-compatible gateway plus an offline advisor and
policy replay lab for agent-aware LLM serving evidence. It is not an inference
engine, Kubernetes stack, GPU cloud, or production autopilot.

```mermaid
flowchart LR
    Agent["Agent SDK or workflow runner"] --> Gateway["Agent Gateway<br/>OpenAI-compatible /v1/chat/completions"]
    Gateway --> BackendA["Local backend A<br/>vLLM / SGLang / Ollama / generic"]
    Gateway --> BackendB["Local backend B<br/>optional second worker"]
    Gateway --> Trace["Sanitized packet files<br/>agent_trace.jsonl<br/>request_dump.jsonl"]
    Probe["Probe scripts<br/>local or Modal"] --> Gateway
    Trace --> ReplayLab["Policy Replay Lab<br/>round-robin vs affinity vs prefix-aware fallback vs leases"]
    ReplayLab --> ReplayReport["Replay report<br/>winner, deltas, privacy contract"]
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

## Policy Replay Path

The Policy Replay Lab reads sanitized `agent_trace.jsonl` output and simulates
`round-robin`, `session-affinity`, `prefix-aware-load-fallback`, and
`agent-locality-lease` locally. It writes deterministic JSON and Markdown
reports with worker-switch counts, worker distribution imbalance, lease reuse,
estimated worker-local prefix value, response-cache savings, compaction savings,
and a claim-bounded recommendation. The companion policy sweep reruns bounded
lease durations against the non-lease baselines to find the shortest lease
window that preserves locality without becoming static stickiness. The policy
discovery suite runs multiple sanitized workload shapes and can choose
`round-robin`, `session-affinity`, prefix-aware fallback, or a bounded lease when
each is appropriate. Policy Autotune searches phase-locality lease parameters
such as lease duration and minimum reusable-prefix tokens while keeping the
prefix-aware fallback as a prior-art baseline. The policy validation ledger then
joins a replay or autotune prediction to live or recorded probe evidence and
marks it confirmed, partially confirmed, failed, or inconclusive. The replay path
does not require a live model server or raw request text.

## Current Policy Experiments

Locality currently carries small reproducible probes for:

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

Locality should stay thin at this stage:

- no custom CUDA kernels,
- no replacement scheduler inside vLLM/SGLang,
- no Kubernetes controller,
- no cloud control plane,
- no automatic power-cap changes,
- no production autopilot claims.
