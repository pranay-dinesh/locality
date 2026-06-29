# Locality Architecture

Locality is a context profiler for self-hosted coding agents. It can sit in
front of an OpenAI-compatible endpoint, read sanitized traces after the fact,
and report repeated, stale, duplicate, cache-hostile, and probably missed-reuse
context before it burns GPU. It is not an inference engine, Kubernetes stack,
GPU cloud, generic scheduler, or production autopilot.

```mermaid
flowchart LR
    Agent["Agent SDK or workflow runner"] --> Gateway["Agent Gateway<br/>OpenAI-compatible /v1/chat/completions"]
    Gateway --> BackendA["Local backend A<br/>vLLM / SGLang / Ollama / generic"]
    Gateway --> BackendB["Local backend B<br/>optional second worker"]
    Gateway --> Trace["Sanitized packet files<br/>agent_trace.jsonl<br/>request_dump.jsonl"]
    Trace --> ContextWaste["Context Waste Profiler<br/>scan / report"]
    ContextWaste --> WasteReport["context_waste_report<br/>cache / compact / clear<br/>keep sticky / prewarm"]
    Trace --> Connect["Live Connect<br/>rolling advisory loop"]
    Metrics["Optional aggregate metrics<br/>/metrics"] --> Connect
    Connect --> LiveReport["live_window_report<br/>current_recommendation<br/>validation_handoff<br/>AutoLocality artifacts"]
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

## Context-Waste Path

`locality scan` reads a sanitized trace and writes
`context_waste_report.json` plus `context_waste_report.md`. `locality report
--last 1h` finds the newest recent gateway trace and runs the same profiler.
The profiler keeps the public product surface narrow: repeated context traffic,
stale context after edits or tool reruns when metadata exists, duplicate
request tokens, cacheable repo/static prefix tokens, cache-hostile prompt
layout, probable missed KV/prefix reuse, tool-gap prewarm opportunities, and
estimated wasted prefill/TTFT when timing fields exist.

Every recommendation is report-only: cache, compact, clear, keep sticky,
prewarm, or investigate. Direct evidence and inferred evidence are labeled
separately, and artifacts avoid raw prompts, completions, tool outputs, local
absolute paths, repository names, secrets, and raw logs.

## Live Connect Path

`locality connect` runs the gateway path plus a background advisory loop. It
periodically snapshots the current sanitized request window, runs trace checks
and AutoLocality when enough replayable LLM rows exist, and writes
`live_window_report.json`, `live_window_report.md`, and
`current_recommendation.json`. It also appends compact `window_history.jsonl`
and `window_history.tsv` rows, plus `window_history_summary.json` and Markdown,
so a run can show whether recommendations and latency/cache proxy signals are
stable across windows. Each report includes validation-readiness checks that
separate connector smoke tests from windows with enough sanitized,
proxy-visible evidence to justify a controlled live validation comparison.
`validation_handoff.json` turns that readiness into a bounded next-step
checklist with per-policy probe command templates and the policy validation
ledger command, while its history-stability fields separate a single ready
window from repeated evidence. `connect-check` validates those artifacts before
sharing a run, and `connect-validate` joins a checked prediction to collected
comparison evidence. If a metrics URL is supplied, it records a sanitized
inventory of relevant aggregate Prometheus metric names, not the raw metrics
body.

The same local server exposes read-only inspection endpoints:
`/locality/status`, `/locality/recommendation`, `/locality/live-window`, and
`/locality/history-summary`. Those endpoints serve the current artifact state;
they are not a separate dashboard or control plane.

This path is intentionally dry-run in v1. It can recommend a candidate policy
and baseline deltas, but exact per-request KV-cache attribution, eviction
causes, and scheduler decisions require engine instrumentation.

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

Locality's active public policy path is intentionally narrow:

- sanitized trace preflight,
- live advisory windows through `locality connect`,
- offline replay of `round-robin`, `session-affinity`,
  `prefix-aware-load-fallback`, and `agent-locality-lease`,
- phase-locality lease autotuning,
- report-only policy-pack generation,
- optional OpenAI-compatible gateway or Modal/vLLM validation.

The repository also retains older probes for prompt layout, prefix prewarm,
mixed-prefill interference, response caching, context compaction, fanout, and
decode variants. Treat those as archived research harnesses until they are tied
back to the trace-to-policy-pack loop with bounded evidence.

When probes use logical workers on one physical server, they prove routing and
packet behavior only. Physical multi-GPU claims require distinct hardware
evidence.

## Non-Goals

Locality should stay thin at this stage:

- no custom CUDA kernels,
- no replacement scheduler inside vLLM/SGLang,
- no Kubernetes controller,
- no cloud control plane,
- no automatic power-cap changes,
- no production autopilot claims.
