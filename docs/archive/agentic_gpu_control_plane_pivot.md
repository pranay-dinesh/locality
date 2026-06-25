# Agentic GPU Control Plane Pivot

Status: strategic pivot proposal
Date: 2026-06-16
Working product frame: agent-aware GPU fleet advisor, with thermal/power as the hidden systems edge

## Executive Decision

Pivot the category, not the codebase.

The old framing was:

```text
Thermal Credit Scheduler: treating GPU thermal headroom as a schedulable resource.
```

The stronger framing is:

```text
Agentic GPU Control Plane: optimizing online LLM and AI-agent fleets around
the whole agent workflow, not just individual inference requests.
```

The current repo should not be scrapped. It already contains valuable pieces:
telemetry collection, thermal debt modeling, LLM-style serving simulation,
external serving harnesses, robustness comparison tools, advisor reports, claim
bundles, dossiers, and verification. Those are exactly the bones of a read-only
fleet advisor.

What should be scrapped is the idea that the product is mainly a thermal
scheduler. Thermal scheduling remains important, but it should become one
feature inside a broader control plane that understands agent traces, KV cache
locality, serving metrics, GPU telemetry, model placement, batching, power caps,
and cost.

## One-Line Thesis

Agents turn inference into a workflow scheduling problem. GPU infrastructure
should optimize the whole agent loop: context reuse, tool waits, prefill/decode
shape, cache locality, model routing, GPU placement, thermal headroom, and
useful task completion.

## Why This Pivot Makes Sense

Normal LLM serving often thinks in terms of individual requests:

```text
request arrives -> prefill -> decode -> response
```

Agent workloads are different:

```text
user task
-> planner call
-> tool call or retrieval
-> follow-up model call with repeated context
-> possible specialist model
-> verifier/reflection call
-> more tools
-> final answer
```

That creates infrastructure behavior that regular single-turn serving does not
capture well:

- repeated system/tool/workspace prefixes,
- long-lived sessions,
- bursts of small LLM calls,
- CPU/network/tool wait gaps between GPU-heavy calls,
- multiple model calls sharing overlapping context,
- prefill-heavy context building followed by decode-heavy interaction loops,
- session affinity and KV cache locality,
- tail latency at the task/workflow level, not only at the request level,
- GPU thermal and power effects that depend on phase sequence and batching.

This makes "agent-aware GPU optimization" a more durable product direction than
"thermal optimization." The buyer cares about agent latency, cost, reliability,
GPU utilization, and production weirdness. Thermal/power modeling is the hard
technical edge that helps produce better recommendations.

## Public Landscape Read

The public ecosystem now has many strong building blocks, but they are
fragmented:

- vLLM exposes production metrics, prefix caching, plugins, and disaggregated
  prefill examples.
- SGLang has strong repeated-prefix and serving-runtime primitives, including
  RadixAttention, prefix caching, and prefill/decode features.
- LMCache and related KV-cache layers make cache reuse and offload observable
  and reusable across engines or workers.
- NVIDIA DCGM Exporter and NVML expose GPU temperature, power, clocks, energy,
  utilization, and throttle-related signals.
- Phoenix, Langfuse, OpenInference, and OpenTelemetry make agent traces and LLM
  spans practical to collect.
- NVIDIA Dynamo explicitly exposes agent context, agent hints, and agent tracing.

The gap is not "nobody has thought about agents." The gap is:

```text
agent workflow traces
+ KV/cache locality
+ LLM serving metrics
+ live GPU telemetry
+ power/thermal headroom
+ model/GPU/fleet placement
= one advisor or control policy
```

That is an integration-and-control gap. It is narrower and more credible than a
generic "Vercel for GPUs" idea.

## Positioning

### Buyer-Facing Positioning

Use this:

```text
A GPU fleet advisor for agentic LLM workloads.
It finds cheaper, faster, and more reliable model-engine-GPU placements by
combining agent traces, KV-cache behavior, serving metrics, and GPU telemetry.
```

Or:

```text
The control plane for agentic inference fleets.
```

### Do Not Lead With

Avoid leading with:

```text
thermal scheduler
GPU temperature optimizer
Vercel for GPUs
new inference engine
custom GPU cloud
```

Those frames either sound too narrow, too crowded, or too infrastructure-heavy.

### Better Mental Model

The product is closer to:

```text
Datadog + query optimizer + fleet advisor for agent-serving GPUs.
```

It observes the workload, understands repeated context and GPU behavior, then
recommends or eventually applies better routing, batching, placement, cache, and
power decisions.

## What We Currently Have

The current repo is not empty scaffolding. It already has useful foundations.

### Keep

Keep these pieces and make them product-facing:

- SQLite telemetry storage and report generation.
- Mock and NVIDIA telemetry providers.
- Thermal debt, recent debt, headroom, temperature slope, and energy accounting.
- External CUDA and model-kernel workload harnesses.
- Controlled external serving harnesses with request-level latency summaries.
- LLM serving simulator with prefill/decode phases, batching, power caps, and
  thermal-headroom policies.
- Matrix comparison and robustness summaries.
- Advisor reports that create ranked suitability matrices.
- Evidence bundles, claim reports, dossiers, and verification.
- Production-safe risk modes and bounded-claim language.

These become the proof and reporting substrate for the new advisor.

### Freeze Or Deprioritize

Freeze these paths unless they directly support agent-aware advisor evidence:

- more fixed-order synthetic matmul/memory duels,
- more threshold-only thermal-credit tuning,
- another scalar delay guard,
- small repeated policy variants that do not change the action set,
- proving "thermal scheduling" as a standalone breakthrough,
- building custom kernels,
- forking a full inference engine before advisor evidence exists,
- pitching GPU hosting or cloud provisioning.

The existing synthetic and external thermal evidence is still valuable as
background. It should stop being the center of gravity.

### Reinterpret

Several current components should be reinterpreted under the new product:

| Current asset | Old role | New role |
|---|---|---|
| Thermal debt model | Scheduler mechanism | Risk/cost feature in the advisor score |
| LLM serving simulator | Prove MPC scheduling | Sandbox for agent workflow traces and action scoring |
| External serving harness | Validate phase scheduler | Validate recommendations on real local GPU traces |
| Advisor report | Side product layer | Primary MVP path |
| Evidence bundles/dossiers | Claim packaging | Design-partner proof packets |
| Matrix runner | Research robustness | Benchmark engine for workload suitability |
| Thermal findings doc | Research ledger | Background technical evidence, not product pitch |

## What Is Missing

The repo now has read-only `agent_trace` and `cache_events` advisor sources.
JSONL/JSON spans, nested OpenTelemetry/OpenInference-style attributes,
session/workflow IDs, tool spans, token counts, prefix/cache keys, task p95,
J/task, thermal-debt/task, cache artifact metadata, residency changes,
evictions, restores, transfers, and restore/transfer latency can flow into
suitability rows.

Locality does not import raw KV tensors. It imports cache/session events and
artifact metadata so the advisor can detect lost locality, eviction pressure,
restore cost, and tool-wait parking opportunities without live actuation.

To become an agentic GPU control plane, the repo still lacks production-grade:

- adapters for real Langfuse/Phoenix/OpenInference exports beyond the initial
  normalized span shape,
- native request/cache exports from vLLM, SGLang, Langfuse, Phoenix, and cache
  managers beyond the current normalized request/cache-event shapes,
- LMCache or engine KV event and metrics ingestion,
- broader live vLLM/SGLang Prometheus scrape support beyond static artifact
  parsing,
- multi-GPU/fleet inventory,
- explicit placement and cache-mode alternatives,
- confidence scoring from repeated real workloads,
- human-approved config diffs,
- autopilot routing or actuation.

That is good. The missing work is product work, not another research rabbit hole.

## Product Scope

### Version 0: Research Reframe

Goal: make the repo tell the new story.

Deliverables:

- this pivot document,
- updated README positioning,
- agentic workload simulator plan,
- advisor roadmap,
- frozen list of non-priority thermal-only experiments.

Success:

- a reader understands that thermal is the hidden edge, not the whole product.

### Version 1: Read-Only Advisor MVP

Goal: produce useful recommendations without controlling production.

Inputs:

- vLLM or SGLang request metrics,
- DCGM/NVML GPU telemetry,
- optional cache/session artifact events and LMCache/KV metrics,
- OpenTelemetry/OpenInference/Langfuse/Phoenix agent traces,
- model metadata,
- GPU inventory and pool labels,
- workload family labels.

Outputs:

- suitability matrix,
- recommended engine/GPU/model placement,
- cache/routing recommendations,
- batch/concurrency recommendations,
- power/thermal recommendations,
- current vs recommended comparison,
- evidence bundle,
- claim-safe brief.

No live routing. No power-limit actuation. No custom inference engine.

### Version 2: Assisted Control

Goal: still human-approved, but closer to production action.

Actions:

- recommend session pinning,
- recommend GPU pool migration,
- recommend power cap changes,
- recommend max batch tokens or concurrency changes,
- recommend prefill/decode split,
- recommend enabling LMCache or engine prefix caching,
- recommend hot-GPU avoidance for decode-heavy workflows.

The operator applies these manually or through a generated config patch.

### Version 3: Autopilot

Goal: controlled actuation with safety rails.

Actions:

- route new sessions to GPU pools,
- preserve KV locality,
- adapt concurrency and batch limits,
- apply bounded power caps,
- shift decode-heavy work away from thermal risk,
- keep rollback-ready policy history.

Autopilot should not be attempted until Version 1 and Version 2 produce repeated
advisor wins on real traces.

## MVP Architecture

```text
Agent app traces
  -> OpenTelemetry/OpenInference/Langfuse/Phoenix adapter
  -> agent workflow table

vLLM/SGLang metrics
  -> serving metrics adapter
  -> request, queue, latency, prefix/cache metrics

LMCache/Mooncake metrics
  -> KV adapter
  -> cache reuse, evictions, offload, transfer metrics

DCGM/NVML/AMD SMI
  -> GPU telemetry adapter
  -> temp, power, clocks, memory, energy, throttle signals

All normalized data
  -> advisor scoring engine
  -> suitability matrix
  -> recommendations
  -> evidence bundle / dossier
```

The first implementation should keep control logic out of the serving hot path.
The advisor can run offline on exported traces and metrics. Once it proves
value, the policy can move closer to vLLM/SGLang plugins or router integrations.

## Core Data Model

### Agent Workflow Record

Minimum fields:

```text
workflow_id
session_id
step_id
parent_step_id
span_kind              # llm, tool, retrieval, embedding, custom
agent_name
tool_name
model_id
engine
start_time
end_time
duration_ms
prompt_tokens
output_tokens
total_tokens
prefix_hash
context_hash
cache_key
slo_deadline_ms
success
error_type
```

Derived fields:

```text
tool_wait_ms
llm_wait_ms
critical_path_ms
next_step_observed
next_step_probability
prefix_reuse_probability
workflow_family
```

### Serving Metrics Record

Minimum fields:

```text
timestamp
engine
model_id
instance_id
gpu_pool
requests_running
requests_waiting
ttft_ms
tpot_ms
itl_ms
e2e_latency_ms
prefill_ms
decode_ms
input_tokens
output_tokens
prefix_cache_hits
prefix_cache_misses
kv_cache_usage_percent
batch_size
max_batched_tokens
```

### GPU Telemetry Record

Minimum fields:

```text
timestamp
node_id
gpu_uuid
gpu_name
gpu_pool
temperature_c
power_w
energy_j
utilization_gpu_percent
utilization_memory_percent
memory_used_mb
sm_clock_mhz
mem_clock_mhz
throttle_reason
power_limit_w
```

Derived fields:

```text
thermal_debt_c_s
recent_thermal_debt_c_s
temperature_slope_c_per_s
effective_headroom_c
throttle_risk_score
joules_per_output_token
joules_per_agent_step
```

### Suitability Matrix Row

This is the primary product object:

```text
workload_family
model_id
engine
gpu_type
gpu_pool
power_cap_w
concurrency_limit
batch_config
cache_config
prefill_decode_mode
expected_task_p95_ms
expected_ttft_ms
expected_tpot_ms
expected_cost_per_task
expected_joules_per_task
expected_cache_hit_rate
expected_throttle_risk
expected_thermal_debt
advisor_score
recommendation
rationale
confidence
```

## Recommendation Classes

The first product should answer a small set of questions extremely well.

### 1. Cache And Routing

Examples:

- Pin this workflow family to GPU pool B because prefix reuse is high.
- Enable LMCache or KV offload because repeated contexts are evicted between
  agent steps.
- Prefer SGLang for this trace because repeated prefixes dominate and
  prefix-cache behavior matters more than raw FLOPs.
- Keep session affinity for this agent family because cache misses add more
  TTFT than cross-GPU load balancing saves.

Metrics:

- prefix hit rate,
- external KV hit rate,
- TTFT,
- prefill time,
- cache eviction rate,
- task p95.

### 2. Batch And Concurrency

Examples:

- Increase decode batch capacity on cooler GPUs.
- Reduce prefill concurrency on this pool because prefill bursts cause tail
  latency spikes.
- Separate prefill and decode for this workload because TTFT and TPOT want
  different GPU pools.
- Keep decode-heavy streaming sessions away from GPUs with high throttle risk.

Metrics:

- running/waiting requests,
- TTFT,
- TPOT,
- p95/p99 task latency,
- useful output tokens/sec,
- queue depth,
- thermal debt.

### 3. Model/Engine/GPU Placement

Examples:

- Run this workflow on SGLang + L40S rather than vLLM + A100 if cost per task is
  the objective.
- Keep this long-context agent on a high-memory pool.
- Route specialist verifier calls to cheaper GPUs because they are short and
  cache-light.
- Do not use MIG for this cache-heavy workload if it causes KV fragmentation or
  capacity pressure.

Metrics:

- cost per completed task,
- memory pressure,
- cache hit rate,
- TTFT,
- output tokens/sec,
- energy per task.

### 4. Power And Thermal

Examples:

- Lower the power limit on decode-heavy steady-state GPUs because J/token
  improves without hurting p95.
- Avoid routing new decode-heavy sessions to this GPU pool while recent thermal
  debt is high.
- Use a cooler pool for the next workflow step because the agent is about to
  enter a long decode loop.
- Spend thermal headroom now because the next step is tool-bound and the GPU
  will naturally cool.

Metrics:

- thermal debt,
- recent thermal debt,
- headroom,
- power,
- clocks,
- throttle reason,
- J/output token,
- J/completed workflow.

## Scoring Model

The old scheduler score focused on useful work versus thermal risk. The new
advisor score should include agent progress and cache future value.

```text
score(action) =
    useful_agent_progress(action)
  + future_kv_reuse_value(action)
  + cache_locality_value(action)
  - slo_risk(action)
  - predicted_thermal_debt(action)
  - throttle_risk(action)
  - energy_cost(action)
  - migration_or_cache_transfer_cost(action)
```

Where:

- `useful_agent_progress` measures critical-path task progress, not raw tokens.
- `future_kv_reuse_value` estimates whether running/pinning now unlocks future
  cache reuse.
- `cache_locality_value` rewards keeping related agent steps near their KV.
- `slo_risk` measures task-level deadline pressure.
- `predicted_thermal_debt` comes from the current RC model.
- `throttle_risk` uses temperature, slope, clocks, power, and throttle reasons.
- `migration_or_cache_transfer_cost` penalizes moving work away from hot KV.

## Metrics That Matter

Do not make tokens/sec the only north star.

Primary product metrics:

- completed agent tasks/sec,
- p95/p99 task completion time,
- cost per completed task,
- joules per completed task,
- useful output tokens per dollar,
- useful output tokens per joule,
- prefix/KV hit rate,
- TTFT and TPOT,
- GPU utilization without SLO violation,
- throttle-risk residency,
- thermal debt per completed task.

Secondary metrics:

- raw request throughput,
- raw tokens/sec,
- average temperature,
- average power.

Temperature alone is not a product metric. It only matters if it changes cost,
latency, reliability, throttling, or density.

## Evidence Gates

The pivot should use strict evidence gates so the story does not become
hand-wavy.

### Advisor MVP Gate

Pass if, on at least three real or realistic agent traces, the advisor can
identify a configuration that improves one of:

- p95 task completion time by at least 10 percent,
- cost per completed task by at least 10 percent,
- joules per completed task by at least 10 percent,
- prefix/KV hit rate by at least 15 percent,
- throttle-risk residency by at least 25 percent,

without worsening task success rate or p95 by more than 3 percent.

### Thermal Edge Gate

Pass if thermal/power features improve advisor decisions versus a cache/latency
only advisor:

- same or better task p95,
- lower thermal debt,
- lower J/task,
- fewer throttle-risk intervals,
- same or better completed tasks/sec.

### Autopilot Gate

Do not build autopilot until advisor mode repeatedly shows:

- clear current-vs-recommended wins,
- stable explanations,
- no hidden SLO regressions,
- low false-positive recommendation rate,
- operator trust from design partners.

## What To Build Next In This Repo

### Step 1: Add This Pivot To The Docs

Create this doc and later update the README top section to say:

```text
Locality is becoming an agent-aware GPU fleet advisor. Its current thermal
scheduler research becomes the power/thermal prediction layer behind the advisor.
```

### Step 2: Define Agent Trace Input Format

Status: initial read-only support implemented.

The current source parser accepts JSONL, JSON span lists, and nested
OpenTelemetry/OpenInference-style attributes. Example fixtures live under:

```text
data/agent_trace_examples/*.jsonl
data/agent_trace_examples/*.json
```

Each event should include:

- workflow/session IDs,
- LLM spans,
- tool spans,
- model IDs,
- token counts,
- timestamps,
- optional prefix/cache keys,
- optional GPU/engine instance IDs.

### Step 3: Extend Advisor Source Parsing

Status: initial read-only support implemented for agent traces, normalized and
native-ish request-level serving traces, live-engine benchmark JSON,
Prometheus/OpenMetrics serving snapshots, DCGM/NVML telemetry artifacts,
serving summaries, comparison reports, matrix summaries, and serving/GPU
time-window overlap.

Still extend it to accept native exports from:

- Langfuse/Phoenix export JSON,
- vLLM/SGLang request dumps,
- additional real-world DCGM/NVML CSV or Prometheus snapshots.

### Step 4: Add Workload Family Detection

Group traces into families:

- coding agent,
- research agent,
- customer-support agent,
- retrieval-heavy agent,
- tool-heavy agent,
- long-context analysis agent,
- multi-model specialist workflow.

Initial grouping can be heuristic:

- repeated prefix rate,
- tool wait ratio,
- average prompt size,
- output size,
- number of LLM calls per workflow,
- model fan-out,
- cache reuse opportunity.

### Step 5: Build First Agent Suitability Matrix

Add advisor rows keyed by:

```text
workload_family x model x engine x gpu_pool x cache_mode x power_profile
```

Score:

- p95 task latency,
- cost/task,
- J/task,
- cache hit rate,
- throttle risk,
- thermal debt,
- confidence.

### Step 6: Produce Recommendation Markdown

Generate recommendations like:

```text
1. Pin coding-agent sessions to pool-a.
   Reason: 71 percent repeated prefix rate and lower observed TTFT on that pool.

2. Reduce prefill concurrency on pool-b from 8 to 4.
   Reason: prefill bursts align with high thermal slope and p95 spikes.

3. Move verifier calls to pool-c.
   Reason: short outputs, low cache reuse, lower cost/GPU-minute.
```

### Step 7: Only Then Add Live Integrations

After offline advisor evidence works:

- vLLM metrics scrape,
- SGLang metrics scrape,
- DCGM exporter scrape,
- OpenTelemetry collector input,
- LMCache metrics input.

### Step 8: Only Then Add Control

Start with generated config patches:

- router weights,
- session affinity labels,
- max batch tokens,
- max concurrency,
- power cap suggestions,
- cache mode suggestions.

Do not apply them automatically until evidence exists.

## What To Rename

Possible project names:

- Locality,
- AgentGPU,
- AgentFleet,
- InferenceFleet,
- LoopPlane,
- Agentic GPU Advisor,
- Agentic Inference Control Plane.

Recommended short-term repo name:

```text
Locality
```

Do not rename the repo yet. Rename the product concept in docs first.

Recommended one-liner:

```text
Locality is a read-only advisor for agentic LLM fleets. It ranks
model-engine-GPU-pool settings using request traces, KV locality, serving
metrics, and live GPU telemetry, then recommends better routing, batching,
power caps, and placements before users trust autopilot.
```

## What To Tell Users

Use this:

```text
Your agent does not use GPUs like a chatbot.

Agents create repeated prefixes, tool waits, branching sessions, cache reuse,
and prefill/decode bursts. Locality observes those workflows plus GPU telemetry
and tells you where each workload should run, how it should be batched, and
when power/thermal limits are silently hurting p95 and cost.
```

Avoid:

```text
We invented a new scheduler.
We optimize GPU temperatures.
We are Vercel for GPUs.
```

Those are either too narrow or too crowded.

## Product Roadmap

### Milestone A: Internal Pivot Complete

Deliverables:

- pivot doc,
- README update,
- current asset inventory,
- frozen experiment list,
- advisor-first roadmap.

### Milestone B: Offline Agent Trace Advisor

Deliverables:

- example agent trace schema,
- parser,
- workload family classifier,
- first agent suitability matrix,
- recommendation markdown.

### Milestone C: Live Metrics Adapter

Deliverables:

- vLLM metrics ingest,
- DCGM exporter ingest,
- optional SGLang ingest,
- optional LMCache ingest,
- local report joining traces to GPU telemetry.

### Milestone D: Design Partner Packet

Deliverables:

- one-command advisor bundle,
- current-vs-recommended matrix,
- claim-safe brief,
- reproduction commands,
- limitations section.

### Milestone E: Assisted Control

Deliverables:

- generated config suggestions,
- router/session affinity recommendations,
- power cap recommendations,
- concurrency/batch recommendations,
- manual approval workflow.

### Milestone F: Autopilot

Deliverables:

- bounded routing action,
- rollback log,
- safety rules,
- SLO guard,
- thermal guard,
- operator override.

## Risks

### Risk: Existing Serving Systems Absorb The Feature

vLLM, SGLang, Dynamo, or AIBrix may add more agent-aware routing and fleet
optimization.

Mitigation:

- stay engine-agnostic,
- make the advisor work across engines,
- focus on workload-specific diagnosis and evidence bundles,
- own the cross-layer synthesis rather than one scheduler hook.

### Risk: Thermal Is Not A Buying Reason

Most buyers may not care about temperature directly.

Mitigation:

- sell p95, cost/task, GPU utilization, cache misses, and stability,
- use thermal as the hidden explanatory signal.

### Risk: Advisor Recommendations Are Obvious

If the first recommendations are just "use prefix caching" or "increase batch
size," the product is too shallow.

Mitigation:

- explain recommendations with cross-layer evidence,
- compare model-engine-GPU placements,
- quantify tradeoffs,
- focus on agent workflow-level cost and latency.

### Risk: No Access To Real Fleets

The repo can simulate and run local GPU traces, but product proof needs real
multi-GPU or design-partner data.

Mitigation:

- build importers for existing trace/metrics exports,
- make advisor mode read-only and low-risk,
- support offline artifact bundles,
- use local GPU only as smoke validation.

### Risk: Autopilot Is Too Risky

Production teams may not trust automatic routing/power changes.

Mitigation:

- start read-only,
- provide config diffs,
- make rollback obvious,
- show repeated advisor accuracy before control.

## What To Scrap If Necessary

If the product path needs focus, scrap or archive:

- thermal-credit policy variants that do not feed advisor features,
- synthetic matmul/memory tuning not tied to agent traces,
- one-off reports without reproducible configs,
- broad breakthrough language,
- standalone thermal paper positioning,
- any autopilot code before advisor evidence.

Do not scrap:

- telemetry collection,
- report generation,
- external serving harness,
- LLM serving simulator,
- advisor/dossier tooling,
- thermal debt/headroom modeling,
- tests.

## Immediate Backlog Status

Done:

- Add `docs/archive/agentic_gpu_control_plane_pivot.md`.
- Update the README opening to describe Locality as an agent-aware GPU fleet
  advisor, with thermal scheduling as the internal research layer.
- Add `data/agent_trace_examples/` with synthetic agent traces, joined serving
  context, normalized request traces, and an OpenInference-shaped fixture.
- Add an `agent_trace` source type to `locality advisor report`.
- Add normalized `serving_request_trace` support for TTFT/TPOT/cache context.
- Add workload-family summary metrics:
   - LLM calls per workflow,
   - tool wait ratio,
   - repeated prefix ratio,
   - prefill/decode ratio,
   - cache reuse opportunity,
   - task p95.
- Extend `suitability_matrix.csv` with agent and serving-context fields:
   - workflow_family,
   - session_affinity_value,
   - cache_reuse_score,
   - task_p95_ms,
   - joules_per_task,
   - thermal_debt_per_task,
   - serving_context_time_overlap_sec,
   - serving_cache_hit_ratio.
- Generate the first advisor report from a synthetic agent trace plus mock GPU
  telemetry.
- Parse vLLM/SGLang-style benchmark artifacts and Prometheus/OpenMetrics
  snapshots.
- Create a claim-safe design-partner import guide and validation wrapper.
- Add first-class DCGM/NVML CSV and DCGM/OpenMetrics telemetry artifact import
  as advisor source evidence, including timed overlap with agent trace windows.

Still next:

- Validate the native-ish vLLM/SGLang request dump aliases against real operator
  exports beyond the normalized `serving_requests.jsonl` shape.
- Add native Langfuse/Phoenix export adapters beyond the current normalized
  OpenTelemetry/OpenInference-style span shape.
- Harden DCGM/NVML telemetry aliases against multiple real exporter versions.

## Current Verdict

This is the right pivot.

The project should become an agent-aware GPU fleet advisor. The thermal
scheduler work should stay, but it should be repositioned as one of the
technical signals that makes the advisor smarter than a normal observability
dashboard.

The near-term mission is not to prove "thermal scheduling is groundbreaking."
The near-term mission is:

```text
Given real or realistic agent traces, identify better model-engine-GPU-pool
settings than the current deployment, with defensible evidence for lower p95,
lower cost/task, better cache locality, lower energy/task, or lower throttle
risk.
```

If that works, the project has a credible product wedge.

## References

- vLLM metrics: https://docs.vllm.ai/en/stable/design/metrics/
- vLLM disaggregated prefilling: https://docs.vllm.ai/en/latest/features/disagg_prefill/
- vLLM plugin system: https://docs.vllm.ai/en/v0.21.0/design/plugin_system/
- SGLang documentation: https://docs.sglang.ai/
- SGLang project site: https://sgl-project.github.io/
- LMCache repository: https://github.com/lmcache/lmcache
- LMCache KV offload example: https://docs.lmcache.ai/getting_started/quickstart/offload_kv_cache.html
- vLLM LMCache examples: https://docs.vllm.ai/en/latest/examples/disaggregated/lmcache/
- NVIDIA DCGM Exporter: https://docs.nvidia.com/datacenter/dcgm/latest/gpu-telemetry/dcgm-exporter.html
- NVIDIA dcgm-exporter repository: https://github.com/NVIDIA/dcgm-exporter
- NVIDIA Dynamo agents: https://docs.nvidia.com/dynamo/user-guides/agents
- NVIDIA Dynamo agent tracing: https://docs.nvidia.com/dynamo/dev/user-guides/agents/agent-tracing
- OpenTelemetry semantic conventions: https://opentelemetry.io/docs/concepts/semantic-conventions/
- OpenInference specification: https://arize-ai.github.io/openinference/spec/
- Phoenix documentation: https://arize.com/docs/phoenix
- Langfuse tracing docs: https://langfuse.com/docs/observability/get-started
