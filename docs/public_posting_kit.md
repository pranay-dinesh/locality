# Locality Public Posting Kit

Status: early public narrative, evidence-safe
Audience: GPU infra, LLM serving, agent platform, systems research

Companion docs: `docs/project_brief.md`,
`docs/design_partner_quickstart.md`, `docs/agent_locality_leases.md`,
`docs/design_partner_import_guide.md`

## Short Positioning

Locality is a context profiler for self-hosted coding agents using
OpenAI-compatible inference endpoints.

The current wedge is specific: find repeated, stale, duplicate, and
cache-hostile context before it burns GPU.

The technical edge is a falsifiable evidence loop:

- sanitized coding-agent traces in,
- a context-waste profile,
- recommendations to cache, compact, clear, keep sticky, prewarm, or
  investigate,
- optional replay/autotune/live validation when the evidence earns it.

## Honest Claim Boundary

Safe to say:

- Locality is an early context profiler for self-hosted coding agents.
- It can report repeated context traffic, stale context, duplicate requests,
  cacheable prefixes, cache-hostile prompt layout, probable missed reuse, and
  tool-gap prewarm opportunities from sanitized traces.
- It can replay sanitized agent traces to compare `round-robin`,
  `session-affinity`, `prefix-aware-load-fallback`, and
  `agent-locality-lease` when routing validation is justified.
- It can autotune phase-locality lease parameters such as `lease_ms` and
  `min_prefix_tokens`.
- It has a checked-in skewed Modal/vLLM proof artifact showing the tradeoff:
  leases are less sticky than static affinity and less forgetful than
  round-robin.
- Thermal scheduling research remains part of the system, but as a supporting
  risk/cost signal, not the product center.

Do not say yet:

- It is a production autopilot.
- It beats vLLM, SGLang, Dynamo, or any serving engine.
- It is a new inference engine.
- It automatically routes traffic or changes power caps.
- It has proven cost or latency wins on real production fleets.

## Demo Command

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_joined_context_demo.ps1
```

Primary artifact:

```text
reports/advisor_joined_context_example/advisor_summary.md
reports/advisor_joined_context_example/suitability_matrix.csv
```

Good rows to inspect:

- `workflow_family`
- `llm_calls_per_workflow`
- `tool_wait_ratio`
- `repeated_prefix_ratio`
- `cache_reuse_score`
- `session_affinity_value`
- `task_p95_ms`
- `joules_per_task`
- `thermal_debt_per_task`
- `serving_useful_tokens_per_sec`
- `serving_p95_ttft_ms`
- `serving_p95_tpot_ms`
- `serving_cache_hit_ratio`
- `serving_context_time_overlap_sec`
- `serving_context_time_overlap_ratio`
- `telemetry_window_max_temp_c`
- `telemetry_window_avg_power_w`
- `telemetry_window_energy_delta_j`

## Public Demo Packet

Use this when you want screenshot-ready proof tables and a draft post:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/create_public_demo_packet.ps1
```

It writes:

- `reports/public_demo_packet/public_demo_packet.md`
- `reports/public_demo_packet/linkedin_post_draft.md`
- `reports/public_demo_packet/public_readiness_check.md`
- `reports/public_demo_packet/assets/01_import_readiness.png`
- `reports/public_demo_packet/assets/02_trace_import_diagnostics.png`
- `reports/public_demo_packet/assets/03_workflow_signals.png`
- `reports/public_demo_packet/tables/import_readiness.csv`
- `reports/public_demo_packet/tables/agent_trace_import_diagnostics.csv`
- `reports/public_demo_packet/tables/workflow_signals.csv`

The three PNG cards are intended to attach as a LinkedIn carousel:

1. `Import Readiness`
2. `Agent Trace Import Diagnostics`
3. `Workflow Signals`

Post only when `public_readiness_check.md` reports `pass`. For the short manual
preflight, use `docs/first_public_post_checklist.md`.

## First LinkedIn Post

I have been turning a GPU scheduling research repo into a narrower systems
lab for agentic inference routing.

The thesis is simple: agent sessions have phases.

Static session affinity is too sticky: it preserves locality, but can pin a
long-running agent to one worker.

Round-robin is too forgetful: it balances requests, but repeatedly throws away
worker-local prefix value.

Locality tests the middle: bounded locality leases.

The loop is:

- sanitized coding-agent traces in
- context-waste profile
- recommendations to cache, compact, clear, keep sticky, or prewarm
- optional replay/sweep/autotune only when the evidence justifies validation

The current checked-in proof keeps a skewed Modal/vLLM workload as supporting
evidence:

- round-robin: balanced workers, but 16 session worker switches
- static affinity: 0 switches, but a 15/6 worker split and worse p95 latency
- locality leases: 1 switch, 9/12 worker split, and lower p95 than static
  affinity

It is not a production autopilot, not a new inference engine, and not a claim
that it beats vLLM or SGLang. It is a local-first way to see whether a coding
agent is wasting context before routing or serving changes are considered.

I am looking for engineers running agentic workloads who can sanity-check the
trace shape and the proof loop.

## Follow-Up Post Ideas

1. Coding agents need context freshness checks, not just request-level metrics.
2. Repeated repo and tool context can be profiled without storing prompt text.
3. Tool waits are hidden prewarm slack in agent workloads.
4. KV-cache locality matters, but first show where repeated context exists.
5. Read-only context reports are the right first step before optimization claims.

## Design-Partner Ask

Use this when you want feedback without pretending the project is production
software:

```text
If you run agentic workloads on vLLM, SGLang, or a similar serving stack, I am
looking for sanitized traces to test Locality's context-waste profiler.

I do not need prompts, completions, customer text, or secrets. The useful shape
is workflow/session IDs, span kind, model/engine/worker labels, timestamps,
token counts, prefix/cache hashes, freshness flags, duplicate flags, TTFT/TPOT,
cache hit/miss counts, and optional GPU telemetry.

The output is an evidence packet, not an autopilot: a context-waste report,
plain recommendations, and optional replay/autotune results only when the trace
earns deeper validation.

The local check is:

locality scan --trace <sanitized_trace_dir_or_file> --out reports/partner_context_waste
```

## One-Liner Replies

If someone asks "is this a scheduler?":

```text
No. The MVP is read-only: sanitized trace profiling, context-waste reports, and
human-inspectable recommendations. Control comes later only if the evidence
earns trust.
```

If someone asks "why not just use vLLM/SGLang metrics?":

```text
Those metrics are necessary, but agent workflows add session, tool-wait, and
prefix/cache-locality structure. Locality tries to combine those with serving
and GPU telemetry instead of looking at each layer separately.
```

If someone asks "why thermal?":

```text
Temperature is not the product metric. It matters when it predicts throttling,
energy/task, SLO risk, or whether a pool should accept more decode-heavy work.
```
