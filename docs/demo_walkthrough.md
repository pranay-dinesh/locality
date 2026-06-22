# Locality Joined-Context Demo Walkthrough

Status: local example, evidence-safe
Audience: people evaluating the agent-aware advisor pivot

## What This Demo Shows

This demo exercises the read-only advisor path for agentic LLM fleets:

```text
agent workflow trace
+ cache/session events
+ request-level serving events
+ live-engine style serving metrics
+ overlapping GPU telemetry window
-> workload-family suitability matrix and recommendations
```

It shows that Locality can join workflow shape, serving context, and GPU
telemetry into one report. It does not prove production savings, automatic
routing, or a new inference engine.

## Run It

From the repo root:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_joined_context_demo.ps1
```

The script:

1. creates `runs/agent_trace_joined_context_telemetry.sqlite`,
2. reads the example source directory at
   `data/agent_trace_examples/joined_context`,
3. writes a fresh advisor report to
   `reports/advisor_joined_context_example`.

## Inputs

The example source directory contains:

- `agent_trace.jsonl`: span-style agent workflow events with workflow,
  session, step, model, engine, token, cache, energy, and thermal-debt fields.
- `cache_events.jsonl`: cache/session metadata events with session binds,
  artifact stores, matches, evictions, transfers, restores, residency changes,
  bytes, and restore/transfer latency. It does not contain raw KV tensors.
- `serving_requests.jsonl`: request-level serving events with TTFT, TPOT,
  output tokens, cache-hit/miss fields, engine/model labels, GPU pool, and
  timestamps.
- `vllm_benchmark.json`: read-only serving context for the coding-agent
  example, including the observed serving window.
- `sglang_benchmark.json`: read-only serving context for the research-agent
  example, including the observed serving window.

The telemetry script creates a small SQLite run whose timestamps overlap the
agent spans. This lets the advisor attach per-workflow telemetry windows without
requiring a local GPU.

## Outputs

The primary outputs are:

- `reports/advisor_joined_context_example/advisor_summary.md`
- `reports/advisor_joined_context_example/suitability_matrix.csv`
- `reports/advisor_joined_context_example/advisor_scores.png`
- `reports/advisor_joined_context_example/advisor_thermal_tradeoff.png`

The CSV is the most useful integration artifact. The markdown summary is the
fastest way to inspect the current demo.

For external traces, use `docs/design_partner_import_guide.md` and
`scripts/validate_design_partner_import.ps1` instead of hand-assembling
commands.

To create screenshot-ready public artifacts from the same joined-context demo,
run:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/create_public_demo_packet.ps1
```

That writes `reports/public_demo_packet/public_demo_packet.md`,
`reports/public_demo_packet/linkedin_post_draft.md`, CSV tables for import
readiness, trace-import diagnostics, and workflow signals, plus PNG cards under
`reports/public_demo_packet/assets`.

## How To Read The Report

Start with `Agent Workflow Signals`.

The `coding-agent` row demonstrates the core pivot:

- repeated-prefix evidence is high,
- cache-reuse score is non-zero,
- tool waits occupy a meaningful share of task time,
- the row has matching serving context,
- the serving context overlaps the agent workflow window,
- request-level serving events contribute TTFT/TPOT and cache-hit evidence,
- the row has overlapping GPU telemetry samples.

Then inspect `Cache / Session Diagnostics`. The joined cache fixture shows the
same coding-agent session bound to multiple workers/GPU pools, a repeated
artifact match, eviction to slower residency, transfer cost, and a high restore
latency on resume.

That combination supports read-only recommendations such as preserving session
affinity, investigating cache eviction pressure, checking restore cost before
expanding offload, and evaluating tool-wait parking policies.

The `research-agent` row has tool-wait and telemetry context, but less
prefix/cache-locality evidence. The advisor should therefore be more cautious
about session-affinity and cache-retention recommendations for that family.

## Important Boundaries

Treat this as a product-shape demo, not a benchmark claim.

Safe conclusions:

- Locality can parse agent traces into workflow-family rows.
- Locality can parse normalized request-level serving events into TTFT/TPOT,
  throughput, and cache-hit context.
- Locality can parse cache/session metadata events without importing raw KV
  tensors.
- Locality can join agent rows with serving metrics by labels and observed time
  windows.
- Locality can attach overlapping GPU telemetry windows.
- Locality can produce human-readable recommendations from observed evidence.

Unsafe conclusions:

- the advisor improves production latency or cost,
- the advisor should change routing automatically,
- either example engine is better in general,
- thermal optimization is the whole product.

## Next Engineering Step

The highest-leverage next step is broadening the current normalized
request/cache trace support into native vLLM, SGLang, Langfuse, Phoenix, and
cache-manager exports:

```text
agent span timestamps
+ engine request/cache metrics
+ GPU instance and pool labels
-> workflow-family rows with task p95, TTFT/TPOT, cache reuse, J/task,
   thermal debt/task, and throttle risk from the same time window
```

That is the bridge from a local example to design-partner evidence packets.
