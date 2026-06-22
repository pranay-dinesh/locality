# Locality Project Brief

## What It Is

Locality is an early read-only advisor for agentic LLM fleets.

It ingests agent workflow traces, serving metrics, cache/locality signals, and
GPU telemetry, then produces a suitability matrix for model-engine-GPU-pool
settings. The MVP is not an autopilot. It is an evidence packet operators can
inspect before changing routing, batching, cache, placement, or power settings.

## Why Agents Need A Different GPU View

Agents do not behave like single-turn chatbots. A single user task may create:

- repeated system/tool/workspace prefixes,
- long-lived sessions,
- tool and retrieval waits between GPU-heavy spans,
- multiple model calls with overlapping context,
- prefill-heavy bursts followed by decode-heavy work,
- KV-cache reuse opportunities,
- task-level p95 that is not visible from request-level metrics alone.

That means GPU fleet decisions should be made around the workflow, not only
around isolated inference requests.

## What Works Today

The current repo can:

- parse JSONL/JSON agent traces, including nested OpenTelemetry/OpenInference
  attributes, into workflow-family rows,
- derive LLM calls/workflow, tool-wait ratio, repeated-prefix ratio,
  cache-reuse score, session-affinity value, task p95, J/task, and
  thermal-debt/task,
- parse vLLM/SGLang-style benchmark JSON and Prometheus/OpenMetrics snapshots,
- parse request-level serving trace JSONL for TTFT/TPOT, output-token
  throughput, cache-hit ratio, and observed serving windows,
- join agent trace rows with matching serving artifacts by engine/model labels,
- require time-window overlap for serving artifacts that provide observed
  start/end timestamps,
- attach live serving context such as output tokens/sec, serving p95, TTFT, and
  TPOT,
- attach overlapping GPU telemetry windows from SQLite telemetry runs,
- include thermal debt, energy, max temperature, throttle signals, and facility
  proxy metrics when the source artifacts provide them,
- generate advisor summaries, suitability CSVs, plots, evidence bundles, claim
  reports, dossiers, and verification reports.

## Demo

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_joined_context_demo.ps1
```

Primary outputs:

- `reports/advisor_joined_context_example/advisor_summary.md`
- `reports/advisor_joined_context_example/suitability_matrix.csv`
- `reports/advisor_joined_context_example/advisor_scores.png`
- `reports/advisor_joined_context_example/advisor_thermal_tradeoff.png`

See `docs/demo_walkthrough.md` for how to read the generated report and where
the evidence boundary is. See `docs/design_partner_import_guide.md` for a
sanitized bring-your-own-trace import path.

The bring-your-own-trace check is:

```powershell
locality advisor import-check --source <sanitized_source_dir>
```

The joined demo shows two workflow families:

- `coding-agent` on `vllm / example-7b / pool-a`
- `research-agent` on `sglang / example-7b / pool-b`

Each agent row includes workflow signals and matching serving context.
With the demo benchmark timestamps and telemetry DB, each agent row also
includes request-level serving cache evidence, serving-window overlap,
overlapping GPU sample counts, max temperature, average power, energy delta, and
throttle counts.

## Current Recommendation Classes

Locality can currently emit read-only recommendations such as:

- preserve session affinity when repeated-prefix/cache evidence is high,
- audit prefix/KV cache retention before changing routing,
- use tool-wait gaps as rebatching or cooling windows,
- classify workflow families as prefill-heavy or decode-heavy,
- review joined trace plus serving evidence before producing config changes,
- prefer lower-risk or lower-energy observed configurations when comparable
  evidence exists.

These are recommendations for investigation and manual review, not automated
actions.

## What The Thermal Work Became

The original thermal-credit scheduler research is still part of the project, but
it is no longer the product headline.

It now supplies a systems edge for the advisor:

- thermal debt,
- recent debt,
- headroom,
- temperature slope,
- energy/task,
- throttle-risk and max-temperature evidence.

Temperature by itself is not the product metric. It matters when it predicts
SLO risk, throttling, energy/task, reliability, or whether a GPU pool should
accept more agent work.

## Honest Claim Boundary

Safe to claim:

- Locality is an early read-only advisor prototype.
- It can ingest agent traces and serving artifacts into a joined suitability
  matrix.
- It can produce workflow-aware recommendations from observed evidence.
- It preserves the thermal/power research as a risk and cost signal.

Not safe to claim yet:

- production autopilot,
- proven cost or latency wins on real production fleets,
- superiority over vLLM, SGLang, Dynamo, or any serving engine,
- automatic routing or power-cap actuation,
- a new inference engine.

## Next Engineering Step

Broaden the current normalized request/cache trace support into native
vLLM/SGLang request dumps and Langfuse/Phoenix exports:

```text
agent spans
+ vLLM/SGLang request and cache metrics
+ DCGM/NVML telemetry
-> workflow-family suitability rows with task p95, cache locality, J/task,
   thermal debt/task, throttle risk, and confidence.
```

After that, the project can produce design-partner-style evidence packets from
real exported traces without touching production routing.
