# Locality Public Posting Kit

Status: early public narrative, evidence-safe
Audience: GPU infra, LLM serving, agent platform, systems research

Companion docs: `docs/project_brief.md`, `docs/demo_walkthrough.md`,
`docs/design_partner_import_guide.md`

## Short Positioning

Locality is a read-only advisor for agentic LLM fleets.

It ingests agent workflow traces, serving metrics, cache/locality signals, and
GPU telemetry, then produces a suitability matrix for model-engine-GPU-pool
settings. The current wedge is offline recommendations, not autopilot.

The technical edge is cross-layer evidence:

- agent workflow shape: repeated prefixes, tool waits, sessions, branching
- serving shape: prefill/decode balance, task p95, engine labels
- locality shape: prefix/cache keys, cache hit/miss evidence
- GPU shape: energy, thermal debt, headroom, throttle risk

## Honest Claim Boundary

Safe to say:

- Locality is an early read-only advisor prototype.
- It now parses JSONL/JSON agent traces, including nested
  OpenTelemetry/OpenInference-style attributes, into workload-family suitability
  rows.
- It derives task-level and workflow-level metrics such as repeated-prefix
  ratio, tool-wait ratio, cache-reuse score, task p95, J/task, and
  thermal-debt/task.
- Thermal scheduling research remains part of the system, but as a signal for
  risk/cost, not the whole product.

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

I have been turning a GPU thermal-scheduling research repo into something more
product-shaped: a read-only advisor for agentic LLM fleets.

The thesis is simple: agents do not use GPUs like single-turn chatbots.

They create repeated prefixes, tool waits, long-lived sessions, branching
workflows, prefill/decode bursts, and opportunities for KV-cache reuse. So the
unit of optimization should not just be "one inference request." It should be
the whole agent workflow.

Locality now ingests exported agent traces, matching serving artifacts, and
overlapping GPU telemetry windows, then turns them into workload-family metrics:

- LLM calls per workflow
- tool wait ratio
- repeated prefix ratio
- cache reuse score
- task p95
- joules per task
- thermal debt per task
- serving TTFT/TPOT context when engine metrics are present
- GPU temperature, power, energy, and throttle context when telemetry is present

It is not an autopilot and not a new inference engine. The first version is an
offline advisor: observe traces, rank model-engine-GPU-pool settings, and make
recommendations a human can inspect.

The fun part is that the original thermal work did not get thrown away. It
became the hidden systems edge: power/thermal risk as one signal inside a
broader agent-aware fleet advisor.

Next step: broaden the current normalized request/cache trace support into
native vLLM/SGLang request dumps and Langfuse/Phoenix exports so the
recommendations can explain cache locality, p95, energy, and throttle risk from
one evidence packet.

## Follow-Up Post Ideas

1. Agents need workflow-level GPU metrics, not just request-level metrics.
2. KV-cache locality is a placement problem, not only an engine feature.
3. Tool waits are hidden scheduling slack in agent workloads.
4. Thermal optimization is not a product by itself, but throttle-risk prediction
   can make fleet recommendations smarter.
5. Read-only advisors are the right first step before GPU autopilot.

## Design-Partner Ask

Use this when you want feedback without pretending the project is production
software:

```text
If you run agentic workloads on vLLM, SGLang, or a similar serving stack, I am
looking for sanitized traces to test Locality's read-only advisor path.

I do not need prompts, completions, customer text, or secrets. The useful shape
is workflow/session IDs, span kind, model/engine/GPU-pool labels, timestamps,
token counts, prefix/cache keys or hashes, TTFT/TPOT, cache hit/miss counts, and
optional GPU telemetry.

The output is an evidence packet, not an autopilot: workflow-family rows,
cache/locality signals, task p95, serving context, GPU telemetry overlap, and
manual recommendations to inspect. It also reports import-readiness checks for
agent traces, serving context, time-window overlap, and cache evidence.

The local check is:

locality advisor import-check --source <sanitized_source_dir>
```

## One-Liner Replies

If someone asks "is this a scheduler?":

```text
Not yet. The MVP is read-only: trace/metric ingestion, suitability matrices, and
human-inspectable recommendations. Control comes later only if the advisor earns
trust.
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
