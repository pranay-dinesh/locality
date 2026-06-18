# GPUalpha

GPUalpha is becoming a read-only advisor for agentic LLM fleets. It ranks
model-engine-GPU-pool settings using request traces, KV/cache locality, serving
metrics, and live GPU telemetry, then recommends better routing, batching, power
caps, and placements before any operator trusts autopilot.

The core thesis is that agents do not use GPUs like single-turn chatbots. They
create repeated prefixes, tool waits, long-lived sessions, branching workflows,
KV-cache reuse, prefill/decode bursts, and multi-model calls. GPU infrastructure
should optimize around the whole agent workflow, not just individual inference
requests.

The original Thermal Credit Scheduler work is still valuable, but it is now the
hidden systems edge: thermal/power prediction, thermal debt, headroom, and
throttle-risk modeling inside the broader fleet advisor. GPUalpha is not a new
inference engine, a GPU cloud, or a proven autopilot.

The current repo includes:

- GPU telemetry collection into SQLite from mock and NVIDIA providers
- Thermal analysis reports with temperature, power, throttling, latency, and debt plots
- Reactive threshold and thermal-credit control policies
- External CUDA model-kernel experiments for phase fingerprints
- A minimal LLM-style serving simulator with arrivals, prefill/decode phases,
  chunked prefill, decode batching, FIFO/no-control, reactive, Sarathi-like,
  and thermal-credit scheduler variants
- Matrix reports for useful SLO-goodput, p95/p99 latency, thermal debt,
  throttle risk, energy per request/token, facility energy, and water proxy
- Agent trace advisor parsing for JSONL/JSON span exports, including nested
  OpenTelemetry/OpenInference-style attributes, with workflow-family, tool-wait,
  repeated-prefix, cache-reuse, task-p95, J/task, and thermal-debt/task metrics
- Request-level serving trace parsing for TTFT/TPOT, output-token throughput,
  cache-hit ratio, and observed serving windows
- Read-only advisor reports, evidence bundles, claim reports, dossiers, and
  verification tooling
- Tests that pass without requiring a GPU

Full vLLM/SGLang live integration, cluster routing, Kubernetes actuation,
production cooling control, and autopilot are not implemented yet. The near-term
goal is offline advisor mode: import traces and metrics, produce a suitability
matrix, explain tradeoffs, and keep claims bounded.

The CLI is exposed as both `gpualpha` and the legacy `tcs` command. Existing
docs use `tcs` where older scripts still do, but new product-facing usage can
prefer `gpualpha`.

## Current Evidence Snapshot

Latest RTX 5060 external-serving evidence is bounded, not breakthrough-grade.
The combined serving dossier remains `bounded-evidence-ready`, with no serving
policy currently promoted as fully supported.

- The tiny stable44 traces found small thermal-debt reductions, but repeated
  request-throughput evidence stayed mixed.
- A generated 12-request fixed-arrival trace (`load12_fixed_5060_v1`) exposed a
  better stress test. In that single run, `chunked_reactive54_fifo` kept request
  throughput close to FIFO (`-1.18%`) while reducing thermal debt by `4.56 C*s`;
  p95 request latency worsened `+1.36%` and J/request worsened `+0.54%`. The
  refreshed advisor marks this leg eligible under the tested production-safe SLO
  and flags its two throttle samples as non-thermal power-cap signals, not
  thermal throttle. This is a replication target, not a claim.
- A focused FIFO-vs-reactive replication on the same load12 trace
  (`load12_fixed_reactive_rep1_5060`) repeated the thermal-tradeoff shape:
  request throughput `-0.72%`, p95 request latency `+0.86%`, J/request `+1.37%`,
  thermal debt `99.42 -> 41.91 C*s`, and max temp `62 -> 60 C`. Across the
  refreshed robustness aggregate, `chunked_reactive54_fifo` now has 9 reports
  with mean request-throughput delta `-1.76%`, so it is still a thermal-risk
  tradeoff candidate, not a throughput breakthrough.
- Decode-window MPC variants on the same 12-request trace reduced thermal debt
  mostly by sleeping `19-26s`, losing `31-36%` request throughput and worsening
  energy/request. Treat those as delay-overhead regressions until admission delay
  is bounded or made genuinely work-conserving without raising debt.

## Install

```bash
pip install -e ".[dev]"
```

## Quick Agent Advisor Demo

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_joined_context_demo.ps1
```

This generates a joined agent-trace, serving-metric, and GPU-telemetry advisor
report under `reports/advisor_joined_context_example`. Start with
`advisor_summary.md` for the narrative report and `suitability_matrix.csv` for
the integration artifact.

See `docs/demo_walkthrough.md` for how to read the demo and what claims it does
and does not support.

To generate screenshot-ready tables and a conservative LinkedIn draft from the
joined-context evidence bundle:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/create_public_demo_packet.ps1
```

Outputs land in `reports/public_demo_packet`, including
`linkedin_post_draft.md`, PNG cards under `reports/public_demo_packet/assets`,
and `public_readiness_check.md`.

Before posting, use `docs/first_public_post_checklist.md`.

## Bring Your Own Agent Trace

For a sanitized design-partner import path, see
`docs/design_partner_import_guide.md`.

The import check runs the advisor and writes a shareable evidence bundle:

```powershell
tcs advisor import-check --source data/agent_trace_examples/joined_context --telemetry-db runs/agent_trace_joined_context_telemetry.sqlite
```

After the first exploratory import, add `--strict-readiness` to fail when the
packet is missing agent rows, import diagnostics, serving context, join
evidence, timestamp overlap, or cache evidence:

```powershell
tcs advisor import-check --source data/agent_trace_examples/joined_context --telemetry-db runs/agent_trace_joined_context_telemetry.sqlite --strict-readiness
```

On Windows, the wrapper uses the same command:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/validate_design_partner_import.ps1 -Source data/agent_trace_examples/joined_context -TelemetryDb runs/agent_trace_joined_context_telemetry.sqlite
```

Use this path for external traces before discussing any autopilot or config
changes. It keeps the MVP in read-only advisor mode.

## Phase 1 Smoke Test

```bash
tcs doctor
tcs collect --provider mock --duration-sec 10 --db runs/mock.sqlite
tcs analyze --db runs/mock.sqlite --run-id latest --out reports/mock
pytest
```

For local NVIDIA telemetry:

```bash
tcs collect --provider auto --duration-sec 60 --interval-sec 1 --db runs/gpu_smoke.sqlite
tcs analyze --db runs/gpu_smoke.sqlite --run-id latest --out reports/gpu_smoke
```

For a full no-heat experiment smoke test:

```bash
tcs experiment synthetic --config configs/experiment.idle.yaml
tcs replay-control --db runs/idle_smoke.sqlite --run-id latest --policy reactive-threshold --out reports/replay_idle
```

For heat-producing synthetic GPU workloads, install the optional torch extra and
use `configs/experiment.synthetic.yaml`.

## Policy Matrix

The current research loop is:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_policy_matrix_repeats.ps1 -Repeats 3
```

This runs baseline, reactive threshold, and thermal-credit fast policies
sequentially with GPU cool-down checks, then writes an aggregate comparison.

## LLM-Style Serving Matrix

For the simulator evidence path:

```powershell
tcs experiment llm-serving-matrix --config configs/experiment.llm_serving_hot_matrix.yaml
```

This compares reactive threshold, Sarathi-like chunked prefill, plain
thermal-credit, and phase-aware thermal-credit-window policies. The generated
summary in `reports/llm_serving_hot_matrix/matrix_summary.md` reports support
rates with confidence intervals, useful goodput, latency, thermal debt,
facility energy, and water proxy metrics.

For a short real-CUDA phase smoke test:

```powershell
tcs experiment controlled-external-plan --plan configs/external_model_plan.llm_prefill_decode_smoke.yaml --policy thermal-credit --policy-config configs/controller.thermal_credit_60_llm_phase_smoke.yaml --db runs/external_llm_phase_thermal_credit.sqlite --run-name external_llm_phase_thermal_credit --provider auto --interval-sec 0.25 --timeout-sec 20 --repeat-count 1 --out reports/external_llm_phase_thermal_credit --debt-threshold-c 60
```

The smoke test verifies the external prefill/decode bridge and fingerprints
real kernels, but a cool run with no delayed decisions should not be treated as
thermal-control proof.

## Agent-Aware GPU Fleet Advisor

GPUalpha now includes a read-only product layer for turning agent traces,
serving metrics, simulator output, and telemetry evidence into a ranked
suitability matrix. It does not route traffic or change power limits; it writes
recommendations that an operator can inspect before changing production.

Generate an advisor report from an agent trace plus matching serving metrics and
request-level serving events:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_joined_context_demo.ps1
```

Agent trace rows can include `workflow_id`, `session_id`, `step_id`, `span_kind`,
`model`, `tool_name`, timestamps, token counts, `prefix_hash`/`cache_key`,
engine labels, GPU pool labels, optional cache hit/miss counts, optional
`energy_j`, and optional `thermal_debt_c_s`. These fields may be flat or nested
under OpenTelemetry/OpenInference-style `attributes`. The advisor derives workload-family
metrics such as LLM calls per workflow, tool wait ratio, repeated prefix ratio,
prefill/decode ratio, cache reuse opportunity, task p95, J/task, and
thermal-debt/task.

When a trace row shares an engine/model label with live-engine benchmark,
request-level serving trace, or Prometheus artifacts in the same source set, the
advisor attaches that serving context and writes `serving_*` fields into the
suitability matrix. If both sides include observed time windows, the advisor
requires overlap and writes `serving_context_time_overlap_sec` plus
`serving_context_time_overlap_ratio`. Request traces can also populate
`serving_cache_hit_ratio`.

When a telemetry DB is supplied, the advisor also computes per-agent-row GPU
telemetry windows from overlapping samples and writes `telemetry_window_*`
fields for temperature, power, energy, and throttle evidence.

Advisor reports and evidence bundles include an `Agent Trace Import Diagnostics`
table showing recognized fields, inferred fields, missing recommended fields,
and nested alias paths such as `attributes.openinference.span.kind`.

See `docs/demo_walkthrough.md` for a guided local demo, and
`docs/agent_trace_advisor_source.md` for the current parser contract,
limitations, and next implementation steps.

For a concise project brief and public-facing language, see
`docs/project_brief.md` and `docs/public_posting_kit.md`.

Generate an advisor report from an existing LLM serving matrix:

```powershell
tcs advisor report --source reports/llm_serving_hot_matrix/matrix_summary.json --out reports/advisor_hot_matrix
```

For production-oriented recommendations, pass an SLO and rank eligible configs
ahead of risky ones:

```powershell
tcs advisor report --source reports/llm_serving_hot_matrix --slo-ms 20000 --risk-mode production-safe --out reports/advisor_hot_matrix_safe
```

The report also emits a `current_vs_recommended` section when it can infer a
current baseline label such as `fifo`, `no-control`, or `baseline`. If your
current production label is different, pass it explicitly:

```powershell
tcs advisor report --source reports/llm_serving_hot_matrix --current-policy reactive-threshold --slo-ms 20000 --risk-mode production-safe --out reports/advisor_current_compare
```

You can pass multiple sources, including `matrix_summary.json`,
`serving_summary.json`, `summary.json`, or a report directory:

```powershell
tcs advisor report --source reports/llm_serving_hot_matrix --source reports/mock/summary.json --out reports/advisor_multi
```

Read-only live-engine artifacts are supported without installing the engine.
The advisor can normalize common vLLM/SGLang benchmark JSON fields such as
request throughput, output-token throughput, p95/p99 latency, completion
counts, and optional energy/thermal fields. It can also parse
Prometheus/OpenMetrics snapshots with latency histograms:

```powershell
tcs advisor report --source data/advisor_examples --current-policy vllm --slo-ms 1500 --risk-mode production-safe --out reports/advisor_live_engine_example
```

For a shareable package with source inventory, validation checks, limitations,
and links to all advisor artifacts, use the bundle command:

```powershell
tcs advisor bundle --source data/advisor_examples --current-policy vllm --slo-ms 1500 --risk-mode production-safe --title "GPUalpha Live Engine Evidence Bundle" --out reports/evidence_live_engine_example
```

Existing matrix reports can be bundled without rerunning the simulator. The
bundle preserves matrix context such as scenario count, policy-run count,
scenario mode, policies, and support verdict so claim reports can make bounded
replication statements:

```powershell
tcs advisor bundle --source reports/llm_serving_hot_matrix --current-policy reactive-threshold --slo-ms 20000 --risk-mode production-safe --title "GPUalpha Hot Matrix Existing Evidence Bundle" --out reports/hot_matrix_existing_evidence_bundle
```

Existing controlled external-serving comparison reports can also be bundled.
These use real local prefill/decode run summaries, request-level p95/p99
latency, thermal debt, throttle samples, and estimated joules/request when
`comparison.json` is present:

```powershell
tcs advisor bundle --source reports/external_serving_stable44_v2_comparison --current-policy fifo_noop --slo-ms 22000 --risk-mode production-safe --title "GPUalpha External Serving Stable44 V2 Evidence Bundle" --out reports/external_serving_stable44_v2_evidence_bundle
```

On a local NVIDIA GPU, the stable four-leg external-serving runner can produce
a fresh comparison with FIFO, reactive, decode-window thermal credit, and
recent-window MPC variants:

```powershell
tcs experiment stable44-chunked-matrix --tag fresh_ext_5060_v1 --start-temp-target-c 49 --start-temp-tolerance-c 2 --start-temp-stable-samples 1 --start-temp-max-cycles 80 --outer-timeout-sec 180 --per-phase-timeout-sec 15 --max-temp-abort-c 72 --debt-threshold-c 54 --interval-sec 0.2 --decode-window-prefill-wait-sec 1.0 --shuffle --seed 17
tcs advisor bundle --source reports/fresh_ext_5060_v1_comparison --current-policy chunked_fifo_noop --slo-ms 30000 --risk-mode production-safe --title "GPUalpha Fresh RTX 5060 External Serving Evidence Bundle" --out reports/fresh_ext_5060_v1_evidence_bundle
```

To move beyond the tiny three-request smoke trace, generate a larger deterministic
external-serving request plan from the same local phase templates. Fixed arrivals
are useful for controlled queue pressure; Poisson arrivals are useful for a
more service-like randomized trace:

```powershell
tcs experiment generate-external-serving-plan --template configs/external_serving_plan.llm_prefill_decode_hot_probe_nowarm_chunked_mlp.yaml --out configs/external_serving_plan.generated_12req_fixed.yaml --request-count 12 --arrival-mode fixed --interarrival-sec 0.35 --request-id-prefix load
tcs experiment stable44-chunked-matrix --plan configs/external_serving_plan.generated_12req_fixed.yaml --tag load12_fixed_5060_v1 --start-temp-target-c 49 --start-temp-tolerance-c 2 --start-temp-stable-samples 1 --start-temp-max-cycles 80 --outer-timeout-sec 300 --per-phase-timeout-sec 15 --max-temp-abort-c 72 --debt-threshold-c 54 --interval-sec 0.2 --decode-window-prefill-wait-sec 1.0 --shuffle --seed 31 --include-latency-guard --include-safe-work-conserving-guard
tcs advisor report --source reports/load12_fixed_5060_v1_comparison --current-policy chunked_fifo_noop --slo-ms 100000 --risk-mode production-safe --out reports/load12_fixed_5060_v1_advisor
```

For replication, run only FIFO and the current reactive lead to save wall time
and avoid spending cycles on known delay-overhead regressions. The repeat
wrapper writes each child comparison, a `comparison_robustness.json` aggregate,
and `stable44_repeats_manifest.json` with seeds and exact child commands:

```powershell
tcs experiment stable44-chunked-repeats --plan configs/external_serving_plan.generated_12req_fixed.yaml --tag load12_fixed_reactive_repeats_5060 --repeat-count 3 --seed-start 51 --start-temp-target-c 49 --start-temp-tolerance-c 2 --start-temp-stable-samples 1 --start-temp-max-cycles 80 --outer-timeout-sec 300 --per-phase-timeout-sec 15 --max-temp-abort-c 72 --debt-threshold-c 54 --interval-sec 0.2 --decode-window-prefill-wait-sec 1.0 --shuffle --only-leg chunked_fifo_noop --only-leg chunked_reactive54_fifo --out reports/load12_fixed_reactive_repeats_5060_robustness
```

The single focused replication already captured in this repository can still be
regenerated directly:

```powershell
tcs experiment stable44-chunked-matrix --plan configs/external_serving_plan.generated_12req_fixed.yaml --tag load12_fixed_reactive_rep1_5060 --start-temp-target-c 49 --start-temp-tolerance-c 2 --start-temp-stable-samples 1 --start-temp-max-cycles 80 --outer-timeout-sec 300 --per-phase-timeout-sec 15 --max-temp-abort-c 72 --debt-threshold-c 54 --interval-sec 0.2 --decode-window-prefill-wait-sec 1.0 --shuffle --seed 41 --only-leg chunked_fifo_noop --only-leg chunked_reactive54_fifo
tcs advisor report --source reports/load12_fixed_reactive_rep1_5060_comparison --current-policy chunked_fifo_noop --slo-ms 100000 --risk-mode production-safe --out reports/load12_fixed_reactive_rep1_5060_advisor
```

The latency-guard, balanced-guard, soft-guard, blunt work-conserving guard, and
soft-delay-only work-conserving guard MPC legs are available for controlled runs
when the baseline repeated result improves thermal debt but worsens tail latency.
The work-conserving guards keep the scheduler read-only but bypass admission
sleeps when every ready prefill/decode phase would otherwise be delayed. The
soft-delay-only variant still respects hard thermal-envelope blocks, so it is
the safer follow-up when the blunt fallback trades latency for too much thermal
debt:

```powershell
tcs experiment stable44-chunked-matrix --tag guard_compare_5060_v1 --start-temp-target-c 49 --start-temp-tolerance-c 2 --start-temp-stable-samples 1 --start-temp-max-cycles 80 --outer-timeout-sec 180 --per-phase-timeout-sec 15 --max-temp-abort-c 72 --debt-threshold-c 54 --interval-sec 0.2 --decode-window-prefill-wait-sec 1.0 --shuffle --seed 29 --include-latency-guard --include-balanced-guard --include-soft-guard --include-work-conserving-guard --include-safe-work-conserving-guard
```

To aggregate repeated external-serving comparisons, summarize their robustness.
The robustness report includes request-level throughput, p95/p99 request
latency, joules/request, thermal debt, max-temperature deltas, report-level
sign consistency, and simple 95% confidence intervals when those fields are
present:

```powershell
tcs summarize-comparisons --comparison reports/soft_guard_5060_v1_comparison --comparison reports/balanced_guard_5060_v1_comparison --comparison reports/latency_guard_5060_v1_comparison --comparison reports/fresh_ext_5060_v1_comparison --comparison reports/external_serving_stable44_v2_comparison --comparison reports/external_serving_stable44_v2_chunked_recent_comparison --comparison reports/external_serving_stable44_v1_comparison --comparison reports/stable44_chunked_exact44_seed7_partial_comparison --comparison reports/stable44_chunked_seed8_partial_comparison --out reports/external_serving_request_robustness_5060
```

The current RTX 5060 stress aggregate also includes the load12 comparison:

```powershell
tcs summarize-comparisons --comparison reports/load12_fixed_5060_v1_comparison --comparison reports/load12_fixed_reactive_rep1_5060_comparison --comparison reports/safe_work_conserving_5060_v1_comparison --comparison reports/work_conserving_5060_v1_comparison --comparison reports/soft_guard_5060_v1_comparison --comparison reports/balanced_guard_5060_v1_comparison --comparison reports/latency_guard_5060_v1_comparison --comparison reports/fresh_ext_5060_v1_comparison --comparison reports/external_serving_stable44_v2_comparison --comparison reports/external_serving_stable44_v2_chunked_recent_comparison --comparison reports/external_serving_stable44_v1_comparison --comparison reports/stable44_chunked_exact44_seed7_partial_comparison --comparison reports/stable44_chunked_seed8_partial_comparison --out reports/external_serving_request_robustness_5060_with_load12
```

The claim layer treats external-serving throughput as supported only when a
repeated row clears throughput, thermal-debt, max-temperature, and
report-level sign-consistency gates. A positive average with only minority
positive reports is kept as a partial/best-available tradeoff, not a supported
throughput claim.

For the product path, `serving-study` runs that robustness step, builds a
serving evidence bundle from the comparisons, synthesizes claims, writes a
dossier, and verifies the dossier in one command:

```powershell
tcs advisor serving-study --comparison reports/soft_guard_5060_v1_comparison --comparison reports/balanced_guard_5060_v1_comparison --comparison reports/latency_guard_5060_v1_comparison --comparison reports/fresh_ext_5060_v1_comparison --comparison reports/external_serving_stable44_v2_comparison --comparison reports/external_serving_stable44_v2_chunked_recent_comparison --comparison reports/external_serving_stable44_v1_comparison --comparison reports/stable44_chunked_exact44_seed7_partial_comparison --comparison reports/stable44_chunked_seed8_partial_comparison --bundle reports/hot_matrix_existing_evidence_bundle --bundle reports/local_rtx_evidence_bundle --bundle reports/evidence_live_engine_example --current-policy chunked_fifo_noop --slo-ms 30000 --risk-mode production-safe --title "GPUalpha RTX 5060 Serving Study With Soft Guard" --out reports/serving_study_5060_soft_guard
```

The refreshed load12-inclusive study is:

```powershell
tcs advisor serving-study --comparison reports/load12_fixed_5060_v1_comparison --comparison reports/load12_fixed_reactive_rep1_5060_comparison --comparison reports/safe_work_conserving_5060_v1_comparison --comparison reports/work_conserving_5060_v1_comparison --comparison reports/soft_guard_5060_v1_comparison --comparison reports/balanced_guard_5060_v1_comparison --comparison reports/latency_guard_5060_v1_comparison --comparison reports/fresh_ext_5060_v1_comparison --comparison reports/external_serving_stable44_v2_comparison --comparison reports/external_serving_stable44_v2_chunked_recent_comparison --comparison reports/external_serving_stable44_v1_comparison --comparison reports/stable44_chunked_exact44_seed7_partial_comparison --comparison reports/stable44_chunked_seed8_partial_comparison --bundle reports/hot_matrix_existing_evidence_bundle --bundle reports/local_rtx_evidence_bundle --bundle reports/evidence_live_engine_example --current-policy chunked_fifo_noop --slo-ms 120000 --risk-mode production-safe --title "GPUalpha RTX 5060 Serving Study With Load12 Fixed Arrivals" --out reports/serving_study_5060_load12_fixed_v1
```

To create a concise operator/public-facing readout from that verified study:

```powershell
tcs advisor brief --study reports/serving_study_5060_soft_guard --title "GPUalpha RTX 5060 Serving Brief With Soft Guard" --out reports/serving_study_5060_soft_guard_brief
```

For one-command local validation, collect telemetry, analyze it, and bundle the
local context with any simulator or live-engine sources:

```powershell
tcs advisor local-bundle --provider auto --duration-sec 30 --interval-sec 1 --source reports/llm_serving_hot_matrix --current-policy fifo --slo-ms 20000 --risk-mode production-safe --title "GPUalpha Local RTX Evidence Bundle" --out reports/local_rtx_evidence_bundle
```

For a hardware-free smoke test, swap `--provider auto` for `--provider mock` and
use a short duration:

```powershell
tcs advisor local-bundle --provider mock --duration-sec 0 --source data/advisor_examples --out reports/local_mock_evidence_bundle
```

To run a small LLM-serving matrix from scratch and package the result in one
step:

```powershell
tcs advisor matrix-bundle --config configs/experiment.llm_serving_advisor_smoke_matrix.yaml --current-policy fifo --slo-ms 4000 --risk-mode production-safe --title "GPUalpha Matrix Smoke Evidence Bundle" --out reports/matrix_smoke_evidence_bundle
```

To turn one or more evidence bundles into an external-facing claim report with
supported claims, cautions, and not-yet-proven claims:

```powershell
tcs advisor claim-report --bundle reports/matrix_smoke_evidence_bundle --bundle reports/local_rtx_evidence_bundle --bundle reports/evidence_live_engine_example --title "GPUalpha Claim Report" --out reports/claim_report_smoke
```

For the stronger current evidence path, include the replicated hot-matrix
bundle. This can support a bounded phase-aware thermal-scheduling claim while
still keeping broad breakthrough language behind a guardrail:

```powershell
tcs advisor claim-report --bundle reports/hot_matrix_existing_evidence_bundle --bundle reports/local_rtx_evidence_bundle --bundle reports/evidence_live_engine_example --title "GPUalpha Claim Report With Hot Matrix Evidence" --out reports/claim_report_hot_matrix
```

To include both replicated simulator evidence and real local external-serving
evidence:

```powershell
tcs advisor claim-report --bundle reports/hot_matrix_existing_evidence_bundle --bundle reports/external_serving_stable44_v2_evidence_bundle --bundle reports/local_rtx_evidence_bundle --bundle reports/evidence_live_engine_example --title "GPUalpha Claim Report With Hot Matrix And External Serving Evidence" --out reports/claim_report_hot_matrix_external
```

To include a fresh local RTX 5060 external-serving run in the shareable claim
packet, plus the replicated external-serving robustness report:

```powershell
tcs advisor claim-report --bundle reports/hot_matrix_existing_evidence_bundle --bundle reports/fresh_ext_5060_v1_evidence_bundle --bundle reports/external_serving_stable44_v2_evidence_bundle --bundle reports/local_rtx_evidence_bundle --bundle reports/evidence_live_engine_example --robustness-report reports/external_serving_request_robustness_5060 --title "GPUalpha Claim Report With Fresh RTX 5060 External Serving Evidence" --out reports/claim_report_fresh_ext_5060
```

To package the claim report, evidence bundle summaries, matrix replication
stats, local telemetry context, reproduction commands, and artifact manifest
into one shareable study packet:

```powershell
tcs advisor dossier --claim-report reports/claim_report_hot_matrix --title "GPUalpha Hot Matrix Evidence Dossier" --out reports/dossier_hot_matrix
```

For the richer packet with external-serving evidence:

```powershell
tcs advisor dossier --claim-report reports/claim_report_hot_matrix_external --title "GPUalpha Hot Matrix And External Serving Evidence Dossier" --out reports/dossier_hot_matrix_external
```

For the fresh RTX 5060 packet:

```powershell
tcs advisor dossier --claim-report reports/claim_report_fresh_ext_5060 --title "GPUalpha Fresh RTX 5060 Evidence Dossier" --out reports/dossier_fresh_ext_5060
```

Then verify the dossier manifest, artifact hashes, matrix evidence thresholds,
local telemetry DB presence, and claim/verdict consistency:

```powershell
tcs advisor verify-dossier --dossier reports/dossier_hot_matrix --out reports/dossier_hot_matrix_verification
```

```powershell
tcs advisor verify-dossier --dossier reports/dossier_hot_matrix_external --out reports/dossier_hot_matrix_external_verification
```

```powershell
tcs advisor verify-dossier --dossier reports/dossier_fresh_ext_5060 --out reports/dossier_fresh_ext_5060_verification
```

The highest-level workflow runs a matrix, collects optional local telemetry, and
then writes a claim report in one shot:

```powershell
tcs advisor evidence-suite --config configs/experiment.llm_serving_advisor_smoke_matrix.yaml --extra-source data/advisor_examples --provider mock --duration-sec 0 --current-policy fifo --slo-ms 4000 --risk-mode production-safe --title "GPUalpha Evidence Suite Smoke" --out reports/evidence_suite_smoke
```

Optional RTX 5060/local NVIDIA validation path:

```powershell
tcs collect --provider auto --duration-sec 60 --interval-sec 1 --db runs/local_5060.sqlite --run-name local_5060_smoke
tcs analyze --db runs/local_5060.sqlite --run-id latest --out reports/local_5060_smoke
tcs advisor report --source reports/llm_serving_hot_matrix --telemetry-db runs/local_5060.sqlite --telemetry-run-id latest --out reports/advisor_local_5060
```

Advisor outputs:

- `advisor_summary.json`
- `advisor_summary.md`
- `suitability_matrix.csv`
- `advisor_scores.png`
- `advisor_thermal_tradeoff.png`

Risk modes:

- `balanced`: rank by weighted score while still showing risk flags,
- `thermal-safe`: rank thermally eligible configs first,
- `slo-safe`: rank SLO-eligible configs first,
- `production-safe`: require both thermal and SLO eligibility before risky
  configs can lead the matrix.

The product message is SLO-good tokens per dollar, joule, and liter. Thermal
debt, throttle risk, and facility proxies are the hidden advantage behind the
recommendations, not the whole product pitch.

## Project Principle

The first useful product artifact is a claim-safe suitability matrix for an
agent workload family: task p95, cache/session locality, energy per task,
thermal debt per task, and concrete read-only recommendations. Telemetry remains
the foundation, and mock mode keeps the pipeline testable without NVIDIA
hardware.
