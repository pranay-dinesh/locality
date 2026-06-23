# Locality

[![CI](https://github.com/pranay-dinesh/locality/actions/workflows/ci.yml/badge.svg)](https://github.com/pranay-dinesh/locality/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Locality is a local-first, OpenAI-compatible agent gateway and offline policy
replay lab for agentic LLM GPU fleets.

It ingests agent traces, serving metrics, cache/session events, and GPU
telemetry, then produces a suitability matrix that explains which
model-engine-GPU-pool choices look safer or more efficient for a workflow.
It can also replay sanitized gateway traces offline to compare routing/cache
policies before anyone changes production traffic.

The project started as thermal scheduling research. That work is still useful,
but it now sits underneath the bigger product thesis: agent workloads use GPUs
differently than ordinary single-turn LLM serving. Agents create repeated
prefixes, tool waits, long-lived sessions, cache reuse, prefill/decode bursts,
and multi-step workflows. Locality tries to reason about that full workflow
before anyone trusts automatic routing or control.

Locality is not an inference engine, GPU cloud, Kubernetes controller, or
production autopilot. Today it is an offline advisor.

## Start Here

If you are new to the repo:

1. Read [Design-Partner Quickstart](docs/design_partner_quickstart.md) for the
   shortest external trial path.
2. Read [Architecture](docs/architecture.md) for the gateway, packet, advisor,
   and benchmark-lab shape.
3. Run the offline [Policy Replay Lab](docs/policy_replay_lab.md) proof:

   ```powershell
   locality policy-replay-lab --trace data/agent_trace_examples/policy_replay_lab --out reports/policy_replay_lab_demo
   ```

   Expected headline: `agent-locality-lease` preserves the same estimated
   worker-local prefix value as static session affinity, `2.00x` round-robin,
   while avoiding static affinity's worker imbalance.

4. Generate the checked-in skewed validation proof:

   ```powershell
   locality agent-locality-proof --evidence data/agent_trace_examples/agent_locality_skewed_proof/agent_locality_lease_comparison_summary.json --out reports/agent_locality_skewed_proof
   ```

5. Run the joined-context advisor demo:

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/run_joined_context_demo.ps1
   ```

6. Inspect `reports/advisor_joined_context_example/advisor_summary.md` and
   `reports/advisor_joined_context_example/suitability_matrix.csv`.
7. Validate the public packet:

   ```powershell
   .venv\Scripts\python.exe scripts\check_public_readiness.py
   ```

For contribution workflow and claim boundaries, see
[CONTRIBUTING.md](CONTRIBUTING.md). For sensitive trace handling, see
[SECURITY.md](SECURITY.md).

## What Works Today

- Agent trace parsing from JSONL/JSON, including nested
  OpenTelemetry/OpenInference-style attributes.
- Request-level serving trace parsing for TTFT, TPOT, latency, throughput, and
  cache hit/miss context, including native-ish vLLM/SGLang request dumps.
- Cache/session event parsing for session binds, artifact matches, evictions,
  restores, transfers, restore latency, and residency movement.
- GPU telemetry collection into SQLite from mock and NVIDIA providers.
- Advisor reports with a ranked suitability matrix, import diagnostics,
  warnings, and claim-bounded recommendations.
- Offline Policy Replay Lab reports that compare `round-robin`,
  `session-affinity`, and `agent-locality-lease` on sanitized gateway traces.
- Thermal scheduling research paths, including simulator experiments, external
  CUDA workload tests, and policy comparison tooling.
- Tests that pass without requiring an NVIDIA GPU.

## What Is Not Built Yet

- Native production adapters for every vLLM, SGLang, Langfuse, Phoenix, DCGM, or
  Prometheus export shape.
- Live traffic routing.
- Cluster-wide GPU placement.
- Kubernetes actuation.
- Automatic power-limit or cooling control.
- Production autopilot.

The next real bar is external validation on real or realistic agent traces, not
more synthetic scheduler tuning.

## Open Source Status

Locality is licensed under the [MIT License](LICENSE). The project is
alpha-stage: useful for local experiments, trace import validation, and
reproducible benchmark packets, but not a production control plane.

## Install

Requires Python 3.11 or newer.

```bash
pip install -e ".[dev]"
```

The CLI is exposed as `locality`.

Optional torch workloads require:

```bash
pip install -e ".[dev,torch]"
```

## Quick Demo

Run the joined-context agent advisor demo:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_joined_context_demo.ps1
```

This creates a small mock telemetry DB, reads example agent/serving/cache
fixtures from `data/agent_trace_examples/joined_context`, and writes:

- `reports/advisor_joined_context_example/advisor_summary.md`
- `reports/advisor_joined_context_example/suitability_matrix.csv`
- `reports/advisor_joined_context_example/advisor_scores.png`
- `reports/advisor_joined_context_example/advisor_thermal_tradeoff.png`

Start with the Markdown summary for the narrative report and the CSV for the
machine-readable integration artifact.

For a guided explanation, see `docs/demo_walkthrough.md`.

## Bring Your Own Trace

For design-partner or external data, start with:

- `docs/design_partner_import_guide.md`
- `docs/agent_trace_advisor_source.md`
- `docs/real_packet_probe.md`

Minimum useful packet:

```text
source-directory/
  agent_trace.jsonl
  serving_requests.jsonl or vllm_request_dump.json / sglang_request_dump.jsonl
  cache_events.jsonl
  dcgm_telemetry.csv or dcgm_metrics.prom   # optional GPU telemetry artifact
```

Locality does not need prompts, completions, customer text, raw KV tensors, or
secrets. It works best with redacted identifiers, timestamps, model/engine/GPU
labels, token counts, cache keys or hashes, latency fields, and telemetry
windows.

Validate an import packet with:

```powershell
locality advisor import-check --source data/agent_trace_examples/joined_context
```

`--telemetry-db` is still supported for Locality SQLite telemetry runs. Design
partners can also include small DCGM/NVML CSV or DCGM/OpenMetrics files in the
source directory.

On Windows, the wrapper is:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/validate_design_partner_import.ps1 -Source data/agent_trace_examples/joined_context -TelemetryDb runs/agent_trace_joined_context_telemetry.sqlite
```

Use `--strict-readiness` once a packet is meant to be evaluated seriously.

To create a first real local packet from an OpenAI-compatible server, start
vLLM and run the packet probe:

```powershell
vllm serve Qwen/Qwen2.5-1.5B-Instruct --host 0.0.0.0 --port 8000 --generation-config vllm --enable-prefix-caching
.venv\Scripts\python.exe scripts\run_agent_packet_probe.py
```

The probe writes `agent_trace.jsonl` plus a vLLM or SGLang request dump under
`runs/agent_packet_probe_<timestamp>/` and prints the matching
`advisor import-check --strict-readiness` command.

For a Windows-native smoke test without WSL, Ollama can be used as a generic
OpenAI-compatible server:

```powershell
ollama pull qwen2.5-coder:1.5b
.venv\Scripts\python.exe scripts\run_agent_packet_probe.py --engine ollama --capture-nvidia-smi
```

For a longer local RTX 5060 pressure run:

```powershell
.venv\Scripts\python.exe scripts\run_agent_packet_probe.py --engine ollama --scenario coding-agent --calls 24 --max-tokens 256 --tool-wait-sec 2 --wait-every 4 --repeat-prefix-heavy --capture-nvidia-smi
```

To put a thin agent-aware gateway in front of a local OpenAI-compatible server:

```powershell
locality agent-gateway --upstream-base-url http://127.0.0.1:8000/v1 --port 8088
```

Point an agent SDK at `http://127.0.0.1:8088/v1`. The gateway forwards
`/v1/chat/completions`, canonicalizes stable system/developer context ahead of
dynamic turns, maps `developer` messages to `system` by default for broad local
engine compatibility, deduplicates deterministic repeated calls when
`temperature` is `0`, and writes sanitized `agent_trace.jsonl` plus
`request_dump.jsonl` packet files under `runs/locality_gateway_<timestamp>/`.
For local routing experiments, pass multiple upstreams with `--upstream
worker-a=http://127.0.0.1:8000/v1 --upstream worker-b=http://127.0.0.1:8001/v1`
and set `--affinity-policy round-robin`, `--affinity-policy session-affinity`,
or `--affinity-policy agent-locality-lease`. The lease policy keeps a session on
one upstream while a safe, local score says cache/workflow locality is useful,
then releases it after the lease expires instead of sticking forever. Callers can
set `metadata.locality.affinity_lease_ms`, `tool_wait_expected_ms`, and
`routing_time_ms` for deterministic local probes; traces record only numeric
lease facts and fixed reason labels, not raw prompts, completions, or tool
outputs. See [Agent Locality Leases](docs/agent_locality_leases.md) for details.

Agents can opt into safe context compaction by adding request metadata:

```json
{
  "metadata": {
    "locality": {
      "compact_history": true,
      "compacted_context": "safe summary of prior history; no raw tool output",
      "session_id": "sess-local",
      "step_id": "edit-03"
    }
  }
}
```

To run a reproducible gateway smoke against a local Ollama-compatible endpoint
and validate the resulting packet:

```powershell
.venv\Scripts\python.exe scripts\run_agent_gateway_smoke.py
```

The smoke runs two interleaved sessions through the gateway, records
observe-only session-affinity labels, exercises deterministic response-cache
hits, and validates the resulting packet with `advisor import-check`.

For vLLM, pass the upstream and model explicitly:

```powershell
.venv\Scripts\python.exe scripts\run_agent_gateway_smoke.py --upstream-base-url http://127.0.0.1:8000/v1 --engine vllm --model Qwen/Qwen2.5-1.5B-Instruct
```

To compare two-upstream routing labels locally, run:

```powershell
.venv\Scripts\python.exe scripts\run_agent_gateway_routing_probe.py
```

By default this uses the local Ollama OpenAI-compatible endpoint twice, with
two distinct worker labels. To point at two real local servers:

```powershell
.venv\Scripts\python.exe scripts\run_agent_gateway_routing_probe.py --upstream-a-base-url http://127.0.0.1:8000/v1 --upstream-b-base-url http://127.0.0.1:8001/v1 --engine vllm --model Qwen/Qwen2.5-1.5B-Instruct
```

The probe writes separate packets for `round-robin` and `session-affinity`,
then records per-session worker switches in `routing_probe_summary.json`.

To compare bounded Agent Locality Leases against both baselines:

```powershell
.venv\Scripts\python.exe scripts\run_agent_gateway_lease_probe.py
```

The lease probe writes separate packets for `round-robin`, `session-affinity`,
and `agent-locality-lease`, then records per-session switches, lease reuse
counts, and fixed lease reason labels in `lease_probe_summary.json`. When both
upstream URLs point at the same local server, this is routing and packet evidence
only; it is not a physical multi-GPU performance result.

To replay an already-sanitized gateway trace offline without starting any model
server:

```powershell
locality policy-replay-lab --trace data/agent_trace_examples/policy_replay_lab --out reports/policy_replay_lab_demo
```

The bundled fixture produces a deterministic winner: `agent-locality-lease`
preserves `7,200` estimated worker-local prefix tokens, `2.00x` the
round-robin value, while matching static session affinity's locality value and
avoiding its sticky worker-count imbalance (`0` vs `6`). See
[Policy Replay Lab](docs/policy_replay_lab.md) for the report shape and input
contract.

To turn the replay into a small offline policy search, sweep lease windows:

```powershell
locality policy-sweep --trace data/agent_trace_examples/policy_replay_lab --out reports/policy_sweep_demo
```

The bundled sweep discovers a `250 ms` lease as the shortest candidate that
keeps the full `7,200` worker-local prefix-token value while avoiding static
session affinity's imbalance. Longer `500 ms` and `1000 ms` candidates preserve
the same cache value but become sticky (`worker-a=7, worker-b=1`), which is the
kind of threshold an operator wants to find offline before changing production.

To test whether the lab can say more than "always use leases", run the
multi-scenario discovery suite:

```powershell
locality policy-discovery-suite --trace-dir data/agent_trace_examples/policy_discovery_suite --out reports/policy_discovery_suite_demo
```

The bundled suite evaluates four sanitized workload shapes and produces mixed
recommendations: `agent-locality-lease@250ms` for a phase-shifted hot burst,
`round-robin` for no-locality and response-cache-heavy workloads, and
`session-affinity` when a single long-running session gets no balance benefit
from lease complexity.

The replay path also accepts JSON exports with top-level `spans` or `events`
arrays and nested OpenInference-style attributes, so a sanitized export such as
`data/agent_trace_examples/openinference_trace.json` can be replayed directly.

To search a richer phase-locality policy space, autotune policy parameters:

```powershell
locality policy-autotune --trace data/agent_trace_examples/policy_replay_lab --out reports/policy_autotune_demo
```

The bundled autotune run discovers
`phase-locality-lease@250ms/min_prefix=1600`: a selective lease policy that
preserves the full `7,200` estimated worker-local prefix-token value while
reducing static affinity's worker imbalance. See
[Policy Autotune](docs/policy_autotune.md).

To live-validate that exact offline recommendation against local or Modal vLLM
workers, run the agent-locality lease probe with the same knobs:

```powershell
.venv\Scripts\python.exe scripts\run_agent_locality_lease_vllm_probe.py --policy agent-locality-lease --base-urls http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1 --model Qwen/Qwen2.5-1.5B-Instruct --lease-ms 250 --min-prefix-tokens 1600
```

To make static session affinity show its production risk, run the Modal probe
with a skewed agent workload:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_agent_locality_lease_probe.py --workload-shape skewed-agent --sessions 5 --turns 9 --lease-ms 250 --min-prefix-tokens 1600
```

Then package the checked-in validation summary into a concise proof artifact:

```powershell
locality agent-locality-proof --evidence data\agent_trace_examples\agent_locality_skewed_proof\agent_locality_lease_comparison_summary.json --out reports\agent_locality_skewed_proof
```

The checked-in skewed proof is in
`reports/agent_locality_skewed_proof/agent_locality_skewed_proof.md`.

To join a replay prediction to recorded or live probe evidence, write a
validation ledger:

```powershell
locality policy-validation-ledger --prediction reports/policy_validation_prediction_demo/policy_sweep_report.json --validation data/agent_trace_examples/policy_validation_ledger/agent_locality_lease_comparison_summary.json --out reports/policy_validation_ledger_demo
```

The bundled ledger fixture confirms the replay prediction
`agent-locality-lease@250ms` against recorded aggregate vLLM-style evidence. See
[Policy Validation Ledger](docs/policy_validation_ledger.md).

To run a true cloud vLLM packet without installing WSL, use:

```powershell
.venv\Scripts\python.exe -m pip install ".[cloud]"
.venv\Scripts\python.exe -m modal setup
.venv\Scripts\modal.exe run scripts\modal_vllm_packet_probe.py
```

To test a cache-locality action, run the same long-prefix workload with prefix
caching off and on:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_packet_probe.py --prefix-caching off --static-context-repetitions 48 --max-tokens 128
.venv\Scripts\modal.exe run scripts\modal_vllm_packet_probe.py --prefix-caching on --static-context-repetitions 48 --max-tokens 128
```

On Modal L4 with Qwen2.5-1.5B-Instruct, this cut warm p95 TTFT from about
184.8 ms to 42.3 ms and improved useful output tokens/sec by about 14%.

With prefix caching on, prompt layout also matters. The same long repeated
context ran faster when static context came before per-step dynamic context:
warm p95 TTFT dropped from about 192.4 ms to 39.0 ms on the Modal L4 probe,
with the same median prompt token count.
Packets that expose this safe layout metadata now produce an
`agent_prompt_layout_canonicalization` advisor recommendation.

To test worker-local cache affinity under interleaved sessions, run the Modal
two-worker duel:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_session_affinity_probe.py --policy round-robin --sessions 8 --turns 3 --static-context-repetitions 48 --max-tokens 128 --gpu-memory-utilization 0.40
.venv\Scripts\modal.exe run scripts\modal_vllm_session_affinity_probe.py --policy affinity --sessions 8 --turns 3 --static-context-repetitions 48 --max-tokens 128 --gpu-memory-utilization 0.40
```

In the first Modal L4 run, affinity doubled worker-local prefix reuse
(`33.3% -> 66.7%`), cut p50 TTFT from about `186.2 ms` to `36.9 ms`, and cut
p50 latency by about `23.5%`.

To benchmark bounded Agent Locality Leases with the same streamed vLLM timing
path and fresh worker caches for each policy:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_agent_locality_lease_probe.py --sessions 5 --turns 5 --static-context-repetitions 48 --max-tokens 96 --gpu-memory-utilization 0.40 --lease-ms 300 --lease-hot-burst-turns 3
```

The runner compares `round-robin`, `session-affinity`, and
`agent-locality-lease`, then writes `agent_locality_lease_comparison_summary.json`
inside the downloaded zip. It starts two vLLM worker processes in one Modal L4
container, so treat results as worker-local prefix-cache routing evidence, not a
physical multi-GPU placement claim.

Observed on Modal L4 with two vLLM workers, Qwen2.5-1.5B-Instruct, 5 sessions,
5 turns/session, and a 300 ms lease: the lease policy reduced session worker
switches versus round-robin (`20 -> 5`), improved p50 TTFT (`43.0 ms -> 37.2 ms`)
and p50 latency (`507.3 ms -> 415.8 ms`), while still releasing every session
once after expiry instead of sticking forever like static affinity.
Packets with safe lease counters or worker-switch evidence now produce the
`agent_locality_lease_routing` advisor recommendation.

To test using tool-wait time to prewarm a stable prefix before the next real
agent call:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_prefix_prewarm_probe.py --variant baseline --sessions 8 --static-context-repetitions 48 --max-tokens 128 --prewarm-max-tokens 4
.venv\Scripts\modal.exe run scripts\modal_vllm_prefix_prewarm_probe.py --variant prewarm --sessions 8 --static-context-repetitions 48 --max-tokens 128 --prewarm-max-tokens 4
```

On Modal L4, prewarm raised real-call prefix hits from `0%` to `100%`, cut
post-tool p50 TTFT from about `189.7 ms` to `35.9 ms`, and cut p50 real-call
latency by about `37.4%`. Locality now emits
`agent_prefix_prewarm_candidate` for traces with tool waits, long stable
context, and low cache reuse.

To test whether long-prefill agent calls block short post-tool calls on one
vLLM worker:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_mixed_prefill_probe.py --scheduler-mode default --long-requests 4 --short-requests 8 --short-delay-sec 0.05 --static-context-repetitions 64 --long-max-tokens 64 --short-max-tokens 32 --gpu-memory-utilization 0.80 --max-num-seqs 16 --warmup-calls 1
.venv\Scripts\modal.exe run scripts\modal_vllm_mixed_prefill_probe.py --scheduler-mode chunked-small --long-requests 4 --short-requests 8 --short-delay-sec 0.05 --static-context-repetitions 64 --long-max-tokens 64 --short-max-tokens 32 --gpu-memory-utilization 0.80 --max-num-batched-tokens 512 --max-num-seqs 16 --warmup-calls 1
.venv\Scripts\modal.exe run scripts\modal_vllm_mixed_prefill_probe.py --scheduler-mode default --dispatch-policy short-priority --long-requests 4 --short-requests 8 --short-delay-sec 0.05 --static-context-repetitions 64 --long-max-tokens 64 --short-max-tokens 32 --gpu-memory-utilization 0.80 --max-num-seqs 16 --warmup-calls 1
```

This exposed real queue interference: short calls launched 50 ms after four
long-prefill calls saw about `1.22 s` p50 TTFT on the default run. Explicit
chunked prefill with `--max-num-batched-tokens 512` did not improve it, and
`256` was worse. The useful action was agent-side short-priority dispatch:
hold long prefills briefly and release short post-tool calls first. On the
same Modal L4 workload, short p50 TTFT fell from `1108.7 ms` to `116.2 ms`
with duration moving from `1.415 s` to `1.460 s`. Locality now emits
`agent_short_priority_dispatch` for traces that show short followups queued
behind long-prefill work.

To test agent response deduplication for deterministic repeated subcalls:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_response_cache_probe.py --variant baseline --calls 8 --unique-prompts 2 --max-tokens 128 --gpu-memory-utilization 0.80 --max-num-seqs 16
.venv\Scripts\modal.exe run scripts\modal_vllm_response_cache_probe.py --variant response-cache --calls 8 --unique-prompts 2 --max-tokens 128 --gpu-memory-utilization 0.80 --max-num-seqs 16
```

On Modal L4, response-cache dedup reduced GPU calls from `8` to `2`, avoided
`6` duplicate GPU requests, and cut wall time from `4.48 s` to `1.98 s`.
Locality now emits `agent_response_cache_dedup` when traces show repeated
sanitized response-cache keys with little or no hit rate.

To test context compaction for agents that carry large prior tool/history
blocks through every turn:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_context_compaction_probe.py --variant full-history --turns 8 --history-blocks 64 --max-tokens 48 --gpu-memory-utilization 0.80 --max-num-seqs 16
.venv\Scripts\modal.exe run scripts\modal_vllm_context_compaction_probe.py --variant compacted --turns 8 --history-blocks 64 --max-tokens 48 --gpu-memory-utilization 0.80 --max-num-seqs 16
```

The local version works against any OpenAI-compatible vLLM/SGLang endpoint and
writes `context_compaction_summary.json` plus the usual `agent_trace.jsonl` and
request dump. Locality emits `agent_context_compaction` when a trace shows full
history being carried while a compact state would remove substantial repeated
prompt tokens.

On Modal L4, the compacted variant cut prompt tokens from `15,744` to `1,751`
for the same 8-turn workflow, reduced carried-history tokens by about `97%`,
cut warm p50 TTFT from `46.1 ms` to `31.7 ms`, and cut warm p95 latency from
`208.7 ms` to `190.7 ms`.

To test decode-side acceleration, compare normal vLLM with speculative decoding:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_decode_accel_probe.py --variant baseline --calls 8 --max-tokens 192 --gpu-memory-utilization 0.80
.venv\Scripts\modal.exe run scripts\modal_vllm_decode_accel_probe.py --variant speculative --draft-model Qwen/Qwen2.5-0.5B-Instruct --num-speculative-tokens 4 --calls 8 --max-tokens 192 --gpu-memory-utilization 0.80
```

On this Modal L4 workload, draft-model speculative decoding regressed p50 TPOT
from `13.2 ms` to `19.0 ms`, so Locality treats it as a guardrail result, not
an optimization to promote.

For independent post-tool branches, fanout release is the strong decode-side
win:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_fanout_batch_probe.py --variant sequential --calls 8 --max-tokens 192 --gpu-memory-utilization 0.80 --max-num-seqs 16
.venv\Scripts\modal.exe run scripts\modal_vllm_fanout_batch_probe.py --variant fanout --calls 8 --max-tokens 192 --batch-window-sec 0.0 --gpu-memory-utilization 0.80 --max-num-seqs 16
.venv\Scripts\modal.exe run scripts\modal_vllm_fanout_batch_probe.py --variant fanout --calls 8 --max-tokens 192 --batch-window-sec 0.0 --fanout-width 4 --gpu-memory-utilization 0.80 --max-num-seqs 16
```

Fanout release cut wall time from `10.96 s` to `3.02 s` (`-72.5%`) and raised
output tokens/sec from `68.5` to `242.0` (`+253%`). The tradeoff is worse
per-request latency. Bounded fanout width `4` kept most of the wall-clock win
(`3.74 s`, `201.8` output tok/s) while lowering p95 request latency from
`2719.5 ms` to `2157.0 ms`. Locality emits
`agent_parallel_fanout_batching` only when traces explicitly mark independent
branches that are safe to release together.

See `docs/modal_vllm_probe_runbook.md`.

## Local Telemetry Smoke Test

Hardware-free smoke test:

```bash
locality doctor
locality collect --provider mock --duration-sec 10 --db runs/mock.sqlite
locality analyze --db runs/mock.sqlite --run-id latest --out reports/mock
pytest
```

Local NVIDIA telemetry:

```bash
locality collect --provider auto --duration-sec 60 --interval-sec 1 --db runs/gpu_smoke.sqlite
locality analyze --db runs/gpu_smoke.sqlite --run-id latest --out reports/gpu_smoke
```

## Repository Map

```text
src/locality/
  advisor.py                 Advisor parser, scoring, reports, bundles
  cli.py                     CLI commands exposed as locality
  telemetry/                 Mock/NVIDIA telemetry providers and SQLite storage
  workloads/                 Synthetic, external, and serving workload helpers
  experiments/               Experiment runners and serving simulators
  control/                   Thermal/reactive policy prototypes
  analysis/                  Metrics, reports, robustness, comparisons

data/
  advisor_examples/          Tiny live-engine style fixtures
  agent_trace_examples/      Agent trace, cache event, and joined-context fixtures

docs/
  demo_walkthrough.md        How to run and read the joined-context demo
  design_partner_quickstart.md
                             Short no-GPU proof path for external engineers
  design_partner_import_guide.md
                             What external operators should export
  agent_trace_advisor_source.md
                             Parser contract and accepted fields
  agentic_gpu_control_plane_pivot.md
                             Product pivot and roadmap
  thermal_findings.md        Research history and evidence notes

reports/                     Generated output, ignored except .gitkeep
runs/                        Generated SQLite runs, ignored except .gitkeep
```

## Current Direction

The immediate plan is:

1. Put the no-GPU replay/autotune/proof path in front of external engineers.
2. Collect sanitized traces from real agent workloads.
3. Validate whether safe prefix/session/cache counters are enough to recommend
   `agent-locality-lease`.
4. Run live vLLM packets only when the offline recommendation is specific enough
   to confirm or reject.

The useful product artifact is a claim-safe routing recommendation for an agent
workflow family: locality value, session switches, worker balance, latency,
evidence gaps, and the tradeoff between static affinity, round-robin, and
bounded leases.

## Claim Discipline

Locality should be described as a local-first routing lab, not an autopilot.

Good current claim:

```text
Locality replays sanitized agent traces to compare round-robin, static session
affinity, and bounded locality leases before production routing changes.
```

Avoid:

```text
Locality automatically optimizes GPU fleets in production.
```

That is the future direction, not the current product.
