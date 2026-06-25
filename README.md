# Locality

[![CI](https://github.com/pranay-dinesh/locality/actions/workflows/ci.yml/badge.svg)](https://github.com/pranay-dinesh/locality/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Locality is a local-first agent runtime optimization lab for self-hosted,
OpenAI-compatible LLM inference.

It helps answer a narrow systems question before you change production traffic:

```text
When should an agent session stay near worker-local context,
when should it be released,
and what does that trade off in locality, balance, latency, and cost?
```

The current loop is:

```text
sanitized traces
-> workload profile
-> offline replay / sweep / autotune
-> report-only runtime policy pack
-> live validation packet when needed
```

Locality is not an inference engine, GPU cloud, Kubernetes controller, model
server, custom CUDA project, or production autopilot. It is an evidence tool for
finding token, cache, and routing waste in agent workloads.

## Current Status

Locality is alpha-stage research software with a focused, reproducible proof
path. It is useful for local experiments, sanitized trace validation, and design
partner conversations. It is not ready to route production traffic.

The central claim today:

> Agent sessions have phases. Static affinity is too sticky; round-robin is too
> forgetful; bounded locality leases are the measurable middle.

The latest checked-in skewed-agent Modal/vLLM proof:

| Policy | Worker split | Session switches | p95 latency | Duration |
|---|---:|---:|---:|---:|
| `round-robin` | 11 / 10 | 16 | 1116.619 ms | 16.723 s |
| `session-affinity` | 15 / 6 | 0 | 628.866 ms | 10.689 s |
| `agent-locality-lease` | 9 / 12 | 1 | 572.188 ms | 10.873 s |

Interpretation:

- vs static affinity, leases reduced worker request imbalance by `66.7%`,
  estimated prefill-token imbalance by `66.7%`, and p95 latency by `9.0%`;
- vs round-robin, leases reduced session worker switches by `93.8%` and cold
  prefix recompute by `40.0%`;
- tradeoff: leases accepted `20.0%` more cold-prefix recompute than static
  affinity and ran `1.7%` longer wall-clock than static affinity in this run.

This proof starts two vLLM worker processes in one Modal L4 container. Treat it
as worker-local prefix-cache routing evidence, not a physical multi-GPU
placement claim.

## Table Of Contents

- [Quickstart](#quickstart)
- [GPU And Serving Primer](#gpu-and-serving-primer)
- [What Locality Does](#what-locality-does)
- [Core Concepts](#core-concepts)
- [End-To-End Workflows](#end-to-end-workflows)
- [Command And Script Map](#command-and-script-map)
- [Input Data Formats](#input-data-formats)
- [Outputs And How To Read Them](#outputs-and-how-to-read-them)
- [Privacy And Security Model](#privacy-and-security-model)
- [Project Boundaries](#project-boundaries)
- [Development](#development)
- [Repository Map](#repository-map)
- [Roadmap](#roadmap)
- [License](#license)

## Quickstart

Requirements:

- Python `3.11+`
- Windows PowerShell, Linux shell, or macOS shell
- No GPU required for the first proof path

Set up a local environment:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

On Linux/macOS:

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"
```

Run the no-GPU demo:

```powershell
.venv\Scripts\locality.exe demo
```

It writes a report-only policy pack:

```text
.locality/demo/profile.json
.locality/demo/agent_trace_check.json
.locality/demo/agent_trace_check.md
.locality/demo/policy.yaml
.locality/demo/replay_results.csv
.locality/demo/report.md
.locality/demo/policy_pack_check.json
.locality/demo/policy_pack_check.md
```

For your own sanitized trace, first check that it is readable, useful, and does
not appear to contain raw prompts, completions, tool outputs, or common secret
patterns:

```powershell
.venv\Scripts\locality.exe trace-check --trace data\agent_trace_examples\policy_replay_lab
```

Then generate the same kind of policy pack directly:

```powershell
.venv\Scripts\locality.exe policy-pack --trace data\agent_trace_examples\policy_replay_lab --out reports\my_policy_pack
```

Before sharing the pack or using it to plan a live validation run, check it:

```powershell
.venv\Scripts\locality.exe policy-pack-check --pack reports\my_policy_pack
```

For the underlying commands, run the no-GPU proof path manually:

```powershell
.venv\Scripts\locality.exe policy-replay-lab --trace data\agent_trace_examples\policy_replay_lab --out reports\policy_replay_lab_demo
.venv\Scripts\locality.exe policy-autotune --trace data\agent_trace_examples\policy_replay_lab --out reports\policy_autotune_demo
.venv\Scripts\locality.exe agent-locality-proof --evidence data\agent_trace_examples\agent_locality_skewed_proof\agent_locality_lease_comparison_summary.json --out reports\agent_locality_skewed_proof
```

Read:

```text
reports/agent_locality_skewed_proof/agent_locality_skewed_proof.md
```

Run the joined advisor demo:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_joined_context_demo.ps1
```

Then inspect:

```text
reports/advisor_joined_context_example/advisor_summary.md
reports/advisor_joined_context_example/suitability_matrix.csv
```

Run the full local test suite:

```powershell
.venv\Scripts\ruff.exe check
.venv\Scripts\mypy.exe src
.venv\Scripts\pytest.exe -q
```

The current suite passes without an NVIDIA GPU.

## GPU And Serving Primer

This section is for ML/software engineers who are new to GPU serving.
For a deeper glossary of routing, cache, and latency terms, see
[Locality Concepts](docs/concepts.md).

### GPU

A GPU is an accelerator built for doing many numeric operations in parallel.
LLM inference spends most of its time doing matrix multiplications and attention
operations, which map well to GPUs.

In Locality, "GPU" usually means the accelerator that runs an LLM serving
worker such as vLLM or SGLang. Locality itself does not implement kernels or
serve model weights.

### Model Server

A model server accepts API requests and runs the model on a GPU. Examples:

- `vLLM`
- `SGLang`
- `Ollama`
- any OpenAI-compatible `/v1/chat/completions` endpoint

Locality can sit in front of these servers as a thin gateway, or it can read
their exported request traces after the fact.

### Worker

A worker is a serving process or instance that handles model requests. In a
single machine, you might run two vLLM worker processes on different ports. In
a real fleet, workers may map to different GPUs or hosts.

Locality records worker labels such as `worker-00`, not raw topology secrets.

### Prefill

Prefill is the first part of an LLM request, where the model reads the prompt
tokens and builds internal attention state. Long prompts make prefill expensive.

Agent workloads often have long repeated system/developer/tool/workspace
prefixes, so prefill can dominate cost and latency.

### Decode

Decode is the part after prefill where the model generates output tokens one by
one. Decode is often measured by per-output-token time.

### TTFT

TTFT means "time to first token." It is the user-visible delay before streaming
starts. Long prompts, cold prefix cache, queueing, or overloaded workers can
raise TTFT.

### TPOT

TPOT means "time per output token." It measures decode speed once generation
has started.

### KV Cache

Transformer inference stores intermediate attention state in a key/value cache,
usually called the KV cache. If a future request repeats the same prefix on the
same worker, the server may reuse cached state instead of recomputing it.

That is why locality matters: the same session on the same worker can be
faster, but pinning every session forever can overload one worker.

### Prefix Cache

Prefix caching is a common KV-cache optimization. If two requests share the
same beginning of the prompt, the server can reuse work for that stable prefix.

Locality treats prefix identity as a hash or token count, not as raw prompt
text.

### Round-Robin

Round-robin routing sends each request to the next worker in order. It balances
request counts, but it can destroy locality because related turns bounce across
workers.

### Session Affinity

Session affinity keeps a session on one worker. It preserves locality, but it
can be too sticky when one long-running "whale" agent keeps one worker busy
while others are idle.

### Locality Lease

A locality lease keeps a session on a worker only while a safe locality signal
is hot. After the lease expires, the route can be released and reassigned.

This is Locality's current wedge: bounded locality rather than permanent
affinity.

### GPU Telemetry

Telemetry is hardware observation: temperature, power draw, energy counters,
throttle flags, utilization, and memory use. Locality can ingest GPU telemetry
when available, but the locality-lease proof does not require physical GPU
telemetry.

### Modal

Modal is a cloud runtime used here to launch reproducible vLLM probes on an L4
GPU. Modal credits are only needed for live validation packets. The first
offline proof path runs locally without cloud spend.

## What Locality Does

Locality has four main surfaces.

### 1. Agent Gateway

The gateway accepts OpenAI-compatible chat-completion requests and forwards
them to one or more local upstreams.

It can:

- canonicalize stable system/developer context;
- map `developer` messages to `system` for local engine compatibility;
- deduplicate deterministic repeated calls when `temperature=0`;
- route across workers with `round-robin`, `session-affinity`, or
  `agent-locality-lease`;
- write sanitized packet files under `runs/locality_gateway_<timestamp>/`.

It should not record prompts, completions, raw tool output, secrets, or
customer data in packet metadata.

### 2. Offline Policy Lab

The policy lab reads sanitized traces and simulates routing policies without a
live model server.

It can:

- replay `round-robin`, `session-affinity`,
  `prefix-aware-load-fallback`, and `agent-locality-lease`;
- sweep lease durations;
- run a multi-scenario discovery suite;
- autotune `lease_ms` and `min_prefix_tokens`;
- write deterministic JSON/Markdown reports.

This is the fastest way to test whether a trace contains useful locality
signal.

### 3. Live Validation Packets

The live probe scripts run real OpenAI-compatible model calls against vLLM,
SGLang, Ollama, or Modal-hosted vLLM.

They produce packet directories with:

- `agent_trace.jsonl`
- `cache_events.jsonl`
- request dumps such as `vllm_request_dump.json`
- summary JSON files
- optional `nvidia_smi.csv`

The goal is to confirm, partially confirm, reject, or qualify an offline
recommendation.

### 4. Advisor And Import Checks

The advisor reads local evidence files and produces human-readable reports and
CSV matrices.

It can join:

- agent workflow spans;
- serving request traces;
- cache/session events;
- live-engine benchmark summaries;
- GPU telemetry files or SQLite telemetry runs.

This path is useful for design partners who can export sanitized evidence but
do not want to run Locality in front of production traffic.

## Core Concepts

### Sanitized Trace

A sanitized trace is a JSON/JSONL file that keeps safe metadata:

- workflow/session IDs or hashes;
- span kind;
- timestamps;
- token counts;
- model/engine/worker labels;
- prefix/cache hashes;
- cache hit/miss counters;
- routing labels.

It does not contain prompts, completions, customer text, tool outputs, secrets,
raw logs, raw code, raw KV tensors, or model weights.

### Workflow Family

A workflow family is a coarse label such as `coding-agent`, `research-agent`,
or `support-agent`. It lets Locality compare behavior by kind of agent work
rather than by individual user or customer.

### Stable Prefix

A stable prefix is repeated prompt context: system instructions, developer
messages, tool schemas, workspace summaries, or other safe repeated context.
Locality estimates how much stable prefix exists without storing the text.

### `min_prefix_tokens`

`min_prefix_tokens` is a threshold used by phase-locality leases. If a request
does not have enough reusable prefix, Locality should not create a lease.

The checked-in autotune proof discovers:

```text
phase-locality-lease@250ms/min_prefix=1600
```

### Whale Agent

A whale agent is a session that runs longer or heavier than the rest of the
workload. Static affinity can overload the worker holding that whale.

The skewed proof creates one whale agent and four normal agents to expose this
risk.

### Evidence Packet

An evidence packet is the output of a Locality run: traces, summaries, reports,
and CSVs that explain a recommendation. It is a decision aid, not an automatic
config change.

## End-To-End Workflows

### Workflow 1: Five-Minute No-GPU Lease Proof

Use this when someone wants to understand the core idea quickly.

```powershell
.venv\Scripts\locality.exe policy-replay-lab --trace data\agent_trace_examples\policy_replay_lab --out reports\policy_replay_lab_demo
.venv\Scripts\locality.exe policy-autotune --trace data\agent_trace_examples\policy_replay_lab --out reports\policy_autotune_demo
.venv\Scripts\locality.exe agent-locality-proof --evidence data\agent_trace_examples\agent_locality_skewed_proof\agent_locality_lease_comparison_summary.json --out reports\agent_locality_skewed_proof
```

What happens:

1. `policy-replay-lab` replays the bundled trace across routing policies,
   including a prefix-aware load-fallback prior-art baseline.
2. `policy-autotune` searches the phase-locality lease parameter space.
3. `agent-locality-proof` packages checked-in live Modal/vLLM evidence into a
   concise report.

Main output:

```text
reports/agent_locality_skewed_proof/agent_locality_skewed_proof.md
```

### Workflow 2: Run The Agent Gateway Locally

Use this when you have an OpenAI-compatible local model server.

Start vLLM:

```powershell
vllm serve Qwen/Qwen2.5-1.5B-Instruct --host 0.0.0.0 --port 8000 --generation-config vllm --enable-prefix-caching
```

Start Locality in front of it:

```powershell
.venv\Scripts\locality.exe agent-gateway --upstream-base-url http://127.0.0.1:8000/v1 --port 8088
```

Point an agent SDK at:

```text
http://127.0.0.1:8088/v1
```

For two upstream workers:

```powershell
.venv\Scripts\locality.exe agent-gateway --upstream worker-a=http://127.0.0.1:8000/v1 --upstream worker-b=http://127.0.0.1:8001/v1 --affinity-policy agent-locality-lease --port 8088
```

Useful request metadata:

```json
{
  "metadata": {
    "locality": {
      "session_id": "sess-123",
      "step_id": "edit-04",
      "affinity_lease_ms": 250,
      "min_prefix_tokens": 1600,
      "tool_wait_expected_ms": 600
    }
  }
}
```

What gets written:

```text
runs/locality_gateway_<timestamp>/agent_trace.jsonl
runs/locality_gateway_<timestamp>/request_dump.jsonl
```

### Workflow 3: Validate A Design-Partner Import Packet

Use this when an external team gives you sanitized files.

Expected shape:

```text
partner_source/
  agent_trace.jsonl
  serving_requests.jsonl
  cache_events.jsonl
  vllm_benchmark.json or sglang_benchmark.json
  dcgm_telemetry.csv or dcgm_metrics.prom
```

Run:

```powershell
.venv\Scripts\locality.exe advisor import-check --source partner_source --strict-readiness --out reports/partner_import
```

Windows wrapper:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\validate_design_partner_import.ps1 -Source partner_source -StrictReadiness
```

Primary outputs:

```text
reports/partner_import/evidence_bundle.md
reports/partner_import/evidence_bundle.json
reports/partner_import/advisor_report/advisor_summary.md
reports/partner_import/advisor_report/suitability_matrix.csv
```

### Workflow 4: Create A Local Packet From A Model Server

Use this when you want fresh local evidence from vLLM, SGLang, Ollama, or a
generic OpenAI-compatible endpoint.

Generic local vLLM:

```powershell
.venv\Scripts\python.exe scripts\run_agent_packet_probe.py --engine vllm --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen2.5-1.5B-Instruct
```

Windows/Ollama smoke:

```powershell
ollama pull qwen2.5-coder:1.5b
.venv\Scripts\python.exe scripts\run_agent_packet_probe.py --engine ollama --capture-nvidia-smi
```

Longer agent-shaped run:

```powershell
.venv\Scripts\python.exe scripts\run_agent_packet_probe.py --engine ollama --scenario coding-agent --calls 24 --max-tokens 256 --tool-wait-sec 2 --wait-every 4 --repeat-prefix-heavy --capture-nvidia-smi
```

The script prints the exact `advisor import-check` command for the packet it
writes.

It also writes an `agent_trace.jsonl` file. Feed the run directory back through
the trace and policy-pack checks:

```powershell
.venv\Scripts\locality.exe trace-check --trace runs\<agent_packet_probe_dir>
.venv\Scripts\locality.exe policy-pack --trace runs\<agent_packet_probe_dir> --out reports\local_probe_policy_pack
.venv\Scripts\locality.exe policy-pack-check --pack reports\local_probe_policy_pack
```

A single Ollama or single vLLM endpoint can still validate trace capture,
sanitization, latency, and GPU telemetry. Expect `trace-check` and
`policy-pack-check` to warn about routing strength until the trace includes at
least two workers or upstream labels. In that case the generated pack should
say `routing.policy: no-routing-change`; use it as trace/telemetry evidence,
not as a routing recommendation.

### Workflow 5: Run Fresh Modal/vLLM Validation

Use this when offline evidence is specific enough to justify cloud spend.

Install cloud dependencies:

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev,cloud]"
.venv\Scripts\modal.exe setup
```

Run the skewed-agent lease validation:

```powershell
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONUTF8='1'
.venv\Scripts\modal.exe run scripts\modal_vllm_agent_locality_lease_probe.py --workload-shape skewed-agent --sessions 5 --turns 9 --lease-ms 250 --min-prefix-tokens 1600
```

The UTF-8 environment variables avoid Windows console encoding issues when
Modal prints Unicode status characters.

Package the downloaded zip:

```powershell
.venv\Scripts\locality.exe agent-locality-proof --evidence runs\<downloaded_zip>.zip --out reports\agent_locality_skewed_proof_live --run-url <modal_run_url>
```

### Workflow 6: Generate Public Demo Material

Use this before posting or sending screenshots.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\create_public_demo_packet.ps1
```

It writes:

```text
reports/public_demo_packet/public_demo_packet.md
reports/public_demo_packet/linkedin_post_draft.md
reports/public_demo_packet/public_readiness_check.md
reports/public_demo_packet/assets/01_import_readiness.png
reports/public_demo_packet/assets/02_trace_import_diagnostics.png
reports/public_demo_packet/assets/03_workflow_signals.png
```

Readiness gate:

```powershell
.venv\Scripts\python.exe scripts\check_public_readiness.py
```

Post only when the readiness report says `pass`.

### Workflow 7: Collect And Analyze GPU Telemetry

Hardware-free mock telemetry:

```powershell
.venv\Scripts\locality.exe doctor
.venv\Scripts\locality.exe collect --provider mock --duration-sec 10 --db runs/mock.sqlite
.venv\Scripts\locality.exe analyze --db runs/mock.sqlite --run-id latest --out reports/mock
```

Local NVIDIA telemetry:

```powershell
.venv\Scripts\locality.exe collect --provider auto --duration-sec 60 --interval-sec 1 --db runs/gpu_smoke.sqlite
.venv\Scripts\locality.exe analyze --db runs/gpu_smoke.sqlite --run-id latest --out reports/gpu_smoke
```

Telemetry is useful for energy, thermal debt, temperature, and throttle-risk
context. It is not required for the no-GPU lease proof.

### Workflow 8: Run Research Simulators And Control Experiments

These commands preserve earlier thermal/control research. They are not the
current product wedge, but they remain useful for experiments.

Examples:

```powershell
.venv\Scripts\locality.exe workload synthetic --duration-sec 5 --mode idle --db runs/mock_workload.sqlite
.venv\Scripts\locality.exe experiment synthetic --config configs/experiment.synthetic.yaml --db runs/synthetic.sqlite
.venv\Scripts\locality.exe experiment llm-serving-sim --config configs/experiment.llm_serving_sim.yaml --out reports/llm_serving_sim
.venv\Scripts\locality.exe compare-runs --run baseline=reports/a/summary.json --run candidate=reports/b/summary.json --out reports/compare
```

Use these as lab tools, not public product claims.

## Command And Script Map

### Top-Level CLI Commands

| Command | Purpose |
|---|---|
| `locality demo` | Run the no-GPU OSS demo and write `.locality/demo/profile.json`, trace check, `policy.yaml`, replay CSV, report, and pack check. |
| `locality trace-check` | Preflight an agent trace for privacy, replayability, worker context, and locality signal. |
| `locality policy-pack` | Generate a report-only runtime policy pack from a sanitized trace. |
| `locality policy-pack-check` | Validate a policy pack's schema, guardrails, and evidence files. |
| `locality doctor` | Check local environment basics such as Python modules, SQLite writeability, and GPU/DCGM reachability. |
| `locality agent-gateway` | Start the OpenAI-compatible gateway in front of local upstreams. |
| `locality collect` | Supporting research command: collect GPU telemetry into SQLite from `mock`, `auto`, or NVIDIA providers. |
| `locality analyze` | Supporting research command: analyze a telemetry DB and write summary reports. |
| `locality calibrate-mpc` | Research command: calibrate thermal-headroom MPC settings from prior experiment summaries. |
| `locality replay-control` | Research command: replay a control policy against recorded telemetry/events. |
| `locality compare-runs` | Research command: compare analyzed run summaries. |
| `locality summarize-comparisons` | Research command: aggregate multiple comparison reports into a robustness summary. |

### Policy Lab Commands

| Command | Purpose |
|---|---|
| `locality policy-replay-lab` | Replay a sanitized trace across `round-robin`, `session-affinity`, `prefix-aware-load-fallback`, and `agent-locality-lease`. |
| `locality policy-sweep` | Sweep lease durations against non-lease baselines to find the shortest useful bounded lease. |
| `locality policy-discovery-suite` | Run replay/sweep across multiple scenario directories. |
| `locality policy-autotune` | Search `lease_ms` and `min_prefix_tokens` for phase-locality leases. |
| `locality policy-validation-ledger` | Join an offline prediction to live or recorded validation evidence. |
| `locality agent-locality-proof` | Package skewed validation evidence into a concise proof report. |

### Advisor Commands

| Command | Purpose |
|---|---|
| `locality advisor report` | Generate a standard advisor report from source evidence. |
| `locality advisor bundle` | Generate a report plus bundle artifacts. |
| `locality advisor import-check` | Validate design-partner import readiness and write evidence bundles. |
| `locality advisor local-bundle` | Package local evidence for inspection. |
| `locality advisor matrix-bundle` | Package matrix-style advisor evidence. |
| `locality advisor evidence-suite` | Run a broader evidence suite. |
| `locality advisor serving-study` | Build a serving-focused study report. |
| `locality advisor brief` | Generate a concise study brief. |
| `locality advisor claim-report` | Generate claim-bounded report text. |
| `locality advisor dossier` | Generate a deeper evidence dossier. |
| `locality advisor verify-dossier` | Verify a generated dossier. |

### Workload And Experiment Commands

| Command | Purpose |
|---|---|
| `locality workload synthetic` | Run a synthetic workload and log workload events. |
| `locality experiment synthetic` | Run synthetic thermal/control experiments. |
| `locality experiment controlled-synthetic` | Run controlled synthetic experiments with policy decisions. |
| `locality experiment external` | Run arbitrary external subprocess workloads. |
| `locality experiment controlled-external` | Run external jobs through a controlled policy loop. |
| `locality experiment controlled-external-plan` | Run a YAML plan of external jobs. |
| `locality experiment generate-external-serving-plan` | Generate external serving request plans. |
| `locality experiment controlled-external-serving` | Run controlled serving-style external workloads. |
| `locality experiment stable44-chunked-matrix` | Run Stable 44 chunked serving matrix experiments. |
| `locality experiment stable44-chunked-repeats` | Repeat Stable 44 chunked experiments. |
| `locality experiment llm-serving-sim` | Run the local LLM serving simulator. |
| `locality experiment llm-serving-matrix` | Run a matrix of serving simulator configs. |
| `locality experiment webgl` | Run WebGL-related experiment helpers. |

### Local Probe Scripts

| Script | Purpose |
|---|---|
| `scripts/run_agent_packet_probe.py` | Create a sanitized packet from a real OpenAI-compatible model endpoint. |
| `scripts/run_agent_gateway_smoke.py` | Smoke test the gateway and validate the packet. |
| `scripts/run_agent_gateway_routing_probe.py` | Compare local round-robin vs session-affinity routing labels. |
| `scripts/run_agent_gateway_lease_probe.py` | Compare local round-robin, static affinity, and locality leases. |
| `scripts/run_agent_locality_lease_vllm_probe.py` | Stream real calls against vLLM/SGLang/Ollama endpoints for one lease policy. |
| `scripts/run_session_affinity_probe.py` | Test worker-local session affinity behavior. |
| `scripts/run_prefix_prewarm_probe.py` | Test prefix prewarm after tool waits. |
| `scripts/run_mixed_prefill_probe.py` | Test short calls queued behind long-prefill calls. |
| `scripts/run_response_cache_probe.py` | Test deterministic response-cache deduplication. |
| `scripts/run_context_compaction_probe.py` | Test compaction of repeated carried history. |
| `scripts/run_decode_accel_probe.py` | Test decode acceleration variants such as speculative decoding. |
| `scripts/run_fanout_batch_probe.py` | Test releasing independent post-tool branches together. |
| `scripts/validate_design_partner_import.ps1` | Windows wrapper for strict design-partner import checks. |
| `scripts/create_public_demo_packet.ps1` | Build the public demo packet and readiness report. |

### Modal Probe Scripts

These run vLLM on Modal and may spend cloud credits.

| Script | Purpose |
|---|---|
| `scripts/modal_vllm_agent_locality_lease_probe.py` | Compare round-robin, static affinity, and locality leases on Modal/vLLM. |
| `scripts/modal_vllm_packet_probe.py` | Run a general Modal/vLLM packet probe. |
| `scripts/modal_vllm_session_affinity_probe.py` | Validate worker-local session affinity. |
| `scripts/modal_vllm_prefix_prewarm_probe.py` | Validate prefix prewarm during tool waits. |
| `scripts/modal_vllm_mixed_prefill_probe.py` | Validate prefill interference and short-priority dispatch. |
| `scripts/modal_vllm_response_cache_probe.py` | Validate deterministic response-cache dedup. |
| `scripts/modal_vllm_context_compaction_probe.py` | Validate context compaction. |
| `scripts/modal_vllm_decode_accel_probe.py` | Validate decode acceleration variants. |
| `scripts/modal_vllm_fanout_batch_probe.py` | Validate independent fanout release. |

## Input Data Formats

### `agent_trace.jsonl`

One JSON object per span/event. Useful fields:

```json
{
  "workflow_id": "wf-hash",
  "session_id": "sess-hash",
  "step_id": "step-001",
  "span_kind": "llm",
  "workflow_family": "coding-agent",
  "engine": "vllm",
  "model": "example-7b",
  "gpu_pool": "pool-a",
  "start_time": "2026-06-17T00:00:00Z",
  "end_time": "2026-06-17T00:00:02.400Z",
  "prompt_tokens": 1800,
  "output_tokens": 140,
  "prefix_hash": "hash-system-tools-v1",
  "prefix_cache_hits": 1
}
```

OpenTelemetry/OpenInference-style nested `attributes` are accepted. See:

```text
data/agent_trace_examples/openinference_trace.json
```

### `serving_requests.jsonl`

One JSON object per model-server request. Useful fields:

```json
{
  "request_id": "req-hash",
  "engine": "vllm",
  "model_id": "example-7b",
  "gpu_pool": "pool-a",
  "workload_label": "coding-agent",
  "start_time": "2026-06-17T00:00:00Z",
  "end_time": "2026-06-17T00:00:02.400Z",
  "ttft_ms": 96,
  "tpot_ms": 24,
  "prompt_tokens": 1800,
  "output_tokens": 140,
  "prefix_cache_hit": true
}
```

Locality also accepts native-ish vLLM/SGLang request dumps such as:

```text
vllm_request_dump.json
sglang_request_dump.jsonl
request_dump.jsonl
```

### `cache_events.jsonl`

Cache/session metadata events. Useful event types:

```text
SessionOpened
SessionBound
ArtifactStored
ArtifactMatched
ArtifactEvicted
ArtifactTransferred
ArtifactRestored
ArtifactPinned
ArtifactUnpinned
```

Locality does not import raw KV tensors. It imports cache/session metadata so a
report can discuss locality, eviction pressure, restore cost, and session
spread.

### GPU Telemetry Files

Accepted telemetry artifacts include:

```text
dcgm_telemetry.csv
gpu_telemetry.csv
gpu_metrics.csv
nvml_telemetry.csv
nvidia_smi.csv
dcgm_metrics.prom
dcgm_metrics.openmetrics
dcgm_exporter.prom
```

Useful fields:

- timestamp
- GPU UUID or coarse pool label
- GPU temperature
- power draw
- energy counter
- throttle reason
- utilization
- memory used/total

Timestamps are strongly preferred. Without timestamps, Locality can say
telemetry exists, but it cannot prove overlap with an agent workflow.

## Outputs And How To Read Them

### Policy Reports

Policy lab commands write JSON and Markdown reports under `reports/`.

Important fields:

- `session_worker_switch_count`: how often sessions move between workers;
- `worker_distribution_imbalance`: how uneven the worker request counts are;
- `estimated_locality_cache_value_tokens`: estimated useful worker-local prefix
  value;
- `estimated_cold_prefix_recompute_tokens`: tokens likely recomputed because
  locality was lost;
- `recommendation`: the chosen policy and reason.

### Agent Locality Proof

The proof report summarizes one validation packet:

```text
reports/agent_locality_skewed_proof/agent_locality_skewed_proof.md
```

Read this first when explaining the project to another infra engineer.

### Advisor Summary

`advisor_summary.md` is the narrative report. It explains top candidates,
recommendations, warnings, and evidence boundaries.

### Suitability Matrix

`suitability_matrix.csv` is the machine-readable table. Use it when integrating
Locality output into notebooks, dashboards, or downstream analysis.

### Evidence Bundle

`evidence_bundle.md` and `evidence_bundle.json` record import readiness,
recognized fields, missing evidence, and the exact artifacts used.

### Public Packet

`reports/public_demo_packet/` contains a claim-safe Markdown packet, LinkedIn
draft, readiness report, CSV tables, and PNG cards.

## Privacy And Security Model

Locality should not require or store:

- prompts;
- completions;
- tool arguments;
- tool outputs;
- customer text;
- customer names;
- tenant IDs;
- repository names;
- ticket IDs;
- secrets;
- credentials;
- raw logs;
- raw code;
- raw KV tensors;
- model weights.

Safe artifacts should use:

- stable hashes;
- coarse workflow labels;
- token counts;
- timestamps;
- routing labels;
- worker or GPU-pool labels;
- cache hit/miss counters;
- latency summaries;
- telemetry summaries.

If a gateway, advisor, or probe writes raw sensitive data into packet metadata,
treat it as a security bug. See [SECURITY.md](SECURITY.md).

## Project Boundaries

Locality should stay narrow.

In scope:

- local OpenAI-compatible gateway experiments;
- sanitized trace replay;
- bounded locality lease policies;
- vLLM/SGLang/Ollama packet probes;
- import/readiness checks;
- evidence reports;
- GPU telemetry as supporting context;
- thermal research as a supporting signal.

Out of scope for now:

- production autopilot;
- Kubernetes controller;
- cluster-wide scheduler;
- GPU cloud;
- custom CUDA kernels;
- replacing vLLM/SGLang/Ollama;
- generic benchmark zoo;
- automatic power-cap actuation;
- claiming production cost/latency wins without partner validation.

## Development

Install dev dependencies:

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Optional extras:

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev,cloud]"
.venv\Scripts\python.exe -m pip install -e ".[dev,torch]"
```

Run checks:

```powershell
.venv\Scripts\ruff.exe check
.venv\Scripts\mypy.exe src
.venv\Scripts\pytest.exe -q
```

Run public readiness:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\create_public_demo_packet.ps1
.venv\Scripts\python.exe scripts\check_public_readiness.py
```

Contribution priorities:

- improve sanitized trace import coverage;
- make evidence packets easier to verify;
- add deterministic tests for routing policy behavior;
- improve docs for design partners;
- keep public claims falsifiable.

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Repository Map

```text
src/locality/
  agent_gateway.py           OpenAI-compatible gateway and routing logic
  advisor.py                 Import parsing, scoring, reports, evidence bundles
  policy_replay.py           Offline replay, sweep, discovery suite
  policy_autotune.py         Phase-locality parameter search
  policy_validation.py       Prediction vs validation ledger
  policy_proof.py            Skewed locality proof packager
  cli.py                     Typer CLI exposed as locality
  telemetry/                 Mock/NVIDIA telemetry providers and SQLite storage
  workloads/                 Synthetic, external, and serving workload helpers
  experiments/               Experiment runners and serving simulators
  control/                   Thermal/reactive policy prototypes
  analysis/                  Metrics, reports, robustness, comparisons

data/agent_trace_examples/
  policy_replay_lab/         Minimal replay/autotune trace
  policy_discovery_suite/    Scenario traces for mixed policy outcomes
  policy_validation_ledger/  Recorded validation fixture
  agent_locality_skewed_proof/
                             Checked-in Modal/vLLM skewed proof summary
  joined_context/            Advisor import demo with trace/serving/cache/telemetry
  openinference_trace.json   OpenInference-style import fixture

docs/
  design_partner_quickstart.md
  design_partner_import_guide.md
  policies.md
  prior_art.md
  agent_locality_leases.md
  policy_replay_lab.md
  policy_autotune.md
  policy_validation_ledger.md
  modal_vllm_probe_runbook.md
  real_packet_probe.md
  architecture.md
  project_brief.md

scripts/
  run_*                      Local probes and experiment helpers
  modal_vllm_*               Modal/vLLM validation probes
  create_public_demo_packet.ps1
  check_public_readiness.py

reports/                     Generated reports; mostly ignored except proof artifacts
runs/                        Generated run data and downloaded zips; ignored
configs/                     Experiment and controller configs
tests/                       Unit and integration tests
```

## Roadmap

Immediate:

1. Put the no-GPU replay/autotune/proof path in front of external engineers.
2. Collect sanitized traces from real agent workloads.
3. Verify whether safe prefix/session/cache counters are enough to recommend
   `agent-locality-lease` over known baselines.
4. Use live vLLM packets to confirm, partially confirm, or reject offline
   recommendations.

Later, only if the evidence loop earns trust:

- broader trace adapters;
- production shadow-mode validation;
- safer routing integrations;
- more robust multi-worker/multi-host validation;
- stronger telemetry and cost accounting.

## Related Docs

- [Locality Concepts](docs/concepts.md)
- [Design-Partner Quickstart](docs/design_partner_quickstart.md)
- [Architecture](docs/architecture.md)
- [Runtime Policies](docs/policies.md)
- [Prior Art And Boundaries](docs/prior_art.md)
- [Agent Locality Leases](docs/agent_locality_leases.md)
- [Policy Replay Lab](docs/policy_replay_lab.md)
- [Policy Autotune](docs/policy_autotune.md)
- [Policy Validation Ledger](docs/policy_validation_ledger.md)
- [Design-Partner Import Guide](docs/design_partner_import_guide.md)
- [Modal vLLM Probe Runbook](docs/modal_vllm_probe_runbook.md)
- [Real Packet Probe](docs/real_packet_probe.md)
- [Security Policy](SECURITY.md)
- [Contributing](CONTRIBUTING.md)

## License

Locality is licensed under the [MIT License](LICENSE).
