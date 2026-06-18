# GPUalpha Design-Partner Import Guide

Status: first read-only import path
Audience: teams willing to share sanitized agent-serving evidence

## What GPUalpha Needs

GPUalpha works best when a source directory contains a small evidence packet:

```text
partner_source/
  design_partner_manifest.json      # optional, use the example template
  agent_trace.jsonl
  cache_events.jsonl                # optional but valuable
  serving_requests.jsonl
  vllm_benchmark.json or sglang_benchmark.json
  telemetry.sqlite                  # optional
```

The advisor is read-only. It parses files, writes reports, and makes
human-inspectable recommendations. It does not call your serving stack, route
traffic, change power limits, or act as an inference engine.

## Redaction Rules

Do not share:

- raw prompts or completions,
- tool arguments or tool outputs,
- customer names, emails, user IDs, tenant IDs, repository names, ticket IDs,
- secrets, API keys, URLs with credentials, file paths containing customer data,
- exact hostnames if they identify customers or internal topology.

Instead, share stable hashes or coarse labels:

- `workflow_id`: hash or synthetic ID,
- `session_id`: hash or synthetic ID,
- `prefix_hash` / `cache_key`: hash,
- `artifact_id`, `content_hash`, `parent_hash`: stable hashes,
- `workflow_family`: coarse label such as `coding-agent`, `research-agent`,
  `support-agent`, `tool-heavy-agent`,
- `gpu_pool`: coarse label such as `pool-a`, `h100-east`, `l4-batch`.

Keep timestamps if you can. Time-window overlap is what lets GPUalpha join agent
spans, serving requests, and GPU telemetry without seeing sensitive text.

## Required: Agent Trace

Use `agent_trace.jsonl` for one JSON object per span/event.

Minimum useful fields:

```json
{
  "workflow_id": "wf-abc123",
  "session_id": "sess-abc123",
  "step_id": "step-0001",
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

For tool/retrieval spans, use `span_kind: "tool"` or `span_kind: "retrieval"`
and include start/end times. GPU fields are optional on non-GPU spans.

OpenTelemetry/OpenInference-style nested `attributes` are also accepted. See
`data/agent_trace_examples/openinference_trace.json`.

## Strongly Recommended: Serving Requests

Use `serving_requests.jsonl` for request-level serving events. These are what
make the advisor explain TTFT, TPOT, cache behavior, and request-level overlap.

Useful fields:

```json
{
  "request_id": "req-abc123",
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

Accepted cache fields include `prefix_cache_hit`, `prefix_cache_hits`,
`prefix_cache_misses`, `cache_hits`, `cache_misses`, `kv_cache_hits`, and
`kv_cache_misses`.

## Optional But Valuable: Cache Events

Use `cache_events.jsonl` for cache/session/memory artifact events. GPUalpha does
not import raw KV tensors. It imports cache/session events and artifact metadata.
The advisor uses those events to detect lost locality, eviction pressure,
restore cost, and tool-wait parking opportunities.

Useful event types:

```text
SessionOpened
SessionBound
SessionClosed
ArtifactStored
ArtifactMatched
ArtifactPromoted
ArtifactEvicted
ArtifactTransferred
ArtifactRestored
ArtifactPinned
ArtifactUnpinned
```

Minimum useful event:

```json
{
  "timestamp": "2026-06-17T00:00:15.200Z",
  "event_type": "ArtifactRestored",
  "session_id": "sess-abc123",
  "workflow_id": "coding-agent",
  "request_id": "req-abc123",
  "worker_id": "worker-b",
  "gpu_pool": "pool-b",
  "engine": "vllm",
  "model_id": "example-7b",
  "artifact_type": "kv_prefix",
  "artifact_id": "artifact-hash-system-tools",
  "prefix_hash": "hash-system-tools-v1",
  "previous_residency": "remote_cache",
  "target_residency": "gpu_hbm",
  "bytes": 73400320,
  "latency_ms": 420,
  "reason": "resume-agent-step"
}
```

Nested/OpenTelemetry-style attributes are accepted, including
`attributes.event.name`, `attributes.cache.event`,
`attributes.cache.artifact_id`, `attributes.cache.prefix_hash`,
`attributes.cache.residency`, `attributes.cache.previous_residency`,
`attributes.cache.target_residency`, `attributes.cache.bytes`,
`attributes.cache.hit`, `attributes.cache.miss`, `attributes.session.id`,
`attributes.workflow.id`, `attributes.request.id`, `attributes.worker.id`,
`attributes.gpu.uuid`, `attributes.gpu.pool`,
`attributes.gen_ai.request.model`, `attributes.llm.model_name`, and
`attributes.engine.name`.

## Optional: Serving Summary

Add a benchmark or metrics summary when available:

- `vllm_benchmark.json`
- `sglang_benchmark.json`
- `metrics.prom`
- `prometheus_metrics.txt`

Useful fields include request throughput, output-token throughput, p95/p99
latency, TTFT/TPOT, max temperature, joules/output-token, and observed start/end
times.

## Optional: GPU Telemetry

If you can provide GPU telemetry, prefer a GPUalpha SQLite telemetry DB and pass
it with `--telemetry-db`. If that is not available yet, share DCGM/NVML exports
as a separate artifact and keep these fields:

- timestamp,
- GPU UUID or coarse pool label,
- GPU temperature,
- power draw,
- energy counter when available,
- throttle flags or throttle reason,
- utilization,
- memory used/total.

## Run A Local Import Check

Use the first-class advisor command:

```powershell
tcs advisor import-check --source data/agent_trace_examples/joined_context
```

With telemetry:

```powershell
tcs advisor import-check --source data/agent_trace_examples/joined_context --telemetry-db runs/agent_trace_joined_context_telemetry.sqlite
```

Use strict readiness once you expect a complete packet. It still writes the
bundle, but exits non-zero if the agent, import-diagnostics, serving, join, or
serving-cache evidence checks warn or fail. Missing `cache_events.jsonl` stays a
warning because cache/session events are optional:

```powershell
tcs advisor import-check --source data/agent_trace_examples/joined_context --telemetry-db runs/agent_trace_joined_context_telemetry.sqlite --strict-readiness
```

On Windows, this wrapper runs the same command and uses the local `.venv` if
present:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/validate_design_partner_import.ps1 -Source data/agent_trace_examples/joined_context
```

Wrapper with telemetry:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/validate_design_partner_import.ps1 -Source data/agent_trace_examples/joined_context -TelemetryDb runs/agent_trace_joined_context_telemetry.sqlite
```

Wrapper with strict readiness:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/validate_design_partner_import.ps1 -Source data/agent_trace_examples/joined_context -TelemetryDb runs/agent_trace_joined_context_telemetry.sqlite -StrictReadiness
```

Primary outputs:

- `reports/design_partner_import/advisor_report/advisor_summary.md`
- `reports/design_partner_import/advisor_report/suitability_matrix.csv`
- `reports/design_partner_import/evidence_bundle.md`
- `reports/design_partner_import/evidence_bundle.json`

## Minimum Evidence Bar

A useful first packet should produce:

- at least one `agent_trace` row,
- at least one `serving_request_trace`, `live_engine_benchmark`, or
  `prometheus_snapshot` row,
- `workflow_family`,
- `task_p95_ms`,
- `serving_context_count`,
- `serving_context_time_overlap_sec` when timestamps exist,
- `serving_cache_hit_ratio` when request cache fields exist.
- optional `cache_events` rows when cache/session events are available.

GPU telemetry is optional for the first conversation, but it is needed before
making thermal or throttle-risk recommendations with confidence.

An example manifest template lives at
`data/agent_trace_examples/design_partner_manifest.example.json`.

The generated evidence bundle includes import-readiness checks:

- `agent_trace_rows_present`
- `agent_trace_import_diagnostics_present`
- `serving_context_rows_present`
- `agent_serving_join_present`
- `serving_time_overlap_present`
- `serving_cache_evidence_present`
- `cache_events_present`
- `cache_event_import_diagnostics_present`

It also includes an `Agent Trace Import Diagnostics` table. Use that table to
confirm which trace fields GPUalpha recognized, which fields it inferred, and
which recommended fields are still missing. This is especially useful for
OpenTelemetry/OpenInference exports where useful data may be nested under
`attributes.*` paths.

When cache events are present, the bundle also includes `Cache / Session
Diagnostics` and `Cache Event Import Diagnostics`. Use those tables to inspect
session spread, artifact matches, evictions, restores, transfers, residency
changes, and restore/transfer p95 latency.

Warnings do not mean the import failed unless `--strict-readiness` is set. They
identify which evidence is missing before treating recommendations as more than
exploratory.

## What GPUalpha Will Return

Expect an evidence packet, not an autopilot config:

- workflow-family suitability rows,
- trace/serving/telemetry joins,
- cache-locality and session-affinity signals,
- TTFT/TPOT and task-p95 context,
- thermal and energy signals when present,
- recommendation text for manual review,
- limitations and missing-evidence warnings.

The right next discussion after an import is usually:

```text
Which workflow family has the most cache locality or tool-wait slack, and what
manual routing/cache/placement experiment would test that safely?
```
