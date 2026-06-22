# Agent Trace Advisor Source

Status: first read-only parser implemented
Primary command:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_joined_context_demo.ps1
```

See `docs/demo_walkthrough.md` for the guided demo. The lower-level advisor
command remains useful for custom sources once you have your own trace and
telemetry artifacts.

## Purpose

`agent_trace` is the first source type for the agent-aware GPU fleet advisor
pivot. It imports exported workflow spans and turns them into suitability matrix
rows keyed by workflow family, engine, model, and GPU pool. The companion
`cache_events` source imports cache/session metadata so the advisor can explain
lost locality, eviction pressure, restore cost, and tool-wait parking
opportunities.

Locality does not import raw KV tensors. It imports cache/session events and
artifact metadata. The advisor uses those events to detect lost locality,
eviction pressure, restore cost, and tool-wait parking opportunities. This keeps
the MVP offline and read-only: no routing, no power-limit changes, no raw KV
export/import, and no serving-engine fork.

## Supported Inputs

The first parser supports:

- JSONL, one span/event object per line.
- JSON arrays of span/event objects.
- JSON objects with `events`, `spans`, `agent_trace`, `agent_spans`, or `traces`.

The parser accepts direct fields and common nested/OpenTelemetry-style fields
after flattening. Useful fields include:

- `workflow_id`, `session_id`, `step_id`, `parent_step_id`
- `span_kind`: `llm`, `tool`, `retrieval`, `embedding`, or wait-like values
- `workflow_family`, when known
- `agent_name`, `tool_name`
- `model`, `model_id`, `engine`, `gpu_pool`
- `start_time`, `end_time`, `duration_ms`
- `prompt_tokens`, `output_tokens`, `total_tokens`
- `prefix_hash`, `prefix_key`, `context_hash`, `cache_key`, `kv_cache_key`
- `prefix_cache_hits`, `prefix_cache_misses`
- optional `fanout_variant` and `batch_window_sec` when the trace distinguishes
  sequential versus parallel release of independent agent branches
- optional `response_cache_policy`, `response_cache_key`,
  `response_cache_hit`, `gpu_call_required`, and
  `duplicate_request_observed` when the trace distinguishes deterministic
  repeated subcalls from application response-cache hits
- optional `context_policy`, `raw_history_tokens_estimated`,
  `compacted_context_tokens_estimated`,
  `context_compaction_opportunity_tokens`, and
  `context_compaction_ratio` when the trace distinguishes full carried
  tool/history context from compacted agent state
- optional `energy_j` and `thermal_debt_c_s`

The parser also accepts nested or dotted attribute paths commonly seen in
OpenTelemetry/OpenInference-style exports, including:

- `attributes.openinference.span.kind`
- `attributes.gen_ai.request.model`
- `attributes.llm.token_count.prompt`
- `attributes.llm.token_count.completion`
- `attributes.workflow.family`
- `attributes.session.id`
- `attributes.gpu.pool`
- `attributes.prefix.hash`
- `attributes.kv_cache.hits`
- `attributes.kv_cache.misses`
- `attributes.prefill.duration_ms`
- `attributes.decode.duration_ms`

For a small standalone fixture, see
`data/agent_trace_examples/openinference_trace.json`.

You can run that parser-only fixture with:

```powershell
locality advisor report --source data/agent_trace_examples/openinference_trace.json --out reports/advisor_openinference_example
```

That example intentionally has no joined serving artifact or telemetry DB; it
only verifies trace normalization and workflow-family metrics.

## Import Diagnostics

Every advisor report now includes an `agent_trace_import_diagnostics` block in
`advisor_summary.json` and an `Agent Trace Import Diagnostics` table in
`advisor_summary.md`.

The diagnostic block is source-level, not a recommendation. It reports:

- input format,
- event count and parsed span count,
- canonical fields recognized,
- fields inferred by Locality defaults or timestamp math,
- recommended fields missing from the source,
- alias paths recognized after flattening, such as
  `attributes.openinference.span.kind`.

Use this before interpreting recommendations. If `model_id`, `engine`,
`gpu_pool`, token counts, prefix/cache fields, or timestamps are missing, the
advisor can still produce exploratory rows, but the result should be treated as
an import-quality discussion rather than an infrastructure recommendation.

## Derived Metrics

The advisor now writes these agent-aware fields into `suitability_matrix.csv`:

- `workflow_family`
- `workflow_count`
- `llm_calls_per_workflow`
- `tool_wait_ratio`
- `repeated_prefix_ratio`
- `prefill_decode_ratio`
- `cache_reuse_opportunity`
- `cache_reuse_score`
- `response_cache_hit_ratio`
- `response_cache_duplicate_key_ratio`
- `response_cache_duplicate_observation_count`
- `response_cache_avoided_gpu_call_count`
- `response_cache_dedup_signal`
- `context_raw_history_tokens_estimated`
- `context_compacted_tokens_estimated`
- `context_compaction_saved_tokens_estimated`
- `context_compaction_opportunity_tokens`
- `context_compaction_ratio`
- `context_compaction_signal`
- `session_affinity_value`
- `task_p95_ms`
- `task_p99_ms`
- `joules_per_task`
- `thermal_debt_per_task`

For compatibility with existing scoring, `task_p95_ms`/`task_p99_ms` also feed
the latency metrics, `joules_per_task` feeds the energy metric, and
`thermal_debt_per_task` feeds the thermal metric.

When a trace explicitly marks independent branch execution with
`fanout_variant: "sequential"`, Locality can emit
`agent_parallel_fanout_batching`. That recommendation is intentionally
conservative: it is only a prompt to test releasing known-independent post-tool
branches together, while checking workflow wall time and per-request tail
latency.

When a trace includes repeated `response_cache_key` values with
`response_cache_policy: "baseline"` or little observed `response_cache_hit`,
Locality can emit `agent_response_cache_dedup`. This is for deterministic
classification, routing, validation, or planning subcalls where exact duplicate
payload reuse is safe. Verify it against a no-cache baseline by checking
avoided GPU calls, wall time, and correctness guardrails.

When a trace marks `context_policy: "full-history"` and exposes large
`context_compaction_opportunity_tokens`, Locality can emit
`agent_context_compaction`. This is for agent loops that carry raw prior
tool/history text into later LLM turns even though a bounded state summary would
preserve the needed working memory. Verify it by comparing prompt tokens, TTFT,
latency, and task quality against a compacted-state run.

When matching serving artifacts are loaded in the same source set, agent trace
rows also receive:

- `serving_context_count`
- `serving_goodput_requests_per_sec`
- `serving_useful_tokens_per_sec`
- `serving_p95_latency_ms`
- `serving_p99_latency_ms`
- `serving_p95_ttft_ms`
- `serving_p95_tpot_ms`
- `serving_cache_hit_ratio`
- `serving_context_time_overlap_sec`
- `serving_context_time_overlap_ratio`

The current matcher joins on engine and model labels, with optional GPU-pool
matching when both sides provide it. If both the agent row and serving artifact
provide observed time windows, the matcher rejects non-overlapping artifacts and
records the overlap in the suitability matrix. Windowless benchmark artifacts
still fall back to label-based matching. The advisor does not infer
hypothetical placements.

Serving artifacts can provide time windows with fields such as
`observed_start_time`/`observed_end_time`, `benchmark_start_time`/
`benchmark_end_time`, `window_start_time`/`window_end_time`, or a start/end plus
duration.

Request-level serving traces are supported as read-only context artifacts when
the source is named `serving_requests.jsonl`, `serving_requests.json`,
`vllm_requests.jsonl`, `vllm_requests.json`, `vllm_request_dump.jsonl`,
`vllm_request_dump.json`, `sglang_requests.jsonl`, `sglang_requests.json`,
`sglang_request_dump.jsonl`, `sglang_request_dump.json`,
`request_trace.jsonl`, `request_trace.json`, `request_dump.jsonl`,
`request_dump.json`, `request_log.jsonl`, or `request_log.json`.

Request dumps can be newline-delimited JSON objects, JSON arrays, or JSON
objects containing request lists under `serving_requests`, `requests`,
`request_logs`, `request_trace`, `traces`, `events`, `records`,
`vllm_requests`, `vllm_request_dump`, `sglang_requests`,
`sglang_request_dump`, `request_dump`, `request_log`, or
`benchmark_requests`. Each request event can include:

- `request_id` or `id`
- `engine`, `backend`, `server`, `runtime`, or `gen_ai.system`
- `model`, `model_id`, `model_name`, `served_model`, or
  `gen_ai.request.model`
- `gpu_pool`, `worker_id`, `instance_id`, `node_id`, `replica`, or `pod`
- `arrival_time`, `start_time`, `started_at`, `finished_time`, `end_time`,
  `completed_at`, or exact duration/latency fields
- `ttft_ms`, `time_to_first_token_ms`, or `first_token_latency_ms`
- `tpot_ms`, `inter_token_latency_ms`, or `time_per_output_token_ms`
- `latency_ms`, `e2e_latency_ms`, `request_latency_ms`, or `duration_ms`
- `prompt_tokens`, `num_prompt_tokens`, or `input_tokens`
- `output_tokens`, `completion_tokens`, `generated_tokens`, or
  `num_generated_tokens`
- `prefix_cache_hit`, `prefix_cache_hits`, `prefix_cache_miss`,
  `prefix_cache_misses`, `cache_hit`, or `cache_miss`
- optional `energy_j` and `thermal_debt_c_s`

These request traces become `serving_request_trace` rows and are also preferred
as serving context for matching agent rows when their engine/model/GPU-pool
labels and time windows overlap.

Common native-ish aliases such as `arrival_time`, `finished_at`,
`started_at`, `num_prompt_tokens`, `num_generated_tokens`, `served_model`,
`worker_id`, `instance_id`, `cache_hit`, `cache_miss`, and
`used_prefix_cache` are accepted.

Small safe examples live at:

- `data/agent_trace_examples/vllm_request_dump.json`
- `data/agent_trace_examples/sglang_request_dump.jsonl`

Cache/session event traces are supported when the source is named
`cache_events.jsonl` or `cache_events.json`. JSON objects may also provide a
`cache_events`, `cache_session_events`, `session_events`, `memory_artifact_events`,
or `artifact_events` list.

Supported event types include:

- `SessionOpened`, `SessionBound`, `SessionClosed`
- `ArtifactStored`, `ArtifactMatched`, `ArtifactPromoted`
- `ArtifactEvicted`, `ArtifactTransferred`, `ArtifactRestored`
- `ArtifactPinned`, `ArtifactUnpinned`

Useful cache fields include:

- `timestamp`, `event_type`
- `session_id`, `workflow_id`, `trajectory_id`, `request_id`
- `worker_id`, `node_id`, `gpu_uuid`, `gpu_pool`
- `engine`, `model_id`
- `artifact_type`, `artifact_id`, `prefix_hash`, `parent_hash`, `content_hash`
- `tenant_salt`, `trust_group`
- `residency`, `previous_residency`, `target_residency`
- `bytes`, `latency_ms`, `hit`, `miss`, `reason`

Nested/OpenTelemetry-style attributes are accepted too, including:

- `attributes.event.name`
- `attributes.cache.event`
- `attributes.cache.artifact_id`
- `attributes.cache.artifact_type`
- `attributes.cache.prefix_hash`
- `attributes.cache.parent_hash`
- `attributes.cache.residency`
- `attributes.cache.previous_residency`
- `attributes.cache.target_residency`
- `attributes.cache.bytes`
- `attributes.cache.hit`
- `attributes.cache.miss`
- `attributes.cache.reason`
- `attributes.session.id`
- `attributes.workflow.id`
- `attributes.trajectory.id`
- `attributes.request.id`
- `attributes.worker.id`
- `attributes.gpu.uuid`
- `attributes.gpu.pool`
- `attributes.gen_ai.request.model`
- `attributes.llm.model_name`
- `attributes.engine.name`

Cache events become `cache_events` rows in `advisor_summary.json` and
`suitability_matrix.csv`. The Markdown report adds a `Cache / Session
Diagnostics` table plus `Cache Event Import Diagnostics`.

When `--telemetry-db` is supplied, agent trace rows receive overlapping GPU
window metrics:

- `telemetry_window_sample_count`
- `telemetry_window_max_temp_c`
- `telemetry_window_avg_power_w`
- `telemetry_window_energy_delta_j`
- `telemetry_window_joules_per_task`
- `telemetry_window_throttle_sample_count`
- `telemetry_window_thermal_throttle_sample_count`
- `telemetry_window_power_throttle_sample_count`

The same window metrics are also attached when a source directory contains a
timed DCGM/NVML telemetry artifact. Supported file sources include:

- `dcgm_telemetry.csv`
- `gpu_telemetry.csv`
- `gpu_metrics.csv`
- `nvml_telemetry.csv`
- `nvidia_smi.csv`
- `dcgm_metrics.prom`
- `dcgm_metrics.openmetrics`
- `dcgm_exporter.prom`

CSV aliases include DCGM field names such as `DCGM_FI_DEV_GPU_TEMP`,
`DCGM_FI_DEV_POWER_USAGE`, `DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION`,
`DCGM_FI_DEV_GPU_UTIL`, `DCGM_FI_DEV_FB_USED`, and
`DCGM_FI_DEV_CLOCKS_THROTTLE_REASONS`. OpenMetrics/Prometheus DCGM snapshots are
recognized by `DCGM_FI_DEV_*` metric names. Energy counters named like
`DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION` are normalized from millijoules to
joules.

For examples, see:

- `data/agent_trace_examples/joined_context/dcgm_telemetry.csv`
- `data/advisor_examples/dcgm_metrics.prom`

Cache event rows add these fields to `suitability_matrix.csv`:

- `session_count`
- `artifact_count`
- `cache_event_count`
- `cache_hit_count`, `cache_miss_count`, `cache_hit_ratio`
- `artifact_store_count`, `artifact_match_count`
- `artifact_eviction_count`, `artifact_restore_count`,
  `artifact_transfer_count`
- `artifact_promote_count`, `artifact_pin_count`, `artifact_unpin_count`
- `evictions_per_session`, `restores_per_session`, `transfers_per_session`
- `bytes_transferred`
- `restore_latency_p95_ms`, `transfer_latency_p95_ms`
- `session_bind_count`
- `worker_count`, `gpu_pool_count`
- `session_worker_spread`, `session_gpu_pool_spread`
- `residency_gpu_count`, `residency_cpu_count`, `residency_ssd_count`,
  `residency_remote_count`

## Current Limitations

This is a source parser, not an optimizer. It can rank observed rows when
multiple workflow-family/engine/model/pool combinations are present, but it does
not yet synthesize hypothetical placements or router configs.

The first cache and session-affinity metrics are heuristic. They count repeated
prefix/cache keys, observed cache hit/miss fields, session spread, residency
changes, evictions, restores, and transfer/restore latencies. They do not import
raw KV tensors and they do not prove that a specific LMCache, Mooncake, or engine
policy will improve production behavior without a follow-up experiment.

Thermal and energy fields are optional. If traces do not include task-level
energy or thermal debt, the advisor still parses workload shape but warns about
missing energy/thermal evidence.

## Next Engineering Step

1. Add a small `AgentTraceSpan` normalization model instead of loose dictionaries.
2. Broaden request/cache-level parsing from the current normalized JSONL shape
   to more native vLLM, SGLang, Langfuse, Phoenix, and cache-manager exports.
3. Validate DCGM/NVML telemetry artifacts against real operator exports and add
   any missing field aliases.
4. Split observed rows into current-vs-alternative candidates using explicit
   engine/GPU pool labels.
5. Add recommendation text specific to agent traces:
   session pinning, prefix-cache enablement, prefill/decode split, lower prefill
   concurrency, and hot-pool avoidance.
6. Only after repeated read-only wins, generate human-approved config diffs.
