# Stale KV Correctness Benchmark

Locality's current breakthrough candidate is not "KV caching is new." It is a
benchmark and evidence contract for a narrower failure mode:

```text
When agent sources mutate, cached KV may still point at old source versions.
The benchmark measures whether that stale reuse becomes a wrong answer, a
fail-closed recompute, or an auditable miss.
```

## Prior-Art Boundary

Active adjacent work already covers large parts of the space:

- vLLM Automatic Prefix Caching reuses KV blocks for identical prompt prefixes:
  <https://docs.vllm.ai/en/latest/design/prefix_caching/>.
- SGLang RadixAttention keeps reusable KV in a radix tree across generation
  calls: <https://arxiv.org/pdf/2312.07104>.
- LMCache turns KV cache into a persistent, multi-tier reuse layer:
  <https://docs.lmcache.ai/>.
- KVShare explores semantic-aware KV sharing and partial recomputation:
  <https://arxiv.org/html/2503.16525v1>.
- SideQuest targets stale tool-response eviction for long-horizon agents:
  <https://arxiv.org/html/2602.22603v1>.
- GroundedCache frames unsafe served rate and false-hit rate for RAG answer
  reuse under document drift: <https://arxiv.org/html/2605.27494v1>.
- TensorRT-LLM's semantic KV-cache RFC lists namespace, stale-donor, and
  fail-closed safety rules: <https://github.com/NVIDIA/TensorRT-LLM/issues/14918>.
- AgentKV-style lifecycle-control work directly overlaps with semantic KV
  provenance and fail-closed freshness contracts:
  <https://openreview.net/forum?id=7QxNireqPQ>.

So the open wedge should stay precise: agent/source mutation traces, stale-KV
failure measurement, conditional false-hit rate, and fail-closed recompute
evidence. Runtime claims only come after real serving traces show the problem.

## Current Metrics

`locality stale-kv-bench` reports per-scenario metrics:

- `stale_answer_rate_percent`: wrong/stale answers over all answer events.
- `conditional_false_hit_rate_percent`: stale cached answers over answer events
  that reported cache hits or used KV blocks.
- `stale_kv_read_count`: cached KV reads whose source versions lagged the
  current source-version table.
- `tokens_at_risk`: cached tokens attached to stale reads.
- `fail_closed_event_count`: runtime outcomes that refused, invalidated, or
  recomputed instead of trusting stale cache.
- `recompute_fraction_percent`: observed repair recompute tokens divided by the
  full-prefill baseline when that evidence exists.

`locality stale-kv-suite` aggregates a directory of scenarios and adds:

- `scenario_failure_rate_percent`
- `suite_stale_answer_rate_percent`
- `suite_conditional_false_hit_rate_percent`
- `suite_tokens_at_risk`
- `suite_fail_closed_event_count`

`locality stale-kv-evidence` checks whether a live trace can support those
metrics before we trust them. It reports coverage for:

- answer provenance;
- cache-hit evidence;
- cache-outcome evidence;
- KV provenance;
- KV token counts;
- recompute evidence;
- timing evidence.

`locality stale-kv-contract` validates the fail-closed freshness contract in
`configs/stale_kv/freshness_contract.yaml`. The contract requires:

- namespace fields that bind reuse to model, tokenizer, adapter, tenant,
  cache generation, source version, position, attention mask, and KV layout;
- source-version, source-mutation, KV-write, and answer events;
- KV write source refs and token counts;
- expected and observed answer source refs;
- cache-hit or cache-outcome evidence;
- fail-closed outcomes for stale, unknown, or incompatible reuse;
- falsifiable kill/prototype thresholds;
- no raw prompt, completion, source, or tool payloads in reports.

## Kill Criteria

Use the benchmark as a hard filter:

- If real vLLM/SGLang/LMCache or hosted OpenAI-compatible traces show stale
  answer rate below `2%` and conditional false-hit rate below `2%` on
  mutating-source agent workloads, kill or sharply narrow the runtime idea.
- If either rate is double digit, build the smallest fail-closed runtime
  contract prototype.
- If stale KV reads are common but stale answers are rare, stay at the profiler
  and observability layer.
- If fail-closed recompute cost is low, do not invent a new framework; document
  the guard and measure adoption pain.

## Evidence Contract

A useful scenario should include sanitized events with:

- source version events for documents, repo files, tool results, or memory;
- KV/cache write events with source refs and token counts;
- source mutation events;
- answer events with expected and observed source refs;
- cache hit or used-KV-block metadata;
- optional fail-closed/recompute outcome and recompute token counts.

Reports must not contain raw prompt text, raw tool output, local absolute paths,
repository names, or secrets. Use hashed source/request labels and sanitized
scenario IDs.

## Live Trace Workflow

1. Capture or synthesize a sanitized mutating-source trace from the target stack.
2. Run `locality stale-kv-evidence --trace <trace>`.
3. If evidence status is `fail`, instrument the missing fields before making
   correctness claims.
4. If evidence status is `warn`, run the suite but treat runtime economics as
   incomplete.
5. Run `locality stale-kv-contract --evidence-check <evidence-check-json>` to
   verify the fail-closed contract boundary.
6. If evidence status is `pass`, run `locality stale-kv-suite --scenarios <trace>`.
7. Apply the kill criteria before building any runtime/framework layer.
