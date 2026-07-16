# Modal vLLM Packet Probe Runbook

Use this when you want a true Linux GPU/vLLM packet without installing WSL or a
new OS on your laptop.

The Modal runner starts vLLM on a remote Modal L4 GPU, runs Locality's packet
probe inside the same container, captures `nvidia-smi`, validates the packet,
and downloads a zip into local `runs/`.

## 1. Install And Authenticate Modal

From PowerShell in the Locality repo:

```powershell
cd "C:\Users\Pranay Dinesh\Documents\Locality"
.venv\Scripts\python.exe -m pip install ".[cloud]"
.venv\Scripts\python.exe -m modal setup
```

`modal setup` opens a browser for authentication. Finish that flow, then come
back to PowerShell.

## 2. Run The Cloud vLLM Probe

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_packet_probe.py
```

The first run builds a container image and downloads
`Qwen/Qwen2.5-1.5B-Instruct`, so expect it to take several minutes.

The script writes a local zip like:

```text
runs/modal_vllm_packet_<timestamp>.zip
```

That zip contains:

```text
runs/modal_vllm_packet_probe_<timestamp>/
  agent_trace.jsonl
  vllm_request_dump.json
  nvidia_smi.csv
  vllm_server.log
reports/modal_vllm_packet_probe_<timestamp>_import/
  evidence_bundle.md
  advisor_report/
```

## Optional Tuning

For a shorter smoke run:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_packet_probe.py --calls 8 --max-tokens 128
```

For lower memory pressure:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_packet_probe.py --max-model-len 2048 --gpu-memory-utilization 0.70
```

## Prefix-Cache Optimization Experiment

The light probe is useful for import validation, but it is too small to show a
large cache-locality win. To test whether Locality's repeated-prefix signal maps
to a real serving improvement, run the same long-prefix workload with vLLM prefix
caching disabled and enabled:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_packet_probe.py --prefix-caching off --static-context-repetitions 48 --max-tokens 128
.venv\Scripts\modal.exe run scripts\modal_vllm_packet_probe.py --prefix-caching on --static-context-repetitions 48 --max-tokens 128
```

The `--static-context-repetitions` flag appends repeated sanitized agent context
blocks to every request. The prompt text is sent to the local vLLM server but is
not stored in `agent_trace.jsonl` or the request dump.

Observed on Modal L4 with `Qwen/Qwen2.5-1.5B-Instruct`, 24 calls, context
repetitions 48:

| Metric | Prefix off | Prefix on | Delta |
|---|---:|---:|---:|
| Median prompt tokens | 2807 | 2807 | 0 |
| Workflow duration | 37.496 s | 34.524 s | -7.9% |
| Warm p50 TTFT | 179.5 ms | 37.6 ms | -79.1% |
| Warm p95 TTFT | 184.8 ms | 42.3 ms | -77.1% |
| Warm p50 latency | 820.8 ms | 687.1 ms | -16.3% |
| Warm p95 latency | 1895.0 ms | 1757.9 ms | -7.2% |
| Useful output tokens/sec | 60.17 | 68.57 | +14.0% |

This is the first useful action test: for long repeated agent context, preserving
prefix-cache locality produces a measurable serving improvement.

## Prompt Layout Optimization Experiment

Once prefix caching is enabled, agent prompt layout matters. The same repeated
context can either be placed before per-step dynamic context, which preserves a
stable cacheable prefix, or after it, which breaks the long shared prefix before
vLLM can reuse it.

Run both layouts with prefix caching enabled:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_packet_probe.py --prefix-caching on --static-context-repetitions 48 --static-context-position dynamic-before-static --max-tokens 128
.venv\Scripts\modal.exe run scripts\modal_vllm_packet_probe.py --prefix-caching on --static-context-repetitions 48 --static-context-position stable-prefix --max-tokens 128
```

`stable-prefix` sends the repeated static agent context before the per-step
dynamic note. `dynamic-before-static` sends the same content but puts the
per-step note first, so each request has a different prefix before the long
static block.

Observed on Modal L4 with `Qwen/Qwen2.5-1.5B-Instruct`, 24 calls, prefix caching
enabled, context repetitions 48:

| Metric | Dynamic before static | Stable prefix | Delta |
|---|---:|---:|---:|
| Median prompt tokens | 2845 | 2845 | 0 |
| Workflow duration | 38.206 s | 32.176 s | -15.8% |
| Warm p50 TTFT | 185.7 ms | 36.2 ms | -80.5% |
| Warm p95 TTFT | 192.4 ms | 39.0 ms | -79.7% |
| Warm p50 latency | 853.2 ms | 643.2 ms | -24.6% |
| Warm p95 latency | 1908.2 ms | 1755.8 ms | -8.0% |
| Useful output tokens/sec | 59.88 | 68.27 | +14.0% |
| Max GPU temperature | 61 C | 57 C | -4 C |

The output token counts differed between the two runs, so TTFT is the cleanest
signal. The useful-token throughput still improved because the stable-prefix
layout removed repeated prefill work from the warm calls.

Locality now carries this into the advisor report when packets include safe
layout metadata. If a trace shows large repeated static context behind
per-step dynamic text, the recommendations table includes
`agent_prompt_layout_canonicalization`, with the estimated repeated tokens that
can be moved into the cacheable prefix.

## Session-Affinity Routing Experiment

The next cache-locality question is whether related agent sessions should stay
on a cache-warm worker instead of being spread across workers. To test this
without installing a new OS, the Modal session-affinity runner starts two vLLM
OpenAI-compatible servers in one remote container and runs the same interleaved
multi-session workload against one routing policy at a time.

Run each policy separately so every run starts with fresh worker-local caches:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_session_affinity_probe.py --policy round-robin --sessions 8 --turns 3 --static-context-repetitions 48 --max-tokens 128 --gpu-memory-utilization 0.40
.venv\Scripts\modal.exe run scripts\modal_vllm_session_affinity_probe.py --policy affinity --sessions 8 --turns 3 --static-context-repetitions 48 --max-tokens 128 --gpu-memory-utilization 0.40
```

`round-robin` intentionally alternates each session's turns across workers, so
a session's stable prefix can be cold on more than one vLLM process. `affinity`
hashes each synthetic session to one worker, so repeated turns for that session
return to the same worker-local prefix cache. The packet includes
`cache_events.jsonl` route observations with
`same_sanitized_prefix_sent_to_same_worker` as the cache signal basis; treat it
as routing/locality evidence, not as a raw engine KV dump.

Each zip contains `session_affinity_summary.json`, `agent_trace.jsonl`,
`cache_events.jsonl`, `vllm_request_dump.json`, `nvidia_smi.csv`, worker logs,
and a strict-readiness import report.

Observed on Modal L4 with two vLLM workers, `Qwen/Qwen2.5-1.5B-Instruct`, 8
sessions, 3 turns/session, context repetitions 48:

| Metric | Round-robin | Affinity | Delta |
|---|---:|---:|---:|
| Worker-local prefix hit ratio | 33.3% | 66.7% | +100.0% |
| Avg workers/session | 2.0 | 1.0 | -50.0% |
| p50 TTFT | 186.2 ms | 36.9 ms | -80.2% |
| p95 TTFT | 236.3 ms | 229.0 ms | -3.1% |
| p50 latency | 556.4 ms | 425.6 ms | -23.5% |
| p95 latency | 572.9 ms | 621.0 ms | +8.4% |
| Workflow duration | 13.542 s | 11.619 s | -14.2% |
| Useful output tokens/sec | 49.84 | 54.05 | +8.4% |

The output token counts differed by about 7%, so treat useful-token throughput
as directional. The clean signal is the route-locality mechanism: affinity
doubled observed worker-local prefix reuse and collapsed median TTFT by avoiding
a second cold prefill for each session.

## Agent Locality Lease Routing Experiment

Static session affinity is useful for cache locality, but it never releases a
session. Agent Locality Leases test a bounded version: reuse a worker while a
session is in a hot cache/locality window, then release it after the lease
expires and let round-robin rebalance.

Run all three policies in one Modal job:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_agent_locality_lease_probe.py --sessions 5 --turns 5 --static-context-repetitions 48 --max-tokens 96 --gpu-memory-utilization 0.40 --lease-ms 300 --lease-hot-burst-turns 3
```

The pause/resume candidate is opt-in so the default job stays at three policy
legs:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_agent_locality_lease_probe.py --policies round-robin,session-affinity,agent-locality-lease,resume-aware-locality-lease --sessions 5 --turns 5 --static-context-repetitions 48 --max-tokens 96 --gpu-memory-utilization 0.40 --lease-ms 300 --lease-hot-burst-turns 3
```

The runner starts two vLLM OpenAI-compatible servers in one remote L4 container,
runs one policy, validates the packet, shuts both workers down, then starts fresh
workers for the next policy. Restarting between policies keeps worker-local
prefix caches from leaking across variants.

The default workload has five sessions and five turns. Each session has a
three-turn hot burst inside the lease window, a synthetic expiry gap, then a
two-turn renewed burst. The expected routing shape is:

- `round-robin`: alternates sessions across workers.
- `session-affinity`: keeps every session on one worker for all turns.
- `agent-locality-lease`: keeps each session on one worker during the hot burst,
  releases after expiry, then creates a new lease on the next selected worker.
- `resume-aware-locality-lease`: after expiry, can route the same session/prefix
  back to a previously seen worker to test post-pause warm-prefix recovery.

The downloaded zip contains per-policy `agent_locality_lease_summary.json`
files, `agent_locality_lease_comparison_summary.json`, worker logs,
`agent_trace.jsonl`, `cache_events.jsonl`, `vllm_request_dump.json`,
`nvidia_smi.csv`, and strict-readiness import reports.

Treat this as worker-local prefix-cache routing evidence. The default Modal
runner uses two vLLM worker processes inside one L4 container, not two physical
GPUs.

Observed on Modal L4 with two vLLM worker processes,
`Qwen/Qwen2.5-1.5B-Instruct`, 5 sessions, 5 turns/session, context repetitions
48, and a 300 ms lease:

| Metric | Round-robin | Session affinity | Agent locality lease |
|---|---:|---:|---:|
| Worker-local prefix hit ratio | 60.0% | 80.0% | 60.0% |
| Session worker switches | 20 | 0 | 5 |
| Avg workers/session | 2.0 | 1.0 | 2.0 |
| Lease new/reused/expired | 0 / 0 / 0 | 0 / 0 / 0 | 10 / 15 / 5 |
| p50 TTFT | 43.0 ms | 38.0 ms | 37.2 ms |
| p95 TTFT | 254.2 ms | 237.4 ms | 230.6 ms |
| Warm p50 TTFT | 38.0 ms | 37.6 ms | 36.5 ms |
| p50 latency | 507.3 ms | 389.6 ms | 415.8 ms |
| p95 latency | 646.3 ms | 568.7 ms | 574.7 ms |
| Workflow duration | 14.567 s | 11.858 s | 11.585 s |
| Useful output tokens/sec | 52.10 | 57.85 | 52.91 |

The lease policy cut session worker switches by `75%` versus round-robin
(`20 -> 5`) and improved p50 TTFT (`43.0 ms -> 37.2 ms`) plus p50 latency
(`507.3 ms -> 415.8 ms`) on this run. Compared with static affinity, it
intentionally gave up permanent stickiness: every session moved once after the
lease expiry, while p50/p95 TTFT stayed roughly comparable. Output token counts
differed (`759`, `686`, and `613`), so token throughput and total duration are
directional; route sequence, lease reuse/expiry counts, and TTFT are the cleaner
signals.

## Connector Sidecar Harness

Use this harness when the thing you want to validate is the external connector
loop rather than a particular routing policy comparison:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_connect_sidecar_harness.py --calls 12 --static-context-repetitions 48
```

The runner starts one vLLM OpenAI-compatible server on Modal L4, starts
`locality connect` as the advisory proxy, sends a sanitized packet probe through
the proxy, then runs:

```text
locality connect-check
locality connect-poll
locality connect-poll-check
locality connect-sidecar --dry-run
locality connect-sidecar-check
locality connect-sidecar-run-check
locality connect-sidecar-run-archive
locality connect-sidecar-run-archive-check
```

The downloaded zip contains:

```text
runs/modal_vllm_connect_sidecar_<timestamp>/
  connect/
  packet_probe/
  locality_connect.log
  vllm_server.log
  modal_connector_sidecar_harness_manifest.json
  modal_connector_sidecar_harness_manifest.md
reports/modal_vllm_connect_sidecar_<timestamp>_connect_check/
reports/modal_vllm_connect_sidecar_<timestamp>_poll/
reports/modal_vllm_connect_sidecar_<timestamp>_sidecar/
reports/modal_vllm_connect_sidecar_<timestamp>_sidecar_plan/
reports/modal_vllm_connect_sidecar_<timestamp>_sidecar_run_check/
reports/modal_vllm_connect_sidecar_<timestamp>_sidecar_run.zip
reports/modal_vllm_connect_sidecar_<timestamp>_sidecar_run_archive_check/
```

This is evidence automation only. The sidecar remains dry-run, dedupes by
`decision_fingerprint`, and records planned or skipped Locality evidence steps.
It does not mutate provider runtime state, KV cache state, production routing,
GPU allocation, or external deployment policy.

Before sharing the downloaded zip, validate the packet:

```powershell
.venv\Scripts\locality.exe connect-sidecar-harness-check --evidence runs\<downloaded_zip>.zip --out reports\modal_connector_sidecar_harness_check --strict
```

The check verifies the harness manifest, manifest artifact labels against the
exact run/report paths implied by the run label, including the real
connect/probe directories and vLLM/connect logs, manifest/plan provider
context, manifest workload/polling shape metadata, required connect/poll/sidecar
artifacts, the provider-neutral sidecar run plan, sidecar run artifacts, the
nested sidecar run archive and archive-check report, dry-run command boundary
with the exact expected step set and no duplicate, unknown, shell-chained, or
credential-like commands, manifest privacy flags, validation statuses, declared
poll/sidecar loop counts against summaries, and raw-text/secret absence in the
JSON summaries. It revalidates the embedded
sidecar plan, replays sidecar run validation, and checks the sidecar run archive
directly, so stale manifest labels, plan-check reports, run-check reports, or
archive-check reports cannot hide a tampered nested packet. It bounds the outer
packet to text evidence plus the single nested sidecar zip, and scans text, CSV,
and log packet members for local paths and secret-like strings.

## Tool-Wait Prefix Prewarm Experiment

Session affinity and prompt layout improve repeated turns, but the first
post-tool turn of a new session can still pay a cold prefill. The prefix-prewarm
probe tests whether an agent can use a tool-wait window to send one tiny
prefix-only request, warming the stable context before the real post-tool call.

Run each variant separately so the server starts from a fresh prefix cache:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_prefix_prewarm_probe.py --variant baseline --sessions 8 --static-context-repetitions 48 --max-tokens 128 --prewarm-max-tokens 4
.venv\Scripts\modal.exe run scripts\modal_vllm_prefix_prewarm_probe.py --variant prewarm --sessions 8 --static-context-repetitions 48 --max-tokens 128 --prewarm-max-tokens 4
```

`baseline` waits for the simulated tool result and then sends the real request
cold. `prewarm` sends a tiny sanitized cache-warming request during the wait
window, then sends the same real post-tool request. The prewarm request does not
store prompt or completion text; the packet marks cache evidence as
`same_sanitized_prefix_prewarmed_before_real_call`.

Observed on Modal L4 with vLLM prefix caching enabled,
`Qwen/Qwen2.5-1.5B-Instruct`, 8 sessions, context repetitions 48, and a 250 ms
tool-wait window:

| Metric | Baseline | Prewarm | Delta |
|---|---:|---:|---:|
| Real-call prefix hit ratio | 0.0% | 100.0% | +100.0 pp |
| Real-call p50 TTFT | 189.7 ms | 35.9 ms | -81.1% |
| Real-call p95 TTFT | 850.4 ms | 38.3 ms | -95.5% |
| Real-call p50 latency | 420.9 ms | 263.6 ms | -37.4% |
| Real-call p95 latency | 1091.9 ms | 266.1 ms | -75.6% |
| Observed workflow duration | 6.203 s | 4.839 s | -22.0% |
| Real output tokens/sec | 24.18 | 29.14 | +20.5% |

Output tokens differed by about 6%, so throughput is directional. The clean
claim is the post-tool latency path: prewarming turns cold first real calls into
cache hits when the prewarm fits inside an existing wait window. Locality emits
`agent_prefix_prewarm_candidate` when a trace has long stable context,
tool-wait windows, and low observed cache reuse.

## Mixed-Prefill Scheduling Probe

Agent workloads often mix long context-building calls with short post-tool
follow-ups. The mixed-prefill probe sends four long-context requests, waits 50
ms, then sends eight short requests to the same vLLM worker. It measures whether
short calls pay long-prefill queue delay.

Run the default server behavior first:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_mixed_prefill_probe.py --scheduler-mode default --long-requests 4 --short-requests 8 --short-delay-sec 0.05 --static-context-repetitions 64 --long-max-tokens 64 --short-max-tokens 32 --gpu-memory-utilization 0.80 --max-num-seqs 16 --warmup-calls 1
```

Then compare explicit chunked prefill. The first tested setting used 512
batched tokens:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_mixed_prefill_probe.py --scheduler-mode chunked-small --long-requests 4 --short-requests 8 --short-delay-sec 0.05 --static-context-repetitions 64 --long-max-tokens 64 --short-max-tokens 32 --gpu-memory-utilization 0.80 --max-num-batched-tokens 512 --max-num-seqs 16 --warmup-calls 1
```

Then test the agent-side dispatch action. This keeps the vLLM server in its
default mode but holds long context-building requests for the same 50 ms window
so short post-tool calls get first-token priority:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_mixed_prefill_probe.py --scheduler-mode default --dispatch-policy short-priority --long-requests 4 --short-requests 8 --short-delay-sec 0.05 --static-context-repetitions 64 --long-max-tokens 64 --short-max-tokens 32 --gpu-memory-utilization 0.80 --max-num-seqs 16 --warmup-calls 1
```

Observed on Modal L4 with vLLM, `Qwen/Qwen2.5-1.5B-Instruct`, prefix caching
disabled, 4 long requests, 8 short requests, context repetitions 64, and a 50
ms short-request delay:

| Variant | Dispatch policy | Max batched tokens | Short p50 TTFT | Short p95 TTFT | Short p50 latency | Short p95 latency | Duration |
|---|---|---:|---:|---:|---:|---:|---:|
| Default | Long-first | server default | 1217.7 ms | 1219.4 ms | 1375.0 ms | 1433.4 ms | 1.539 s |
| Chunked | Long-first | 512 | 1278.1 ms | 1308.7 ms | 1425.3 ms | 1439.7 ms | 1.568 s |
| Chunked | Long-first | 256 | 1757.5 ms | 1786.4 ms | 1887.7 ms | 1919.5 ms | 2.015 s |
| Default rerun | Long-first | server default | 1108.7 ms | 1109.6 ms | 1250.5 ms | 1308.9 ms | 1.415 s |
| Default rerun | Short-priority | server default | 116.2 ms | 120.9 ms | 1202.1 ms | 1225.4 ms | 1.460 s |

The server-side chunked-prefill settings are negative guardrail results for
this workload. The useful action is agent-side short-priority dispatch: a brief
hold on long prefills cut short-followup p50 TTFT by about `89.5%`
(`1108.7 ms -> 116.2 ms`) while total duration moved only about `+3.2%` on the
matched rerun. End-to-end short latency improved modestly because the short
responses still decode in the shared batch; the clean claim is first-token
responsiveness for latency-sensitive post-tool calls. Locality emits
`agent_short_priority_dispatch` when traces mark short followups queued behind
long-prefill work.

## Response-Cache Dedup Probe

Agent workflows sometimes ask identical deterministic subquestions more than
once: classification, routing, validation, checklist extraction, or repeated
planner scoring. Prefix caching can reduce prefill, but it still decodes every
duplicate request. The response-cache probe compares sending every duplicate
subcall to vLLM against serving exact repeated sanitized payloads from an
application-level response cache.

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_response_cache_probe.py --variant baseline --calls 8 --unique-prompts 2 --max-tokens 128 --gpu-memory-utilization 0.80 --max-num-seqs 16
.venv\Scripts\modal.exe run scripts\modal_vllm_response_cache_probe.py --variant response-cache --calls 8 --unique-prompts 2 --max-tokens 128 --gpu-memory-utilization 0.80 --max-num-seqs 16
```

Observed on Modal L4 with vLLM, `Qwen/Qwen2.5-1.5B-Instruct`, prefix caching
enabled, 8 logical calls, and 2 unique sanitized prompts:

| Variant | Logical calls | GPU calls | Cache hits | Avoided GPU calls | Hit ratio | Wall time | GPU prompt tokens | GPU output tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 8 | 8 | 0 | 0 | 0.0% | 4.480 s | 1240 | 264 |
| Response cache | 8 | 2 | 6 | 6 | 75.0% | 1.981 s | 310 | 66 |

This is an application-level optimization rather than a vLLM knob: do not use
it for nondeterministic, user-visible creative generation unless correctness
guardrails allow exact reuse. It is strong for deterministic agent subcalls
where the prompt payload is identical and sanitized. Locality emits
`agent_response_cache_dedup` when traces expose repeated response-cache keys
with little or no response-cache hit rate.

## Context Compaction Probe

Agent loops often carry raw prior tool/history text into every later LLM turn.
That can waste prefill work even when the real task only needs a compact state
summary. The context-compaction probe compares the unsafe-for-performance
pattern, `full-history`, against `compacted`, where the same sanitized history
blocks are represented by bounded state metadata.

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_context_compaction_probe.py --variant full-history --turns 8 --history-blocks 64 --max-tokens 48 --gpu-memory-utilization 0.80 --max-num-seqs 16
.venv\Scripts\modal.exe run scripts\modal_vllm_context_compaction_probe.py --variant compacted --turns 8 --history-blocks 64 --max-tokens 48 --gpu-memory-utilization 0.80 --max-num-seqs 16
```

Both variants use the same vLLM server. The packet records token counts and
safe metadata such as `context_policy`, `raw_history_tokens_estimated`,
`compacted_context_tokens_estimated`, and
`context_compaction_opportunity_tokens`; it does not store prompt text,
completion text, or raw tool outputs. `cache_events.jsonl` is intentionally not
written because this probe observes prompt-shape metadata rather than engine
KV-cache events. Locality emits `agent_context_compaction` when full carried
history creates a large token-saving opportunity.

Observed on Modal L4 with vLLM, `Qwen/Qwen2.5-1.5B-Instruct`, prefix caching
enabled, 8 turns, and 64 carried history blocks:

| Variant | Prompt tokens | Actual history tokens | Output tokens | Wall time | Warm p50 TTFT | Warm p95 latency |
|---|---:|---:|---:|---:|---:|---:|
| Full history | 15,744 | 13,824 | 97 | 3.378 s | 46.1 ms | 208.7 ms |
| Compacted | 1,751 | 376 | 101 | 3.335 s | 31.7 ms | 190.7 ms |

The main win is reduced prompt/prefill work: prompt tokens fell by about
`88.9%`, carried-history tokens by about `97.3%`, warm p50 TTFT by about
`31.1%`, and warm p95 latency by about `8.6%`.

## Decode Acceleration Probe

Once prefix/cache wins remove most TTFT, light agent calls become decode-bound.
The decode acceleration probe compares normal vLLM serving against draft-model
speculative decoding on the same decode-heavy synthetic agent workflow.

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_decode_accel_probe.py --variant baseline --calls 8 --max-tokens 192 --gpu-memory-utilization 0.80
.venv\Scripts\modal.exe run scripts\modal_vllm_decode_accel_probe.py --variant speculative --draft-model Qwen/Qwen2.5-0.5B-Instruct --num-speculative-tokens 4 --calls 8 --max-tokens 192 --gpu-memory-utilization 0.80
```

Observed on Modal L4 with target `Qwen/Qwen2.5-1.5B-Instruct`:

| Variant | p50 TPOT | p50 latency | p95 latency | Wall time | Output tok/s |
|---|---:|---:|---:|---:|---:|
| Baseline | 13.224 ms | 1437.4 ms | 1830.2 ms | 11.377 s | 66.01 |
| Speculative draft | 19.028 ms | 1918.2 ms | 4160.0 ms | 18.400 s | 41.09 |

This is a negative result. The 0.5B draft model made decode slower for this
small target/model/workload combination, so do not promote speculative decoding
without a model-specific acceptance-rate win.

## Parallel Branch Fanout Probe

The stronger decode-side optimization is to release independent post-tool agent
branches together so the serving engine can decode-batch them. This is only
valid when branches are independent and the application cares about workflow
wall time more than each individual request's standalone latency.

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_fanout_batch_probe.py --variant sequential --calls 8 --max-tokens 192 --gpu-memory-utilization 0.80 --max-num-seqs 16
.venv\Scripts\modal.exe run scripts\modal_vllm_fanout_batch_probe.py --variant fanout --calls 8 --max-tokens 192 --batch-window-sec 0.0 --gpu-memory-utilization 0.80 --max-num-seqs 16
.venv\Scripts\modal.exe run scripts\modal_vllm_fanout_batch_probe.py --variant fanout --calls 8 --max-tokens 192 --batch-window-sec 0.0 --fanout-width 4 --gpu-memory-utilization 0.80 --max-num-seqs 16
```

Observed on Modal L4 with vLLM and `Qwen/Qwen2.5-1.5B-Instruct`:

| Variant | Fanout width | Wall time | Output tok/s | p50 TPOT | p50 request latency | p95 request latency |
|---|---:|---:|---:|---:|---:|---:|
| Sequential | 1 | 10.960 s | 68.52 | 13.206 ms | 1438.1 ms | 1886.0 ms |
| Fanout | all 8 | 3.017 s | 241.96 | 13.734 ms | 1913.4 ms | 2719.5 ms |
| Fanout | 4 | 3.742 s | 201.76 | 13.512 ms | 1475.1 ms | 2157.0 ms |
| Fanout | 2 | 6.375 s | 117.65 | 13.398 ms | 1457.4 ms | 2188.1 ms |

Fanout cut workflow wall time by about `72.5%` and raised output-token
throughput by about `253%`. The tradeoff is visible: per-request p50 latency
worsened by about `33%`, so this is not a generic latency optimization. It is
an agent-orchestration optimization for parallel branches.

The bounded-width runs make the knob more practical. Width `4` preserved most
of the wall-time gain (`10.960 s -> 3.742 s`) while reducing the unbounded
fanout p95 request latency from `2719.5 ms` to `2157.0 ms`. Width `2` kept
per-request latency similar to width `4`, but gave up too much workflow
throughput for this workload. Locality emits `agent_parallel_fanout_batching`
when traces explicitly mark independent branches as sequential. The variants
produced slightly different output token counts, so throughput is directional;
wall time and request latency percentiles are the cleanest results.

## What Success Looks Like

The remote logs should show:

- vLLM health check passed,
- `run_agent_packet_probe.py` writing a packet directory,
- `advisor import-check` passing strict readiness,
- a local zip written under `runs/`.

## Cleanup

Modal functions scale down automatically after the run. Check your Modal
dashboard afterward and stop/delete anything unexpected if it remains running.
