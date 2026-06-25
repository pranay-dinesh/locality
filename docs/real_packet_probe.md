# Real Packet Probe

Use `locality-packet-probe` to create the next practical external validation
packet from a local OpenAI-compatible vLLM, SGLang, or Ollama server. The
legacy `scripts/run_agent_packet_probe.py` wrapper is kept for repo-local
compatibility.

The probe is read-only. It sends a tiny synthetic agent workflow to the serving
endpoint, streams responses, measures request timing, and writes sanitized
Locality import artifacts. It does not store raw prompts, completions, tool
outputs, customer data, secrets, routing decisions, Kubernetes state, or power
control actions.

## Start vLLM

```powershell
vllm serve Qwen/Qwen2.5-1.5B-Instruct --host 0.0.0.0 --port 8000 --generation-config vllm --enable-prefix-caching
```

The probe defaults to `http://127.0.0.1:8000/v1` and model
`Qwen/Qwen2.5-1.5B-Instruct`.

## Run The Probe

```powershell
.venv\Scripts\locality-packet-probe.exe
```

The default output directory is:

```text
runs/agent_packet_probe_<timestamp>/
```

For SGLang:

```powershell
.venv\Scripts\locality-packet-probe.exe --engine sglang --base-url http://127.0.0.1:30000/v1
```

For Ollama on Windows:

```powershell
ollama pull qwen2.5-coder:1.5b
.venv\Scripts\locality-packet-probe.exe --engine ollama --capture-nvidia-smi
```

For a longer local 5060 pressure run:

```powershell
.venv\Scripts\locality-packet-probe.exe --engine ollama --scenario coding-agent --calls 24 --max-tokens 256 --tool-wait-sec 2 --wait-every 4 --repeat-prefix-heavy --capture-nvidia-smi
```

For a cache-sensitive long-prefix vLLM run:

```powershell
.venv\Scripts\locality-packet-probe.exe --engine vllm --scenario coding-agent --calls 24 --max-tokens 128 --tool-wait-sec 2 --wait-every 4 --repeat-prefix-heavy --static-context-repetitions 48 --capture-nvidia-smi
```

`--static-context-repetitions` appends repeated sanitized context blocks to every
request. The prompt text is sent to the local server but is not stored in
Locality's output artifacts. Use it when validating prefix-cache or session
locality recommendations; keep it at `0` for a light smoke packet.

Use `--static-context-position stable-prefix` to place repeated static context
before per-step dynamic context, which is the cache-friendly layout. Use
`--static-context-position dynamic-before-static` to run a cache-hostile
comparison with the same content and token count. This is useful when validating
whether an agent framework is accidentally putting request-specific state before
large shared instructions, policies, or retrieved context.

The probe records only safe prompt-layout metadata in `agent_trace.jsonl`:
`static_context_position`, `static_context_tokens_estimated`, and
`cacheable_prefix_tokens_estimated`. Locality uses those fields to emit
`agent_prompt_layout_canonicalization` when a packet shows large repeated static
context that could be moved into the cacheable prefix.

If you already have two OpenAI-compatible endpoints running, use
`scripts/run_session_affinity_probe.py` to compare worker-local cache affinity
against round-robin routing:

```powershell
.venv\Scripts\python.exe scripts\run_session_affinity_probe.py --base-urls http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1 --policy affinity --sessions 8 --turns 3 --static-context-repetitions 48
```

Run the same command with `--policy round-robin` in a fresh server/cache state
to make the comparison. The script writes `cache_events.jsonl` route
observations, a request dump, an agent trace, and `session_affinity_summary.json`
without storing raw prompts or completions.

To test prefix prewarming during tool waits on one endpoint:

```powershell
.venv\Scripts\python.exe scripts\run_prefix_prewarm_probe.py --base-url http://127.0.0.1:8000/v1 --variant prewarm --sessions 8 --static-context-repetitions 48 --prewarm-max-tokens 4
```

Run the same command with `--variant baseline` from a fresh server/cache state.
The prewarm variant sends a tiny sanitized prefix-only request during each
simulated tool wait, then measures the next real post-tool call. Locality uses
the resulting cache/session evidence to emit `agent_prefix_prewarm_candidate`
when long stable context and tool waits exist but real calls are still cold.

To test mixed-prefill queue interference on one endpoint:

```powershell
.venv\Scripts\python.exe scripts\run_mixed_prefill_probe.py --base-url http://127.0.0.1:8000/v1 --scheduler-variant default --long-requests 4 --short-requests 8 --short-delay-sec 0.05 --static-context-repetitions 64 --long-max-tokens 64 --short-max-tokens 32 --capture-nvidia-smi
.venv\Scripts\python.exe scripts\run_mixed_prefill_probe.py --base-url http://127.0.0.1:8000/v1 --scheduler-variant default --dispatch-policy short-priority --long-requests 4 --short-requests 8 --short-delay-sec 0.05 --static-context-repetitions 64 --long-max-tokens 64 --short-max-tokens 32 --capture-nvidia-smi
```

The script sends long-context requests and then short post-tool requests while
the long prefills are still in flight. Use `--dispatch-policy short-priority`
to hold long prefills briefly and release short post-tool calls first. It writes
`mixed_prefill_summary.json` with separate TTFT and latency percentiles for
`long-prefill` and `short-followup` request classes. Locality emits
`agent_short_priority_dispatch` when traces show short followups queued behind
long-prefill work. It intentionally skips `cache_events.jsonl`: the
OpenAI-compatible stream proves request timing and prompt shape, but not
server-side KV artifact residency or hit/miss events.

To test decode-heavy agent calls on one endpoint:

```powershell
.venv\Scripts\python.exe scripts\run_decode_accel_probe.py --base-url http://127.0.0.1:8000/v1 --variant baseline --calls 8 --max-tokens 192 --capture-nvidia-smi
```

This writes `decode_accel_summary.json` with p50/p95 TTFT, TPOT, latency, and
output-token throughput. Use it when comparing decode-side server variants such
as speculative decoding; do not assume speculative decoding helps without a
matching baseline.

To test independent post-tool branch batching:

```powershell
.venv\Scripts\python.exe scripts\run_fanout_batch_probe.py --base-url http://127.0.0.1:8000/v1 --variant sequential --calls 8 --max-tokens 192
.venv\Scripts\python.exe scripts\run_fanout_batch_probe.py --base-url http://127.0.0.1:8000/v1 --variant fanout --calls 8 --max-tokens 192 --batch-window-sec 0.0
.venv\Scripts\python.exe scripts\run_fanout_batch_probe.py --base-url http://127.0.0.1:8000/v1 --variant fanout --calls 8 --max-tokens 192 --batch-window-sec 0.0 --fanout-width 4
```

`fanout` releases independent LLM calls together after a simulated tool wait.
Use `--fanout-width` to cap how many calls are released at once; `0` means all
calls. The summary separates workflow wall time from per-request latency so the
tradeoff is visible. Locality emits `agent_parallel_fanout_batching` only when
the trace explicitly marks independent branches as sequential.

To test response-cache deduplication for deterministic repeated subcalls:

```powershell
.venv\Scripts\python.exe scripts\run_response_cache_probe.py --base-url http://127.0.0.1:8000/v1 --variant baseline --calls 8 --unique-prompts 2 --max-tokens 128 --capture-nvidia-smi
.venv\Scripts\python.exe scripts\run_response_cache_probe.py --base-url http://127.0.0.1:8000/v1 --variant response-cache --calls 8 --unique-prompts 2 --max-tokens 128 --capture-nvidia-smi
```

The response-cache variant sends only the first occurrence of each identical
sanitized prompt payload to the GPU and records later exact duplicates as
application response-cache hits. It writes `response_cache_summary.json` and,
when hits occur, `cache_events.jsonl` with safe `agent_response_cache_entry`
metadata. Locality emits `agent_response_cache_dedup` when a baseline trace
shows repeated response-cache keys with little or no hit rate.

To test context compaction for carried agent history:

```powershell
.venv\Scripts\python.exe scripts\run_context_compaction_probe.py --base-url http://127.0.0.1:8000/v1 --variant full-history --turns 8 --history-blocks 64 --max-tokens 48 --capture-nvidia-smi
.venv\Scripts\python.exe scripts\run_context_compaction_probe.py --base-url http://127.0.0.1:8000/v1 --variant compacted --turns 8 --history-blocks 64 --max-tokens 48 --capture-nvidia-smi
```

`full-history` carries growing sanitized prior-turn history blocks through each
LLM call. `compacted` replaces those blocks with bounded state metadata. The
script writes `context_compaction_summary.json`, `agent_trace.jsonl`, and the
engine request dump. It skips `cache_events.jsonl` because the observation is
prompt-shape and token-count evidence, not a real KV-cache event. Locality
emits `agent_context_compaction` when the full-history trace shows a large
token-saving opportunity.

To capture local NVIDIA telemetry at the same time:

```powershell
.venv\Scripts\locality-packet-probe.exe --capture-nvidia-smi
```

If `nvidia-smi` is not installed or not on `PATH`, the probe continues and
prints a warning.

## What It Writes

For vLLM:

```text
runs/agent_packet_probe_<timestamp>/
  agent_trace.jsonl
  vllm_request_dump.json
  nvidia_smi.csv                 # only with --capture-nvidia-smi
```

For SGLang:

```text
runs/agent_packet_probe_<timestamp>/
  agent_trace.jsonl
  sglang_request_dump.jsonl
  nvidia_smi.csv                 # only with --capture-nvidia-smi
```

For Ollama or another generic OpenAI-compatible server:

```text
runs/agent_packet_probe_<timestamp>/
  agent_trace.jsonl
  request_dump.jsonl
  nvidia_smi.csv                 # only with --capture-nvidia-smi
```

The default smoke workflow makes six streamed LLM calls with the same static
system/developer context and two simulated tool waits. The `coding-agent`
scenario defaults to 24 streamed calls and periodic simulated tool waits for a
longer local pressure run. Request rows include start/end timestamps, TTFT,
rough TPOT, latency, token counts from streaming usage when available, and
estimates otherwise.

The script does not write `cache_events.jsonl` by default. The OpenAI-compatible
streaming API shows that the same prefix was sent repeatedly, but it does not
prove server-side KV artifact hits, restores, transfers, residency, or evictions.
The request dump therefore labels cache evidence as
`repeated_static_context_observed`; treat it as an input-shape signal, not a
verified engine cache trace.

Each successful run writes a compact summary for quick inspection:

```text
runs/agent_packet_probe_<timestamp>/packet_summary.json
```

The summary contains request counts, worker count, p50/p95 latency and prefill
timings, token totals, repeated-prefix signal counts, telemetry-file presence,
and privacy flags. It does not contain prompts, completions, or tool outputs.

## Validate The Packet

At the end of a successful run, the script prints the exact validation and
handoff commands:

```powershell
.venv\Scripts\locality.exe trace-check --trace runs\agent_packet_probe_<timestamp> --out reports\agent_packet_probe_<timestamp>_trace_check
.venv\Scripts\locality.exe policy-pack --trace runs\agent_packet_probe_<timestamp> --out reports\agent_packet_probe_<timestamp>_policy_pack
.venv\Scripts\locality.exe policy-pack-check --pack reports\agent_packet_probe_<timestamp>_policy_pack
.venv\Scripts\locality.exe policy-pack-archive --pack reports\agent_packet_probe_<timestamp>_policy_pack --out reports\agent_packet_probe_<timestamp>_policy_pack.zip
.venv\Scripts\locality.exe policy-pack-check --pack reports\agent_packet_probe_<timestamp>_policy_pack.zip --out reports\agent_packet_probe_<timestamp>_policy_pack_zip_check
```

Run those commands from the repo root. Start with:

```text
reports/agent_packet_probe_<timestamp>_trace_check/agent_trace_check.md
reports/agent_packet_probe_<timestamp>_policy_pack/report.md
reports/agent_packet_probe_<timestamp>_policy_pack_zip_check/policy_pack_check.md
```

Single-endpoint probes, especially Ollama smoke tests, should validate capture,
sanitization, latency, and optional GPU telemetry. They usually should not
produce a routing recommendation because Locality only observed one logical
worker. In that case, `trace-check` and `policy-pack-check` warn about routing
strength and the policy pack should say `routing.policy: no-routing-change`.

Warnings about missing GPU telemetry are expected unless
`--capture-nvidia-smi` produced timed samples that overlap the agent workflow.
