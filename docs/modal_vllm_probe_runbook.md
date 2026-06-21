# Modal vLLM Packet Probe Runbook

Use this when you want a true Linux GPU/vLLM packet without installing WSL or a
new OS on your laptop.

The Modal runner starts vLLM on a remote Modal L4 GPU, runs GPUalpha's packet
probe inside the same container, captures `nvidia-smi`, validates the packet,
and downloads a zip into local `runs/`.

## 1. Install And Authenticate Modal

From PowerShell in the GPUalpha repo:

```powershell
cd "C:\Users\Pranay Dinesh\Documents\GPUalpha"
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
large cache-locality win. To test whether GPUalpha's repeated-prefix signal maps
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

GPUalpha now carries this into the advisor report when packets include safe
layout metadata. If a trace shows large repeated static context behind
per-step dynamic text, the recommendations table includes
`agent_prompt_layout_canonicalization`, with the estimated repeated tokens that
can be moved into the cacheable prefix.

## What Success Looks Like

The remote logs should show:

- vLLM health check passed,
- `run_agent_packet_probe.py` writing a packet directory,
- `advisor import-check` passing strict readiness,
- a local zip written under `runs/`.

## Cleanup

Modal functions scale down automatically after the run. Check your Modal
dashboard afterward and stop/delete anything unexpected if it remains running.
