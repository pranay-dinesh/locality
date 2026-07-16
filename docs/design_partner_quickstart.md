# Locality Design-Partner Quickstart

Status: external trial path
Audience: coding-agent, LLM serving, and GPU infra engineers

Locality is a context profiler for self-hosted coding agents.
The current wedge is narrow:

```text
sanitized traces
-> context-waste profile
-> recommendations to cache, compact, clear, keep sticky, or prewarm
-> optional replay / autotune / live validation when the evidence earns it
```

It is not a production autopilot, Kubernetes scheduler, GPU cloud, inference
engine, or replacement for vLLM/SGLang. Treat it as a way to find repeated and
stale context before changing production traffic.

## Five-Minute No-GPU Proof

From a fresh clone:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\locality.exe doctor --skip-endpoints
.venv\Scripts\locality.exe doctor --skip-endpoints --json
```

The JSON form redacts the local hostname by default for safer sharing.

Run the bundled context-waste scan:

```powershell
.venv\Scripts\locality.exe scan --trace data\agent_trace_examples\policy_replay_lab
```

It writes `context_waste_report.json` and `context_waste_report.md` under
`reports\context_waste_scan\`.

To profile live traffic, put Locality in front of an OpenAI-compatible endpoint:

```powershell
.venv\Scripts\locality.exe gateway --target-url http://localhost:8000/v1 --watch
```

Point your coding agent at `http://127.0.0.1:8088/v1`, then summarize the newest
recent trace:

```powershell
.venv\Scripts\locality.exe report --last 1h
```

Run the bundled offline policy demo when you want the deeper validation path:

```powershell
.venv\Scripts\locality.exe demo
```

It writes a report-only policy pack under `.locality\demo\`:

```text
.locality\demo\profile.json
.locality\demo\agent_trace_check.json
.locality\demo\agent_trace_check.md
.locality\demo\policy.yaml
.locality\demo\manifest.json
.locality\demo\replay_results.csv
.locality\demo\report.md
.locality\demo\policy_pack_check.json
.locality\demo\policy_pack_check.md
```

Expected recommendation:

```text
phase-locality-lease@250ms/min_prefix=1600
```

You can also run the current trace-to-pack loop directly:

```powershell
.venv\Scripts\locality.exe trace-check --trace data\agent_trace_examples\policy_replay_lab
.venv\Scripts\locality.exe policy-pack --trace data\agent_trace_examples\policy_replay_lab --out reports\policy_replay_lab_pack
.venv\Scripts\locality.exe policy-pack-check --pack reports\policy_replay_lab_pack
```

The lower-level commands still exist when you want to inspect each stage:

```powershell
.venv\Scripts\locality.exe policy-replay-lab --trace data\agent_trace_examples\policy_replay_lab --out reports\policy_replay_lab_demo
.venv\Scripts\locality.exe policy-autotune --trace data\agent_trace_examples\policy_replay_lab --out reports\policy_autotune_demo
```

The replay/autotune winner should still be:

```text
phase-locality-lease@250ms/min_prefix=1600
```

Package the checked-in Modal validation summary into a proof report:

```powershell
.venv\Scripts\locality.exe agent-locality-proof --evidence data\agent_trace_examples\agent_locality_skewed_proof\agent_locality_lease_comparison_summary.json --out reports\agent_locality_skewed_proof
```

Read:

```text
reports\agent_locality_skewed_proof\agent_locality_skewed_proof.md
```

The headline to verify is:

- static session affinity preserved locality but overloaded the worker that held
  the long-running whale agent,
- round-robin balanced workers but repeatedly destroyed session locality,
- `agent-locality-lease` moved the whale after expiry, then kept the resumed
  phase local.

## What The Current Proof Says

The checked-in skewed validation summary comes from a Modal L4 run with two vLLM
worker processes and `Qwen/Qwen2.5-1.5B-Instruct`:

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
  affinity and ran `1.7%` longer wall-clock than static affinity in this run
  because the whale can move after expiry.

This is worker-local prefix-cache routing evidence, not a physical multi-GPU
claim. The Modal runner starts two vLLM worker processes in one L4 container.

## Optional Live vLLM Validation

If you want to spend cloud time, run the same skewed workload on Modal:

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev,cloud]"
.venv\Scripts\modal.exe setup
.venv\Scripts\modal.exe run scripts\modal_vllm_agent_locality_lease_probe.py --workload-shape skewed-agent --sessions 5 --turns 9 --lease-ms 250 --min-prefix-tokens 1600
```

The runner downloads an evidence zip under `runs\`. Generate a proof report from
that zip:

```powershell
.venv\Scripts\locality.exe agent-locality-proof --evidence runs\<downloaded_zip>.zip --out reports\agent_locality_skewed_proof_live --run-url <modal_run_url>
```

Use live numbers as validation evidence only after checking the generated
`agent_locality_skewed_proof.md` caveat and policy table.

## Bring Your Own Sanitized Trace

For an offline replay, Locality needs sanitized agent trace rows, not prompts.
The most useful fields are:

```text
workflow_id or hash
session_id or hash
span_kind
workflow_family
engine / model / worker or gpu_pool labels
start_time / end_time
prompt_tokens / output_tokens
prefix_hash or cache key hash
cache hit/miss counters when available
agent_locality_* routing counters when exported from the gateway
```

Preflight it first:

```powershell
.venv\Scripts\locality.exe trace-check --trace <sanitized_trace_dir_or_file>
```

Look for `context_phase_evidence` in the check output. A strong trace has
sanitized prefix/cache, phase-shift, prefill/decode, response-cache, or
compaction counters that make AutoLocality policy discovery worth running. A
warning means the trace may still be private and replayable, but it is probably
too thin to justify routing or KV-cache conclusions.

Then generate and validate a report-only policy pack:

```powershell
.venv\Scripts\locality.exe policy-pack --trace <sanitized_trace_dir_or_file> --out reports\partner_policy_pack
.venv\Scripts\locality.exe policy-pack-check --pack reports\partner_policy_pack
.venv\Scripts\locality.exe policy-pack-archive --pack reports\partner_policy_pack --out reports\partner_policy_pack.zip --strict
.venv\Scripts\locality.exe policy-pack-check --pack reports\partner_policy_pack.zip --strict
```

For a fuller advisor packet with serving and telemetry context, follow
[Design-Partner Import Guide](design_partner_import_guide.md):

```powershell
.venv\Scripts\locality.exe advisor import-check --source <sanitized_source_dir> --strict-readiness
```

## Do Not Share

Do not send Locality:

- prompts or completions,
- tool arguments or tool outputs,
- customer text, tenant names, repository names, ticket IDs, or exact user IDs,
- secrets, API keys, credentials, private URLs, or raw logs,
- raw KV tensors or model weights.

Use stable hashes, coarse workflow labels, token counts, timing, routing labels,
and cache hit/miss counters instead.

## Feedback That Helps Most

The best first feedback is not "does this benchmark win?" It is:

- does the lease proof match a routing pain you have seen in agent workloads?
- can your trace system export the safe counters Locality expects?
- which field names or formats should Locality accept next?
- what would make the recommendation packet trustworthy enough to run a
  production shadow test?

The current bar is design-partner evidence and trace compatibility. Production
routing, cluster scheduling, and automatic power control come later only if this
offline loop earns trust.
