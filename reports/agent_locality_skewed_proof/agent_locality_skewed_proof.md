# Agent Locality Lease Skewed Workload Proof

Claim: agent sessions have phases. Static affinity is too sticky; round-robin is too forgetful; locality leases are the measurable middle.

## Evidence

Source: `data/agent_trace_examples/agent_locality_skewed_proof/agent_locality_lease_comparison_summary.json`
Summary member: `data/agent_trace_examples/agent_locality_skewed_proof/agent_locality_lease_comparison_summary.json`

Run URL: https://modal.com/apps/lootcopper/main/ap-XvHxNRSWHyU3lus2gfEEce
Model: `Qwen/Qwen2.5-1.5B-Instruct`
Workload: `skewed-agent`, 5 sessions, 9 turns, one whale agent plus four normal agents
Policy knobs: lease `250` ms, min prefix `1600` tokens, static context repetitions `48`

This Modal runner starts two vLLM worker processes in one L4 container. Treat results as worker-local prefix-cache routing evidence, not a claim about physical multi-GPU placement.

## Headline

Against static session affinity, the lease reduced worker request imbalance by 66.7% and estimated prefill-token imbalance by 66.7%, with p95 latency -25.6% and duration -25.4%.

Against round-robin, the lease cut session worker switches by 93.8% and cold prefix recompute by 40.0%, while preserving a balanced worker split.

## Policy Metrics

| Policy | Worker split | Switches | Max worker share | Prefix hit | Cold recompute | Prefix value | Prefill imbalance | p95 latency | Duration |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `round-robin` | 11 / 10 | 16 | 52.4% | 52.4% | 26730 | 29403 | 2871 | 633.004 ms | 11.138 s |
| `session-affinity` | 15 / 6 | 0 | 71.4% | 76.2% | 13365 | 42768 | 25857 | 830.100 ms | 14.283 s |
| `agent-locality-lease` | 9 / 12 | 1 | 57.1% | 71.4% | 16038 | 40095 | 8622 | 617.199 ms | 10.662 s |

## Lease Behavior

The whale agent under `agent-locality-lease` moved once after expiry: `sess-800d68c991cf` followed `worker-00 x3 -> worker-01 x6`. Normal agents stayed local for their three-turn hot burst.

This is the product behavior to preserve: keep a hot phase near its worker-local prefix cache, then release the route when the phase cools.

## Recommendation

Use `phase-locality-lease@250ms/min_prefix=1600` as the validation-backed routing candidate for skewed agent workloads with reusable safe prefix signal. Keep `round-robin` as the no-locality fallback and keep static session affinity as a baseline, not the default answer.

Tradeoff: the lease accepts +20.0% more cold-prefix recompute than static affinity because the whale can move after expiry. That is the price paid for lower imbalance and better tail latency.

## Reproduce

Run the Modal validation packet:

```powershell
.venv\Scripts\modal.exe run scripts\modal_vllm_agent_locality_lease_probe.py --workload-shape skewed-agent --sessions 5 --turns 9 --lease-ms 250 --min-prefix-tokens 1600
```

Generate this proof report from a checked-in evidence summary or downloaded zip:

```powershell
locality agent-locality-proof --evidence data/agent_trace_examples/agent_locality_skewed_proof/agent_locality_lease_comparison_summary.json --out reports/agent_locality_skewed_proof --run-url https://modal.com/apps/lootcopper/main/ap-XvHxNRSWHyU3lus2gfEEce
```

## Privacy

This proof uses the comparison summary emitted by the validation packet. It stores policy labels, routing counters, latency summaries, token counts, and worker id sequences. It does not include prompts, completions, tool outputs, code, logs, secrets, or customer text.
