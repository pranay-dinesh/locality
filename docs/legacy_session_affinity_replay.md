# Historical session-affinity replay

## Scope

This page preserves the bounded scheduler experiment that supports the
session-aware routing statement in the project history. It is deliberately
separate from Locality's current LMCache key-isolation contribution.

The experiment was a controlled replay, not a production deployment or a
multi-GPU benchmark. It used two vLLM worker **processes sharing one NVIDIA
L4**, not two physical GPUs.

## Recorded result

The replay contained 21 requests across five synthetic agent sessions. Against
a round-robin baseline, the session-aware policy produced:

| Metric | Round-robin | Session-aware | Change |
| --- | ---: | ---: | ---: |
| Session worker switches | 16 | 1 | -15 |
| Estimated cold-prefix recomputation | baseline | lower | -40% |

"Cold-prefix recomputation" is a routing-trace estimate: a same-session request
sent to a worker without that session's prior prefix is counted as a cold
recompute opportunity. It is not raw KV-cache telemetry, a measured GPU
throughput result, or a claim about production traffic.

## Implementation and reproduction boundary

The current repository keeps the session-affinity mechanics and test coverage:

- [Modal vLLM probe](../scripts/modal_vllm_session_affinity_probe.py) starts
  two vLLM processes in one L4 container and runs an affinity or round-robin
  policy.
- [Session-affinity runner](../scripts/run_session_affinity_probe.py)
  constructs the synthetic sessions and records the route sequence.
- [Unit tests](../tests/test_session_affinity_probe.py) assert the
  affinity and round-robin worker assignment behavior.
- [Architecture](../architecture.md#policy-replay-path) describes the current
  report-only policy replay boundary.

The public probe defaults may differ from this historical 21-request workload.
A rerun must preserve the recorded request/session shape and start fresh worker
processes for each policy before comparing results.

## Non-claims

Do not use this experiment to claim:

- a multi-GPU scheduler or a production rollout;
- exact engine-level cache hits, evictions, or prefix-cache attribution;
- general latency or throughput improvements beyond the recorded replay;
- a causal hardware-performance result from 21 requests.

The defensible statement is that Locality included a small, session-aware vLLM
routing replay which reduced worker switches and estimated avoidable cold-prefix
recomputation under the stated synthetic workload.
