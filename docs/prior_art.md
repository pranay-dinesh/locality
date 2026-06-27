# Prior Art And Project Boundaries

Locality is not the first project to notice that KV-cache locality matters.
Cache-aware routing, prefix caching, session affinity, and agent-aware serving
are active areas across open-source systems and research papers.

This page exists so contributors can build from the real state of the field
instead of rediscovering it.

For claim-by-claim source notes and required experiment artifacts, see the
[Prior Art Ledger](research/prior_art_ledger.md).

## Locality's Narrow Lane

Locality aims to be:

```text
an open-source agent runtime optimization lab for self-hosted
OpenAI-compatible inference
```

The workflow is:

```text
sanitized agent trace
-> offline replay / autotune
-> report-only runtime policy pack
-> optional live advisory connector / lightweight gateway validation
```

That is different from building a model server, Kubernetes control plane,
custom CUDA stack, or full distributed serving platform.

`locality connect` extends this lane into live traffic, but only as a dry-run
advisory loop in v1. It observes proxy-visible request shape, prefix hashes,
timings, duplicate subcalls, worker labels, and optional aggregate metrics. It
does not claim exact per-request KV-cache attribution or engine scheduler
control unless a future engine integration supplies that evidence.

## Practical Systems

| System | Relevant Work | Locality Boundary |
|---|---|---|
| [NVIDIA Dynamo](https://docs.nvidia.com/dynamo/user-guides/agents) | Agent hints, backend-specific agent serving guidance, KV-aware routing, SGLang session control, speculative prefill, observability, and replay-oriented tooling. | Dynamo is the closest broad production system. Locality should stay lighter: trace-to-policy lab first, gateway enforcement second. |
| [Ray Serve PrefixCacheAffinityRouter](https://docs.ray.io/en/latest/serve/llm/user-guides/prefix-aware-routing.html) | Routes shared-prefix requests to the same replicas to improve KV-cache reuse. Ray's routing docs also describe load-balance fallback behavior. | Locality treats Ray-style prefix-aware load fallback as a serious offline replay/autotune baseline, not as a strawman. |
| [SGLang Model Gateway](https://github.com/sgl-project/sglang/blob/main/docs/advanced_features/sgl_model_gateway.md) | OpenAI-compatible routing gateway with cache-aware routing and session-affinity support in the SGLang ecosystem. | Locality should not compete as a generic SGLang gateway. It can generate evidence and policy choices that might be tested against SGLang. |
| [AIBrix Gateway Routing](https://aibrix.readthedocs.io/latest/features/gateway-plugins.html) | Prefix-cache routing, prefix-cache plus load-aware Preble-style routing, fairness, and multi-turn conversation support. | AIBrix is cluster/Kubernetes oriented. Locality should be useful before a team adopts a stack like this. |
| [llm-d KV-cache aware routing](https://github.com/llm-d/llm-d-kv-cache) | Pluggable services for KV-cache-aware routing and cross-node cache coordination in vLLM-based serving. | llm-d is infrastructure-heavy compared with a local policy lab. |
| [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/stable/design/prefix_caching/) | Engine-level prefix caching for reusable KV blocks. | Locality does not replace engine prefix caching; it tries to route and profile workloads so engines can benefit from it. |
| [vLLM Production Stack KV-aware routing](https://docs.vllm.ai/projects/production-stack/en/vllm-stack-0.1.5/tutorials/kvaware.html) | Kubernetes-oriented routing that keeps shared-prefix requests near cache-hot instances. | Locality should not become a production-stack clone. |
| [LMCache](https://github.com/LMCache/LMCache) | KV-cache storage, reuse, and offload across serving systems. | LMCache manages KV lifecycle; Locality profiles and recommends runtime policies around agent traces. |
| LiteLLM, Helicone, Portkey, LangSmith Gateway | API unification, provider routing, fallback, observability, redaction, and response or semantic caching. | These are broad gateway/observability tools. Locality should focus on self-hosted runtime efficiency and trace-derived policies. |

## Research Neighbors

These papers and systems are especially relevant:

- **Continuum / CacheTTL**: multi-turn agent serving with TTL-style KV
  retention during tool waits. This is the closest algorithmic neighbor to
  locality leases.
- **KVFlow**: workflow-aware KV management with future-step value and prefetch.
- **PBKV**: prediction-based KV management for dynamic agent workflows.
- **Autellix**: program-aware scheduling for agentic inference.
- **ThunderAgent**: program-aware agentic inference with scheduler and tool
  resource management.
- **SAGA**: workflow-atomic scheduling, session-affinity batching, work
  stealing, and fairness for AI agent inference.
- **AgentServeSim**: hardware-aware simulation for multi-turn LLM agent
  serving.
- **Preble**: distributed prompt scheduling that balances prefix reuse and load.
- **DistServe / Splitwise / Sarathi-Serve / Orca**: foundational serving,
  prefill/decode separation, and batching/scheduling work.

The important lesson: Locality should not claim that workflow-aware or
cache-aware agent serving is undiscovered. It should claim that a small,
local-first, sanitized trace-to-policy workflow is still useful and hackable.

## What Is Commodity

These are not enough to be Locality's whole story:

- OpenAI-compatible proxying
- round-robin routing
- static session affinity
- basic prefix caching
- response caching
- redaction / omit-logs settings
- generic observability dashboards
- provider fallback routing
- Kubernetes deployment templates

Locality can use or interoperate with these ideas, but should not pretend they
are novel.

## What May Still Be Interesting

The promising gap is the combination:

```text
privacy-preserving traces
-> workload profile
-> routing/context policy replay
-> autotuned policy pack
-> rolling live advisory window
-> small live validation packet
-> human-readable tradeoff report
```

That combination is valuable if it helps developers answer:

```text
What runtime policy should my self-hosted agent stack use,
and what is the evidence?
```

## Contribution Rule

When adding a new policy, benchmark, or claim:

1. Name the closest prior art.
2. Add a baseline that resembles it when practical.
3. Explain what Locality does differently.
4. Include a failure case.
5. Keep the public claim evidence-bound.

