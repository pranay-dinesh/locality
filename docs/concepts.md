# Locality Concepts

This guide explains the GPU serving and routing terms used throughout Locality.
It is written for ML and software engineers who understand models and programs,
but may not have operated LLM GPU serving systems before.

## The Serving Stack

### GPU

A GPU is a processor built to run many numeric operations at once. LLM inference
uses large matrix multiplications and attention operations, which fit this kind
of parallel hardware well.

Locality does not implement GPU kernels, compile CUDA, or run model weights by
itself. Locality studies how requests should move across model-serving workers
that already run on GPUs through systems such as vLLM, SGLang, Ollama, or another
OpenAI-compatible server.

### Model Server

A model server is the process that accepts an API request and runs the model.
For example, vLLM may expose an OpenAI-compatible endpoint such as:

```text
http://127.0.0.1:8000/v1/chat/completions
```

When Locality runs as a gateway, the application calls Locality first. Locality
then forwards the request to one of the upstream model servers.

### Worker

A worker is one serving process or instance that can handle model requests. In a
small local test, two workers might mean two vLLM processes on two ports. In a
larger deployment, workers may map to different GPUs, hosts, or replicas.

Locality usually cares about worker-local state rather than physical placement.
If the same prefix is warm on `worker-a`, sending the next related request to
`worker-a` may avoid recomputing some work.

### OpenAI-Compatible

OpenAI-compatible means the server accepts requests shaped like OpenAI's
`/v1/chat/completions` API. This matters because agent frameworks can often point
at a local model server by changing `base_url` and `api_key`, without rewriting
the agent.

Locality uses this compatibility as a narrow integration surface. It is not
trying to become a new model server.

## What Happens During One LLM Request

### Prompt Tokens And Output Tokens

Prompt tokens are the input tokens the model reads. Output tokens are the tokens
the model generates. Long agent prompts often include repeated system messages,
developer instructions, tool schemas, code summaries, retrieved context, and
conversation history.

### Prefill

Prefill is the first stage of inference. The model reads the prompt tokens and
builds attention state. Long prompts make prefill expensive.

Agent workloads often repeat a large stable prefix. If that repeated prefix is
cold on a worker, the worker has to process it again. If the prefix is warm and
reusable, the worker may avoid some of that prefill cost.

### Decode

Decode is the generation stage. The model produces output tokens one at a time
or in small batches. Decode speed is often reported as time per output token.

### TTFT

TTFT means time to first token. It is the delay before streaming begins. TTFT can
rise because of long prefill, cold prefix cache, queueing, overloaded workers, or
slow scheduling.

### TPOT

TPOT means time per output token. It describes decode speed after the first token
has started.

### Latency

Latency is the full request time. TTFT is the first visible wait. TPOT affects
the stream after that. A routing policy can improve TTFT by preserving useful
prefix locality, but it can hurt total latency if it overloads one worker.

## Cache And Locality

### KV Cache

Transformer models store intermediate attention state in a key/value cache,
usually called the KV cache. KV cache is not a normal application cache that
stores final responses. It stores internal model state that can make future
tokens cheaper to process.

If a future request repeats the same prefix on the same worker, the serving
engine may reuse some cached state instead of recomputing it. That reuse is the
reason locality can matter.

### Prefix Cache

Prefix caching is a KV-cache optimization for repeated prompt prefixes. If many
requests begin with the same stable context, a serving engine may be able to
reuse the cached prefix.

Locality does not store prompt text to detect this. It uses sanitized fields such
as prefix hashes, token counts, cache counters, and worker labels.

### Worker-Local Cache

KV cache is usually local to a worker. If `worker-a` has a warm prefix and
`worker-b` does not, routing the next related request to `worker-b` can destroy
the benefit.

This creates the central tradeoff:

- keep related requests near the worker that has useful cache,
- but avoid pinning too much work to one worker forever.

### Response Cache

A response cache stores the final response for a repeated deterministic request.
That is different from KV cache. If a response-cache hit happens, a request may
not need a GPU route at all.

Locality tracks response-cache evidence separately because it changes the
routing decision. A request that can be answered from response cache should not
be used as proof that GPU locality helped.

## Routing Policies

### Round-Robin

Round-robin sends each new routed request to the next worker in order:

```text
request 1 -> worker-a
request 2 -> worker-b
request 3 -> worker-a
request 4 -> worker-b
```

It is simple and usually balances request counts. Its weakness is that related
agent turns can bounce between workers. That can lose prefix-cache reuse.

In Locality language, round-robin is balanced but forgetful.

### Session Affinity

Session affinity keeps a session on the worker it first used:

```text
session A -> worker-a forever
session B -> worker-b forever
session A -> worker-a again
```

It can preserve worker-local cache well. Its weakness is stickiness. If one
"whale" agent has many more turns than the others, the worker holding that agent
can become overloaded while another worker has spare capacity.

In Locality language, session affinity is local but sticky.

### Prefix-Aware Load Fallback

Prefix-aware routing tries to send a request to a worker that has already seen
the same prefix. A load fallback prevents that choice from overloading one
worker too much.

Locality implements `prefix-aware-load-fallback` as an offline replay and
autotune baseline. It is not a live gateway mode today. It exists so locality
leases are compared against a serious known baseline, not only against plain
round-robin.

In Locality language, prefix-aware fallback is the fair prior-art baseline.

### Agent Locality Lease

An agent locality lease keeps a session on a worker for a bounded window while a
safe locality signal is hot. When the lease expires, routing can release the
session and rebalance.

The policy is trying to capture agent phases:

```text
hot phase -> stay near warm prefix
gap or phase change -> release route
next hot phase -> choose again
```

In Locality language, a lease is the measurable middle only if it beats simpler
baselines on the trace.

### `min_prefix_tokens`

`min_prefix_tokens` is a threshold for selective leases. If a request has too
little reusable stable prefix, Locality should not create a lease. This avoids
adding routing stickiness for requests that have little cache value.

The checked-in autotune demo discovers:

```text
phase-locality-lease@250ms/min_prefix=1600
```

That means the offline search found a 250 ms lease useful only for requests with
at least 1600 estimated reusable prefix tokens.

## Locality Metrics

### Session Worker Switches

A session worker switch happens when two routed requests from the same session
go to different workers. Fewer switches usually means better locality. Zero
switches can also mean too much stickiness, so this metric is not enough by
itself.

### Worker Distribution Imbalance

Worker distribution imbalance measures how unevenly routed requests are spread
across workers. A high imbalance means one worker handled much more work than
another.

For example:

```text
worker-a=15, worker-b=6 -> imbalance 9
worker-a=9, worker-b=12 -> imbalance 3
```

Lower imbalance is usually safer, especially when one agent is much heavier than
the rest.

### Worker-Local Prefix Value

Worker-local prefix value is Locality's offline estimate of how many reusable
prefix tokens were preserved by routing related requests to workers that had
already seen the same sanitized prefix key.

It is not a direct dollar cost and not a direct latency measurement. It is a
proxy for "how much prefill work might this policy preserve?"

### Cold Prefix Recompute

Cold prefix recompute is the opposite side of locality value. It estimates how
much reusable prefix had to be processed cold because a request landed on a
worker without that prefix warm.

### Lease Reuse

Lease reuse counts how often a request reused an existing locality lease. It is
useful only with other metrics. A high reuse count can be good if balance stays
healthy. It can be bad if it just means one overloaded session never releases.

## How To Read A Locality Result

Do not ask only "which policy won?" Ask why it won.

Good lease evidence usually looks like this:

- more worker-local prefix value than round-robin,
- lower worker imbalance than static session affinity,
- fewer session worker switches than round-robin,
- no claim that it replaces vLLM, SGLang, Dynamo, or Kubernetes.

Weak lease evidence looks like this:

- the lease ties static affinity exactly,
- there is no reusable prefix signal,
- response-cache hits explain most of the savings,
- the result comes only from a synthetic trace and has no live validation packet.

Locality should recommend the boring policy when the trace does not justify a
lease. That is a feature, not a failure.

