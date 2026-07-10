# GPU LLM optimization search: candidate kill ledger

Research snapshot: 2026-07-09. This is a falsification ledger, not an idea list. A candidate is killed when an upstream implementation, paper, open PR, or one-line/manual configuration supplies the same mechanism; when its advantage disappears against the strongest tuned baseline; or when two bounded implementation attempts fail to produce a 5% isolated signal. “Survives” below means only that the next bounded experiment is justified. It does not imply novelty or the 20% graduation gate.

## Source snapshot

The code search used these repository states. Links are to immutable commits rather than moving documentation where possible.

| Project | Audited revision | Most relevant existing mechanism |
|---|---|---|
| [vLLM](https://github.com/vllm-project/vllm/commit/766469a4c460043ae52cda19b1c52f0dc87e555c) | `766469a4c460043ae52cda19b1c52f0dc87e555c` | attention-backend selection, chunked prefill, compilation/CUDA-graph capture sizes, quantized kernels |
| [SGLang](https://github.com/sgl-project/sglang/commit/8d0fd341507710d628bf3e05d88ae87253970b78) | `8d0fd341507710d628bf3e05d88ae87253970b78` | phase-specific attention backends, adaptive speculation, chunking, MoE/GEMM tuning |
| [llama.cpp](https://github.com/ggml-org/llama.cpp/commit/049326a00025d00b08cc188ed716b681e984a3f8) | `049326a00025d00b08cc188ed716b681e984a3f8` | backend/device selection, automatic fit, layer/tensor split |
| [FlashInfer](https://github.com/flashinfer-ai/flashinfer/commit/38f9ba9e982b74255b932cb007242e7d6ddfd9dc) | `38f9ba9e982b74255b932cb007242e7d6ddfd9dc` | planned attention, split-KV, POD attention, specialized GEMM/MoE paths |
| [FlashAttention](https://github.com/Dao-AILab/flash-attention/commit/5835c733e7e9c07606b045255768e8a7e9e851bd) | `5835c733e7e9c07606b045255768e8a7e9e851bd` | dense GQA through SM121 and an SM120 Pack-GQA implementation |
| [Triton](https://github.com/triton-lang/triton/commit/ecb3a7bb6901889f07de2373db4dfb199ee5d804) | audit record `8c8f04`; fresh exact HEAD `ecb3a7bb6901889f07de2373db4dfb199ee5d804` | [`triton.autotune`](https://triton-lang.org/main/python-api/generated/triton.autotune.html) and cached shape-keyed configuration search |
| [CUTLASS](https://github.com/NVIDIA/cutlass/commit/e6233cbac5d7c7a865c19c91cd684ceece19513c) | `e6233cbac5d7c7a865c19c91cd684ceece19513c` | [`cutlass_profiler`](https://github.com/NVIDIA/cutlass/blob/e6233cbac5d7c7a865c19c91cd684ceece19513c/tools/profiler/README.md) and architecture/layout-specific kernels |
| [PyTorch](https://github.com/pytorch/pytorch/commit/28bfafdc5e8ee4fa4dbea6dc92947d1dfb5bde35) | `28bfafdc5e8ee4fa4dbea6dc92947d1dfb5bde35` | SDPA eligibility checks, ordered backend priority, and the public `sdpa_kernel` override |
| [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM/commit/8e7b98c09b4c9470dba7cc8118de66fbcab87f00) | `8e7b98c09b4c9470dba7cc8118de66fbcab87f00` | kernel autotuning, attention/MoE backend choice, graph padding and capture grids |

The seven-character Triton value in the original audit record no longer resolved through GitHub on 2026-07-09, so it cannot honestly be presented as an exact immutable revision. The fresh full HEAD is recorded to close that reproducibility gap; conclusions here rely only on the stable, documented autotuning mechanism.

## Disposition summary

| # | Candidate | Disposition | Decisive reason |
|---:|---|---|---|
| 1 | SafeTune / SM120 GQA SDPA guard | **Killed as an optimizer; retain the profiler concept** | A real wheel-specific cliff exists, but the public manual policy is faster, cuDNN cold plans reverse short/dynamic workloads, and Linux/7B transfer is null. |
| 2 | Grammar-aware partial LM head | **Killed** | Qwenium PR #13 and NanoSpec independently implement the same exact active-vocabulary projection. |
| 3 | Adaptive split-KV attention planning | **Killed as a thesis** | FlashInfer already plans split-KV by shapes and exposes the relevant controls. |
| 4 | Shape-aware quantized GEMM/MoE dispatch | **Killed as a thesis** | CUTLASS, Triton, FlashInfer, vLLM, SGLang, and TensorRT-LLM already profile or dispatch these shape/SKU-specific paths. |
| 5 | Adaptive speculative verification length | **Killed** | SGLang has shipped adaptive speculative steps and has an explicit cost-aware roadmap; several papers match the mechanism. |
| 6 | Online chunked-prefill controller | **Killed** | Sarathi/Sarathi-Serve and upstream serving knobs are direct matches. |
| 7 | Workload-aware CUDA-graph boundary tuner | **Killed as an optimization; retained as tooling concept** | vLLM and TensorRT-LLM already expose and discuss capture grids, padding, lazy capture, and break-even trade-offs. |
| 8 | Ragged-batch attention packer | **Killed** | PackInfer directly targets compute- and I/O-aware packing of heterogeneous sequence lengths. |
| 9 | Prefill/decode kernel overlap | **Killed** | POD-Attention and NanoFlow are direct, stronger implementations. |
| 10 | Heterogeneous consumer-GPU placement tuner | **Killed for this search** | llama.cpp exposes the manual policy; current heterogeneous-serving work already optimizes placement. No matching hardware pair was available for a cheap novelty test. |
| 11 | SLO-aware GPU clock/DVFS controller | **Killed** | EcoInfer is a direct LLM-serving implementation; Zeus establishes the recurring-job energy search pattern. |

## 1. SafeTune: correctness-guarded runtime dispatch, narrowed to SM120 GQA SDPA

- **Observed bottleneck.** On an RTX 5060 (SM120), the Windows PyTorch 2.11 wheel had no usable FlashAttention SDPA kernel. Default SDPA therefore fell through to math for dense causal GQA even though cuDNN was valid. On repeated fixed causal prefills, the implemented warm-plan guard reduced host latency by 57.3%, 82.2%, and 95.4% at 128, 512, and 2,048 tokens. A zero-Python-overhead static priority arm was 9.5–109.9% faster than the guard; in the fresh-process public-context experiment, the guard was 6.3–130.6% slower in steady state. Monotonically growing KV traces made the cuDNN policy 608–1,471% slower over 30 requests because each unseen shape paid plan construction; estimated break-even was 293–1,365 requests. This is a wheel-specific dispatch and amortization cliff, not a universal backend ranking.
- **Proposed mechanism.** A conservative eager-only guard promotes cuDNN after Flash/Efficient only for CUDA SM120, cuDNN >= 9.15.1, FP16/BF16, inference, dropout-free, mask-free, square causal GQA, head dimension <=128 and divisible by eight, compatible strides, the untouched default priority, and an explicit `plan_is_warm` promise. Dynamic decode shapes are deliberately excluded.
- **Expected benefit.** Recover the fixed-shape latency/energy loss on the affected Windows wheel after enough exact-shape reuse. In practice the Python wrapper was not cost-free on rejected paths, and the same public manual policy delivered the fast backend with less steady-state overhead.
- **Strongest existing baseline.** Upstream PyTorch with all eligible backends plus a correctly tuned public [`sdpa_kernel(..., set_priority=True)`](https://github.com/pytorch/pytorch/blob/28bfafdc5e8ee4fa4dbea6dc92947d1dfb5bde35/torch/nn/attention/__init__.py) order. SGLang also supports [different prefill and decode backends](https://github.com/sgl-project/sglang/blob/8d0fd341507710d628bf3e05d88ae87253970b78/docs/advanced_features/attention_backend.md).
- **Simplest manual equivalent.** Wrap the call in `sdpa_kernel([FLASH_ATTENTION, EFFICIENT_ATTENTION, CUDNN_ATTENTION, MATH], set_priority=True)`, or put cuDNN first on the measured Windows build.
- **Nearest prior art.** PyTorch’s SDPA eligibility/priority dispatcher and manual API; FlashInfer’s architecture/shape-aware backend selection; FlashAttention’s [SM120 Pack-GQA commit](https://github.com/Dao-AILab/flash-attention/commit/5835c733e7e9c07606b045255768e8a7e9e851bd); SGLang hybrid attention. PyTorch also has an open [variable-sequence cuDNN compilation issue](https://github.com/pytorch/pytorch/issues/154602).
- **Weakest novelty claim.** Only the negative policy is potentially differentiating: detect one missed SM120/wheel combination, require warm-plan evidence, and refuse unsafe/dynamic shapes. Backend benchmarking or parameter search itself is not novel.
- **Fastest novelty kill test.** Demonstrate that the public context manager plus one hardware check reproduces every selected call. It does; the broad SafeTune novelty claim is killed.
- **Fastest performance kill test.** Randomize upstream/manual/guard over fixed and first-seen growing shapes, three processes and 30 requests, then repeat on Linux and an older GPU. The kill fired: L4 already selected Flash and the guard added 1–25% synthetic host overhead; pinned Qwen2.5-7B showed no measurable TTFT, ITL, E2E, GPU-time, energy, or goodput advantage for any alternate static order. RTX PRO 6000 was unavailable because the Modal account lacked a payment method.
- **Correctness risk.** Mask semantics, bottom-right speculative masks, dropout/autograd, noncontiguous layouts, backend numerical drift, hidden global backend state, `torch.compile` graph breaks, thread races, and unbounded plan-cache cost. These are why the current guard is narrow and diagnostic rather than a transparent global patch.
- **Likely $5 product form.** A one-command compatibility profiler that detects missing/slow attention paths, measures cold and warm break-even, verifies outputs, and emits a public-API recommendation. Users provide the GPU.
- **Current disposition.** **No-go as an optimizer and no breakthrough.** Keep the code as a diagnostic/upstream-reproducer and retain only the compatibility-profiler product concept. Any recommendation must be emitted as an explicit public-API policy after cold/warm break-even and correctness tests; do not transparently wrap every SDPA call.

## 2. Grammar-aware exact partial LM-head projection

- **Observed bottleneck.** Structured decoding often permits a tiny token set, yet a dense LM head still computes all vocabulary logits and a grammar engine masks most of them. The cost is plausible for large vocabularies, but the local implementation was stopped before expensive GPU validation after an exact prior-art match.
- **Proposed mechanism.** Obtain the exact valid-token set before projection, gather those LM-head rows, compute only active logits, scatter or sample in the compact space, and fall back to dense projection above a measured active-vocabulary threshold.
- **Expected benefit.** Reduce LM-head FLOPs and memory traffic roughly with active-vocabulary fraction when grammar enumeration and gather costs remain small.
- **Strongest existing baseline.** Qwenium’s merged implementation and NanoSpec, compared with SGLang/XGrammar compressed-FSM and jump-forward decoding rather than an untuned dense loop.
- **Simplest manual equivalent.** `F.linear(hidden, lm_head.weight[allowed_ids])` followed by an index remap, with dense fallback.
- **Nearest prior art.** [Qwenium PR #13](https://github.com/rye-001/Qwenium/pull/13), merged as [`dea556448d6466f5b389de49d2478ac60f1a97bf`](https://github.com/rye-001/Qwenium/commit/dea556448d6466f5b389de49d2478ac60f1a97bf), gathers valid rows before the forward pass, uses a `k < V/8` fallback, includes byte-identical differential tests, and reported grammar enumeration dominating any token/s gain. [NanoSpec (arXiv:2605.26444)](https://arxiv.org/abs/2605.26444) uses an exact dynamic active vocabulary with preallocated gather/overlap. [SGLang](https://arxiv.org/abs/2312.07104) already uses compressed FSMs and jump-forward decoding.
- **Weakest novelty claim.** None remained for exact active-row projection; only an implementation-specific integration or a faster valid-token enumerator could be new.
- **Fastest novelty kill test.** Compare the algorithm, fallback rule, and correctness contract with Qwenium PR #13. It is a direct match.
- **Fastest performance kill test.** Time grammar enumeration, row gather, projection, remap, and end-to-end token latency separately across active-set sizes; if non-projection overhead dominates or two integrations miss 5%, stop.
- **Correctness risk.** Omitted valid tokens, tokenizer/grammar state races, logits processors that need the full vocabulary, tied/sharded heads, sampling normalization, and numerical/tie differences.
- **Likely $5 product form.** A structured-output compatibility profiler that reports whether projection or grammar-state work dominates; not a defensible optimizer by itself.
- **Current disposition.** **Killed before GPU spend** by exact code and paper matches plus Qwenium’s negative end-to-end result.

## 3. Shape- and workload-aware split-KV attention planner

- **Observed bottleneck.** Long-context decode reads a large KV cache with little query work. Too few KV splits underfill SMs; too many add partial-output reduction, workspace, and launch overhead. This search saw the expected KV-length scaling but did not establish an independent end-to-end signal before the prior-art kill.
- **Proposed mechanism.** Select split count/tile size by GPU, head geometry, batch, KV length, determinism requirement, and available workspace; cache only correctness-equivalent plans.
- **Expected benefit.** Remove occupancy cliffs at long context without taxing short decode or CUDA-graph paths.
- **Strongest existing baseline.** FlashInfer’s planned paged attention and SGLang’s FlashInfer backend with split-tile and deterministic controls, not a fixed arbitrary split count.
- **Simplest manual equivalent.** Sweep the exposed decode/prefill split tile or split-count setting for the target shapes and pin the winner.
- **Nearest prior art.** [FlashInfer](https://github.com/flashinfer-ai/flashinfer/tree/38f9ba9e982b74255b932cb007242e7d6ddfd9dc) has a plan/run API and split-KV machinery; [SGLang’s backend](https://github.com/sgl-project/sglang/blob/8d0fd341507710d628bf3e05d88ae87253970b78/python/sglang/srt/layers/attention/flashinfer_backend.py) exposes split tile sizes and disables unsafe graph/split combinations.
- **Weakest novelty claim.** A cross-runtime safety and regression layer might be useful, but selection of a split-KV configuration from shapes is already known.
- **Fastest novelty kill test.** Map every proposed feature/key to FlashInfer planner inputs and SGLang environment controls. The core mapping is complete.
- **Fastest performance kill test.** Compare upstream planner, best manual split, and proposed cache on short/long KV and ragged batches; require >5% beyond the manual best twice.
- **Correctness risk.** Nondeterministic reductions, insufficient workspace, graph-capture incompatibility, numerical accumulation order, and stale plans after driver/library changes.
- **Likely $5 product form.** A kernel-plan cache inspector and regression checker, not a new kernel planner.
- **Current disposition.** **Killed as a novel optimization.** No reason to spend Modal budget without a new mechanism beyond the upstream planner.

## 4. Quantized GEMM/MoE shape-cliff dispatcher

- **Observed bottleneck.** Quantized linear and MoE performance changes sharply with token count, hidden size, expert fan-out, group size, layout, repack state, and GPU architecture. Small decode batches can lose to launch/reduction overhead while prefill favors tensor-core kernels. Upstream release notes and code contain SKU/shape-specific fixes, confirming the cliff; this search did not claim a new measured kernel.
- **Proposed mechanism.** Correctness-gated dispatch among CUTLASS, Triton, FlashInfer/TRT-LLM and dense fallbacks, including one-time weight repacking and a break-even model.
- **Expected benefit.** Avoid bad threshold choices and amortize layout conversion for repeated serving shapes.
- **Strongest existing baseline.** The runtime’s tuned architecture-specific kernel catalog with offline autotuning/repacking enabled, plus the best manually forced backend.
- **Simplest manual equivalent.** Benchmark each exposed MoE/GEMM backend for representative token counts, repack once, and set the backend/config flag.
- **Nearest prior art.** [`triton.autotune`](https://triton-lang.org/main/python-api/generated/triton.autotune.html), [`cutlass_profiler`](https://github.com/NVIDIA/cutlass/blob/e6233cbac5d7c7a865c19c91cd684ceece19513c/tools/profiler/README.md), FlashInfer’s specialized GEMM/MoE paths, TensorRT-LLM autotuning, and vLLM/SGLang tuned configuration tables. The [vLLM release history](https://github.com/vllm-project/vllm/releases) includes explicit SM120 and RTX PRO 6000 tuned kernels.
- **Weakest novelty claim.** Only an independent compatibility/regression database for neglected consumer SKUs might be new; generic backend/config search is not.
- **Fastest novelty kill test.** Search each proposed dispatch key and repack in those catalogs and current PRs. Nearly all are represented.
- **Fastest performance kill test.** Hold quantization, layout, weights, and correctness fixed; compare tuned upstream, best manual backend, and dispatcher including repack/compile amortization. Stop after two <5% attempts.
- **Correctness risk.** Scale/zero-point conventions, expert routing order, padding, unsupported dimensions, overflow/accumulation precision, stale packed weights, and quantization-quality differences masquerading as speedups.
- **Likely $5 product form.** A compatibility matrix and “which installed kernel is actually active?” profiler.
- **Current disposition.** **Killed as a technical thesis; possible diagnostic product only.**

## 5. Adaptive speculative verification length

- **Observed bottleneck.** A fixed draft/verification depth wastes draft and target work when acceptance falls, while a shallow depth leaves speedup unused when acceptance is high. Batch size, context, grammar, and target/drafter pair move the optimum. The local q=2/4/8 attention isolates did not include acceptance/draft costs and therefore cannot support an end-to-end claim.
- **Proposed mechanism.** Choose verification length per phase or request from recent accepted lengths, batch/context cost, and a calibrated target-time model; switch among pre-captured tiers.
- **Expected benefit.** Improve accepted tokens per target invocation and SLO goodput under mixed workloads.
- **Strongest existing baseline.** SGLang Adaptive Spec V2/cost-aware tiers, tuned independently for the same model pair and workload.
- **Simplest manual equivalent.** Sweep `--speculative-num-steps` over a trace, then pin the best value or use a two-threshold EMA policy.
- **Nearest prior art.** SGLang’s [adaptive speculative-decoding roadmap](https://github.com/sgl-project/sglang/issues/23705) describes EMA/cost-aware tier switching using accepted length, batch, and sequence length; shipped releases list adaptive steps. [SpecDec++](https://arxiv.org/abs/2405.19715), [PEARL](https://arxiv.org/abs/2408.11850), [PACER](https://arxiv.org/abs/2602.01274), and [SpecKV](https://arxiv.org/abs/2605.02888) all adapt candidate length.
- **Weakest novelty claim.** None for adaptive length itself; perhaps a better untrained controller for one unsupported runtime.
- **Fastest novelty kill test.** Compare state, action, and cost features with SGLang #23705 and the papers. The proposed controller is contained by them.
- **Fastest performance kill test.** Replay identical prompts and seeds against SGLang adaptive, best fixed depth, and the candidate; include draft, verify, rejection, graph, and CPU costs.
- **Correctness risk.** Rejection-sampling invariants, random-number consumption, grammar/logprob compatibility, graph-tier state, mixed-request batching, and output equivalence.
- **Likely $5 product form.** A speculative-decoding trace analyzer that recommends model pair/depth; not a novel runtime controller.
- **Current disposition.** **Killed** by current upstream and paper matches.

## 6. SLO-aware online chunked-prefill controller

- **Observed bottleneck.** Large prefills stall decode and raise inter-token latency; small chunks add scheduling and kernel overhead and can inflate TTFT. Concurrency and prompt length move the break-even.
- **Proposed mechanism.** Adapt chunk size from decode SLO slack, current batch, prompt tail, and GPU utilization instead of using one static size.
- **Expected benefit.** Higher SLO goodput under mixed prefill/decode load without sacrificing isolated prefill throughput.
- **Strongest existing baseline.** Sarathi-Serve’s stall-free/decode-maximal policy and a correctly tuned vLLM/SGLang chunked-prefill size.
- **Simplest manual equivalent.** Sweep the runtime’s chunk-size/max-batched-tokens flag on the target arrival trace and pin the best SLO point.
- **Nearest prior art.** [SARATHI](https://arxiv.org/abs/2308.16369), [Sarathi-Serve](https://arxiv.org/abs/2403.02310), and vLLM’s [upstream chunked-prefill RFC](https://github.com/vllm-project/vllm/issues/3130) directly cover chunked prefills and decode-maximal/stall-free scheduling.
- **Weakest novelty claim.** A trace-specific controller may be an engineering variant, but neither chunking nor SLO-aware selection is a defensible core novelty claim.
- **Fastest novelty kill test.** Express the policy in Sarathi’s scheduling terms and current vLLM/SGLang knobs. The proposed action space is already exposed.
- **Fastest performance kill test.** Randomized arrival-trace replay against Sarathi/tuned upstream and the oracle best static chunk; require confidence intervals above both, not merely defaults.
- **Correctness risk.** KV-cache bookkeeping, prefix-cache interaction, starvation, scheduler fairness, OOM at chunk boundaries, and misleading throughput gains that violate ITL/TTFT SLOs.
- **Likely $5 product form.** A trace-replay chunk-size recommender.
- **Current disposition.** **Killed** as already-known and manually reproducible.

## 7. Workload-aware CUDA-graph capture boundary tuner

- **Observed bottleneck.** Decode is often launch-bound, but graph replay only helps captured shapes. Sparse capture grids increase padding work; dense grids consume startup time and VRAM. Cold or short-lived deployments may never amortize capture.
- **Proposed mechanism.** Select capture sizes and eager/lazy capture from a workload histogram, memory budget, padding cost, and measured break-even; fall back to eager execution outside safe ranges.
- **Expected benefit.** Lower launch overhead with less padding, capture time, and graph memory than a generic grid.
- **Strongest existing baseline.** Tuned vLLM full/piecewise CUDA graphs or TensorRT-LLM piecewise/generation graphs with manual capture sizes and padding.
- **Simplest manual equivalent.** Set the observed hot batch/token counts as capture sizes, cap the maximum, and disable graphs for cold/rare shapes.
- **Nearest prior art.** vLLM’s [lazy-capture RFC #20098](https://github.com/vllm-project/vllm/issues/20098) explicitly discusses startup, memory, eager/lazy subsets, and workload-specific sizes. TensorRT-LLM’s [piecewise CUDA-graph guide](https://github.com/NVIDIA/TensorRT-LLM/blob/8e7b98c09b4c9470dba7cc8118de66fbcab87f00/docs/source/features/torch_compile_and_piecewise_cuda_graph.md) documents capture-token tuning, mandatory padding, and the memory/concurrency trade-off.
- **Weakest novelty claim.** A portable break-even profiler may be useful; capture-grid optimization itself is not novel.
- **Fastest novelty kill test.** Compare the objective and action set with those two upstream designs. They match.
- **Fastest performance kill test.** Include startup/capture time and graph VRAM in short-, medium-, and long-lived traces; compare to the oracle manual grid. A warm-only win is insufficient.
- **Correctness risk.** Static-address assumptions, stale metadata, padding leaks into semantics, LoRA/speculation shape state, mid-run OOM, and nondeterministic latency spikes from lazy capture.
- **Likely $5 product form.** A capture-grid calculator and cold-start/VRAM report that emits existing runtime flags.
- **Current disposition.** **Killed as an optimization candidate; retained only as a low-risk tooling concept.**

## 8. Compute- and I/O-aware ragged attention packing

- **Observed bottleneck.** Heterogeneous sequence lengths create thread-block imbalance, padding, fragmented KV access, and stragglers in concurrent batches. Simple length bucketing reduces but does not eliminate these effects.
- **Proposed mechanism.** Pack compatible query–key regions across requests into load-balanced launches and co-locate shared-prefix KV regions.
- **Expected benefit.** Higher occupancy and lower KV traffic for concurrent, heavy-tailed sequence batches.
- **Strongest existing baseline.** PackInfer and the best FlashAttention/FlashInfer varlen or paged kernel with length-aware scheduling.
- **Simplest manual equivalent.** Bucket requests by context length/shared prefix and run separate microbatches.
- **Nearest prior art.** [PackInfer](https://arxiv.org/abs/2602.06072) directly packs heterogeneous requests into compute-balanced kernels and adds I/O-aware shared-prefix/KV layout, reporting 13.0–20.1% lower latency and 20% higher throughput than FlashAttention.
- **Weakest novelty claim.** None for the proposed kernel mechanism; a lightweight scheduler-only approximation would be a product trade-off, not the same technical contribution.
- **Fastest novelty kill test.** Compare packing unit, load-balance objective, and KV layout with PackInfer. It is a direct match.
- **Fastest performance kill test.** Heavy-tailed randomized batches against PackInfer and best length bucketing; require benefit after queueing and repacking overhead.
- **Correctness risk.** Causal boundaries, position encodings, shared-prefix ownership, KV compaction races, per-request masks, and output reordering.
- **Likely $5 product form.** A workload analyzer that recommends bucketing for runtimes lacking PackInfer.
- **Current disposition.** **Killed** by direct primary prior art.

## 9. Prefill-on-decode / operation-level overlap

- **Observed bottleneck.** Prefill attention is compute-heavy while decode attention is memory-bandwidth-heavy; executing them serially leaves complementary resources idle. Hybrid batches alone do not guarantee intra-SM overlap.
- **Proposed mechanism.** Co-schedule prefill and decode tiles/kernels with controlled SM/resource partitioning, or decompose layer operations across CUDA streams.
- **Expected benefit.** Hide one phase under the other and improve mixed-workload throughput and tail latency.
- **Strongest existing baseline.** FlashInfer POD-Attention integrated into a Sarathi-style scheduler, plus NanoFlow for operation-level overlap.
- **Simplest manual equivalent.** Put prefill and decode work on separate streams and tune concurrency/resource caps; this is weaker than a fused/resource-partitioned kernel.
- **Nearest prior art.** [POD-Attention](https://arxiv.org/abs/2410.18038) explicitly overlaps prefill and decode attention on one SM and reports up to 59% kernel speedup; it is exposed in [FlashInfer’s POD API](https://docs.flashinfer.ai/api/pod.html). [NanoFlow](https://homes.cs.washington.edu/~arvind/papers/nanoflow.pdf) schedules operation-level nano-batches to overlap complementary work.
- **Weakest novelty claim.** None for overlap itself; only a new kernel/resource-allocation method on an unsupported architecture could survive.
- **Fastest novelty kill test.** Map the proposed resource split and scheduling timeline to POD-Attention/NanoFlow. The core is covered.
- **Fastest performance kill test.** Compare against FlashInfer POD and tuned separate kernels at matched P:D ratios, including scheduler overhead and SLOs.
- **Correctness risk.** Stream synchronization, KV visibility, starvation, resource oversubscription, graph capture, and nondeterministic scheduling.
- **Likely $5 product form.** An overlap-eligibility/compatibility checker; not a competing kernel.
- **Current disposition.** **Killed** by direct, stronger implementations.

## 10. Empirical heterogeneous consumer-GPU placement and split tuner

- **Observed bottleneck.** Unequal GPUs and PCIe links make equal layer/tensor splits poor: the slowest device or collective dominates, while memory capacity, KV ownership, and prefill/decode characteristics pull placement in different directions.
- **Proposed mechanism.** Probe each GPU/link, then choose device order, layer fractions, tensor versus pipeline split, KV placement, and CPU spill for the user’s prompt/output mix.
- **Expected benefit.** Fit larger models or outperform memory-proportional splits on mixed consumer hardware.
- **Strongest existing baseline.** llama.cpp automatic fit plus a manually tuned `--split-mode`, `--tensor-split`, `--main-gpu`, GPU-layer count, and KV type; for clusters, current heterogeneous-serving placement systems.
- **Simplest manual equivalent.** Run llama.cpp’s device listing, benchmark `layer` versus `tensor`, and set split proportions by measured compute/memory rather than VRAM alone.
- **Nearest prior art.** llama.cpp documents [multi-GPU modes and manual split controls](https://github.com/ggml-org/llama.cpp/blob/049326a00025d00b08cc188ed716b681e984a3f8/docs/multi-gpu.md). [HeteGen](https://arxiv.org/abs/2403.01164), [Cronus](https://arxiv.org/abs/2509.17357), and [ShuntServe](https://arxiv.org/abs/2606.18600) address heterogeneous execution or placement with analytical/empirical policies.
- **Weakest novelty claim.** A cheap local tuner for arbitrary consumer pairs and llama.cpp flags might be underserved, but automatic empirical placement is not a strong research novelty claim.
- **Fastest novelty kill test.** Compare the proposed output to llama.cpp auto-fit/manual controls and heterogeneous placement objectives in the cited systems.
- **Fastest performance kill test.** On at least two unequal GPUs, compare auto-fit, best manual split, and tuner across prefill/decode/concurrency; include model-load/tuning cost and PCIe topology. The required hardware pair was not available cheaply in this search.
- **Correctness risk.** Unsupported mixed architectures, unreliable P2P/IOMMU, collective hangs, OOM from scratch/KV imbalance, quantized-KV incompatibility, and version-specific flags.
- **Likely $5 product form.** A local llama.cpp split wizard that benchmarks the user’s own GPUs and emits a reproducible command.
- **Current disposition.** **Killed for the present research search**: product-shaped but weakly novel, manually reproducible, and lacking the required heterogeneous hardware validation.

## 11. Phase- and SLO-aware GPU DVFS/clock controller

- **Observed bottleneck.** Decode is frequently memory-bound, so maximum core clock can add power with little latency benefit; prefill is more compute-sensitive. The energy-optimal clock changes with batch, phase, model, thermals, and SLO slack.
- **Proposed mechanism.** Predict the lowest clock that meets the next iteration’s latency budget, cache decisions by workload state, and restore safe defaults on uncertainty.
- **Expected benefit.** Lower joules per correct token while preserving TTFT/ITL goodput.
- **Strongest existing baseline.** EcoInfer against default/tuned vLLM, plus an oracle/manual locked-clock sweep under the same power and thermal state.
- **Simplest manual equivalent.** Sweep supported clocks with `nvidia-smi -lgc`, select the lowest SLO-passing point for prefill/decode, and pin it.
- **Nearest prior art.** [EcoInfer](https://www.mdpi.com/2079-9292/15/10/2139) performs iteration-level workload-aware GPU frequency control for vLLM with a latency predictor, decision cache, and asynchronous actuation, reporting 21.5% average energy savings. [Zeus](https://arxiv.org/abs/2208.06102) establishes energy/time optimization over job- and GPU-level configurations.
- **Weakest novelty claim.** A permission-safe consumer-GPU advisor might be a useful packaging variant; the controller and objective are not novel.
- **Fastest novelty kill test.** Compare features, action cadence, caching, and SLO constraint with EcoInfer. It is a direct match.
- **Fastest performance kill test.** Randomized clock arms after thermal stabilization, board-energy integration, and matched outputs; compare to the oracle manual clock and include actuation overhead. Consumer drivers may forbid the action entirely.
- **Correctness risk.** Privilege requirements, unsupported clocks, thermal-history confounding, global effects on other processes, clock-transition latency, and unstable tail SLOs.
- **Likely $5 product form.** A read-mostly energy profiler that recommends a clock/power cap and never changes it without explicit user approval.
- **Current disposition.** **Killed** by direct LLM-serving prior art and operational risk.

## Selection

Only candidate 1 justified implementation because it began with a measured, unusually large static-dispatch cliff on an accessible SM120 GPU and could be bounded by explicit correctness and amortization guards. It did not survive. The fastest path is reproducible with a public manual override; the wrapper loses to that policy; first-seen and growing shapes reverse the result; L4 already uses Flash; and the complete pinned 7B transfer run is statistically null. The technical optimization is therefore killed. The useful residue is an open-source compatibility profiler that finds such cliffs and recommends existing public controls without claiming the search itself as novelty. All other candidates were killed before additional GPU spend because a primary source or current upstream mechanism matched the technical core.
