# SafeTune SDPA dispatch findings

Research snapshot: 2026-07-09. This report uses only the finalized evidence under
`reports/safetune_sdpa/`. Positive improvement means less time or energy, or more
throughput/goodput, as appropriate. Every inferential interval is a 95% paired
hierarchical bootstrap interval over independent process starts and then matched
requests unless a table says otherwise.

## Verdict

**No-go as a novel optimization and no breakthrough claim.** The search found a
real compatibility cliff on one Windows SM120 installation: its PyTorch wheel had
no usable FlashAttention SDPA kernel for dense GQA, and the upstream priority
order tried math before a valid cuDNN path. A warm, fixed-shape cuDNN policy cut
isolated attention time by 67-98% and peak extra allocation during the call by as
much as 98.8%.
That result does not graduate:

- A public/manual backend policy reproduces the fast path and is consistently
  faster than the Python runtime guard. Generic dispatch or parameter search is
  therefore not novel.
- A fresh cuDNN plan cost roughly 289-328 ms per fixed prefill shape. The
  128- and 512-token prefills needed 1,315 and 239 calls, respectively, for the
  guard to break even. Twelve monotonically growing decode shapes made a
  30-request trace 608-1,471% slower and needed an estimated 293-1,365 requests
  to break even.
- On an NVIDIA L4 with a working FlashAttention backend, the actual guard was a
  deliberate no-op and its Python wrapper cost 1-25% in the synthetic tests.
- On pinned Qwen2.5-7B inference, every policy was statistically tied with
  upstream: the best end-to-end point estimate was 0.47%, with a 95% interval of
  -0.30% to 1.62%. No latency, GPU-time, throughput, goodput, or energy interval
  excluded zero.

The defensible output is an open-source compatibility profiler and an upstream
reproducer, not an optimizer advertised as faster. A small paid compatibility
report could eventually be useful, but only after reproducing the affected
installation class on more GPUs and frameworks.

| Graduation route | Evidence | Decision |
|---|---|---|
| At least 20% end-to-end latency, goodput, GPU-time, energy, or cost | Qwen2.5-7B L4 E2E: at most 0.47% point improvement; every 95% CI crosses zero | Fail |
| At least 25% memory reduction that enables a larger model/context/batch | Isolated SM120 prefill peak extra call allocation fell from 1,144.1 to 14.0 MiB, but no larger model, context, or batch was enabled | Fail |
| At least 2x in a narrow common regime | Warm fixed-shape isolated attention exceeded 2x, but a one-line manual policy matched it and cold/dynamic traces reversed it | Novelty and total-cost fail |

## What was implemented and what each comparison means

The implementation is a deliberately narrow eager-mode compatibility guard in
`src/locality/sdpa_guard.py`. It changes priority from the upstream
`[Flash, Efficient, Math, cuDNN, Overrideable]` to
`[Flash, Efficient, cuDNN, Math, Overrideable]` only when all of the following
are true:

- CUDA SM120 and cuDNN at least 9.15.1;
- FP16 or BF16, inference-only, zero dropout, no explicit attention mask;
- rank-four square causal GQA, valid head ratio, contiguous last dimension,
  head dimension at most 128 and divisible by eight;
- the caller has explicitly promised that the exact cuDNN plan is already warm;
- the process still has the untouched upstream priority order.

It preserves disabled backends and leaves MHA, dynamic decode/cross attention,
masked speculative verification, autograd, other architectures, and custom
policies unchanged. Metadata extraction is a `torch.compile` graph break, and
PyTorch's priority context is process-global, so this prototype is neither a
transparent compiled-mode patch nor a thread-safe serving wrapper.

The experiment arms must not be conflated:

| Arm | Meaning |
|---|---|
| `upstream_default` / `upstream` | Ordinary PyTorch 2.11 SDPA with all installed eligible backends and its default order |
| `cudnn_first_public_api` | Simplest manual equivalent: public `sdpa_kernel(..., set_priority=True)` around each call |
| `cudnn_first_static` | Oracle/strongest manual ranking with cuDNN first and the priority change outside the timed region |
| `manual_flash_cudnn_math_static` | Static diagnostic for `[Flash, Efficient, cuDNN, Math]`, also outside the timed region; this is the idealized zero-wrapper-overhead policy, not the guard |
| `runtime_guard` | The implemented Python guard. It dispatches only validated, prewarmed, square causal SM120 GQA; otherwise it calls upstream |
| `flash_only`, `cudnn_only`, `math_only`, `efficient_only` | Backend-isolation controls. Flash-only is also the directly competing upstream FlashAttention path on L4 |
| Qwen `flash_only_public`, `cudnn_first_manual`, `manual_flash_efficient_cudnn_math` | Persistent outer public contexts, so policy-context overhead is not charged per layer/call |

The very large decode, verification, and batched-decode gains in the **static
policy** columns are diagnostic evidence that ranking matters. They are not
gains from the **actual guard**, which intentionally refuses those dynamic or
masked shapes.

## Reproducibility ledger

### Repository and evidence revisions

The fresh branch was based on `origin/main` at
`6aa85af7d1c46b30678a44a97e1a773e463b5a40`. The implementation history used by
the evidence is:

| Revision | Role |
|---|---|
| `d7e9d12634b18091061537472930f3860ae95d16` | Initial guarded SDPA implementation and experiment runners |
| `65e0a5a61532419ed998d2a39fce58ce1304e238` | Non-SM120 fast rejection; recorded by the finalized L4 synthetic run |
| `3fc397ea52a13d77aa9de1d686a2084fd6428f4e` | Public-manual baseline; recorded by fixed-shape, growing-decode, and Qwen runs |
| `11a84c2bdc24c86d713d4ef86eae32b3fa2e96ab` | Corrected decision provenance; recorded by the final prefill break-even rerun |

Some submissions correctly recorded that the worktree was dirty. Reproducibility
therefore rests on both the commit and the recorded content hashes:

| Source | SHA-256 |
|---|---|
| `src/locality/sdpa_guard.py` | `92b704db7bd41e3554e4d6f61f5d968f2ccec300c43b6cefbc7071a09481a273` |
| `scripts/benchmark_sdpa_guard.py` (fixed-shape/L4 packet) | `6ba083dede229fd865be4a36771ce62fb7e009e7db4951498b34c53bc3c7436a` |
| `scripts/benchmark_sdpa_guard.py` (audited prefill rerun) | `738d40e48f2b1d64f84fb552cee51fe1a971f00efb5c1732607b115e891ab3f8` |
| `scripts/benchmark_sdpa_prefill_break_even.py` (audited rerun) | `567a26433b5fbbb242494f7c742439145da56b4baa223ebc4bef4be9ee242683` |
| `scripts/modal_sdpa_guard_probe.py` | `b9b020469704d72afa3e510ad21c98f46920e71ef5f4b213725aa12c2e5c23aa` |
| `src/locality/analysis/bootstrap.py` | `613bbf4c24bcefed4c2cb3e0b9e53e631f189f04e32ffc7314d16593517c5866` |
| Qwen 7B runner submitted source | `62f1087618c68c4edf8d2d6cf2130921394f23cf835cfc87b066869a3d6d20d7` |

The fixed-shape and growing-decode packets record commit `3fc397e` but do not
record a worktree-cleanliness flag or per-source hashes. Their exact source state
therefore cannot be proven from the artifacts alone. The prefill, L4 synthetic,
and Qwen packets contain the stronger hash/dirty-state provenance shown above.
For public staging, absolute local paths and GPU UUID/serial/PDI identifiers were
mechanically replaced with explicit redaction markers; measurements and source
hashes were not altered.

### Hardware, driver, CUDA, and dependencies

| Property | Local consumer Blackwell | Modal L4 |
|---|---|---|
| GPU | NVIDIA GeForce RTX 5060, SM120, 30 SMs, 8,546,484,224 bytes (8,151 MiB reported) | NVIDIA L4, Ada SM89, 58 SMs, 23,659,151,360 bytes (23,034 MiB reported) |
| Driver | 610.62 | 580.95.05 |
| OS/container | Windows 11 `10.0.26200` | Linux gVisor, base image `nvidia/cuda:12.9.0-devel-ubuntu22.04` |
| Python | 3.14.5 | 3.12.1 |
| PyTorch | `2.11.0+cu128` | `2.11.0+cu130` (package requested as 2.11.0) |
| PyTorch source revision | `70d99e998b4955e0049d13a98d77ae1b14db1f45` | same |
| CUDA reported by PyTorch | 12.8 | 13.0 |
| CUDA reported by driver | not retained separately | 13.0 |
| cuDNN | 9.19.0 (`91900`) | 9.19.0 (`91900`) |
| Common dependencies | NumPy 2.4.6, nvidia-ml-py 13.590.48 | NumPy 2.4.2, nvidia-ml-py 13.590.48 |
| 7B-only dependencies | n/a | Transformers 5.13.0, Accelerate 1.12.0 |

The successful model run pinned and resolved
`Qwen/Qwen2.5-7B-Instruct` at
`fe11104b620d588ccc049ff6631dd3ea002e3d98`. It used the model's 28-layer,
28-query-head/4-KV-head, head-dimension-128 architecture through Hugging Face
SDPA.

### Final evidence bundles and protocol

| Bundle | Design | Evidence |
|---|---|---|
| SM120 fixed shape | 3 process starts, 30 measurements/arm/start, 5 warmups, randomized arm order | [summary](../reports/safetune_sdpa/sm120_fixed_shape/summary.md), [machine-readable summary](../reports/safetune_sdpa/sm120_fixed_shape/summary.json) |
| SM120 prefill break-even | Fresh process for every arm/shape/start; 3 starts, explicit prewarm plus 30 calls, randomized job order | [summary](../reports/safetune_sdpa/sm120_prefill_break_even/summary.md), [manifest](../reports/safetune_sdpa/sm120_prefill_break_even/manifest.json) |
| SM120 growing decode | Fresh process for every arm/trace/start; 3 starts, 30 requests of 12 increasing-KV steps, randomized job order | [summary](../reports/safetune_sdpa/sm120_growing_decode/summary.md), [manifest](../reports/safetune_sdpa/sm120_growing_decode/manifest.json) |
| L4 synthetic | 3 process starts, 30 measurements/arm/start, 5 warmups, randomized arm order | [summary](../reports/safetune_sdpa/l4_synthetic/summary.md), [Modal provenance](../reports/safetune_sdpa/l4_synthetic/modal_provenance.json) |
| L4 Qwen2.5-7B | 3 independent processes/arm, 30 measured requests/process, randomized 12-job order; 512 input and 4 greedy output tokens | [summary](../reports/safetune_sdpa/l4_qwen7b/summary.md), [raw evidence](../reports/safetune_sdpa/l4_qwen7b/raw.json), [Modal provenance](../reports/safetune_sdpa/l4_qwen7b/modal_provenance.json) |

The finalized L4 synthetic run consumed 94.46 GPU-seconds and recorded an
estimated cost of $0.02097. The successful 7B run consumed 321.59 GPU-seconds
and recorded $0.07139. Including the failed long-model attempt described below,
the retained-plus-failed upper estimate was below $0.36. Earlier replaced L4
synthetic probes add only a few cents, keeping total hosted spend comfortably
below $0.50 and far below the $30 limit.

## SM120 fixed-shape result

The synthetic geometry was Qwen-like GQA: 28 query heads, 4 KV heads, and head
dimension 128. Speculative verification used explicit bottom-right masks.
Batched decode B8/B32 is a tensor-batch concurrency proxy, not a serving-arrival
trace. The MHA rows are regression controls.

Positive percentages mean lower host latency. The preselected static manual arm
is `[Flash, Efficient, cuDNN, Math]`; the final column shows the lowest observed
manual arm, including the cuDNN-first oracle.

| Shape | Upstream mean ms | Runtime guard mean ms | Guard vs upstream (95% CI) | Static manual mean ms | Static vs upstream (95% CI) | Guard vs static (95% CI) | Best observed manual |
|---|---:|---:|---:|---:|---:|---:|---|
| Prefill 128 | 0.4739 | 0.2025 | 57.3% [52.5, 61.0] | 0.0964 | 79.6% [75.4, 83.5] | -109.9% [-141.9, -79.8] | cuDNN-first static |
| Prefill 512 | 1.5494 | 0.2765 | 82.2% [80.5, 83.4] | 0.1865 | 88.0% [86.2, 89.7] | -48.2% [-79.3, -24.8] | `[Flash, Efficient, cuDNN, Math]` static |
| Prefill 2048 | 23.8111 | 1.1023 | 95.4% [95.2, 95.5] | 1.0068 | 95.8% [95.7, 95.9] | -9.5% [-15.4, -4.7] | cuDNN-first static |
| Decode K512 | 0.3508 | 0.3518 | -0.3% [-10.9, 8.7] | 0.0903 | 74.3% [71.6, 76.6] | -289.7% [-340.6, -244.5] | cuDNN-first static |
| Decode K4096 | 1.1184 | 1.1105 | 0.7% [-3.2, 4.0] | 0.1404 | 87.4% [85.8, 88.9] | -690.9% [-790.5, -605.0] | cuDNN-first static |
| Long decode K16384 | 5.1602 | 5.2498 | -1.7% [-8.5, 1.3] | 0.2022 | 96.1% [95.7, 96.4] | -2496.5% [-2722.0, -2276.5] | `[Flash, Efficient, cuDNN, Math]` static |
| Verify q=2 | 1.1681 | 1.2000 | -2.7% [-10.7, 3.0] | 0.3818 | 67.3% [64.4, 70.2] | -214.3% [-243.6, -189.3] | `[Flash, Efficient, cuDNN, Math]` static |
| Verify q=4 | 1.1828 | 1.2174 | -2.9% [-13.1, 2.3] | 0.3780 | 68.0% [66.1, 69.9] | -222.0% [-256.2, -198.5] | cuDNN-first static |
| Verify q=8 | 1.2962 | 1.3151 | -1.5% [-4.0, 1.1] | 0.3876 | 70.1% [67.8, 72.1] | -239.3% [-264.5, -213.4] | cuDNN-first static |
| Batched decode B8 | 8.8817 | 9.1254 | -2.7% [-9.3, -0.1] | 0.3064 | 96.6% [96.4, 96.7] | -2878.5% [-3089.7, -2720.0] | cuDNN-first static |
| Batched decode B32 | 35.3204 | 35.3658 | -0.1% [-0.9, 0.5] | 0.8002 | 97.7% [97.7, 97.8] | -4319.9% [-4473.9, -4179.9] | `[Flash, Efficient, cuDNN, Math]` static |
| MHA prefill 64 | 0.0663 | 0.0819 | -23.4% [-45.8, -9.1] | 0.0731 | -10.1% [-30.9, 4.0] | -12.1% [-40.2, 9.0] | `[Flash, Efficient, cuDNN, Math]` static |
| MHA prefill 128 | 0.0680 | 0.0863 | -26.8% [-49.2, -4.5] | 0.0703 | -3.3% [-19.6, 10.3] | -22.8% [-46.5, -0.0] | upstream |
| MHA prefill 512 | 0.1280 | 0.1386 | -8.3% [-28.0, 7.7] | 0.1253 | 2.1% [-14.1, 15.2] | -10.6% [-26.9, 3.0] | cuDNN-first static |

Only square causal prefills enter the guard. Decode, masked verification,
batched decode, and MHA deliberately remain upstream, so their guard rows mostly
measure wrapper overhead/noise. The B8 regression interval barely excludes zero
(-9.3% to -0.1%), and the MHA 64/128 wrapper overhead is clearly negative. This
is evidence against deploying the Python wrapper globally.

All 101 available arm/shape combinations passed the math-reference tolerance;
the largest absolute difference was 0.001953125 and the worst relative L2 was
0.00031623. Flash-only and
efficient-only correctly reported unsupported-kernel errors on affected shapes
instead of silently changing semantics.

The isolated prefill-2048 peak extra allocation during the timed call was
1,199,628,800 bytes (1,144.1 MiB)
for upstream/math and 14,681,088 bytes (14.0 MiB) for the guarded cuDNN path, a
98.8% reduction. It was not demonstrated to enable a larger model/context/batch,
so it does not satisfy the memory graduation gate.

## Cold-plan cost and break-even

Each prefill arm below ran in a fresh process. Candidate totals include an
explicit forced-cuDNN prewarm and all 30 calls. Positive total improvement means
the candidate was faster after paying that prewarm.

The reported break-even is a conservative prewarm-only estimate:
`explicit candidate prewarm / (already-warm upstream mean - candidate steady
mean)`. It is not a fitted crossover between two independently estimated cold
intercepts.

| Shape | Arm | Prewarm mean ms | 30-call total mean ms | Total improvement vs upstream (95% CI) | Steady call mean ms | Break-even calls |
|---|---|---:|---:|---:|---:|---:|
| Prefill 128 | upstream | 0.00 | 151.34 | baseline | 0.4117 | n/a |
| Prefill 128 | persistent public manual | 323.61 | 326.37 | -115.7% [-119.6, -108.7] | 0.0719 | 953 |
| Prefill 128 | runtime guard | 323.32 | 329.26 | -117.6% [-117.8, -117.1] | 0.1658 | 1,315 |
| Prefill 512 | upstream | 0.00 | 187.46 | baseline | 1.5885 | n/a |
| Prefill 512 | persistent public manual | 327.88 | 333.24 | -77.8% [-89.6, -69.3] | 0.1536 | 229 |
| Prefill 512 | runtime guard | 325.78 | 333.32 | -77.8% [-82.5, -74.9] | 0.2213 | 239 |
| Prefill 2048 | upstream | 0.00 | 846.03 | baseline | 23.8375 | n/a |
| Prefill 2048 | persistent public manual | 288.69 | 319.38 | 62.2% [62.2, 62.3] | 0.9984 | 13 |
| Prefill 2048 | runtime guard | 296.14 | 329.05 | 61.1% [60.6, 61.9] | 1.0615 | 14 |

The guard never beat the simpler public manual policy in steady state: it was
130.6% slower at 128 tokens (95% CI 98.6-162.9% slower), 44.1% slower at 512
(23.7-67.9%), and 6.3% slower at 2,048 (3.5-9.4%); all three intervals excluded
zero. Thirty-call totals were tied at 128 (-0.9%, 95% CI -4.3% to 0.8%) and 512
(-0.0%, -7.8% to 7.2%), while the guard was 3.0% slower at 2,048 (-4.4% to
-0.8%). These total-cost intervals resample only three paired process totals, so
their endpoints are useful directionally rather than as high-precision tail
estimates.

The dynamic-shape kill test was harsher. Each request performed 12 decode steps
at monotonically increasing KV lengths, so the first candidate request built 12
cuDNN plans.

| Trace | First upstream ms | First cuDNN ms | Warm upstream ms | Warm cuDNN ms | 30-request improvement (95% CI) | Break-even requests |
|---|---:|---:|---:|---:|---:|---:|
| B1, K512..K523 | 133.25 | 3,809.33 | 3.84 | 1.15 | -1470.6% [-1538.4, -1423.0] | 1,365 |
| B1, K4096..K4107 | 149.87 | 3,872.39 | 13.84 | 1.09 | -608.1% [-627.2, -594.2] | 293 |

Every recorded result was finite, but this trace recorded finiteness rather than
a math-reference numerical comparison. The table sums the 12 isolated SDPA call
timings; it excludes priority-setting/context overhead and unrelated model work.
Even on that conservative attention-only basis, an unconditional decode
promotion is unsafe although its reused calls are much faster.

## L4 synthetic transfer result

L4 had FlashAttention compiled and enabled. The actual guard rejected SM89
before inspecting the full policy state, while the static diagnostic still
tested the proposed priority order.

| Shape | Upstream mean ms | Runtime guard mean ms | Guard vs upstream (95% CI) | Static manual mean ms | Static vs upstream (95% CI) | Guard vs static (95% CI) | Best observed manual |
|---|---:|---:|---:|---:|---:|---:|---|
| Prefill 128 | 0.0906 | 0.1131 | -24.8% [-34.9, -9.2] | 0.0881 | 2.7% [-6.7, 17.1] | -28.3% [-34.7, -23.0] | upstream |
| Prefill 512 | 0.1068 | 0.1310 | -22.7% [-28.7, -16.7] | 0.1063 | 0.4% [-6.0, 6.7] | -23.3% [-28.3, -18.3] | `[Flash, Efficient, cuDNN, Math]` static |
| Prefill 2048 | 0.5965 | 0.6366 | -6.7% [-9.4, -4.3] | 0.6036 | -1.2% [-3.8, 1.3] | -5.5% [-7.6, -3.5] | upstream |
| Decode K512 | 0.1451 | 0.1601 | -10.4% [-14.0, -7.0] | 0.1439 | 0.8% [-4.6, 5.7] | -11.3% [-15.6, -5.4] | cuDNN-first static |
| Decode K4096 | 0.1454 | 0.1625 | -11.8% [-17.1, -6.1] | 0.1453 | 0.0% [-4.5, 4.7] | -11.8% [-15.1, -8.5] | cuDNN-first static |
| Long decode K16384 | 0.1687 | 0.1846 | -9.4% [-21.8, 1.8] | 0.1624 | 3.7% [-9.7, 16.3] | -13.6% [-25.0, -3.1] | `[Flash, Efficient, cuDNN, Math]` static |
| Verify q=2 | 1.7963 | 1.8160 | -1.1% [-1.4, -0.8] | 0.3901 | 78.3% [78.1, 78.4] | -365.5% [-368.8, -362.3] | cuDNN-first static |
| Verify q=4 | 1.8426 | 1.8785 | -1.9% [-5.1, -0.6] | 0.3876 | 79.0% [78.7, 79.2] | -384.7% [-398.7, -376.3] | cuDNN-first static |
| Verify q=8 | 1.9169 | 1.9337 | -0.9% [-1.1, -0.5] | 0.3907 | 79.6% [79.3, 79.8] | -394.9% [-400.3, -387.1] | cuDNN-first static |
| Batched decode B8 | 0.3264 | 0.3410 | -4.5% [-11.9, 2.3] | 0.3116 | 4.6% [-1.7, 10.6] | -9.5% [-17.9, -0.8] | cuDNN-first static |
| Batched decode B32 | 1.2634 | 1.2942 | -2.4% [-5.0, 0.7] | 1.2566 | 0.5% [-2.9, 3.8] | -3.0% [-5.4, -0.4] | cuDNN-first static |
| MHA prefill 64 | 0.1207 | 0.1417 | -17.4% [-21.1, -13.9] | 0.1213 | -0.5% [-3.5, 2.3] | -16.8% [-21.1, -13.0] | upstream |
| MHA prefill 128 | 0.1184 | 0.1377 | -16.2% [-19.7, -12.9] | 0.1180 | 0.3% [-2.9, 3.2] | -16.6% [-20.2, -13.1] | upstream |
| MHA prefill 512 | 0.1352 | 0.1522 | -12.5% [-16.4, -8.8] | 0.1335 | 1.3% [-1.6, 4.0] | -14.0% [-17.5, -10.4] | cuDNN-first static |

The masked verification cliff is real, but it is another manual-policy finding,
not a guard win: the current guard refuses explicit masks, and the static public
ordering exactly reproduces the fast backend. All 112 available arm/shape
comparisons passed correctness tolerance with maximum absolute error
0.001953125.

## GPU-time, launches, bandwidth, VRAM, utilization, and energy

Host and GPU times below are pooled means. Energy and utilization are arithmetic
means of the three per-start loop summaries; I/O is the median of three
per-start, median-derived lower bounds; peak extra VRAM is the maximum across
starts; launch count is for one profiled attention invocation. `Static` means
`[Flash, Efficient, cuDNN, Math]`. The Windows profiler returned zero CUDA
events, so those cells are reported as unavailable rather than interpreted as
zero launches.

| GPU / shape | Arm | Host mean ms | GPU mean us | CUDA launches | I/O lower bound GB/s | Peak extra VRAM MiB | Board energy mJ/call | Mean GPU/memory util % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 5060 / prefill 512 | upstream | 1.5494 | 1498.6 | n/a | 5.73 | 94.01 | 205.821 | 70.8 / 23.3 |
| RTX 5060 / prefill 512 | runtime guard | 0.2765 | 225.3 | n/a | 38.39 | 3.50 | 11.054 | 62.0 / 1.0 |
| RTX 5060 / prefill 512 | static | 0.1865 | 124.3 | n/a | 67.72 | 3.50 | 9.986 | 84.7 / 1.0 |
| RTX 5060 / long decode K16384 | upstream | 5.1602 | 5115.4 | n/a | 6.64 | 737.78 | 583.794 | 95.5 / 73.4 |
| RTX 5060 / long decode K16384 | runtime guard (no-op) | 5.2498 | 5204.0 | n/a | 6.65 | 737.78 | 580.234 | 96.5 / 74.8 |
| RTX 5060 / long decode K16384 | static | 0.2022 | 155.5 | n/a | 240.74 | 0.12 | 11.088 | 94.2 / 71.6 |
| L4 / prefill 512 | upstream | 0.1068 | 87.1 | 1 | 100.52 | 3.56 | 3.602 | 83.1 / 0.0 |
| L4 / prefill 512 | runtime guard (no-op) | 0.1310 | 110.5 | 1 | 79.53 | 3.56 | 3.854 | 68.6 / 0.0 |
| L4 / prefill 512 | static | 0.1063 | 85.7 | 1 | 102.40 | 3.56 | 3.717 | 91.0 / 0.0 |
| L4 / long decode K16384 | upstream | 0.1687 | 143.1 | 2 | 269.57 | 0.37 | 4.288 | 63.4 / 0.0 |
| L4 / long decode K16384 | runtime guard (no-op) | 0.1846 | 159.2 | 2 | 229.65 | 0.37 | 4.683 | 68.1 / 31.2 |
| L4 / long decode K16384 | static | 0.1624 | 137.3 | 2 | 269.19 | 0.37 | 4.342 | 65.3 / 0.0 |

These measurements need careful interpretation:

- GPU time is from CUDA events around the call. The synthetic host and GPU
  results agree on the direction of the cliff.
- The I/O number is an algorithmic minimum-byte lower bound divided by GPU
  event time, not an Nsight-measured DRAM bandwidth counter.
- Energy comes from NVML's total-board energy counter over repeated 0.5-second
  loops and is normalized by completed calls. It includes background/idle board
  power and has no inferential interval in the synthetic packet.
- Utilization is NVML-sampled at 20 ms, much coarser than an individual kernel.
  It characterizes the loop, not each call.
- Launch counts are complete for the profiled synthetic attention call on L4;
  they are unavailable on the Windows wheel.

## Qwen2.5-7B result on L4

The successful model experiment used 512 prompt tokens, four greedy output
tokens, one warmup, three fresh processes per arm, and 30 measured requests per
process. SLOs were TTFT <= 1,000 ms, per-request p95 ITL <= 100 ms, and E2E <=
2,000 ms. Each request had three decode ITL observations, so its p95 is a small
within-request summary rather than a long-tail server estimate.
TTFT includes prefill, final-position logits, greedy selection, and the first
output token. ITL is synchronized cached one-token decode after the first token.
This was direct Hugging Face inference, not a continuous-batching server.
Nearly every arm/start missed its ITL SLO only at request index 9, with a roughly
176-198 ms p95 spike. That periodic position suggests a Python GC/cache or other
harness effect; the paired policy result remains useful, but SLO goodput here is
descriptive and must not be read as production-serving goodput.

| Arm | TTFT median ms | ITL median / p95 ms | E2E host / GPU ms | Input tok/s | Decode tok/s | Request output tok/s | SLO pass | SLO goodput tok/s | Energy mJ/request | Peak allocated GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| upstream | 170.412 | 59.473 / 61.098 | 350.874 / 350.327 | 3004.48 | 16.679 | 11.400 | 96.7% | 10.905 | 28,069.0 | 14.291 |
| Flash-only public | 169.333 | 59.484 / 61.032 | 349.708 / 349.237 | 3023.63 | 16.682 | 11.438 | 96.7% | 10.925 | 28,061.0 | 14.291 |
| cuDNN-first manual | 168.896 | 59.473 / 60.987 | 349.224 / 348.632 | 3031.45 | 16.686 | 11.454 | 96.7% | 10.951 | 28,085.5 | 14.291 |
| `[Flash, Efficient, cuDNN, Math]` manual | 170.262 | 59.692 / 61.131 | 350.980 / 350.340 | 3007.13 | 16.641 | 11.397 | 97.8% | 11.041 | 28,134.5 | 14.291 |

Paired improvements versus upstream are below. Positive is better.

| Arm | TTFT (95% CI) | Median ITL (95% CI) | p95 ITL (95% CI) | E2E host (95% CI) | E2E GPU (95% CI) |
|---|---:|---:|---:|---:|---:|
| Flash-only | 0.63% [-0.57, 2.08] | -0.02% [-0.35, 0.33] | 0.11% [-0.08, 0.24] | 0.33% [-0.37, 1.22] | 0.31% [-0.37, 1.21] |
| cuDNN-first | 0.89% [-0.47, 2.74] | 0.00% [-0.30, 0.30] | 0.18% [-0.01, 0.32] | 0.47% [-0.30, 1.62] | 0.48% [-0.26, 1.65] |
| `[Flash, Efficient, cuDNN, Math]` | 0.09% [-1.60, 2.16] | -0.37% [-0.76, 0.37] | -0.05% [-0.36, 0.12] | -0.03% [-1.06, 1.31] | -0.00% [-1.03, 1.25] |

| Arm | Input throughput (95% CI) | Decode throughput (95% CI) | Request throughput (95% CI) | SLO goodput (95% CI) | Energy (95% CI) |
|---|---:|---:|---:|---:|---:|
| Flash-only | 0.64% [-0.50, 2.19] | 0.02% [-0.18, 0.28] | 0.33% [-0.40, 1.20] | 0.18% [-0.52, 0.95] | 0.03% [-28.82, 22.93] |
| cuDNN-first | 0.90% [-0.54, 2.90] | 0.05% [-0.18, 0.28] | 0.47% [-0.32, 1.82] | 0.43% [-0.16, 1.17] | -0.06% [-29.05, 23.22] |
| `[Flash, Efficient, cuDNN, Math]` | 0.09% [-1.56, 2.21] | -0.23% [-0.59, 0.30] | -0.03% [-1.11, 1.30] | 1.25% [-1.20, 6.43] | -0.23% [-29.03, 22.23] |

No interval excludes zero. The upstream and explicit Flash policies produced
identical first-token top-five IDs/logits and identical greedy outputs in all 90
paired requests. cuDNN-first also produced identical greedy outputs in all 90;
its first-token top-five ID set matched in 87/90, with maximum top-five logit
difference 0.09375 when IDs matched. This is acceptable for the tested greedy
correctness contract, but it is numerical divergence that a sampling or logprob
product must disclose and retest.

The single profiled four-token request contained 112 attention operator events
(28 layers times four forward passes). Upstream's top-k CUDA trace showed 28
Flash prefill kernels and 84 Flash split-KV decode kernels. The cuDNN-first trace
showed 112 cuDNN attention operator events; the profiler's top-k list is not a
complete full-model kernel-launch count. All arms had the same 14.291 GiB peak
allocated memory. Model weights alone allocated about 14.186 GiB, and median
model load time was 4.30-4.76 seconds.

## Bounded runs that did not produce evidence

### Failed 2K-context 7B attempt

Modal app `ap-ZOWz4fsSZzuWs0elLmuGQB` attempted the same pinned Qwen2.5-7B
revision on L4 with three starts, 30 requests, four arms, two warmups, 2,048
prompt tokens, 16 output tokens, SLOs of 2,000/100/5,000 ms, and 2,000 bootstrap
resamples. The local client reached exit 124 after 1,204 seconds. Remote logs
showed a container retry and progress only to job 10/12, so the app was stopped
to enforce the 20-minute limit. No artifact was retained and no performance or
correctness claim is made from that run. At the L4 price snapshot, 1,204 seconds
would be an approximate upper cost of $0.267; that is an estimate, not a
provenance-measured charge.

### RTX PRO 6000 blocker

On 2026-07-09, the runner was submitted with
`GPUALPHA_MODAL_GPU=RTX-PRO-6000` and `--gpu rtx-pro-6000` as Modal app
`ap-sbNVSbz9lVaoHiqvAhf5UE`. Modal rejected it before GPU allocation with:

> `Please add a payment method to use RTX-PRO-6000 GPU functions.`

Consequently there is no RTX PRO 6000 result. The second tested architecture is
the L4 (SM89), while the affected architecture is represented only by the local
RTX 5060 (SM120).

## Prior art and novelty kill

The source audit used immutable repository revisions wherever possible:

| Project | Audited revision | Mechanism that overlaps SafeTune |
|---|---|---|
| [PyTorch](https://github.com/pytorch/pytorch/commit/28bfafdc5e8ee4fa4dbea6dc92947d1dfb5bde35) | `28bfafdc5e8ee4fa4dbea6dc92947d1dfb5bde35` | SDPA eligibility checks, ordered priority, and public `sdpa_kernel` override |
| [FlashAttention](https://github.com/Dao-AILab/flash-attention/commit/5835c733e7e9c07606b045255768e8a7e9e851bd) | `5835c733e7e9c07606b045255768e8a7e9e851bd` | Dense GQA through SM121 and an SM120 Pack-GQA path |
| [FlashInfer](https://github.com/flashinfer-ai/flashinfer/commit/38f9ba9e982b74255b932cb007242e7d6ddfd9dc) | `38f9ba9e982b74255b932cb007242e7d6ddfd9dc` | Hardware/shape-aware planned attention and split-KV |
| [SGLang](https://github.com/sgl-project/sglang/commit/8d0fd341507710d628bf3e05d88ae87253970b78) | `8d0fd341507710d628bf3e05d88ae87253970b78` | Phase-specific attention backends and tuned runtime policy |
| [vLLM](https://github.com/vllm-project/vllm/commit/766469a4c460043ae52cda19b1c52f0dc87e555c) | `766469a4c460043ae52cda19b1c52f0dc87e555c` | Attention backend selection and architecture-specific configuration |
| [llama.cpp](https://github.com/ggml-org/llama.cpp/commit/049326a00025d00b08cc188ed716b681e984a3f8) | `049326a00025d00b08cc188ed716b681e984a3f8` | Backend/device selection and automatic/manual fit |
| [Triton](https://github.com/triton-lang/triton/commit/ecb3a7bb6901889f07de2373db4dfb199ee5d804) | `ecb3a7bb6901889f07de2373db4dfb199ee5d804` | Shape-keyed cached `triton.autotune` search |
| [CUTLASS](https://github.com/NVIDIA/cutlass/commit/e6233cbac5d7c7a865c19c91cd684ceece19513c) | `e6233cbac5d7c7a865c19c91cd684ceece19513c` | Architecture/layout-specific kernels and `cutlass_profiler` |
| [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM/commit/8e7b98c09b4c9470dba7cc8118de66fbcab87f00) | `8e7b98c09b4c9470dba7cc8118de66fbcab87f00` | Kernel autotuning, backend choice, and graph-shape planning |

The original Triton audit recorded only `8c8f04`, which no longer resolved as an
immutable GitHub revision on 2026-07-09; the table records the fresh full HEAD
used to close that reproducibility gap. The conclusion depends only on Triton's
stable documented autotuning mechanism.

The novelty claim fails at its simplest kill test. PyTorch's public
[`sdpa_kernel(..., set_priority=True)`](https://github.com/pytorch/pytorch/blob/28bfafdc5e8ee4fa4dbea6dc92947d1dfb5bde35/torch/nn/attention/__init__.py)
expresses the same order, and a persistent context matches or beats the guard.
SGLang already supports
[separate attention backends by phase](https://github.com/sgl-project/sglang/blob/8d0fd341507710d628bf3e05d88ae87253970b78/docs/advanced_features/attention_backend.md),
while FlashInfer, Triton, CUTLASS, vLLM, and TensorRT-LLM already plan or tune by
hardware and shape. PyTorch's open
[variable-sequence cuDNN compilation issue](https://github.com/pytorch/pytorch/issues/154602)
also directly anticipates the cold dynamic-shape failure measured here.

The weakest surviving observation is a compatibility bug report: one
PyTorch/Windows/SM120 wheel combination misses a valid, much faster cuDNN GQA
path, and the safe response must account for plan warmth. That is useful but is
not a new dispatch algorithm.

## Open-source and upstream strategy

1. Keep the guard, decision reasons, randomized probes, bootstrap code, and raw
   schemas open source as a reproducible diagnostic. Label the wrapper
   eager-only and experimental.
2. File a PyTorch issue with the exact RTX 5060 environment, default priority,
   Flash/efficient rejection, cuDNN correctness, fixed-shape win, and growing-KV
   reversal. Do not propose unconditional cuDNN-before-math dispatch.
3. Ask upstream to address the root compatibility gap: ensure a supported SM120
   Flash GQA kernel is shipped where intended, or expose a reliable cached-plan
   signal that a C++ dispatcher can use without Python/global-context overhead.
4. If an upstream patch is considered, require tests for custom backend policy,
   masks, autograd, MHA, first-seen shape cost, variable KV length, compilation,
   CUDA graphs, and concurrent callers. The current user-space context is not
   safe enough for transparent serving integration.
5. Contribute the profiler/reproducer before any optimizer claim. The healthy L4
   result is a required no-op control: installations already using Flash should
   not be changed.

## Realistic $5 packaging concept

A credible small product is **not** a hidden autotuner. It is a one-command
"which kernel is actually active?" compatibility profiler that runs on the
user's own GPU and:

- records GPU, driver, CUDA, cuDNN, framework, wheel, model revision, and backend
  eligibility;
- runs a bounded randomized cold/warm shape set, including dynamic KV growth;
- compares upstream, the strongest public manual policy, and isolated backends;
- checks finiteness, allclose, greedy outputs, and numerical divergence;
- reports compile/prewarm break-even, regressions, peak VRAM, board energy, and
  a copy-paste public-API recommendation;
- signs/caches results by the full environment fingerprint and invalidates them
  after any driver/library/model change.

The technical core and schemas should remain open source. A future $5 charge
could cover a curated compatibility-rule update, concise signed report, or
one-click local application. Users supply the GPU; there is no hosted inference,
pricing UI, or automatic global patch. Given the current no-go, even this product
should wait for reproduction on additional affected installations.

## Limitations

- The successful 7B experiment was direct Hugging Face SDPA with 512 input and
  four output tokens. It was not vLLM/SGLang serving, continuous batching, or a
  queueing/SLO load test; its periodic request-index-9 spike also makes goodput
  harness-descriptive.
- B8/B32 synthetic tensors are a concurrency proxy, not independently arriving
  requests. No true concurrent server experiment was completed.
- Speculative verification isolated q=2/4/8 attention shapes. It did not include
  a draft model, acceptance/rejection, target verification, or end-to-end
  speculative-decoding speedup.
- The search did not experimentally evaluate chunked prefill, CUDA-graph capture
  boundaries, quantized GEMM, or MoE kernels. Those mechanisms were prior-art
  kills, not empirical results in this packet.
- RTX PRO 6000 allocation was blocked, and the 2K-context 7B run exceeded the
  bounded time budget. There is no second-GPU 7B long-context confirmation.
- The measured cliff may be specific to the Windows PyTorch wheel. L4 Linux had
  a healthy FlashAttention implementation and no end-to-end policy advantage.
- Only three independent starts were used. Hierarchical bootstrap preserves
  process-level variation, but three starts cannot estimate extreme tails
  precisely.
- Synthetic board-energy/utilization loops are descriptive and coarse. No
  uncertainty interval was computed for them, and no hardware DRAM-bandwidth
  counter was collected.
- Windows CUDA launch profiling was unavailable. Full-model profiler output was
  top-k rather than a complete launch trace.
- Growing-decode validation checked finiteness, not equality to the math
  reference. The fixed-shape and 7B packets contain the stronger correctness
  comparisons.
- Fixed-shape and growing-decode artifacts record their commit but not a source
  hash or clean-worktree flag, so their exact source state is not independently
  provable from the packet.
- Greedy output equality does not prove identical sampling distributions,
  logprobs, or training/backward correctness.
- The Python wrapper graph-breaks `torch.compile` and relies on process-global
  backend priority. No CUDA-graph, compiled full-graph, multi-thread, or
  multi-process serving-safety claim is made.
- The isolated peak-extra-allocation reduction did not demonstrate that a larger model,
  context, or batch becomes feasible, so it is not a memory breakthrough.
