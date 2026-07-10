# SafeTune SDPA evidence index

This directory is the retained evidence bundle for the correctness-guarded SDPA dispatch investigation. The result is a **no-go for a general SafeTune dispatcher**: the large warm fixed-shape SM120 signal is real, but a public manual policy matches it, cuDNN plan construction makes short or shape-changing traces much worse, the guard adds overhead on L4, and the 7B L4 result is statistically indistinguishable from upstream.

Positive percentages below mean lower latency or higher SLO goodput. Every reported interval is a 95% paired interval. Fixed-shape, prefill-break-even, and 7B runs include numerical or token-level comparisons; the growing-decode trace checks finiteness only and must not be treated as a full numerical equivalence test.

## Compact result ledger

| Evidence family | Hardware / workload | Most decision-relevant result | Interpretation |
|---|---|---|---|
| `sm120_fixed_shape/` | RTX 5060 (SM120), warmed synthetic GQA | Guard vs upstream at causal prefill 2048: **+95.4% [95.2, 95.5]**; preselected manual: **+95.8% [95.7, 95.9]** | A large Windows-wheel backend cliff exists, but the manual policy is faster than the wrapper and defeats the novelty claim. |
| `sm120_growing_decode/` | RTX 5060, 12 successively growing KV shapes/request | cuDNN-before-math over 30 requests: **-1470.6% [-1538.4, -1423.0]** from K=512 and **-608.1% [-627.2, -594.2]** from K=4096; estimated break-even 1365 and 293 requests | Cold plans dominate realistic changing shapes; unconditional decode promotion is unsafe. |
| `sm120_prefill_break_even/` | RTX 5060, fresh process per arm/shape/start | Guard including explicit prewarm: prefill 128 **-117.6% [-117.8, -117.1]**, 512 **-77.8% [-82.5, -74.9]**, 2048 **+61.1% [60.6, 61.9]**; break-even 1315, 239, and 14 calls | The narrow survivor is repeatedly reused long prefill; shorter prefill does not amortize compilation in 30 calls. |
| `l4_synthetic/` | NVIDIA L4 (SM89), warmed synthetic GQA | Guard vs upstream: prefill 128 **-24.8% [-34.9, -9.2]**, prefill 2048 **-6.7% [-9.4, -4.3]** | On a Flash-capable second architecture the SM120 guard does not dispatch and its eager wrapper overhead regresses latency. |
| `l4_qwen7b/` | Qwen2.5-7B-Instruct, 512 input + 4 output tokens | Best candidate E2E result, cuDNN-first manual: **+0.47% [-0.30, 1.62]**; 100% exact token agreement with upstream | No transferable 7B-class win; interval includes zero and is far below the graduation gate. |

The fixed-shape and L4 synthetic tables also contain speculative verification, decode, long-context, batched-decode, and MHA control shapes. They do not emulate concurrent request scheduling or continuous batching. Consult each `summary.md` for the complete matched table; the compact ledger intentionally shows only the result that determines each experiment's conclusion.

## Artifact inventory

Only the following subdirectories and file families belong to the retained set:

### `sm120_fixed_shape/`

- `manifest.json`: exact benchmark arguments, seed, output location, arm randomization flag, sample counts, and raw-file list.
- `raw_start_{0,1,2}.json`: one independent process start each; contains environment, randomized arm observations, CUDA-event/host measurements, correctness, memory, energy/profiler data where available, and unsupported-backend errors.
- `summary.json`: machine-readable aggregation and 10,000-resample paired hierarchical bootstrap intervals.
- `summary.md`: human-readable matched table across 14 shapes.

Design: seed `20260709`; 3 independent process starts; 5 warmups and 30 measurements per arm per start; arm order randomized; full suite; profiler requested; 0.5-second energy loop. The static-policy arm is a diagnostic/manual equivalent, not the implemented runtime guard. Because cuDNN plans are shared within a process, this study is warm fixed-shape evidence and intentionally delegates cold break-even to the two fresh-process studies.

### `sm120_growing_decode/`

- `manifest.json`: the complete randomized order of all 12 fresh-process jobs and the raw-file list.
- `raw_growing_decode_b1_k{512,4096}_{upstream_default,cudnn_before_math}_start{0,1,2}.json`: 2 traces × 2 arms × 3 independent fresh processes.
- `summary.json`: machine-readable cold/warm totals, break-even estimates, finiteness checks, and 10,000-resample intervals.
- `summary.md`: compact cold/reuse table.

Design: seed `20260709`; 30 measured requests per job; each request traverses 12 monotonically increasing KV lengths; every trace/arm/start is a new process; parent randomizes all jobs. The uncertainty calculation treats each complete 30-request process total as one independent observation so the one-time cold plan cannot be resampled away as if it were a warm request.

### `sm120_prefill_break_even/`

- `manifest.json`: exact command, dirty-worktree state, source SHA-256 map, complete randomized order of 27 jobs, time limit, and raw-file list.
- `raw_prefill_{128,512,2048}_{upstream,persistent_public_manual,runtime_guard}_start{0,1,2}.json`: 3 shapes × 3 arms × 3 independent fresh processes.
- `summary.json`: machine-readable totals including prewarm, steady-state values, break-even estimates, correctness, and 10,000-resample intervals.
- `summary.md`: human-readable total-cost and guard-versus-manual tables.

Design: seed `20260709`; 30 calls per process; every shape/arm/start is a new process; parent randomizes all jobs. Candidate totals include one explicit forced-cuDNN prewarm. Total-cost intervals resample the three paired process totals; with only three independent starts, their endpoints should not be treated as high-precision tail estimates.

### `l4_synthetic/`

- `manifest.json`: in-container benchmark command and raw-file list. Its `estimated_gpu_cost_usd: 0.0` is the inner benchmark's local-cost placeholder, **not** the Modal bill.
- `modal_provenance.json`: authoritative Modal duration/cost, price snapshot, source hashes, container/dependency versions, commit, and an `nvidia-smi -q` capture with device identifiers redacted.
- `raw_start_{0,1,2}.json`: three independent in-container process starts with the same schema as the local fixed-shape study.
- `summary.json` and `summary.md`: machine- and human-readable full-suite aggregations.

Design: seed `20260709`; 3 process starts; 5 warmups and 30 measurements per arm per start; randomized arm order; full suite; profiler requested; 0.5-second energy loop; 10,000-resample paired hierarchical intervals.

### `l4_qwen7b/`

- `modal_provenance.json`: authoritative Modal duration/cost, source hash, dirty-worktree flag, dependencies, exact model revision, and an `nvidia-smi -q` capture with device identifiers redacted.
- `processes/{00..11}_{arm}_start{0,1,2}.json`: all 12 randomized fresh-process jobs. The numeric prefix is execution order; there are 4 arms × 3 starts.
- `raw.json`: aggregate machine-readable configuration, randomized job order, and process records.
- `summary.json`: arm policies, matched metrics, 2,000-resample paired hierarchical intervals, definitions, and run-integrity status.
- `summary.md`: matched TTFT, ITL, E2E, throughput, SLO, and exact-output tables.

Design: seed `20260709`; 3 fresh process starts per arm; 1 warmup and 30 measured requests per process; randomized arm/start order; 512 prompt tokens and 4 greedy output tokens. SLOs are TTFT ≤1000 ms, per-request p95 ITL ≤100 ms, and E2E ≤2000 ms. Each request has only three decode intervals, so its interpolated p95 is coarse. SLO goodput is passing output tokens divided by total measured E2E time. Almost every SLO miss is the same periodic request index, so this direct-HF goodput is a harness diagnostic rather than production-serving goodput. TTFT includes prefill, final-token logits, greedy selection, and the first output token. This is direct Hugging Face inference, not a continuous-batching server benchmark.

All four arms generated the same greedy tokens on 90/90 paired requests. The cuDNN-first arm nevertheless matched upstream's first-token top-five IDs on only 87/90 requests; among matching-ID requests its maximum top-five logit difference was 0.09375. Exact greedy agreement therefore does not establish sampling or log-probability equivalence.

## Reproduction commands

Run from the repository root. The commands below preserve the recorded experimental parameters and original local output names. Move or copy any existing output directory first if preservation matters.

### Local RTX 5060 studies (PowerShell)

```powershell
python scripts\benchmark_sdpa_guard.py --suite full --starts 3 --samples 30 --warmups 5 --profile --energy-seconds 0.5 --seed 20260709 --output-dir runs\sdpa_guard_local_full_final2

python scripts\benchmark_sdpa_shape_reuse.py --starts 3 --requests 30 --seed 20260709 --output-dir runs\sdpa_shape_reuse_local_final2

python scripts\benchmark_sdpa_prefill_break_even.py --starts 3 --requests 30 --seed 20260709 --output-dir runs\sdpa_prefill_break_even_local_final2
```

The growing-decode manifest records every experimental parameter and job order but, unlike the other two manifests, does not record the original output-directory argument. `runs\sdpa_shape_reuse_local_final2` above is a new deterministic reproduction destination, not a claim about the original path.

### Modal L4 synthetic study (PowerShell)

```powershell
$env:GPUALPHA_MODAL_GPU = 'L4'
python -m modal run scripts\modal_sdpa_guard_probe.py --gpu l4 --suite full --samples 30 --warmups 5 --energy-seconds 0.5 --seed 20260709
```

The command writes `runs\modal_sdpa_guard_l4_<epoch>.zip`. Its archive root is the file set retained under `l4_synthetic/`.

### Modal L4 Qwen2.5-7B study (PowerShell)

```powershell
$env:GPUALPHA_MODAL_GPU = 'L4'
python -m modal run scripts\modal_qwen7b_sdpa_policy_probe.py --gpu l4 --starts 3 --samples 30 --warmups 1 --prompt-tokens 512 --output-tokens 4 --ttft-slo-ms 1000 --itl-slo-ms 100 --e2e-slo-ms 2000 --bootstrap-resamples 2000 --seed 20260709
```

The command writes `runs\modal_qwen7b_sdpa_l4_<epoch>.zip`. Its archive root is the file set retained under `l4_qwen7b/`. The model is pinned to `Qwen/Qwen2.5-7B-Instruct@fe11104b620d588ccc049ff6631dd3ea002e3d98`; do not reproduce against an unpinned moving revision.

Modal CLI version for the synthetic submission was `1.5.0`. Authentication and access to the configured Hugging Face cache volume are external prerequisites and are not captured as repository state.

## Environment and source provenance

| Runs | Recorded source anchor | Runtime |
|---|---|---|
| `sm120_fixed_shape`, `sm120_growing_decode` | HEAD `3fc397ea52a13d77aa9de1d686a2084fd6428f4e`; no source hash or cleanliness flag in these two manifests | Windows 11 `10.0.26200`; Python 3.14.5; RTX 5060 8151 MiB, SM120, driver 610.62; PyTorch `2.11.0+cu128` (`70d99e998b4955e0049d13a98d77ae1b14db1f45`), CUDA 12.8, cuDNN 9.19.0, NumPy 2.4.6, nvidia-ml-py 13.590.48 |
| `sm120_prefill_break_even` | HEAD `11a84c2bdc24c86d713d4ef86eae32b3fa2e96ab`; worktree explicitly dirty; per-source SHA-256 values in `manifest.json` | Same local RTX 5060 environment |
| `l4_synthetic` | Submitted HEAD `65e0a5a61532419ed998d2a39fce58ce1304e238`; four source SHA-256 values in `modal_provenance.json` | CUDA 12.9 Ubuntu 22.04 base image; Python 3.12; L4 23034 MiB, SM89, driver 580.95.05; PyTorch `2.11.0+cu130` (same PyTorch git hash), runtime CUDA 13.0, cuDNN 9.19.0, NumPy 2.4.2, nvidia-ml-py 13.590.48 |
| `l4_qwen7b` | Submitted HEAD `3fc397ea52a13d77aa9de1d686a2084fd6428f4e`; worktree explicitly dirty; runner SHA-256 `62f1087618c68c4edf8d2d6cf2130921394f23cf835cfc87b066869a3d6d20d7` | Same L4/driver/Torch stack; Transformers 5.13.0 and Accelerate 1.12.0; exact model revision above |

The CUDA `12.9.0-devel` string is the Modal image base; PyTorch reports CUDA 13.0 and `nvidia-smi` reports driver capability 13.0. These are distinct provenance fields, not a contradiction.

Commit IDs are not sufficient to reproduce artifacts explicitly marked dirty. For those runs, the SHA-256 records are authoritative for the captured source files. The fixed-shape and growing-decode artifacts do not record either source hashes or worktree cleanliness, so their exact uncommitted source state cannot be proven from the evidence bundle alone. This is a real provenance limitation. The starting/default-branch commit is also not recorded in these artifacts and is therefore not inferred here.

Before public staging, local absolute paths and GPU UUID/serial/PDI identifiers were mechanically replaced with explicit `<WORKTREE>` or `<REDACTED...>` markers. This post-collection privacy pass changed no timing, output, metric, source-hash, or experimental-configuration value.

## Modal cost ledger

| Retained hosted run | GPU seconds | Recorded rate | Estimated cost |
|---|---:|---:|---:|
| `l4_synthetic` | 94.463245916 | $0.000222/s | $0.0209708406 |
| `l4_qwen7b` | 321.590235924 | $0.000222/s | $0.0713930324 |
| **Retained Modal total** | **416.053481840** |  | **$0.0923638730** |

The price snapshot is dated 2026-07-09 and points to `https://modal.com/pricing`. Local RTX 5060 studies record $0 external GPU spend and do not attempt to value electricity or owned-hardware depreciation. This ledger deliberately includes only hosted runs retained in this directory; it is not a claim about charges from exploratory or discarded runs elsewhere.

### Excluded hosted attempts and blockers

| Modal app | Intended run | Outcome | Result/cost treatment |
|---|---|---|---|
| `ap-sbNVSbz9lVaoHiqvAhf5UE` | RTX-PRO-6000 probe | Rejected before GPU allocation with exact error: `Please add a payment method to use RTX-PRO-6000 GPU functions.` | No measurements retained; $0 GPU allocation cost attributed. |
| `ap-ZOWz4fsSZzuWs0elLmuGQB` | L4 Qwen2.5-7B, 2048 input / 16 output tokens, 3 starts × 30 requests × 4 arms, 2 warmups | Client timed out with exit 124 after 1204 seconds following a remote retry; progress reached job 10/12, then the app was manually stopped. | Incomplete run; no measurements retained. Actual billing was not captured; conservative maximum estimate is approximately $0.267. |

Thus the retained-result total remains $0.0923638730. Including the conservative maximum for the incomplete L4 attempt would put known retained-plus-excluded hosted spend at no more than approximately $0.3594; this upper bound is not presented as an actual invoice amount.

## Discarded-run policy

This README is a closed index: evidence outside `reports/safetune_sdpa/`—including files under `runs/`, loose ZIP archives, temporary outputs, and earlier same-name experiments—is exploratory or discarded and must not be pooled into these estimates. In particular:

1. A retained family must include raw process records plus a machine-readable summary and either a manifest or Modal provenance record.
2. Required starts/requests, randomized ordering, and finite measurements must be inspectable. Numerical equivalence checks are additionally required wherever equivalence is claimed; the growing-decode performance kill is explicitly retained as finite-only evidence.
3. A rerun goes into a new directory. It does not overwrite a retained family or replace individual arms selectively.
4. If a run is invalidated, discard the entire affected comparison rather than cherry-picking successful starts or requests. Document the reason before promoting any replacement into this directory.
5. Costs from discarded hosted runs stay in the excluded-attempt ledger above; they are not silently added to the retained-evidence total.

The Markdown summaries are presentation views. For reanalysis, use the JSON raw files and preserve the process-start hierarchy; do not treat the 90 requests from three starts as 90 independent process starts.
