# Causal-prefill SDPA prewarm break-even

Each arm/shape/start ran in a fresh process. Candidate totals include one explicit forced-cuDNN prewarm followed by 30 calls. Positive improvement means lower total time.

| Shape | Arm | Prewarm mean ms | 30-call total mean ms | Total improvement (95% CI) | Steady call mean ms | Break-even calls | Correct |
|---|---|---:|---:|---:|---:|---:|---|
| prefill_128 | upstream | 0.00 | 151.34 | baseline | 0.4117 | n/a | yes |
| prefill_128 | persistent_public_manual | 323.61 | 326.37 | -115.7% [-119.6, -108.7] | 0.0719 | 953 | yes |
| prefill_128 | runtime_guard | 323.32 | 329.26 | -117.6% [-117.8, -117.1] | 0.1658 | 1315 | yes |
| prefill_512 | upstream | 0.00 | 187.46 | baseline | 1.5885 | n/a | yes |
| prefill_512 | persistent_public_manual | 327.88 | 333.24 | -77.8% [-89.6, -69.3] | 0.1536 | 229 | yes |
| prefill_512 | runtime_guard | 325.78 | 333.32 | -77.8% [-82.5, -74.9] | 0.2213 | 239 | yes |
| prefill_2048 | upstream | 0.00 | 846.03 | baseline | 23.8375 | n/a | yes |
| prefill_2048 | persistent_public_manual | 288.69 | 319.38 | 62.2% [62.2, 62.3] | 0.9984 | 13 | yes |
| prefill_2048 | runtime_guard | 296.14 | 329.05 | 61.1% [60.6, 61.9] | 1.0615 | 14 | yes |

## Runtime guard versus preselected public manual policy

Positive means the runtime guard is faster.

| Shape | 30-call total improvement (95% CI) | Steady-call improvement (95% CI) |
|---|---:|---:|
| prefill_128 | -0.9% [-4.3, 0.8] | -130.6% [-162.9, -98.6] |
| prefill_512 | -0.0% [-7.8, 7.2] | -44.1% [-67.9, -23.7] |
| prefill_2048 | -3.0% [-4.4, -0.8] | -6.3% [-9.4, -3.5] |

The total-cost interval resamples three paired process totals. With only three independent starts, inspect the reported per-start effects and do not interpret the bootstrap endpoints as high-precision tail estimates.
