# Qwen2.5-7B SDPA policy probe

Model: `Qwen/Qwen2.5-7B-Instruct@fe11104b620d588ccc049ff6631dd3ea002e3d98`
GPU request: `l4`
Design: 3 independent process starts, 30 measured requests per arm, randomized arm/start order.

| Arm | Requests | TTFT median (ms) | ITL median (ms) | E2E median (ms) | Output tok/s | SLO pass | Exact vs upstream |
|---|---:|---:|---:|---:|---:|---:|---:|
| upstream | 90 | 170.412 | 59.473 | 350.874 | 16.679 | 96.7% | 100% |
| flash_only_public | 90 | 169.333 | 59.484 | 349.708 | 16.682 | 96.7% | 100.0% |
| cudnn_first_manual | 90 | 168.896 | 59.473 | 349.224 | 16.686 | 96.7% | 100.0% |
| manual_flash_efficient_cudnn_math | 90 | 170.262 | 59.692 | 350.980 | 16.641 | 97.8% | 100.0% |

## Paired improvements versus upstream

Positive means the candidate is better. Intervals are 95% paired hierarchical bootstrap intervals.

| Arm | TTFT | ITL | E2E | SLO goodput |
|---|---:|---:|---:|---:|
| flash_only_public | 0.63% [-0.57, 2.08] | -0.02% [-0.35, 0.33] | 0.33% [-0.37, 1.22] | 0.18% [-0.52, 0.95] |
| cudnn_first_manual | 0.89% [-0.47, 2.74] | 0.00% [-0.30, 0.30] | 0.47% [-0.30, 1.62] | 0.43% [-0.16, 1.17] |
| manual_flash_efficient_cudnn_math | 0.09% [-1.60, 2.16] | -0.37% [-0.76, 0.37] | -0.03% [-1.06, 1.31] | 1.25% [-1.20, 6.43] |

## Run integrity

All randomized arm/start jobs completed.

TTFT includes prefill and first-token selection. ITL excludes the first token. This is direct Hugging Face inference, not a continuous-batching serving benchmark.
