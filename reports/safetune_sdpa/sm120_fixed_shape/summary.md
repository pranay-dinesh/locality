# Correctness-guarded SDPA dispatch summary

The runtime guard is only allowed to dispatch after an out-of-band warm-plan signal. The static-policy column is a diagnostic/manual equivalent, not the implemented guard.

| Shape | Workload | Upstream mean ms | Runtime guard mean ms | Guard vs upstream (95% CI) | Preselected manual mean ms | Manual vs upstream (95% CI) | Guard vs manual (95% CI) | Best observed manual |
|---|---|---:|---:|---:|---:|---:|---:|---|
| prefill_128 | prefill_heavy | 0.4739 | 0.2025 | 57.3% [52.5, 61.0] | 0.0964 | 79.6% [75.4, 83.5] | -109.9% [-141.9, -79.8] | cudnn_first_static |
| prefill_512 | prefill_heavy | 1.5494 | 0.2765 | 82.2% [80.5, 83.4] | 0.1865 | 88.0% [86.2, 89.7] | -48.2% [-79.3, -24.8] | manual_flash_cudnn_math_static |
| prefill_2048 | long_context_prefill | 23.8111 | 1.1023 | 95.4% [95.2, 95.5] | 1.0068 | 95.8% [95.7, 95.9] | -9.5% [-15.4, -4.7] | cudnn_first_static |
| decode_512 | decode_heavy | 0.3508 | 0.3518 | -0.3% [-10.9, 8.7] | 0.0903 | 74.3% [71.6, 76.6] | -289.7% [-340.6, -244.5] | cudnn_first_static |
| decode_4096 | decode_heavy | 1.1184 | 1.1105 | 0.7% [-3.2, 4.0] | 0.1404 | 87.4% [85.8, 88.9] | -690.9% [-790.5, -605.0] | cudnn_first_static |
| long_decode_16384 | long_context_decode | 5.1602 | 5.2498 | -1.7% [-8.5, 1.3] | 0.2022 | 96.1% [95.7, 96.4] | -2496.5% [-2722.0, -2276.5] | manual_flash_cudnn_math_static |
| verify_2 | speculative_verification | 1.1681 | 1.2000 | -2.7% [-10.7, 3.0] | 0.3818 | 67.3% [64.4, 70.2] | -214.3% [-243.6, -189.3] | manual_flash_cudnn_math_static |
| verify_4 | speculative_verification | 1.1828 | 1.2174 | -2.9% [-13.1, 2.3] | 0.3780 | 68.0% [66.1, 69.9] | -222.0% [-256.2, -198.5] | cudnn_first_static |
| verify_8 | speculative_verification | 1.2962 | 1.3151 | -1.5% [-4.0, 1.1] | 0.3876 | 70.1% [67.8, 72.1] | -239.3% [-264.5, -213.4] | cudnn_first_static |
| batched_decode_b8 | batched_decode | 8.8817 | 9.1254 | -2.7% [-9.3, -0.1] | 0.3064 | 96.6% [96.4, 96.7] | -2878.5% [-3089.7, -2720.0] | cudnn_first_static |
| batched_decode_b32 | batched_decode | 35.3204 | 35.3658 | -0.1% [-0.9, 0.5] | 0.8002 | 97.7% [97.7, 97.8] | -4319.9% [-4473.9, -4179.9] | manual_flash_cudnn_math_static |
| mha_prefill_64 | mha_regression_control | 0.0663 | 0.0819 | -23.4% [-45.8, -9.1] | 0.0731 | -10.1% [-30.9, 4.0] | -12.1% [-40.2, 9.0] | manual_flash_cudnn_math_static |
| mha_prefill_128 | mha_regression_control | 0.0680 | 0.0863 | -26.8% [-49.2, -4.5] | 0.0703 | -3.3% [-19.6, 10.3] | -22.8% [-46.5, -0.0] | upstream_default |
| mha_prefill_512 | mha_regression_control | 0.1280 | 0.1386 | -8.3% [-28.0, 7.7] | 0.1253 | 2.1% [-14.1, 15.2] | -10.6% [-26.9, 3.0] | cudnn_first_static |
