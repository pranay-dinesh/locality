# Correctness-guarded SDPA dispatch summary

The runtime guard is only allowed to dispatch after an out-of-band warm-plan signal. The static-policy column is a diagnostic/manual equivalent, not the implemented guard.

| Shape | Workload | Upstream mean ms | Runtime guard mean ms | Guard vs upstream (95% CI) | Preselected manual mean ms | Manual vs upstream (95% CI) | Guard vs manual (95% CI) | Best observed manual |
|---|---|---:|---:|---:|---:|---:|---:|---|
| prefill_128 | prefill_heavy | 0.0906 | 0.1131 | -24.8% [-34.9, -9.2] | 0.0881 | 2.7% [-6.7, 17.1] | -28.3% [-34.7, -23.0] | upstream_default |
| prefill_512 | prefill_heavy | 0.1068 | 0.1310 | -22.7% [-28.7, -16.7] | 0.1063 | 0.4% [-6.0, 6.7] | -23.3% [-28.3, -18.3] | manual_flash_cudnn_math_static |
| prefill_2048 | long_context_prefill | 0.5965 | 0.6366 | -6.7% [-9.4, -4.3] | 0.6036 | -1.2% [-3.8, 1.3] | -5.5% [-7.6, -3.5] | upstream_default |
| decode_512 | decode_heavy | 0.1451 | 0.1601 | -10.4% [-14.0, -7.0] | 0.1439 | 0.8% [-4.6, 5.7] | -11.3% [-15.6, -5.4] | cudnn_first_static |
| decode_4096 | decode_heavy | 0.1454 | 0.1625 | -11.8% [-17.1, -6.1] | 0.1453 | 0.0% [-4.5, 4.7] | -11.8% [-15.1, -8.5] | cudnn_first_static |
| long_decode_16384 | long_context_decode | 0.1687 | 0.1846 | -9.4% [-21.8, 1.8] | 0.1624 | 3.7% [-9.7, 16.3] | -13.6% [-25.0, -3.1] | manual_flash_cudnn_math_static |
| verify_2 | speculative_verification | 1.7963 | 1.8160 | -1.1% [-1.4, -0.8] | 0.3901 | 78.3% [78.1, 78.4] | -365.5% [-368.8, -362.3] | cudnn_first_static |
| verify_4 | speculative_verification | 1.8426 | 1.8785 | -1.9% [-5.1, -0.6] | 0.3876 | 79.0% [78.7, 79.2] | -384.7% [-398.7, -376.3] | cudnn_first_static |
| verify_8 | speculative_verification | 1.9169 | 1.9337 | -0.9% [-1.1, -0.5] | 0.3907 | 79.6% [79.3, 79.8] | -394.9% [-400.3, -387.1] | cudnn_first_static |
| batched_decode_b8 | batched_decode | 0.3264 | 0.3410 | -4.5% [-11.9, 2.3] | 0.3116 | 4.6% [-1.7, 10.6] | -9.5% [-17.9, -0.8] | cudnn_first_static |
| batched_decode_b32 | batched_decode | 1.2634 | 1.2942 | -2.4% [-5.0, 0.7] | 1.2566 | 0.5% [-2.9, 3.8] | -3.0% [-5.4, -0.4] | cudnn_first_static |
| mha_prefill_64 | mha_regression_control | 0.1207 | 0.1417 | -17.4% [-21.1, -13.9] | 0.1213 | -0.5% [-3.5, 2.3] | -16.8% [-21.1, -13.0] | upstream_default |
| mha_prefill_128 | mha_regression_control | 0.1184 | 0.1377 | -16.2% [-19.7, -12.9] | 0.1180 | 0.3% [-2.9, 3.2] | -16.6% [-20.2, -13.1] | upstream_default |
| mha_prefill_512 | mha_regression_control | 0.1352 | 0.1522 | -12.5% [-16.4, -8.8] | 0.1335 | 1.3% [-1.6, 4.0] | -14.0% [-17.5, -10.4] | cudnn_first_static |
