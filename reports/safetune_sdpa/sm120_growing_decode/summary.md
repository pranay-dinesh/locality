# Growing-KV cold and reuse result

| Trace | First upstream ms | First cuDNN ms | Warm upstream ms | Warm cuDNN ms | 30-request improvement (95% CI) | Break-even requests |
|---|---:|---:|---:|---:|---:|---:|
| growing_decode_b1_k512 | 133.25 | 3809.33 | 3.84 | 1.15 | -1470.6% [-1538.4, -1423.0] | 1365 |
| growing_decode_b1_k4096 | 149.87 | 3872.39 | 13.84 | 1.09 | -608.1% [-627.2, -594.2] | 293 |
