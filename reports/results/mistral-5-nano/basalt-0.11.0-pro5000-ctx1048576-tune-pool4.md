# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 261.3 | 251.9 | 251.9 | 249.3 | 0.0 |
| 2 | 6 | 0 | 279.1 | 267.6 | 134.2 | 132.4 | 0.0 |
| 4 | 12 | 0 | 353.6 | 331.7 | 83.0 | 86.6 | 0.1 |
| 8 | 24 | 0 | 502.3 | 482.3 | 60.4 | 61.5 | 0.2 |

Maximum aggregate tok/s: 502.3 at level 8.
Peak aggregate mean: 482.3 tok/s at level 8.
Half-rate point: level 2 (level-1 per-request mean 251.9 tok/s, threshold 126.0 tok/s).
