# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 253.7 | 253.7 | 253.7 | 253.7 | 0.1 |
| 4 | 4 | 0 | 533.4 | 533.4 | 135.2 | 134.5 | 0.1 |
| 5 | 5 | 0 | 565.2 | 565.2 | 115.8 | 115.2 | 0.1 |
| 6 | 6 | 0 | 642.9 | 642.9 | 109.2 | 109.0 | 0.2 |

Maximum aggregate tok/s: 642.9 at level 6.
Peak aggregate mean: 642.9 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 253.7 tok/s, threshold 126.8 tok/s).
