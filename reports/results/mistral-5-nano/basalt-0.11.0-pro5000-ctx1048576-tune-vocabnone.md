# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 251.3 | 246.8 | 246.8 | 246.9 | 0.0 |
| 2 | 6 | 0 | 268.8 | 260.8 | 130.4 | 133.4 | 0.0 |
| 4 | 12 | 0 | 394.2 | 387.1 | 96.8 | 96.4 | 0.1 |
| 8 | 24 | 0 | 567.8 | 558.5 | 69.9 | 71.0 | 0.1 |

Maximum aggregate tok/s: 567.8 at level 8.
Peak aggregate mean: 558.5 tok/s at level 8.
Half-rate point: level 2 (level-1 per-request mean 246.8 tok/s, threshold 123.4 tok/s).
