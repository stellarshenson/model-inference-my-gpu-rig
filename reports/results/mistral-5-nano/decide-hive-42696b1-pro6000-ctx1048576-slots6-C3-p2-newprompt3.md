# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 232.1 | 232.1 | 232.1 | 232.1 | 0.0 |
| 4 | 4 | 0 | 523.7 | 523.7 | 132.6 | 132.3 | 0.1 |
| 5 | 5 | 0 | 581.3 | 581.3 | 119.2 | 119.1 | 0.1 |
| 6 | 6 | 0 | 639.2 | 639.2 | 107.9 | 107.6 | 0.2 |

Maximum aggregate tok/s: 639.2 at level 6.
Peak aggregate mean: 639.2 tok/s at level 6.
Half-rate point: level 5 (level-1 per-request mean 232.1 tok/s, threshold 116.0 tok/s).
