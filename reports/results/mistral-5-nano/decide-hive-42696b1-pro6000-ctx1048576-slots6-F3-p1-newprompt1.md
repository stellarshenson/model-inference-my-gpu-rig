# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 269.0 | 269.0 | 269.0 | 269.0 | 0.1 |
| 4 | 4 | 0 | 518.6 | 518.6 | 135.8 | 134.9 | 0.1 |
| 5 | 5 | 0 | 585.9 | 585.9 | 126.1 | 120.9 | 0.1 |
| 6 | 6 | 0 | 669.7 | 669.7 | 118.1 | 117.3 | 0.2 |

Maximum aggregate tok/s: 669.7 at level 6.
Peak aggregate mean: 669.7 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 269.0 tok/s, threshold 134.5 tok/s).
