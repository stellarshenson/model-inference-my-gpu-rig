# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 251.3 | 248.4 | 248.4 | 248.4 | 0.0 |
| 4 | 8 | 0 | 547.7 | 534.7 | 135.8 | 135.5 | 0.1 |
| 5 | 10 | 0 | 596.3 | 592.8 | 121.7 | 119.5 | 0.1 |
| 6 | 12 | 0 | 653.0 | 627.2 | 111.2 | 110.7 | 0.1 |

Maximum aggregate tok/s: 653.0 at level 6.
Peak aggregate mean: 627.2 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 248.4 tok/s, threshold 124.2 tok/s).
