# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 305.7 | 305.7 | 305.7 | 305.7 | 0.1 |
| 10 | 10 | 0 | 897.0 | 897.0 | 90.1 | 89.9 | 0.6 |
| 12 | 12 | 0 | 994.0 | 994.0 | 83.2 | 83.3 | 0.3 |

Maximum aggregate tok/s: 994.0 at level 12.
Peak aggregate mean: 994.0 tok/s at level 12.
Half-rate point: level 1 (level-1 per-request mean 305.7 tok/s, threshold 152.9 tok/s).
