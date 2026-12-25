# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 303.3 | 303.3 | 303.3 | 303.3 | 0.1 |
| 10 | 10 | 0 | 873.1 | 873.1 | 87.6 | 87.4 | 0.5 |
| 12 | 12 | 0 | 1009.5 | 1009.5 | 84.7 | 85.0 | 0.3 |

Maximum aggregate tok/s: 1009.5 at level 12.
Peak aggregate mean: 1009.5 tok/s at level 12.
Half-rate point: level 1 (level-1 per-request mean 303.3 tok/s, threshold 151.6 tok/s).
