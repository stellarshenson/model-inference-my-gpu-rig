# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 213.8 | 204.3 | 204.3 | 202.6 | 0.1 |
| 2 | 6 | 0 | 226.7 | 216.6 | 108.5 | 111.6 | 0.1 |
| 4 | 12 | 0 | 412.3 | 391.9 | 98.0 | 100.0 | 0.1 |
| 8 | 24 | 0 | 524.6 | 498.0 | 62.4 | 63.4 | 0.2 |

Maximum aggregate tok/s: 524.6 at level 8.
Peak aggregate mean: 498.0 tok/s at level 8.
Half-rate point: level 2 (level-1 per-request mean 204.3 tok/s, threshold 102.1 tok/s).
