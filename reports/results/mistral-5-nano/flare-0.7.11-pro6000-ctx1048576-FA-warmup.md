# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 170.3 | 170.3 | 170.3 | 170.3 | 0.2 |
| 12 | 12 | 0 | 963.5 | 963.5 | 82.5 | 81.9 | 0.1 |
| 16 | 16 | 0 | 1214.3 | 1214.3 | 78.1 | 78.0 | 0.0 |

Maximum aggregate tok/s: 1214.3 at level 16.
Peak aggregate mean: 1214.3 tok/s at level 16.
Half-rate point: level 1 (level-1 per-request mean 170.3 tok/s, threshold 85.2 tok/s).
