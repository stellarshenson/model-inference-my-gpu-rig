# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 330.1 | 330.1 | 330.1 | 330.1 | 0.1 |
| 10 | 10 | 0 | 959.6 | 959.6 | 96.1 | 96.1 | 0.5 |
| 12 | 12 | 0 | 1052.6 | 1052.6 | 88.0 | 88.2 | 0.3 |

Maximum aggregate tok/s: 1052.6 at level 12.
Peak aggregate mean: 1052.6 tok/s at level 12.
Half-rate point: level 1 (level-1 per-request mean 330.1 tok/s, threshold 165.0 tok/s).
