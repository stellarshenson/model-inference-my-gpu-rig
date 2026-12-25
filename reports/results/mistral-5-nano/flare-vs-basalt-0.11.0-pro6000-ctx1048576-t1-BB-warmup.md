# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 219.1 | 219.1 | 219.1 | 219.1 | 0.5 |
| 12 | 12 | 0 | 628.1 | 628.1 | 54.0 | 53.4 | 1.3 |
| 16 | 16 | 0 | 780.1 | 780.1 | 50.1 | 49.6 | 0.5 |

Maximum aggregate tok/s: 780.1 at level 16.
Peak aggregate mean: 780.1 tok/s at level 16.
Half-rate point: level 1 (level-1 per-request mean 219.1 tok/s, threshold 109.6 tok/s).
