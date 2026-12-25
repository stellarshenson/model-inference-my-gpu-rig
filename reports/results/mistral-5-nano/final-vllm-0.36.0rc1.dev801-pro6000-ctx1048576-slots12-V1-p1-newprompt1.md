# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 107.0 | 107.0 | 107.0 | 107.0 | 0.2 |
| 10 | 10 | 0 | 730.7 | 730.7 | 79.7 | 80.0 | 0.5 |
| 12 | 12 | 0 | 856.8 | 856.8 | 75.7 | 74.8 | 0.4 |

Maximum aggregate tok/s: 856.8 at level 12.
Peak aggregate mean: 856.8 tok/s at level 12.
Half-rate point: level 12 (level-1 per-request mean 107.0 tok/s, threshold 53.5 tok/s).
