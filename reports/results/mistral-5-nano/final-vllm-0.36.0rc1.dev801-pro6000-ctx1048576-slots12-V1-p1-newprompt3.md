# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 107.0 | 107.0 | 107.0 | 107.0 | 0.2 |
| 10 | 10 | 0 | 698.3 | 698.3 | 71.9 | 71.9 | 0.4 |
| 12 | 12 | 0 | 800.2 | 800.2 | 73.1 | 72.9 | 0.4 |

Maximum aggregate tok/s: 800.2 at level 12.
Peak aggregate mean: 800.2 tok/s at level 12.
Half-rate point: level 12 (level-1 per-request mean 107.0 tok/s, threshold 53.5 tok/s).
