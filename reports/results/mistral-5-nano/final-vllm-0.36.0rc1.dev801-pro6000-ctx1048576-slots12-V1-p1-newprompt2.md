# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 107.4 | 107.4 | 107.4 | 107.4 | 0.2 |
| 10 | 10 | 0 | 808.7 | 808.7 | 83.7 | 82.9 | 0.5 |
| 12 | 12 | 0 | 942.8 | 942.8 | 82.7 | 82.9 | 0.4 |

Maximum aggregate tok/s: 942.8 at level 12.
Peak aggregate mean: 942.8 tok/s at level 12.
Half-rate point: level 12 (level-1 per-request mean 107.4 tok/s, threshold 53.7 tok/s).
