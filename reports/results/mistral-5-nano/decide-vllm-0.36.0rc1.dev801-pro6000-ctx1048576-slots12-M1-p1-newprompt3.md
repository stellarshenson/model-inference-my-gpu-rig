# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 102.5 | 102.5 | 102.5 | 102.5 | 0.3 |
| 8 | 8 | 0 | 570.6 | 570.6 | 74.4 | 74.4 | 0.7 |
| 9 | 9 | 0 | 634.0 | 634.0 | 73.4 | 73.2 | 0.5 |
| 10 | 10 | 0 | 687.2 | 687.2 | 71.8 | 71.2 | 0.8 |

Maximum aggregate tok/s: 687.2 at level 10.
Peak aggregate mean: 687.2 tok/s at level 10.
Half-rate point: level 10 (level-1 per-request mean 102.5 tok/s, threshold 51.3 tok/s).
