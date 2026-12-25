# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 94.7 | 94.7 | 94.7 | 94.7 | 0.3 |
| 8 | 8 | 0 | 572.0 | 572.0 | 75.9 | 75.7 | 0.7 |
| 9 | 9 | 0 | 604.5 | 604.5 | 71.0 | 70.4 | 0.6 |
| 10 | 10 | 0 | 680.3 | 680.3 | 72.7 | 73.0 | 0.5 |
| 11 | 11 | 0 | 752.6 | 752.6 | 73.1 | 72.4 | 0.5 |
| 12 | 12 | 0 | 780.3 | 780.3 | 70.7 | 71.0 | 0.6 |

Maximum aggregate tok/s: 780.3 at level 12.
Peak aggregate mean: 780.3 tok/s at level 12.
Half-rate point: level 12 (level-1 per-request mean 94.7 tok/s, threshold 47.4 tok/s).
