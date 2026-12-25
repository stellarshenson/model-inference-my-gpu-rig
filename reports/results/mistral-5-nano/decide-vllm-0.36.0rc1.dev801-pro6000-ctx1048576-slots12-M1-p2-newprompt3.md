# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 98.8 | 98.8 | 98.8 | 98.8 | 0.2 |
| 8 | 8 | 0 | 592.2 | 592.2 | 78.3 | 78.5 | 0.5 |
| 9 | 9 | 0 | 621.8 | 621.8 | 72.1 | 72.3 | 0.6 |
| 10 | 10 | 0 | 706.2 | 706.2 | 75.0 | 74.9 | 0.5 |

Maximum aggregate tok/s: 706.2 at level 10.
Peak aggregate mean: 706.2 tok/s at level 10.
Half-rate point: level 10 (level-1 per-request mean 98.8 tok/s, threshold 49.4 tok/s).
