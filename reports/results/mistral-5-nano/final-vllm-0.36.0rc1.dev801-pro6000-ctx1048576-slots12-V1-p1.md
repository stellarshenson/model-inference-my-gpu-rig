# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 109.0 | 107.9 | 107.9 | 107.9 | 0.3 |
| 10 | 20 | 0 | 751.1 | 746.3 | 76.9 | 77.1 | 0.7 |
| 12 | 24 | 0 | 887.2 | 868.0 | 74.4 | 74.7 | 0.9 |

Maximum aggregate tok/s: 887.2 at level 12.
Peak aggregate mean: 868.0 tok/s at level 12.
Half-rate point: level 12 (level-1 per-request mean 107.9 tok/s, threshold 53.9 tok/s).
