# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 221.3 | 221.3 | 221.3 | 221.3 | 0.0 |
| 4 | 4 | 0 | 498.9 | 498.9 | 132.8 | 130.0 | 0.1 |
| 5 | 5 | 0 | 553.8 | 553.8 | 113.8 | 113.3 | 0.1 |
| 6 | 6 | 0 | 619.4 | 619.4 | 107.7 | 106.6 | 0.2 |

Maximum aggregate tok/s: 619.4 at level 6.
Peak aggregate mean: 619.4 tok/s at level 6.
Half-rate point: level 5 (level-1 per-request mean 221.3 tok/s, threshold 110.7 tok/s).
