# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 239.8 | 220.3 | 220.3 | 212.8 | 0.1 |
| 2 | 6 | 0 | 265.1 | 239.1 | 119.8 | 123.8 | 0.1 |
| 4 | 12 | 0 | 362.2 | 339.3 | 85.0 | 84.3 | 0.1 |
| 8 | 24 | 0 | 548.2 | 504.3 | 63.1 | 60.8 | 0.1 |

Maximum aggregate tok/s: 548.2 at level 8.
Peak aggregate mean: 504.3 tok/s at level 8.
Half-rate point: level 2 (level-1 per-request mean 220.3 tok/s, threshold 110.1 tok/s).
