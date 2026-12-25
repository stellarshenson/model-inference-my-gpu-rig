# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 248.4 | 239.9 | 239.9 | 245.8 | 0.1 |
| 2 | 6 | 0 | 285.2 | 257.2 | 128.7 | 137.1 | 0.1 |
| 4 | 12 | 0 | 371.6 | 357.5 | 89.5 | 88.1 | 0.1 |
| 8 | 24 | 0 | 534.1 | 484.8 | 60.7 | 59.7 | 0.1 |

Maximum aggregate tok/s: 534.1 at level 8.
Peak aggregate mean: 484.8 tok/s at level 8.
Half-rate point: level 2 (level-1 per-request mean 239.9 tok/s, threshold 119.9 tok/s).
