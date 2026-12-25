# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 309.2 | 307.0 | 307.0 | 307.0 | 0.1 |
| 10 | 20 | 0 | 927.6 | 875.1 | 87.7 | 88.0 | 0.6 |
| 12 | 24 | 0 | 742.4 | 704.7 | 58.9 | 58.9 | 0.2 |

Maximum aggregate tok/s: 927.6 at level 10.
Peak aggregate mean: 875.1 tok/s at level 10.
Half-rate point: level 1 (level-1 per-request mean 307.0 tok/s, threshold 153.5 tok/s).
