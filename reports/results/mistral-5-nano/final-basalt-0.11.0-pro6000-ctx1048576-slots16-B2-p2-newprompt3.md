# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 307.1 | 307.1 | 307.1 | 307.1 | 0.1 |
| 10 | 10 | 0 | 865.0 | 865.0 | 86.7 | 86.6 | 0.6 |
| 12 | 12 | 0 | 979.6 | 979.6 | 82.2 | 82.5 | 0.3 |

Maximum aggregate tok/s: 979.6 at level 12.
Peak aggregate mean: 979.6 tok/s at level 12.
Half-rate point: level 1 (level-1 per-request mean 307.1 tok/s, threshold 153.5 tok/s).
