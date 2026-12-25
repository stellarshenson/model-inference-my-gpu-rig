# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 307.8 | 307.8 | 307.8 | 307.8 | 0.0 |
| 4 | 4 | 0 | 611.7 | 611.7 | 158.1 | 155.5 | 0.1 |
| 5 | 5 | 0 | 676.1 | 676.1 | 136.6 | 136.2 | 0.1 |
| 6 | 6 | 0 | 739.2 | 739.2 | 124.1 | 124.2 | 0.2 |

Maximum aggregate tok/s: 739.2 at level 6.
Peak aggregate mean: 739.2 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 307.8 tok/s, threshold 153.9 tok/s).
