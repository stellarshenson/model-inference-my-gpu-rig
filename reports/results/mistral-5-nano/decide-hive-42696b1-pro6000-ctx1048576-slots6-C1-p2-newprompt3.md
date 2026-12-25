# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 237.6 | 237.6 | 237.6 | 237.6 | 0.0 |
| 4 | 4 | 0 | 529.4 | 529.4 | 133.6 | 133.0 | 0.1 |
| 5 | 5 | 0 | 584.6 | 584.6 | 120.5 | 119.1 | 0.1 |
| 6 | 6 | 0 | 642.9 | 642.9 | 108.5 | 107.9 | 0.2 |

Maximum aggregate tok/s: 642.9 at level 6.
Peak aggregate mean: 642.9 tok/s at level 6.
Half-rate point: level 5 (level-1 per-request mean 237.6 tok/s, threshold 118.8 tok/s).
