# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 74.6 | 74.6 | 74.6 | 74.6 | 0.6 |
| 2 | 2 | 0 | 119.0 | 119.0 | 60.1 | 60.1 | 1.0 |
| 4 | 4 | 0 | 187.8 | 187.8 | 47.9 | 47.9 | 1.3 |
| 8 | 8 | 0 | 352.2 | 352.2 | 44.6 | 44.6 | 1.5 |
| 12 | 12 | 0 | 518.7 | 518.7 | 44.1 | 44.0 | 1.3 |
| 14 | 14 | 0 | 591.7 | 591.7 | 43.4 | 43.2 | 1.6 |
| 16 | 16 | 0 | 604.3 | 604.3 | 38.7 | 38.7 | 1.8 |
| 32 | 32 | 0 | 613.2 | 613.2 | 25.7 | 24.0 | 3.2 |

Maximum aggregate tok/s: 613.2 at level 32.
Peak aggregate mean: 613.2 tok/s at level 32.
Half-rate point: level 16 (level-1 per-request mean 74.6 tok/s, threshold 37.3 tok/s).
