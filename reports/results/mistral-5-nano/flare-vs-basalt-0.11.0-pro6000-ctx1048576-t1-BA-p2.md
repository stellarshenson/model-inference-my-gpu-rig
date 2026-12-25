# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 281.7 | 281.7 | 281.7 | 281.7 | 0.1 |
| 12 | 12 | 0 | 713.6 | 713.6 | 61.7 | 60.5 | 0.6 |
| 14 | 14 | 0 | 790.6 | 790.6 | 58.5 | 58.3 | 0.2 |
| 16 | 16 | 0 | 811.5 | 811.5 | 53.0 | 53.2 | 0.1 |

Maximum aggregate tok/s: 811.5 at level 16.
Peak aggregate mean: 811.5 tok/s at level 16.
Half-rate point: level 1 (level-1 per-request mean 281.7 tok/s, threshold 140.9 tok/s).
