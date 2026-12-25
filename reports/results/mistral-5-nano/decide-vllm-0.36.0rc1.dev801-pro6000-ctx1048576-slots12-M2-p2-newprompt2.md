# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 113.1 | 113.1 | 113.1 | 113.1 | 0.2 |
| 8 | 8 | 0 | 665.7 | 665.7 | 86.0 | 86.4 | 0.5 |
| 9 | 9 | 0 | 711.0 | 711.0 | 81.5 | 80.6 | 0.7 |
| 10 | 10 | 0 | 811.0 | 811.0 | 83.7 | 83.5 | 0.4 |

Maximum aggregate tok/s: 811.0 at level 10.
Peak aggregate mean: 811.0 tok/s at level 10.
Half-rate point: level 10 (level-1 per-request mean 113.1 tok/s, threshold 56.5 tok/s).
