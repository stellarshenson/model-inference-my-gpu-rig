# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 263.9 | 263.9 | 263.9 | 263.9 | 0.0 |
| 12 | 12 | 0 | 625.2 | 625.2 | 54.0 | 54.0 | 0.1 |
| 14 | 14 | 0 | 684.6 | 684.6 | 51.2 | 51.0 | 0.1 |
| 16 | 16 | 0 | 711.1 | 711.1 | 46.7 | 46.4 | 0.2 |

Maximum aggregate tok/s: 711.1 at level 16.
Peak aggregate mean: 711.1 tok/s at level 16.
Half-rate point: level 1 (level-1 per-request mean 263.9 tok/s, threshold 132.0 tok/s).
