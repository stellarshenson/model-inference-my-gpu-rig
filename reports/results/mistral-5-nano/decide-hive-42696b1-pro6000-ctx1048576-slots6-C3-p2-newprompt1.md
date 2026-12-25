# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 257.2 | 257.2 | 257.2 | 257.2 | 0.0 |
| 4 | 4 | 0 | 553.6 | 553.6 | 140.1 | 139.9 | 0.1 |
| 5 | 5 | 0 | 578.0 | 578.0 | 133.0 | 124.8 | 0.1 |
| 6 | 6 | 0 | 635.9 | 635.9 | 109.4 | 109.9 | 0.2 |

Maximum aggregate tok/s: 635.9 at level 6.
Peak aggregate mean: 635.9 tok/s at level 6.
Half-rate point: level 5 (level-1 per-request mean 257.2 tok/s, threshold 128.6 tok/s).
