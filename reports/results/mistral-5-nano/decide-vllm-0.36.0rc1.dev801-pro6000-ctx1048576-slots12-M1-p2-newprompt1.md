# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 87.9 | 87.9 | 87.9 | 87.9 | 0.3 |
| 8 | 8 | 0 | 606.2 | 606.2 | 80.2 | 79.6 | 0.5 |
| 9 | 9 | 0 | 600.5 | 600.5 | 74.0 | 74.7 | 0.5 |
| 10 | 10 | 0 | 691.8 | 691.8 | 74.8 | 74.1 | 0.6 |

Maximum aggregate tok/s: 691.8 at level 10.
Peak aggregate mean: 691.8 tok/s at level 10.
Half-rate point: level 10 (level-1 per-request mean 87.9 tok/s, threshold 44.0 tok/s).
