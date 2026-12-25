# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 149.0 | 149.0 | 149.0 | 149.0 | 0.0 |
| 16 | 16 | 0 | 1165.6 | 1165.6 | 76.2 | 76.4 | 0.0 |
| 18 | 18 | 0 | 1231.9 | 1231.9 | 70.1 | 69.9 | 0.0 |
| 19 | 19 | 0 | 1246.1 | 1246.1 | 67.7 | 67.7 | 0.1 |
| 20 | 20 | 0 | 1290.4 | 1290.4 | 66.7 | 66.0 | 0.1 |

Maximum aggregate tok/s: 1290.4 at level 20.
Peak aggregate mean: 1290.4 tok/s at level 20.
Half-rate point: level 16 (level-1 per-request mean 149.0 tok/s, threshold 74.5 tok/s).
