# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 290.2 | 290.2 | 290.2 | 290.2 | 0.0 |
| 4 | 4 | 0 | 578.4 | 578.4 | 147.3 | 147.9 | 0.1 |
| 5 | 5 | 0 | 605.5 | 605.5 | 126.0 | 122.7 | 0.1 |
| 6 | 6 | 0 | 664.9 | 664.9 | 120.2 | 120.6 | 0.2 |

Maximum aggregate tok/s: 664.9 at level 6.
Peak aggregate mean: 664.9 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 290.2 tok/s, threshold 145.1 tok/s).
