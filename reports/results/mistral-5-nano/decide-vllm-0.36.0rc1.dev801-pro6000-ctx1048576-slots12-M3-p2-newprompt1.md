# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 94.1 | 94.1 | 94.1 | 94.1 | 0.3 |
| 8 | 8 | 0 | 595.4 | 595.4 | 78.2 | 77.8 | 0.6 |
| 9 | 9 | 0 | 683.6 | 683.6 | 79.5 | 79.2 | 0.4 |
| 10 | 10 | 0 | 691.4 | 691.4 | 76.1 | 74.9 | 0.5 |
| 11 | 11 | 0 | 782.0 | 782.0 | 75.4 | 74.9 | 0.5 |
| 12 | 12 | 0 | 844.6 | 844.6 | 76.5 | 77.7 | 0.4 |

Maximum aggregate tok/s: 844.6 at level 12.
Peak aggregate mean: 844.6 tok/s at level 12.
Half-rate point: level 12 (level-1 per-request mean 94.1 tok/s, threshold 47.1 tok/s).
