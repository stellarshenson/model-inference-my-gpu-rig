# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 256.2 | 252.5 | 252.5 | 251.3 | 0.0 |
| 2 | 6 | 0 | 246.3 | 230.5 | 115.3 | 117.8 | 0.1 |
| 4 | 12 | 0 | 359.0 | 340.6 | 85.2 | 84.1 | 0.1 |
| 8 | 24 | 0 | 506.8 | 416.4 | 52.3 | 46.8 | 0.2 |

Maximum aggregate tok/s: 506.8 at level 8.
Peak aggregate mean: 416.4 tok/s at level 8.
Half-rate point: level 1 (level-1 per-request mean 252.5 tok/s, threshold 126.3 tok/s).
