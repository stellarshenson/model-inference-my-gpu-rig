# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 269.4 | 254.5 | 254.5 | 251.8 | 0.0 |
| 2 | 6 | 0 | 270.3 | 246.2 | 123.1 | 131.9 | 0.1 |
| 4 | 12 | 0 | 367.4 | 361.2 | 90.5 | 90.3 | 0.1 |
| 8 | 24 | 0 | 522.5 | 481.6 | 60.3 | 59.6 | 0.2 |

Maximum aggregate tok/s: 522.5 at level 8.
Peak aggregate mean: 481.6 tok/s at level 8.
Half-rate point: level 1 (level-1 per-request mean 254.5 tok/s, threshold 127.3 tok/s).
