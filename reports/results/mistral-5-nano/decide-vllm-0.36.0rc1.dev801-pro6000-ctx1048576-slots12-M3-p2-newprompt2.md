# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 117.8 | 117.8 | 117.8 | 117.8 | 0.2 |
| 8 | 8 | 0 | 691.2 | 691.2 | 88.9 | 88.4 | 0.4 |
| 9 | 9 | 0 | 721.4 | 721.4 | 83.2 | 82.2 | 0.4 |
| 10 | 10 | 0 | 806.7 | 806.7 | 85.8 | 85.9 | 0.4 |
| 11 | 11 | 0 | 889.2 | 889.2 | 83.6 | 83.1 | 0.5 |
| 12 | 12 | 0 | 967.8 | 967.8 | 83.6 | 82.9 | 0.4 |

Maximum aggregate tok/s: 967.8 at level 12.
Peak aggregate mean: 967.8 tok/s at level 12.
Half-rate point: level 12 (level-1 per-request mean 117.8 tok/s, threshold 58.9 tok/s).
