# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 232.6 | 232.6 | 232.6 | 232.6 | 0.1 |
| 12 | 12 | 0 | 672.4 | 672.4 | 59.1 | 58.9 | 0.7 |
| 14 | 14 | 0 | 718.4 | 718.4 | 54.8 | 54.7 | 0.2 |
| 16 | 16 | 0 | 791.8 | 791.8 | 52.9 | 52.8 | 0.1 |

Maximum aggregate tok/s: 791.8 at level 16.
Peak aggregate mean: 791.8 tok/s at level 16.
Half-rate point: level 1 (level-1 per-request mean 232.6 tok/s, threshold 116.3 tok/s).
