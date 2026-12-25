# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 112.7 | 112.7 | 112.7 | 112.7 | 0.2 |
| 8 | 8 | 0 | 659.5 | 659.5 | 87.7 | 88.1 | 0.6 |
| 9 | 9 | 0 | 736.5 | 736.5 | 84.8 | 85.4 | 0.4 |
| 10 | 10 | 0 | 825.5 | 825.5 | 85.2 | 84.6 | 0.4 |

Maximum aggregate tok/s: 825.5 at level 10.
Peak aggregate mean: 825.5 tok/s at level 10.
Half-rate point: level 10 (level-1 per-request mean 112.7 tok/s, threshold 56.4 tok/s).
