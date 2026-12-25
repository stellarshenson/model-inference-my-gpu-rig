# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 113.9 | 113.9 | 113.9 | 113.9 | 0.3 |
| 8 | 8 | 0 | 682.1 | 682.1 | 88.8 | 88.0 | 0.5 |
| 9 | 9 | 0 | 720.2 | 720.2 | 83.2 | 82.1 | 0.5 |
| 10 | 10 | 0 | 789.8 | 789.8 | 81.9 | 81.6 | 0.6 |

Maximum aggregate tok/s: 789.8 at level 10.
Peak aggregate mean: 789.8 tok/s at level 10.
Half-rate point: level 10 (level-1 per-request mean 113.9 tok/s, threshold 57.0 tok/s).
