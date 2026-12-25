# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 70.5 | 70.5 | 70.5 | 70.5 | 0.6 |
| 2 | 2 | 0 | 109.9 | 109.9 | 55.0 | 55.0 | 1.1 |
| 4 | 4 | 0 | 159.9 | 159.9 | 41.1 | 41.3 | 1.5 |
| 8 | 8 | 0 | 353.1 | 353.1 | 44.9 | 44.7 | 1.6 |
| 12 | 12 | 0 | 544.0 | 544.0 | 46.4 | 46.4 | 1.4 |
| 14 | 14 | 0 | 591.6 | 591.6 | 43.6 | 43.7 | 1.6 |
| 16 | 16 | 0 | 464.1 | 464.1 | 29.6 | 29.6 | 1.8 |
| 32 | 32 | 0 | 528.9 | 528.9 | 23.8 | 20.2 | 3.8 |

Maximum aggregate tok/s: 591.6 at level 14.
Peak aggregate mean: 591.6 tok/s at level 14.
Half-rate point: level 14 (level-1 per-request mean 70.5 tok/s, threshold 35.2 tok/s).
