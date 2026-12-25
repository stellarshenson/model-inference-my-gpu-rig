# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 75.7 | 75.7 | 75.7 | 75.7 | 0.5 |
| 2 | 2 | 0 | 99.5 | 99.5 | 50.5 | 50.5 | 1.2 |
| 4 | 4 | 0 | 196.2 | 196.2 | 49.5 | 49.4 | 1.0 |
| 8 | 8 | 0 | 339.0 | 339.0 | 42.9 | 43.0 | 1.4 |
| 12 | 12 | 0 | 492.5 | 492.5 | 41.6 | 41.4 | 1.3 |
| 14 | 14 | 0 | 556.7 | 556.7 | 40.4 | 40.3 | 1.4 |
| 16 | 16 | 0 | 616.1 | 616.1 | 39.7 | 39.8 | 1.7 |
| 32 | 32 | 0 | 455.4 | 455.4 | 19.2 | 16.8 | 4.3 |

Maximum aggregate tok/s: 616.1 at level 16.
Peak aggregate mean: 616.1 tok/s at level 16.
Half-rate point: level 16 (level-1 per-request mean 75.7 tok/s, threshold 37.9 tok/s).
