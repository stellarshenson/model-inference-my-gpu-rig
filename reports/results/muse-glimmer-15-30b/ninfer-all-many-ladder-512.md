# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 74.8 | 74.4 | 74.4 | 74.3 | 0.1 |
| 2 | 6 | 0 | 141.1 | 140.4 | 70.2 | 70.1 | 0.1 |
| 4 | 12 | 0 | 279.1 | 276.3 | 69.1 | 69.5 | 0.1 |
| 8 | 24 | 0 | 506.5 | 498.0 | 62.3 | 63.1 | 0.2 |
| 16 | 48 | 0 | 1043.5 | 1007.0 | 63.1 | 65.0 | 0.4 |
| 32 | 96 | 0 | 1568.8 | 1495.8 | 46.9 | 49.0 | 0.6 |

Maximum aggregate tok/s: 1568.8 at level 32.
Peak aggregate mean: 1495.8 tok/s at level 32.
Half-rate point: level 32 (level-1 per-request mean 74.4 tok/s, threshold 37.2 tok/s).
