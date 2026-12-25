# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 175.1 | 175.1 | 175.1 | 175.1 | 0.2 |
| 12 | 12 | 0 | 1003.9 | 1003.9 | 85.8 | 85.4 | 0.1 |
| 16 | 16 | 0 | 1196.8 | 1196.8 | 78.5 | 78.1 | 0.0 |

Maximum aggregate tok/s: 1196.8 at level 16.
Peak aggregate mean: 1196.8 tok/s at level 16.
Half-rate point: level 1 (level-1 per-request mean 175.1 tok/s, threshold 87.6 tok/s).
