# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 95.3 | 93.0 | 93.0 | 93.8 | 0.5 |
| 2 | 6 | 0 | 175.1 | 165.1 | 84.5 | 85.3 | 0.8 |
| 4 | 12 | 0 | 330.8 | 323.7 | 82.2 | 82.5 | 0.6 |
| 8 | 24 | 0 | 586.2 | 575.0 | 74.3 | 74.0 | 0.8 |
| 16 | 48 | 0 | 940.5 | 908.8 | 59.2 | 59.3 | 1.4 |
| 32 | 96 | 0 | 1364.8 | 1323.9 | 43.0 | 43.5 | 2.4 |

Maximum aggregate tok/s: 1364.8 at level 32.
Peak aggregate mean: 1323.9 tok/s at level 32.
Half-rate point: level 16 (level-1 per-request mean 93.0 tok/s, threshold 46.5 tok/s).
