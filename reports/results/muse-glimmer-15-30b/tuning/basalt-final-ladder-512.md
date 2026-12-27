# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 439.2 | 420.1 | 420.1 | 420.4 | 0.1 |
| 2 | 6 | 0 | 437.8 | 435.5 | 326.1 | 324.8 | 0.7 |
| 4 | 12 | 0 | 432.6 | 429.0 | 222.7 | 178.1 | 1.9 |
| 8 | 24 | 0 | 421.9 | 419.3 | 142.0 | 94.3 | 4.4 |
| 16 | 48 | 0 | 412.5 | 408.7 | 86.2 | 48.1 | 9.5 |
| 32 | 96 | 0 | 403.7 | 403.0 | 50.0 | 24.2 | 19.9 |

Maximum aggregate tok/s: 439.2 at level 1.
Peak aggregate mean: 435.5 tok/s at level 2.
Half-rate point: level 4 (level-1 per-request mean 420.1 tok/s, threshold 210.0 tok/s).
