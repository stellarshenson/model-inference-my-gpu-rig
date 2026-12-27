# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 387.1 | 340.5 | 340.5 | 338.6 | 0.3 |
| 2 | 6 | 0 | 392.1 | 388.1 | 291.6 | 291.3 | 0.7 |
| 4 | 12 | 0 | 391.2 | 389.2 | 202.3 | 161.6 | 2.0 |
| 8 | 24 | 0 | 384.8 | 381.7 | 129.6 | 85.9 | 4.8 |
| 16 | 48 | 0 | 375.8 | 374.9 | 78.9 | 44.1 | 10.3 |
| 32 | 96 | 0 | 370.3 | 369.5 | 46.2 | 22.2 | 21.7 |

Maximum aggregate tok/s: 392.1 at level 2.
Peak aggregate mean: 389.2 tok/s at level 4.
Half-rate point: level 4 (level-1 per-request mean 340.5 tok/s, threshold 170.3 tok/s).
