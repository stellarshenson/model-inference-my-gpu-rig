# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 312.5 | 306.5 | 306.5 | 311.8 | 0.0 |
| 2 | 6 | 0 | 334.3 | 328.4 | 164.7 | 163.8 | 0.0 |
| 4 | 12 | 0 | 580.6 | 565.2 | 141.4 | 140.9 | 0.1 |
| 8 | 24 | 0 | 841.8 | 833.8 | 104.4 | 104.1 | 0.1 |

Maximum aggregate tok/s: 841.8 at level 8.
Peak aggregate mean: 833.8 tok/s at level 8.
Half-rate point: level 2 (level-1 per-request mean 306.5 tok/s, threshold 153.2 tok/s).
