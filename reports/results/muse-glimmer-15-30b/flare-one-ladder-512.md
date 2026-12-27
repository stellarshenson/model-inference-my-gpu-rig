# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 473.5 | 438.3 | 438.3 | 472.7 | 0.1 |
| 2 | 6 | 0 | 473.7 | 471.9 | 353.9 | 353.8 | 0.6 |
| 4 | 12 | 0 | 467.9 | 465.7 | 242.8 | 194.0 | 1.7 |
| 8 | 24 | 0 | 460.6 | 456.8 | 155.5 | 102.9 | 3.9 |
| 16 | 48 | 0 | 448.8 | 445.0 | 94.4 | 52.7 | 8.6 |
| 32 | 96 | 0 | 439.5 | 439.1 | 55.7 | 26.7 | 18.1 |

Maximum aggregate tok/s: 473.7 at level 2.
Peak aggregate mean: 471.9 tok/s at level 2.
Half-rate point: level 4 (level-1 per-request mean 438.3 tok/s, threshold 219.1 tok/s).
