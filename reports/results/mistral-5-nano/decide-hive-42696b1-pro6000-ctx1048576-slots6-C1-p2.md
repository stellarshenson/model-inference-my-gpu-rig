# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 251.5 | 247.7 | 247.7 | 247.7 | 0.0 |
| 4 | 8 | 0 | 541.5 | 540.7 | 137.0 | 137.3 | 0.1 |
| 5 | 10 | 0 | 612.2 | 611.3 | 123.7 | 123.1 | 0.1 |
| 6 | 12 | 0 | 671.4 | 669.1 | 118.7 | 112.8 | 0.1 |

Maximum aggregate tok/s: 671.4 at level 6.
Peak aggregate mean: 669.1 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 247.7 tok/s, threshold 123.9 tok/s).
