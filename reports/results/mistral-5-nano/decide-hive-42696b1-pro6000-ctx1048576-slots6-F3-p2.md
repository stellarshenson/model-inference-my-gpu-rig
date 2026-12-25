# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 232.4 | 229.1 | 229.1 | 229.1 | 0.0 |
| 4 | 8 | 0 | 535.9 | 525.8 | 132.5 | 132.1 | 0.1 |
| 5 | 10 | 0 | 577.8 | 573.5 | 116.7 | 116.7 | 0.1 |
| 6 | 12 | 0 | 631.3 | 628.8 | 107.3 | 107.0 | 0.1 |

Maximum aggregate tok/s: 631.3 at level 6.
Peak aggregate mean: 628.8 tok/s at level 6.
Half-rate point: level 5 (level-1 per-request mean 229.1 tok/s, threshold 114.6 tok/s).
