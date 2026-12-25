# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 259.7 | 258.0 | 258.0 | 258.0 | 0.0 |
| 4 | 8 | 0 | 578.9 | 566.5 | 143.4 | 143.3 | 0.1 |
| 5 | 10 | 0 | 639.9 | 634.4 | 128.5 | 128.4 | 0.1 |
| 6 | 12 | 0 | 690.6 | 684.3 | 116.3 | 116.8 | 0.1 |

Maximum aggregate tok/s: 690.6 at level 6.
Peak aggregate mean: 684.3 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 258.0 tok/s, threshold 129.0 tok/s).
