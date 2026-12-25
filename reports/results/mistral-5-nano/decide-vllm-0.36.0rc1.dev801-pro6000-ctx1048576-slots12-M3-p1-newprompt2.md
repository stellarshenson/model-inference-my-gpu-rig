# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 116.1 | 116.1 | 116.1 | 116.1 | 0.4 |
| 8 | 8 | 0 | 656.9 | 656.9 | 85.1 | 85.2 | 0.6 |
| 9 | 9 | 0 | 722.7 | 722.7 | 82.5 | 82.8 | 0.6 |
| 10 | 10 | 0 | 795.2 | 795.2 | 81.8 | 81.9 | 0.6 |
| 11 | 11 | 0 | 883.3 | 883.3 | 83.6 | 83.9 | 0.5 |
| 12 | 12 | 0 | 924.1 | 924.1 | 81.1 | 80.6 | 0.7 |

Maximum aggregate tok/s: 924.1 at level 12.
Peak aggregate mean: 924.1 tok/s at level 12.
Half-rate point: level 12 (level-1 per-request mean 116.1 tok/s, threshold 58.0 tok/s).
