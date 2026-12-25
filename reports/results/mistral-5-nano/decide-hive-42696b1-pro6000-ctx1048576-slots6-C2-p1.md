# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 260.7 | 253.8 | 253.8 | 253.8 | 0.0 |
| 4 | 8 | 0 | 545.1 | 544.3 | 138.2 | 138.9 | 0.1 |
| 5 | 10 | 0 | 632.4 | 620.4 | 125.4 | 125.9 | 0.1 |
| 6 | 12 | 0 | 688.7 | 687.5 | 116.0 | 116.1 | 0.1 |

Maximum aggregate tok/s: 688.7 at level 6.
Peak aggregate mean: 687.5 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 253.8 tok/s, threshold 126.9 tok/s).
