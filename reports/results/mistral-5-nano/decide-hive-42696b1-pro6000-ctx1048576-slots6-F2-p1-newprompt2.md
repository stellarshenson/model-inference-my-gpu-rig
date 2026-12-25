# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 284.1 | 284.1 | 284.1 | 284.1 | 0.0 |
| 4 | 4 | 0 | 549.7 | 549.7 | 140.3 | 140.0 | 0.1 |
| 5 | 5 | 0 | 620.8 | 620.8 | 125.6 | 125.6 | 0.1 |
| 6 | 6 | 0 | 686.4 | 686.4 | 122.0 | 118.3 | 0.2 |

Maximum aggregate tok/s: 686.4 at level 6.
Peak aggregate mean: 686.4 tok/s at level 6.
Half-rate point: level 1 (level-1 per-request mean 284.1 tok/s, threshold 142.0 tok/s).
