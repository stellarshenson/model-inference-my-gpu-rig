# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 337.2 | 337.2 | 337.2 | 337.2 | 0.1 |
| 10 | 10 | 0 | 985.5 | 985.5 | 98.7 | 98.7 | 0.5 |
| 12 | 12 | 0 | 1071.4 | 1071.4 | 90.0 | 90.4 | 0.3 |

Maximum aggregate tok/s: 1071.4 at level 12.
Peak aggregate mean: 1071.4 tok/s at level 12.
Half-rate point: level 1 (level-1 per-request mean 337.2 tok/s, threshold 168.6 tok/s).
