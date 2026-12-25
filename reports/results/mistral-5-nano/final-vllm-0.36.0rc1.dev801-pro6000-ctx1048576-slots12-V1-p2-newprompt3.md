# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 105.7 | 105.7 | 105.7 | 105.7 | 0.2 |
| 10 | 10 | 0 | 730.1 | 730.1 | 75.6 | 75.6 | 0.4 |
| 12 | 12 | 0 | 782.4 | 782.4 | 68.3 | 68.0 | 0.5 |

Maximum aggregate tok/s: 782.4 at level 12.
Peak aggregate mean: 782.4 tok/s at level 12.
Half-rate point: level 12 (level-1 per-request mean 105.7 tok/s, threshold 52.9 tok/s).
