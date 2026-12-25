# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 234.3 | 204.8 | 204.8 | 234.2 | 0.1 |
| 4 | 12 | 0 | 494.7 | 450.4 | 117.8 | 123.4 | 0.3 |
| 5 | 15 | 0 | 548.1 | 545.4 | 110.9 | 110.6 | 0.1 |
| 6 | 18 | 0 | 629.4 | 610.0 | 110.0 | 105.2 | 0.1 |

Maximum aggregate tok/s: 629.4 at level 6.
Peak aggregate mean: 610.0 tok/s at level 6.
Half-rate point: level 6 (level-1 per-request mean 204.8 tok/s, threshold 102.4 tok/s).
