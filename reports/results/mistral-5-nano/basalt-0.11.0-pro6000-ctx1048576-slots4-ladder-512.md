# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 331.9 | 324.9 | 324.9 | 323.3 | 0.0 |
| 2 | 6 | 0 | 363.2 | 356.1 | 178.4 | 180.4 | 0.0 |
| 4 | 12 | 0 | 614.4 | 571.0 | 143.2 | 138.5 | 0.1 |

Maximum aggregate tok/s: 614.4 at level 4.
Peak aggregate mean: 571.0 tok/s at level 4.
Half-rate point: level 2 (level-1 per-request mean 324.9 tok/s, threshold 162.5 tok/s).
