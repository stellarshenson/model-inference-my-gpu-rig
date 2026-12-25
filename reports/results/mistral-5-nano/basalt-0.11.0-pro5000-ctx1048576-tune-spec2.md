# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 232.5 | 225.5 | 225.5 | 224.4 | 0.1 |
| 2 | 6 | 0 | 250.5 | 227.2 | 114.0 | 123.8 | 0.0 |
| 4 | 12 | 0 | 363.6 | 346.8 | 86.8 | 85.8 | 0.1 |
| 8 | 24 | 0 | 530.4 | 507.0 | 63.5 | 62.1 | 0.2 |

Maximum aggregate tok/s: 530.4 at level 8.
Peak aggregate mean: 507.0 tok/s at level 8.
Half-rate point: level 2 (level-1 per-request mean 225.5 tok/s, threshold 112.8 tok/s).
