# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 256.7 | 247.7 | 247.7 | 247.7 | 0.0 |
| 4 | 8 | 0 | 557.5 | 548.9 | 138.2 | 138.4 | 0.1 |
| 5 | 10 | 0 | 599.9 | 595.9 | 120.7 | 120.8 | 0.1 |
| 6 | 12 | 0 | 657.8 | 657.3 | 117.8 | 114.2 | 0.1 |

Maximum aggregate tok/s: 657.8 at level 6.
Peak aggregate mean: 657.3 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 247.7 tok/s, threshold 123.8 tok/s).
