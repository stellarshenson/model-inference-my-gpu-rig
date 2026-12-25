# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 118.3 | 118.3 | 118.3 | 118.3 | 0.2 |
| 8 | 8 | 0 | 575.2 | 575.2 | 77.2 | 77.5 | 0.5 |
| 9 | 9 | 0 | 672.5 | 672.5 | 78.8 | 78.9 | 0.4 |
| 10 | 10 | 0 | 687.7 | 687.7 | 76.0 | 76.4 | 0.6 |

Maximum aggregate tok/s: 687.7 at level 10.
Peak aggregate mean: 687.7 tok/s at level 10.
Half-rate point: level 10 (level-1 per-request mean 118.3 tok/s, threshold 59.1 tok/s).
