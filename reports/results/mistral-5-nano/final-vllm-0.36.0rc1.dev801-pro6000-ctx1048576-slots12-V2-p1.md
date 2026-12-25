# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 109.0 | 106.0 | 106.0 | 106.0 | 0.2 |
| 10 | 20 | 0 | 760.1 | 744.7 | 77.4 | 77.3 | 0.8 |
| 12 | 24 | 0 | 846.5 | 845.6 | 73.3 | 73.5 | 0.9 |

Maximum aggregate tok/s: 846.5 at level 12.
Peak aggregate mean: 845.6 tok/s at level 12.
Half-rate point: level 12 (level-1 per-request mean 106.0 tok/s, threshold 53.0 tok/s).
