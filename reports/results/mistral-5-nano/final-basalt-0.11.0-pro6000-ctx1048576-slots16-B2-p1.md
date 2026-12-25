# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 300.2 | 296.3 | 296.3 | 296.3 | 0.1 |
| 10 | 20 | 0 | 994.4 | 972.5 | 97.4 | 97.5 | 0.1 |
| 12 | 24 | 0 | 1014.0 | 999.4 | 83.4 | 83.5 | 0.1 |

Maximum aggregate tok/s: 1014.0 at level 12.
Peak aggregate mean: 999.4 tok/s at level 12.
Half-rate point: level 1 (level-1 per-request mean 296.3 tok/s, threshold 148.1 tok/s).
