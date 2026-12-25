# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 273.3 | 273.3 | 273.3 | 273.3 | 0.1 |
| 10 | 10 | 0 | 780.8 | 780.8 | 78.3 | 78.2 | 0.6 |
| 12 | 12 | 0 | 592.2 | 592.2 | 49.6 | 49.7 | 0.3 |

Maximum aggregate tok/s: 780.8 at level 10.
Peak aggregate mean: 780.8 tok/s at level 10.
Half-rate point: level 1 (level-1 per-request mean 273.3 tok/s, threshold 136.7 tok/s).
