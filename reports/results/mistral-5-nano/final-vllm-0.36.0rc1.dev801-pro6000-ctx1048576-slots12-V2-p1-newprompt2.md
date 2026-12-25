# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 111.2 | 111.2 | 111.2 | 111.2 | 0.2 |
| 10 | 10 | 0 | 804.0 | 804.0 | 83.8 | 83.7 | 0.5 |
| 12 | 12 | 0 | 946.1 | 946.1 | 82.7 | 82.6 | 0.5 |

Maximum aggregate tok/s: 946.1 at level 12.
Peak aggregate mean: 946.1 tok/s at level 12.
Half-rate point: level 12 (level-1 per-request mean 111.2 tok/s, threshold 55.6 tok/s).
