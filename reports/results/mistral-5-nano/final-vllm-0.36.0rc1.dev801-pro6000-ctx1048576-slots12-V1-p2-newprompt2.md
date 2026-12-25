# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 111.2 | 111.2 | 111.2 | 111.2 | 0.2 |
| 10 | 10 | 0 | 804.4 | 804.4 | 83.9 | 84.5 | 0.4 |
| 12 | 12 | 0 | 982.8 | 982.8 | 84.0 | 83.9 | 0.4 |

Maximum aggregate tok/s: 982.8 at level 12.
Peak aggregate mean: 982.8 tok/s at level 12.
Half-rate point: level 12 (level-1 per-request mean 111.2 tok/s, threshold 55.6 tok/s).
