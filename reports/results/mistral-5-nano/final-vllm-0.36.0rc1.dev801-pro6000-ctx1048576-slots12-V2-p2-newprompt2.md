# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 105.7 | 105.7 | 105.7 | 105.7 | 0.3 |
| 10 | 10 | 0 | 821.1 | 821.1 | 84.4 | 84.3 | 0.4 |
| 12 | 12 | 0 | 934.1 | 934.1 | 81.4 | 81.7 | 0.6 |

Maximum aggregate tok/s: 934.1 at level 12.
Peak aggregate mean: 934.1 tok/s at level 12.
Half-rate point: level 12 (level-1 per-request mean 105.7 tok/s, threshold 52.8 tok/s).
