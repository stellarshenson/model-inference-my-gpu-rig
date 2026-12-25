# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 108.5 | 108.5 | 108.5 | 108.5 | 0.2 |
| 10 | 10 | 0 | 690.5 | 690.5 | 73.9 | 74.0 | 0.4 |
| 12 | 12 | 0 | 817.6 | 817.6 | 72.3 | 72.4 | 0.6 |

Maximum aggregate tok/s: 817.6 at level 12.
Peak aggregate mean: 817.6 tok/s at level 12.
Half-rate point: level 12 (level-1 per-request mean 108.5 tok/s, threshold 54.2 tok/s).
