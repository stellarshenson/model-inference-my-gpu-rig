# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 337.7 | 337.7 | 337.7 | 337.7 | 0.1 |
| 10 | 10 | 0 | 923.6 | 923.6 | 92.5 | 92.5 | 0.5 |
| 12 | 12 | 0 | 1026.2 | 1026.2 | 86.1 | 86.3 | 0.3 |

Maximum aggregate tok/s: 1026.2 at level 12.
Peak aggregate mean: 1026.2 tok/s at level 12.
Half-rate point: level 1 (level-1 per-request mean 337.7 tok/s, threshold 168.9 tok/s).
