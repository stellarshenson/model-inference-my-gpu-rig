# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 294.3 | 294.3 | 294.3 | 294.3 | 0.1 |
| 10 | 10 | 0 | 846.5 | 846.5 | 84.8 | 84.8 | 0.6 |
| 12 | 12 | 0 | 930.9 | 930.9 | 78.2 | 78.6 | 0.3 |

Maximum aggregate tok/s: 930.9 at level 12.
Peak aggregate mean: 930.9 tok/s at level 12.
Half-rate point: level 1 (level-1 per-request mean 294.3 tok/s, threshold 147.1 tok/s).
