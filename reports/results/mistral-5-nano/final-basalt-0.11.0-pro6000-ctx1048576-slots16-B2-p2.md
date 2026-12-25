# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 301.0 | 294.9 | 294.9 | 294.9 | 0.1 |
| 10 | 20 | 0 | 892.3 | 860.8 | 86.2 | 86.2 | 0.6 |
| 12 | 24 | 0 | 1048.9 | 1038.6 | 86.7 | 86.7 | 0.1 |

Maximum aggregate tok/s: 1048.9 at level 12.
Peak aggregate mean: 1038.6 tok/s at level 12.
Half-rate point: level 1 (level-1 per-request mean 294.9 tok/s, threshold 147.4 tok/s).
