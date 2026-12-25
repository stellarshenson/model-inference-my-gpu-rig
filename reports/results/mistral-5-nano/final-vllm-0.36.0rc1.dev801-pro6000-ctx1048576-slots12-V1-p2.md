# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 108.4 | 107.6 | 107.6 | 107.6 | 0.2 |
| 10 | 20 | 0 | 725.6 | 724.7 | 75.2 | 75.3 | 0.7 |
| 12 | 24 | 0 | 851.0 | 845.7 | 72.7 | 72.4 | 0.9 |

Maximum aggregate tok/s: 851.0 at level 12.
Peak aggregate mean: 845.7 tok/s at level 12.
Half-rate point: level 12 (level-1 per-request mean 107.6 tok/s, threshold 53.8 tok/s).
