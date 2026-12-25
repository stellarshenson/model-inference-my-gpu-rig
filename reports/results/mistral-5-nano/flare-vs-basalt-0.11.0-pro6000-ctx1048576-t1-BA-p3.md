# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 237.7 | 237.7 | 237.7 | 237.7 | 0.1 |
| 12 | 12 | 0 | 685.7 | 685.7 | 59.3 | 59.1 | 0.6 |
| 14 | 14 | 0 | 735.5 | 735.5 | 54.7 | 54.3 | 0.2 |
| 16 | 16 | 0 | 769.2 | 769.2 | 50.1 | 50.1 | 0.1 |

Maximum aggregate tok/s: 769.2 at level 16.
Peak aggregate mean: 769.2 tok/s at level 16.
Half-rate point: level 1 (level-1 per-request mean 237.7 tok/s, threshold 118.9 tok/s).
