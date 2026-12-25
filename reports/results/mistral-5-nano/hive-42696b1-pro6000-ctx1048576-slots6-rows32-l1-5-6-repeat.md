# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 229.2 | 215.5 | 215.5 | 218.3 | 0.1 |
| 5 | 15 | 0 | 559.8 | 556.7 | 113.2 | 112.7 | 0.1 |
| 6 | 18 | 0 | 602.8 | 594.2 | 105.8 | 102.6 | 0.1 |

Maximum aggregate tok/s: 602.8 at level 6.
Peak aggregate mean: 594.2 tok/s at level 6.
Half-rate point: level 5 (level-1 per-request mean 215.5 tok/s, threshold 107.8 tok/s).
