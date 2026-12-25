# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 203.8 | 203.8 | 203.8 | 203.8 | 0.1 |
| 5 | 5 | 0 | 528.7 | 528.7 | 110.9 | 112.7 | 0.2 |
| 6 | 6 | 0 | 585.8 | 585.8 | 99.5 | 99.5 | 0.2 |

Maximum aggregate tok/s: 585.8 at level 6.
Peak aggregate mean: 585.8 tok/s at level 6.
Half-rate point: level 5 (level-1 per-request mean 203.8 tok/s, threshold 101.9 tok/s).
