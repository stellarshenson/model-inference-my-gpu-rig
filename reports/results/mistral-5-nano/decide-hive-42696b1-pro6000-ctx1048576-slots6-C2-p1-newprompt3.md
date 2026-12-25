# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 225.7 | 225.7 | 225.7 | 225.7 | 0.0 |
| 4 | 4 | 0 | 530.9 | 530.9 | 133.9 | 133.9 | 0.1 |
| 5 | 5 | 0 | 576.8 | 576.8 | 118.8 | 117.8 | 0.1 |
| 6 | 6 | 0 | 634.1 | 634.1 | 108.4 | 108.7 | 0.2 |

Maximum aggregate tok/s: 634.1 at level 6.
Peak aggregate mean: 634.1 tok/s at level 6.
Half-rate point: level 5 (level-1 per-request mean 225.7 tok/s, threshold 112.8 tok/s).
