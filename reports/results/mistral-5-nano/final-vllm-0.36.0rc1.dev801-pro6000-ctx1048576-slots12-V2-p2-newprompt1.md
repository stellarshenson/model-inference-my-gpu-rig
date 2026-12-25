# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 99.8 | 99.8 | 99.8 | 99.8 | 0.3 |
| 10 | 10 | 0 | 684.2 | 684.2 | 74.6 | 74.8 | 0.6 |
| 12 | 12 | 0 | 793.9 | 793.9 | 72.8 | 73.8 | 0.6 |

Maximum aggregate tok/s: 793.9 at level 12.
Peak aggregate mean: 793.9 tok/s at level 12.
Half-rate point: level 12 (level-1 per-request mean 99.8 tok/s, threshold 49.9 tok/s).
