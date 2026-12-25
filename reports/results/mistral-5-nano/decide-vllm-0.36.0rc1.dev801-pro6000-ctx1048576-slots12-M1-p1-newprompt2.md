# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 116.6 | 116.6 | 116.6 | 116.6 | 0.2 |
| 8 | 8 | 0 | 674.9 | 674.9 | 88.1 | 88.7 | 0.4 |
| 9 | 9 | 0 | 679.4 | 679.4 | 80.3 | 81.4 | 0.8 |
| 10 | 10 | 0 | 807.5 | 807.5 | 83.5 | 83.4 | 0.6 |

Maximum aggregate tok/s: 807.5 at level 10.
Peak aggregate mean: 807.5 tok/s at level 10.
Half-rate point: level 10 (level-1 per-request mean 116.6 tok/s, threshold 58.3 tok/s).
