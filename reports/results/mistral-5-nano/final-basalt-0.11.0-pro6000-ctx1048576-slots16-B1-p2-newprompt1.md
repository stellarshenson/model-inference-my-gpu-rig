# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 170.6 | 170.6 | 170.6 | 170.6 | 0.2 |
| 10 | 10 | 0 | 614.4 | 614.4 | 61.7 | 61.6 | 0.6 |
| 12 | 12 | 0 | 570.1 | 570.1 | 48.0 | 48.2 | 0.3 |

Maximum aggregate tok/s: 614.4 at level 10.
Peak aggregate mean: 614.4 tok/s at level 10.
Half-rate point: level 1 (level-1 per-request mean 170.6 tok/s, threshold 85.3 tok/s).
