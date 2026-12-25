# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 290.7 | 290.7 | 290.7 | 290.7 | 0.1 |
| 10 | 10 | 0 | 837.1 | 837.1 | 84.0 | 83.8 | 0.6 |
| 12 | 12 | 0 | 918.3 | 918.3 | 77.0 | 77.1 | 0.3 |

Maximum aggregate tok/s: 918.3 at level 12.
Peak aggregate mean: 918.3 tok/s at level 12.
Half-rate point: level 1 (level-1 per-request mean 290.7 tok/s, threshold 145.3 tok/s).
