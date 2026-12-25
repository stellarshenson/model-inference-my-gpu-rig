# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 267.9 | 261.3 | 261.3 | 261.3 | 0.0 |
| 4 | 8 | 0 | 579.0 | 552.4 | 140.9 | 141.3 | 0.1 |
| 5 | 10 | 0 | 634.2 | 628.6 | 127.0 | 126.7 | 0.1 |
| 6 | 12 | 0 | 690.3 | 679.1 | 128.6 | 115.5 | 0.1 |

Maximum aggregate tok/s: 690.3 at level 6.
Peak aggregate mean: 679.1 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 261.3 tok/s, threshold 130.6 tok/s).
