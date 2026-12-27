# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 433.3 | 418.7 | 418.7 | 432.6 | 0.1 |
| 2 | 6 | 0 | 430.9 | 429.7 | 322.1 | 321.7 | 0.6 |
| 4 | 12 | 0 | 426.9 | 424.6 | 221.5 | 176.8 | 1.8 |
| 8 | 24 | 0 | 419.6 | 415.5 | 141.4 | 93.7 | 4.3 |
| 16 | 48 | 0 | 407.1 | 403.4 | 85.5 | 47.7 | 9.5 |
| 32 | 96 | 0 | 399.6 | 399.3 | 50.6 | 24.2 | 19.9 |

Maximum aggregate tok/s: 433.3 at level 1.
Peak aggregate mean: 429.7 tok/s at level 2.
Half-rate point: level 4 (level-1 per-request mean 418.7 tok/s, threshold 209.4 tok/s).
