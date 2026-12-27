# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 410.3 | 402.0 | 402.0 | 408.4 | 0.1 |
| 2 | 6 | 0 | 439.0 | 436.4 | 325.7 | 323.8 | 0.7 |
| 4 | 12 | 0 | 433.5 | 432.1 | 224.3 | 179.6 | 1.8 |
| 8 | 24 | 0 | 425.5 | 421.3 | 142.7 | 94.6 | 4.3 |
| 16 | 48 | 0 | 412.7 | 409.4 | 86.6 | 48.3 | 9.5 |
| 32 | 96 | 0 | 402.8 | 402.1 | 49.3 | 24.1 | 20.0 |

Maximum aggregate tok/s: 439.0 at level 2.
Peak aggregate mean: 436.4 tok/s at level 2.
Half-rate point: level 4 (level-1 per-request mean 402.0 tok/s, threshold 201.0 tok/s).
