# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 262.0 | 262.0 | 262.0 | 262.0 | 0.0 |
| 4 | 4 | 0 | 568.2 | 568.2 | 178.9 | 158.1 | 0.1 |
| 5 | 5 | 0 | 597.2 | 597.2 | 128.2 | 124.7 | 0.1 |
| 6 | 6 | 0 | 677.2 | 677.2 | 123.2 | 120.9 | 0.1 |

Maximum aggregate tok/s: 677.2 at level 6.
Peak aggregate mean: 677.2 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 262.0 tok/s, threshold 131.0 tok/s).
