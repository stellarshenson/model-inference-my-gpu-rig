# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 254.4 | 254.4 | 254.4 | 254.4 | 0.0 |
| 4 | 4 | 0 | 556.8 | 556.8 | 142.6 | 140.4 | 0.1 |
| 5 | 5 | 0 | 609.8 | 609.8 | 124.9 | 124.0 | 0.1 |
| 6 | 6 | 0 | 655.6 | 655.6 | 111.2 | 110.9 | 0.2 |

Maximum aggregate tok/s: 655.6 at level 6.
Peak aggregate mean: 655.6 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 254.4 tok/s, threshold 127.2 tok/s).
