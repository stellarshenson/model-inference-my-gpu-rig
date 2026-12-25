# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 299.2 | 299.2 | 299.2 | 299.2 | 0.0 |
| 4 | 4 | 0 | 631.1 | 631.1 | 161.0 | 160.6 | 0.1 |
| 5 | 5 | 0 | 655.1 | 655.1 | 132.5 | 133.0 | 0.1 |
| 6 | 6 | 0 | 731.0 | 731.0 | 123.3 | 122.1 | 0.2 |

Maximum aggregate tok/s: 731.0 at level 6.
Peak aggregate mean: 731.0 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 299.2 tok/s, threshold 149.6 tok/s).
