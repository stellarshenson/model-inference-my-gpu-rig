# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 291.9 | 291.9 | 291.9 | 291.9 | 0.0 |
| 4 | 4 | 0 | 613.2 | 613.2 | 154.9 | 154.2 | 0.1 |
| 5 | 5 | 0 | 667.5 | 667.5 | 135.5 | 135.9 | 0.1 |
| 6 | 6 | 0 | 729.3 | 729.3 | 122.9 | 122.8 | 0.2 |

Maximum aggregate tok/s: 729.3 at level 6.
Peak aggregate mean: 729.3 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 291.9 tok/s, threshold 145.9 tok/s).
