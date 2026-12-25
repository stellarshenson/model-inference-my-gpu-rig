# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 253.8 | 237.3 | 237.3 | 239.2 | 0.0 |
| 2 | 6 | 0 | 289.9 | 276.3 | 138.2 | 144.5 | 0.1 |
| 4 | 12 | 0 | 443.4 | 439.1 | 110.0 | 109.6 | 0.1 |
| 8 | 24 | 0 | 439.7 | 429.4 | 79.5 | 76.5 | 2.5 |

Maximum aggregate tok/s: 443.4 at level 4.
Peak aggregate mean: 439.1 tok/s at level 4.
Half-rate point: level 2 (level-1 per-request mean 237.3 tok/s, threshold 118.6 tok/s).
