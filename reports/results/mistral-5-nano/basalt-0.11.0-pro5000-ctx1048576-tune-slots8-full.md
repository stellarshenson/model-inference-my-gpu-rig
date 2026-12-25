# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 211.8 | 198.8 | 198.8 | 197.8 | 0.1 |
| 2 | 6 | 0 | 181.6 | 165.7 | 83.0 | 87.9 | 0.2 |
| 4 | 12 | 0 | 408.7 | 384.2 | 96.2 | 93.2 | 0.1 |
| 8 | 24 | 0 | 551.1 | 507.9 | 63.6 | 61.8 | 0.2 |
| 16 | 48 | 0 | 521.4 | 484.8 | 46.7 | 44.3 | 4.5 |
| 32 | 96 | 0 | 593.2 | 557.6 | 37.8 | 29.7 | 10.9 |

Maximum aggregate tok/s: 593.2 at level 32.
Peak aggregate mean: 557.6 tok/s at level 32.
Half-rate point: level 1 (level-1 per-request mean 198.8 tok/s, threshold 99.4 tok/s).
