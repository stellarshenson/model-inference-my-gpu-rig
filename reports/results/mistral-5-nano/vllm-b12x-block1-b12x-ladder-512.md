# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 84.1 | 79.4 | 79.4 | 78.9 | 0.6 |
| 2 | 6 | 0 | 157.3 | 143.9 | 73.2 | 71.2 | 1.1 |
| 4 | 12 | 0 | 303.3 | 279.2 | 71.7 | 69.4 | 1.3 |
| 8 | 24 | 0 | 534.9 | 472.6 | 62.0 | 63.8 | 1.4 |
| 16 | 48 | 0 | 781.4 | 735.3 | 47.5 | 47.8 | 1.8 |
| 32 | 96 | 0 | 609.0 | 591.8 | 27.5 | 22.7 | 9.0 |

Maximum aggregate tok/s: 781.4 at level 16.
Peak aggregate mean: 735.3 tok/s at level 16.
Half-rate point: level 16 (level-1 per-request mean 79.4 tok/s, threshold 39.7 tok/s).
