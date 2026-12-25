# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 310.0 | 302.7 | 302.7 | 301.3 | 0.0 |
| 2 | 6 | 0 | 303.2 | 289.7 | 145.4 | 143.0 | 0.0 |
| 4 | 12 | 0 | 526.2 | 492.4 | 123.2 | 123.5 | 0.1 |
| 8 | 24 | 0 | 760.2 | 736.1 | 92.2 | 94.6 | 0.1 |
| 16 | 48 | 0 | 1182.3 | 1169.5 | 73.2 | 73.6 | 0.1 |
| 32 | 96 | 0 | 1338.7 | 1289.8 | 40.4 | 40.2 | 0.2 |

Maximum aggregate tok/s: 1338.7 at level 32.
Peak aggregate mean: 1289.8 tok/s at level 32.
Half-rate point: level 1 (level-1 per-request mean 302.7 tok/s, threshold 151.4 tok/s).
