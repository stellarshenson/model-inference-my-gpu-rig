# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 252.9 | 251.5 | 251.5 | 251.5 | 0.0 |
| 4 | 8 | 0 | 551.7 | 543.0 | 138.9 | 139.1 | 0.1 |
| 5 | 10 | 0 | 615.2 | 611.7 | 123.4 | 123.4 | 0.1 |
| 6 | 12 | 0 | 662.0 | 659.4 | 115.1 | 110.7 | 0.1 |

Maximum aggregate tok/s: 662.0 at level 6.
Peak aggregate mean: 659.4 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 251.5 tok/s, threshold 125.7 tok/s).
