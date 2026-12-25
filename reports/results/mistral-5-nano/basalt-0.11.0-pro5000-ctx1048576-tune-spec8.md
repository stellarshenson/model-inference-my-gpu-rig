# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 243.2 | 240.3 | 240.3 | 242.6 | 0.0 |
| 2 | 6 | 0 | 267.9 | 258.8 | 129.5 | 131.8 | 0.1 |
| 4 | 12 | 0 | 353.8 | 345.0 | 86.3 | 86.9 | 0.1 |
| 8 | 24 | 0 | 470.7 | 436.6 | 54.7 | 54.7 | 0.2 |

Maximum aggregate tok/s: 470.7 at level 8.
Peak aggregate mean: 436.6 tok/s at level 8.
Half-rate point: level 2 (level-1 per-request mean 240.3 tok/s, threshold 120.1 tok/s).
