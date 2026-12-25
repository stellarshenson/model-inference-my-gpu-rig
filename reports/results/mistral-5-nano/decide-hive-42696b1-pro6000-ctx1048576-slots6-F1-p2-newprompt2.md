# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 274.8 | 274.8 | 274.8 | 274.8 | 0.0 |
| 4 | 4 | 0 | 559.0 | 559.0 | 147.3 | 141.6 | 0.1 |
| 5 | 5 | 0 | 612.0 | 612.0 | 124.9 | 123.4 | 0.1 |
| 6 | 6 | 0 | 658.9 | 658.9 | 113.5 | 113.7 | 0.2 |

Maximum aggregate tok/s: 658.9 at level 6.
Peak aggregate mean: 658.9 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 274.8 tok/s, threshold 137.4 tok/s).
