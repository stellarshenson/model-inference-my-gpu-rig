# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 262.2 | 258.5 | 258.5 | 258.5 | 0.0 |
| 4 | 8 | 0 | 572.6 | 559.8 | 142.5 | 143.4 | 0.1 |
| 5 | 10 | 0 | 615.3 | 609.6 | 125.7 | 125.0 | 0.1 |
| 6 | 12 | 0 | 683.4 | 674.3 | 118.7 | 117.6 | 0.1 |

Maximum aggregate tok/s: 683.4 at level 6.
Peak aggregate mean: 674.3 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 258.5 tok/s, threshold 129.3 tok/s).
