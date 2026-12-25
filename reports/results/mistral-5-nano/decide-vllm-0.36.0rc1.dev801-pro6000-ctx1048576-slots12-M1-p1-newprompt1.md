# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 104.9 | 104.9 | 104.9 | 104.9 | 0.2 |
| 8 | 8 | 0 | 584.6 | 584.6 | 78.1 | 77.3 | 0.7 |
| 9 | 9 | 0 | 629.7 | 629.7 | 75.1 | 74.8 | 0.5 |
| 10 | 10 | 0 | 673.9 | 673.9 | 73.2 | 72.8 | 0.6 |

Maximum aggregate tok/s: 673.9 at level 10.
Peak aggregate mean: 673.9 tok/s at level 10.
Half-rate point: level 10 (level-1 per-request mean 104.9 tok/s, threshold 52.5 tok/s).
