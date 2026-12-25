# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 298.2 | 298.2 | 298.2 | 298.2 | 0.1 |
| 10 | 10 | 0 | 678.4 | 678.4 | 68.2 | 68.0 | 0.6 |
| 12 | 12 | 0 | 629.9 | 629.9 | 53.1 | 53.2 | 0.5 |

Maximum aggregate tok/s: 678.4 at level 10.
Peak aggregate mean: 678.4 tok/s at level 10.
Half-rate point: level 1 (level-1 per-request mean 298.2 tok/s, threshold 149.1 tok/s).
