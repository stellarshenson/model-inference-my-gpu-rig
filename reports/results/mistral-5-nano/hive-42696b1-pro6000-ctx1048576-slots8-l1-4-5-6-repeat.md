# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 214.2 | 204.4 | 204.4 | 213.7 | 0.1 |
| 4 | 12 | 0 | 480.6 | 458.1 | 116.3 | 120.0 | 0.1 |
| 5 | 15 | 0 | 535.6 | 529.5 | 107.9 | 107.5 | 0.1 |
| 6 | 18 | 0 | 561.6 | 531.5 | 90.6 | 91.3 | 0.1 |

Maximum aggregate tok/s: 561.6 at level 6.
Peak aggregate mean: 531.5 tok/s at level 6.
Half-rate point: level 5 (level-1 per-request mean 204.4 tok/s, threshold 102.2 tok/s).
