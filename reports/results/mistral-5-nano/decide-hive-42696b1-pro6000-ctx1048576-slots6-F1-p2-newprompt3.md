# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 219.1 | 219.1 | 219.1 | 219.1 | 0.0 |
| 4 | 4 | 0 | 514.6 | 514.6 | 132.4 | 131.0 | 0.1 |
| 5 | 5 | 0 | 591.3 | 591.3 | 124.1 | 122.0 | 0.1 |
| 6 | 6 | 0 | 687.1 | 687.1 | 118.0 | 116.2 | 0.2 |

Maximum aggregate tok/s: 687.1 at level 6.
Peak aggregate mean: 687.1 tok/s at level 6.
Half-rate point: level 6 (level-1 per-request mean 219.1 tok/s, threshold 109.6 tok/s).
