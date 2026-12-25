# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 238.7 | 238.7 | 238.7 | 238.7 | 0.0 |
| 4 | 4 | 0 | 531.2 | 531.2 | 135.7 | 135.3 | 0.1 |
| 5 | 5 | 0 | 601.5 | 601.5 | 122.0 | 122.2 | 0.1 |
| 6 | 6 | 0 | 644.1 | 644.1 | 109.2 | 108.7 | 0.2 |

Maximum aggregate tok/s: 644.1 at level 6.
Peak aggregate mean: 644.1 tok/s at level 6.
Half-rate point: level 5 (level-1 per-request mean 238.7 tok/s, threshold 119.3 tok/s).
