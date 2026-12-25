# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 234.0 | 234.0 | 234.0 | 234.0 | 0.0 |
| 4 | 4 | 0 | 521.7 | 521.7 | 132.7 | 132.3 | 0.1 |
| 5 | 5 | 0 | 587.5 | 587.5 | 118.1 | 118.0 | 0.1 |
| 6 | 6 | 0 | 647.3 | 647.3 | 108.8 | 109.0 | 0.2 |

Maximum aggregate tok/s: 647.3 at level 6.
Peak aggregate mean: 647.3 tok/s at level 6.
Half-rate point: level 5 (level-1 per-request mean 234.0 tok/s, threshold 117.0 tok/s).
