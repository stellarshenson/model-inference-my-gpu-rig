# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 246.3 | 244.3 | 244.3 | 244.3 | 0.0 |
| 4 | 8 | 0 | 530.6 | 524.0 | 132.7 | 131.5 | 0.1 |
| 5 | 10 | 0 | 587.0 | 584.6 | 119.1 | 119.2 | 0.1 |
| 6 | 12 | 0 | 648.9 | 647.3 | 110.5 | 109.8 | 0.1 |

Maximum aggregate tok/s: 648.9 at level 6.
Peak aggregate mean: 647.3 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 244.3 tok/s, threshold 122.2 tok/s).
