# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 240.3 | 240.3 | 240.3 | 240.3 | 0.0 |
| 4 | 4 | 0 | 525.3 | 525.3 | 137.2 | 135.1 | 0.1 |
| 5 | 5 | 0 | 592.2 | 592.2 | 122.5 | 120.9 | 0.1 |
| 6 | 6 | 0 | 643.5 | 643.5 | 110.0 | 108.1 | 0.2 |

Maximum aggregate tok/s: 643.5 at level 6.
Peak aggregate mean: 643.5 tok/s at level 6.
Half-rate point: level 5 (level-1 per-request mean 240.3 tok/s, threshold 120.2 tok/s).
