# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 243.3 | 243.3 | 243.3 | 243.3 | 0.0 |
| 4 | 4 | 0 | 540.2 | 540.2 | 138.5 | 138.7 | 0.1 |
| 5 | 5 | 0 | 589.9 | 589.9 | 119.3 | 119.1 | 0.1 |
| 6 | 6 | 0 | 637.0 | 637.0 | 109.4 | 108.9 | 0.1 |

Maximum aggregate tok/s: 637.0 at level 6.
Peak aggregate mean: 637.0 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 243.3 tok/s, threshold 121.6 tok/s).
