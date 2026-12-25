# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 246.0 | 246.0 | 246.0 | 246.0 | 0.1 |
| 4 | 4 | 0 | 545.9 | 545.9 | 140.4 | 141.0 | 0.1 |
| 5 | 5 | 0 | 609.4 | 609.4 | 124.3 | 125.5 | 0.1 |
| 6 | 6 | 0 | 665.2 | 665.2 | 112.5 | 112.9 | 0.1 |

Maximum aggregate tok/s: 665.2 at level 6.
Peak aggregate mean: 665.2 tok/s at level 6.
Half-rate point: level 5 (level-1 per-request mean 246.0 tok/s, threshold 123.0 tok/s).
