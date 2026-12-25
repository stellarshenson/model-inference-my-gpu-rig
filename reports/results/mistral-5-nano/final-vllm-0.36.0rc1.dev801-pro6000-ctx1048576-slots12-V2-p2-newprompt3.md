# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 104.4 | 104.4 | 104.4 | 104.4 | 0.2 |
| 10 | 10 | 0 | 761.9 | 761.9 | 78.4 | 78.1 | 0.5 |
| 12 | 12 | 0 | 813.3 | 813.3 | 70.4 | 70.1 | 0.5 |

Maximum aggregate tok/s: 813.3 at level 12.
Peak aggregate mean: 813.3 tok/s at level 12.
Half-rate point: level 12 (level-1 per-request mean 104.4 tok/s, threshold 52.2 tok/s).
