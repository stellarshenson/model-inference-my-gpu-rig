# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 303.9 | 303.9 | 303.9 | 303.9 | 0.0 |
| 4 | 4 | 0 | 641.2 | 641.2 | 163.5 | 163.3 | 0.1 |
| 5 | 5 | 0 | 666.3 | 666.3 | 137.7 | 135.1 | 0.1 |
| 6 | 6 | 0 | 731.9 | 731.9 | 123.5 | 123.2 | 0.2 |

Maximum aggregate tok/s: 731.9 at level 6.
Peak aggregate mean: 731.9 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 303.9 tok/s, threshold 151.9 tok/s).
