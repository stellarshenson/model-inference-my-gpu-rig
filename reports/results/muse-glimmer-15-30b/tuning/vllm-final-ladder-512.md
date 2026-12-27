# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 273.5 | 271.1 | 271.1 | 271.5 | 0.2 |
| 2 | 6 | 0 | 524.3 | 498.7 | 251.7 | 262.1 | 0.2 |
| 4 | 12 | 0 | 1023.1 | 927.7 | 243.8 | 252.1 | 0.2 |
| 8 | 24 | 0 | 1642.5 | 1635.2 | 205.3 | 205.3 | 0.3 |
| 16 | 48 | 0 | 2163.1 | 2148.6 | 134.7 | 134.5 | 0.5 |
| 32 | 96 | 0 | 2425.6 | 2104.3 | 66.4 | 64.6 | 0.8 |

Maximum aggregate tok/s: 2425.6 at level 32.
Peak aggregate mean: 2148.6 tok/s at level 16.
Half-rate point: level 8 (level-1 per-request mean 271.1 tok/s, threshold 135.5 tok/s).
