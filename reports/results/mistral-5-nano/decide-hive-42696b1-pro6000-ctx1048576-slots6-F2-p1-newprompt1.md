# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 267.3 | 267.3 | 267.3 | 267.3 | 0.1 |
| 4 | 4 | 0 | 542.8 | 542.8 | 137.4 | 136.5 | 0.1 |
| 5 | 5 | 0 | 580.7 | 580.7 | 120.9 | 117.9 | 0.1 |
| 6 | 6 | 0 | 648.1 | 648.1 | 112.1 | 112.3 | 0.2 |

Maximum aggregate tok/s: 648.1 at level 6.
Peak aggregate mean: 648.1 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 267.3 tok/s, threshold 133.7 tok/s).
