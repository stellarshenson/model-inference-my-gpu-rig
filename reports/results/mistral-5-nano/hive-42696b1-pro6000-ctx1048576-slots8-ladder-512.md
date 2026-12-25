# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 210.9 | 202.1 | 202.1 | 207.0 | 0.1 |
| 2 | 6 | 0 | 312.7 | 307.3 | 159.8 | 158.0 | 0.1 |
| 4 | 12 | 0 | 463.7 | 428.8 | 109.8 | 108.9 | 0.1 |
| 6 | 18 | 0 | 597.7 | 540.4 | 91.6 | 95.3 | 0.2 |
| 8 | 24 | 0 | 695.6 | 677.2 | 85.5 | 84.7 | 0.2 |

Maximum aggregate tok/s: 695.6 at level 8.
Peak aggregate mean: 677.2 tok/s at level 8.
Half-rate point: level 4 (level-1 per-request mean 202.1 tok/s, threshold 101.0 tok/s).
