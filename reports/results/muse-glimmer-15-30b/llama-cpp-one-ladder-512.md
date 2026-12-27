# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 218.1 | 202.6 | 202.6 | 213.9 | 0.4 |
| 2 | 6 | 0 | 217.0 | 216.6 | 161.8 | 161.6 | 1.4 |
| 4 | 12 | 0 | 215.3 | 213.8 | 111.2 | 88.8 | 3.8 |
| 8 | 24 | 0 | 210.4 | 208.9 | 70.8 | 47.0 | 8.8 |
| 16 | 48 | 0 | 208.0 | 207.7 | 43.5 | 24.4 | 18.7 |
| 32 | 96 | 0 | 208.9 | 208.6 | 26.3 | 12.6 | 38.3 |

Maximum aggregate tok/s: 218.1 at level 1.
Peak aggregate mean: 216.6 tok/s at level 2.
Half-rate point: level 4 (level-1 per-request mean 202.6 tok/s, threshold 101.3 tok/s).
