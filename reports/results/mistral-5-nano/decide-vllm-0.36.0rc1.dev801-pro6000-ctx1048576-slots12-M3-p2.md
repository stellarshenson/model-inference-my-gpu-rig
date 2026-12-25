# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 108.2 | 103.4 | 103.4 | 103.4 | 0.3 |
| 8 | 16 | 0 | 613.9 | 610.8 | 79.6 | 79.2 | 0.7 |
| 9 | 18 | 0 | 671.7 | 664.6 | 76.6 | 76.3 | 0.7 |
| 10 | 20 | 0 | 731.0 | 730.2 | 75.3 | 74.8 | 0.8 |
| 11 | 22 | 0 | 797.1 | 783.9 | 73.8 | 73.7 | 0.9 |
| 12 | 24 | 0 | 847.1 | 832.4 | 71.9 | 71.8 | 0.9 |

Maximum aggregate tok/s: 847.1 at level 12.
Peak aggregate mean: 832.4 tok/s at level 12.
Half-rate point: level 12 (level-1 per-request mean 103.4 tok/s, threshold 51.7 tok/s).
