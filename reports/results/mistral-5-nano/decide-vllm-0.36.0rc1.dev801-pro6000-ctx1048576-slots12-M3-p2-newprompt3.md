# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 102.9 | 102.9 | 102.9 | 102.9 | 0.2 |
| 8 | 8 | 0 | 592.0 | 592.0 | 78.7 | 78.8 | 0.5 |
| 9 | 9 | 0 | 649.1 | 649.1 | 76.1 | 76.2 | 0.4 |
| 10 | 10 | 0 | 716.3 | 716.3 | 77.2 | 76.7 | 0.4 |
| 11 | 11 | 0 | 797.9 | 797.9 | 74.9 | 74.1 | 0.4 |
| 12 | 12 | 0 | 820.5 | 820.5 | 71.9 | 71.8 | 0.4 |

Maximum aggregate tok/s: 820.5 at level 12.
Peak aggregate mean: 820.5 tok/s at level 12.
Half-rate point: level 12 (level-1 per-request mean 102.9 tok/s, threshold 51.4 tok/s).
