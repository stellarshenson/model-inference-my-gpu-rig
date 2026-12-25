# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 231.0 | 226.3 | 226.3 | 225.0 | 0.0 |
| 2 | 6 | 0 | 371.3 | 349.5 | 176.7 | 173.4 | 0.1 |
| 4 | 12 | 0 | 508.0 | 484.9 | 124.7 | 126.8 | 0.1 |
| 5 | 15 | 0 | 620.6 | 574.4 | 120.0 | 113.1 | 0.1 |
| 6 | 18 | 0 | 608.0 | 589.1 | 100.6 | 101.1 | 0.1 |

Maximum aggregate tok/s: 620.6 at level 5.
Peak aggregate mean: 589.1 tok/s at level 6.
Half-rate point: level 5 (level-1 per-request mean 226.3 tok/s, threshold 113.1 tok/s).
