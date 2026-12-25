# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 239.0 | 238.1 | 238.1 | 238.1 | 0.0 |
| 4 | 8 | 0 | 545.0 | 539.3 | 138.6 | 138.0 | 0.1 |
| 5 | 10 | 0 | 612.9 | 597.6 | 121.4 | 122.8 | 0.1 |
| 6 | 12 | 0 | 649.8 | 642.7 | 112.4 | 108.8 | 0.1 |

Maximum aggregate tok/s: 649.8 at level 6.
Peak aggregate mean: 642.7 tok/s at level 6.
Half-rate point: level 5 (level-1 per-request mean 238.1 tok/s, threshold 119.0 tok/s).
