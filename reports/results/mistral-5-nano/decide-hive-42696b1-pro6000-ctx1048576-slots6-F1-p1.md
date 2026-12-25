# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 261.8 | 255.8 | 255.8 | 255.8 | 0.0 |
| 4 | 8 | 0 | 556.2 | 544.0 | 137.9 | 138.3 | 0.1 |
| 5 | 10 | 0 | 608.8 | 601.6 | 122.6 | 121.7 | 0.1 |
| 6 | 12 | 0 | 665.8 | 664.3 | 113.4 | 112.6 | 0.1 |

Maximum aggregate tok/s: 665.8 at level 6.
Peak aggregate mean: 664.3 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 255.8 tok/s, threshold 127.9 tok/s).
