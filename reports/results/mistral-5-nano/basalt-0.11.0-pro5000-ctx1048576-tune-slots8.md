# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 261.8 | 256.3 | 256.3 | 256.1 | 0.0 |
| 2 | 6 | 0 | 256.0 | 240.4 | 120.3 | 118.9 | 0.1 |
| 4 | 12 | 0 | 488.7 | 453.1 | 113.6 | 112.2 | 0.1 |
| 8 | 24 | 0 | 725.3 | 671.1 | 84.1 | 83.2 | 0.1 |

Maximum aggregate tok/s: 725.3 at level 8.
Peak aggregate mean: 671.1 tok/s at level 8.
Half-rate point: level 1 (level-1 per-request mean 256.3 tok/s, threshold 128.2 tok/s).
