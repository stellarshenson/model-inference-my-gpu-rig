# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 256.4 | 256.4 | 256.4 | 256.4 | 0.0 |
| 4 | 4 | 0 | 510.1 | 510.1 | 130.7 | 131.3 | 0.1 |
| 5 | 5 | 0 | 570.5 | 570.5 | 117.5 | 118.0 | 0.1 |
| 6 | 6 | 0 | 654.0 | 654.0 | 115.6 | 114.0 | 0.2 |

Maximum aggregate tok/s: 654.0 at level 6.
Peak aggregate mean: 654.0 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 256.4 tok/s, threshold 128.2 tok/s).
