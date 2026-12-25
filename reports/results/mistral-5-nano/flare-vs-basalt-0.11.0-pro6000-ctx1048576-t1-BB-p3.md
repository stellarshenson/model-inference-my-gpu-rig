# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 255.8 | 255.8 | 255.8 | 255.8 | 0.1 |
| 12 | 12 | 0 | 652.4 | 652.4 | 56.9 | 57.0 | 0.7 |
| 14 | 14 | 0 | 705.7 | 705.7 | 53.0 | 52.9 | 0.3 |
| 16 | 16 | 0 | 698.2 | 698.2 | 45.5 | 45.6 | 0.2 |

Maximum aggregate tok/s: 705.7 at level 14.
Peak aggregate mean: 705.7 tok/s at level 14.
Half-rate point: level 1 (level-1 per-request mean 255.8 tok/s, threshold 127.9 tok/s).
