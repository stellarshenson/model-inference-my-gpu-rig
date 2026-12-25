# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 297.7 | 297.7 | 297.7 | 297.7 | 0.0 |
| 4 | 4 | 0 | 621.2 | 621.2 | 157.4 | 156.5 | 0.1 |
| 5 | 5 | 0 | 683.6 | 683.6 | 139.0 | 139.0 | 0.1 |
| 6 | 6 | 0 | 712.9 | 712.9 | 122.9 | 123.5 | 0.2 |

Maximum aggregate tok/s: 712.9 at level 6.
Peak aggregate mean: 712.9 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 297.7 tok/s, threshold 148.8 tok/s).
