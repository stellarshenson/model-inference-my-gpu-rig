# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 180.6 | 180.6 | 180.6 | 180.6 | 0.1 |
| 16 | 16 | 0 | 1203.9 | 1203.9 | 76.9 | 76.5 | 0.0 |
| 18 | 18 | 0 | 1107.7 | 1107.7 | 63.4 | 63.4 | 0.0 |
| 19 | 19 | 0 | 1278.2 | 1278.2 | 68.3 | 67.7 | 0.1 |
| 20 | 20 | 0 | 1323.3 | 1323.3 | 68.8 | 69.0 | 0.1 |

Maximum aggregate tok/s: 1323.3 at level 20.
Peak aggregate mean: 1323.3 tok/s at level 20.
Half-rate point: level 1 (level-1 per-request mean 180.6 tok/s, threshold 90.3 tok/s).
