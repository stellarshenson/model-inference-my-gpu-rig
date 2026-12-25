# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 193.2 | 193.2 | 193.2 | 193.2 | 0.0 |
| 16 | 16 | 0 | 1219.2 | 1219.2 | 79.5 | 79.4 | 0.0 |
| 18 | 18 | 0 | 1216.8 | 1216.8 | 69.6 | 69.3 | 0.0 |
| 19 | 19 | 0 | 1331.1 | 1331.1 | 72.1 | 71.9 | 0.0 |
| 20 | 20 | 0 | 1379.0 | 1379.0 | 71.3 | 71.1 | 0.1 |

Maximum aggregate tok/s: 1379.0 at level 20.
Peak aggregate mean: 1379.0 tok/s at level 20.
Half-rate point: level 1 (level-1 per-request mean 193.2 tok/s, threshold 96.6 tok/s).
