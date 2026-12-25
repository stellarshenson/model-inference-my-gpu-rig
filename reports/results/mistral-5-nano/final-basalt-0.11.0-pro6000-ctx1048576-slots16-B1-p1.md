# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 295.6 | 288.6 | 288.6 | 288.6 | 0.1 |
| 10 | 20 | 0 | 1015.0 | 1014.4 | 101.6 | 101.6 | 0.1 |
| 12 | 24 | 0 | 1075.1 | 1062.6 | 88.7 | 88.7 | 0.1 |

Maximum aggregate tok/s: 1075.1 at level 12.
Peak aggregate mean: 1062.6 tok/s at level 12.
Half-rate point: level 1 (level-1 per-request mean 288.6 tok/s, threshold 144.3 tok/s).
