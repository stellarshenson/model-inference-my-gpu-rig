# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 236.0 | 236.0 | 236.0 | 236.0 | 0.0 |
| 4 | 4 | 0 | 507.0 | 507.0 | 131.4 | 130.9 | 0.1 |
| 5 | 5 | 0 | 561.2 | 561.2 | 114.8 | 113.7 | 0.1 |
| 6 | 6 | 0 | 641.6 | 641.6 | 114.7 | 114.6 | 0.2 |

Maximum aggregate tok/s: 641.6 at level 6.
Peak aggregate mean: 641.6 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 236.0 tok/s, threshold 118.0 tok/s).
