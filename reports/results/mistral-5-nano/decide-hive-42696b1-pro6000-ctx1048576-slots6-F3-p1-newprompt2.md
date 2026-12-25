# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 291.4 | 291.4 | 291.4 | 291.4 | 0.0 |
| 4 | 4 | 0 | 550.2 | 550.2 | 139.4 | 139.5 | 0.1 |
| 5 | 5 | 0 | 603.1 | 603.1 | 128.7 | 123.4 | 0.1 |
| 6 | 6 | 0 | 663.9 | 663.9 | 114.5 | 113.8 | 0.2 |

Maximum aggregate tok/s: 663.9 at level 6.
Peak aggregate mean: 663.9 tok/s at level 6.
Half-rate point: level 1 (level-1 per-request mean 291.4 tok/s, threshold 145.7 tok/s).
