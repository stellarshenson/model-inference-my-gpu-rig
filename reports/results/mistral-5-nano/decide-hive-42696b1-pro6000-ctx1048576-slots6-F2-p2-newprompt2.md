# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 271.9 | 271.9 | 271.9 | 271.9 | 0.0 |
| 4 | 4 | 0 | 569.4 | 569.4 | 143.8 | 143.8 | 0.1 |
| 5 | 5 | 0 | 603.5 | 603.5 | 124.8 | 123.6 | 0.1 |
| 6 | 6 | 0 | 703.5 | 703.5 | 127.5 | 129.0 | 0.1 |

Maximum aggregate tok/s: 703.5 at level 6.
Peak aggregate mean: 703.5 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 271.9 tok/s, threshold 135.9 tok/s).
