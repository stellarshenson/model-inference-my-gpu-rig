# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 223.8 | 223.8 | 223.8 | 223.8 | 0.0 |
| 4 | 4 | 0 | 528.2 | 528.2 | 141.2 | 142.6 | 0.1 |
| 5 | 5 | 0 | 536.0 | 536.0 | 111.7 | 111.6 | 0.1 |
| 6 | 6 | 0 | 630.5 | 630.5 | 106.9 | 106.3 | 0.2 |

Maximum aggregate tok/s: 630.5 at level 6.
Peak aggregate mean: 630.5 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 223.8 tok/s, threshold 111.9 tok/s).
