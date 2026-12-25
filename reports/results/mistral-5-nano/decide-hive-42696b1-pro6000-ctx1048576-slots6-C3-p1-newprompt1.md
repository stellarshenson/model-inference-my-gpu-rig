# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 254.1 | 254.1 | 254.1 | 254.1 | 0.1 |
| 4 | 4 | 0 | 559.8 | 559.8 | 142.3 | 141.9 | 0.1 |
| 5 | 5 | 0 | 603.3 | 603.3 | 121.7 | 121.7 | 0.1 |
| 6 | 6 | 0 | 656.8 | 656.8 | 111.4 | 111.8 | 0.1 |

Maximum aggregate tok/s: 656.8 at level 6.
Peak aggregate mean: 656.8 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 254.1 tok/s, threshold 127.0 tok/s).
