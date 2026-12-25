# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 241.8 | 238.0 | 238.0 | 237.8 | 0.1 |
| 2 | 6 | 0 | 286.4 | 259.5 | 130.1 | 126.4 | 0.2 |
| 4 | 12 | 0 | 329.9 | 322.5 | 80.7 | 81.0 | 0.6 |
| 8 | 24 | 0 | 504.6 | 463.1 | 58.1 | 60.2 | 0.5 |
| 16 | 48 | 0 | 861.5 | 824.6 | 51.7 | 52.8 | 0.3 |
| 32 | 96 | 0 | 992.3 | 972.6 | 30.5 | 30.3 | 0.4 |

Maximum aggregate tok/s: 992.3 at level 32.
Peak aggregate mean: 972.6 tok/s at level 32.
Half-rate point: level 2 (level-1 per-request mean 238.0 tok/s, threshold 119.0 tok/s).
