# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 160.3 | 154.8 | 154.8 | 152.2 | 0.1 |
| 2 | 6 | 0 | 148.0 | 134.7 | 67.4 | 65.6 | 0.1 |
| 4 | 12 | 0 | 200.8 | 186.6 | 46.7 | 49.5 | 0.1 |
| 8 | 24 | 0 | 347.1 | 319.6 | 40.0 | 38.6 | 0.2 |

Maximum aggregate tok/s: 347.1 at level 8.
Peak aggregate mean: 319.6 tok/s at level 8.
Half-rate point: level 1 (level-1 per-request mean 154.8 tok/s, threshold 77.4 tok/s).
