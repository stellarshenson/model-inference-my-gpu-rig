# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 153.5 | 153.5 | 153.5 | 153.5 | 0.1 |
| 12 | 12 | 0 | 958.2 | 958.2 | 82.2 | 81.9 | 0.1 |
| 16 | 16 | 0 | 1201.1 | 1201.1 | 76.8 | 76.5 | 0.0 |
| 17 | 17 | 0 | 1196.3 | 1196.3 | 72.1 | 71.3 | 0.0 |
| 18 | 18 | 0 | 1191.8 | 1191.8 | 69.2 | 68.4 | 0.0 |
| 19 | 19 | 0 | 1246.5 | 1246.5 | 67.3 | 66.8 | 0.1 |
| 20 | 20 | 0 | 1321.2 | 1321.2 | 68.5 | 68.6 | 0.1 |

Maximum aggregate tok/s: 1321.2 at level 20.
Peak aggregate mean: 1321.2 tok/s at level 20.
Half-rate point: level 12 (level-1 per-request mean 153.5 tok/s, threshold 76.8 tok/s).
