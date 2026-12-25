# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 257.2 | 245.5 | 245.5 | 240.9 | 0.0 |
| 2 | 6 | 0 | 285.5 | 272.6 | 136.4 | 139.5 | 0.1 |
| 4 | 12 | 0 | 390.7 | 369.1 | 92.4 | 96.1 | 0.1 |
| 8 | 24 | 0 | 688.4 | 641.9 | 80.4 | 83.5 | 0.1 |

Maximum aggregate tok/s: 688.4 at level 8.
Peak aggregate mean: 641.9 tok/s at level 8.
Half-rate point: level 2 (level-1 per-request mean 245.5 tok/s, threshold 122.7 tok/s).
