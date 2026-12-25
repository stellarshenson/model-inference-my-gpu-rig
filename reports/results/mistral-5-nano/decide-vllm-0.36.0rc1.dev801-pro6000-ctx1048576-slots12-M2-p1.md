# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 108.2 | 108.1 | 108.1 | 108.1 | 0.2 |
| 8 | 16 | 0 | 638.2 | 627.7 | 81.8 | 81.0 | 0.7 |
| 9 | 18 | 0 | 689.3 | 680.9 | 78.3 | 78.2 | 0.7 |
| 10 | 20 | 0 | 745.1 | 734.7 | 76.9 | 76.9 | 0.7 |

Maximum aggregate tok/s: 745.1 at level 10.
Peak aggregate mean: 734.7 tok/s at level 10.
Half-rate point: level 10 (level-1 per-request mean 108.1 tok/s, threshold 54.1 tok/s).
