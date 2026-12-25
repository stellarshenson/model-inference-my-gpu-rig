# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 100.9 | 100.9 | 100.9 | 100.9 | 0.2 |
| 8 | 8 | 0 | 590.8 | 590.8 | 78.9 | 79.9 | 0.6 |
| 9 | 9 | 0 | 677.8 | 677.8 | 77.6 | 77.5 | 0.4 |
| 10 | 10 | 0 | 678.2 | 678.2 | 70.7 | 69.6 | 0.9 |

Maximum aggregate tok/s: 678.2 at level 10.
Peak aggregate mean: 678.2 tok/s at level 10.
Half-rate point: level 10 (level-1 per-request mean 100.9 tok/s, threshold 50.4 tok/s).
