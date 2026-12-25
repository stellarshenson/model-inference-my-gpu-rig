# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 112.9 | 109.1 | 109.1 | 109.1 | 0.2 |
| 8 | 16 | 0 | 646.9 | 635.1 | 82.2 | 82.1 | 0.6 |
| 9 | 18 | 0 | 675.2 | 662.9 | 76.5 | 76.3 | 0.7 |
| 10 | 20 | 0 | 757.9 | 745.5 | 77.0 | 77.5 | 0.8 |

Maximum aggregate tok/s: 757.9 at level 10.
Peak aggregate mean: 745.5 tok/s at level 10.
Half-rate point: level 10 (level-1 per-request mean 109.1 tok/s, threshold 54.5 tok/s).
