# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 215.8 | 215.8 | 215.8 | 215.8 | 0.1 |
| 12 | 12 | 0 | 586.3 | 586.3 | 50.8 | 50.2 | 0.7 |
| 14 | 14 | 0 | 694.7 | 694.7 | 51.4 | 50.9 | 0.2 |
| 16 | 16 | 0 | 763.1 | 763.1 | 50.5 | 50.2 | 0.1 |

Maximum aggregate tok/s: 763.1 at level 16.
Peak aggregate mean: 763.1 tok/s at level 16.
Half-rate point: level 1 (level-1 per-request mean 215.8 tok/s, threshold 107.9 tok/s).
