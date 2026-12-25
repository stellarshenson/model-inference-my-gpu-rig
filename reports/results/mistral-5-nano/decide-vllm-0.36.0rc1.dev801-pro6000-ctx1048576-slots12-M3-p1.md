# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 108.5 | 106.3 | 106.3 | 106.3 | 0.2 |
| 8 | 16 | 0 | 624.9 | 621.7 | 81.3 | 81.1 | 0.6 |
| 9 | 18 | 0 | 675.2 | 662.8 | 76.1 | 75.9 | 0.8 |
| 10 | 20 | 0 | 746.2 | 737.8 | 75.2 | 75.5 | 0.9 |
| 11 | 22 | 0 | 806.9 | 790.0 | 74.1 | 74.0 | 0.8 |
| 12 | 24 | 0 | 814.0 | 809.9 | 70.2 | 69.9 | 0.9 |

Maximum aggregate tok/s: 814.0 at level 12.
Peak aggregate mean: 809.9 tok/s at level 12.
Half-rate point: level 12 (level-1 per-request mean 106.3 tok/s, threshold 53.1 tok/s).
