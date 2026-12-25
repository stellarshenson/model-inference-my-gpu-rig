# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 106.9 | 105.4 | 105.4 | 105.4 | 0.3 |
| 8 | 16 | 0 | 611.8 | 603.0 | 78.6 | 78.1 | 0.7 |
| 9 | 18 | 0 | 667.1 | 657.4 | 75.5 | 75.6 | 0.8 |
| 10 | 20 | 0 | 737.3 | 726.3 | 75.2 | 75.6 | 0.8 |

Maximum aggregate tok/s: 737.3 at level 10.
Peak aggregate mean: 726.3 tok/s at level 10.
Half-rate point: level 10 (level-1 per-request mean 105.4 tok/s, threshold 52.7 tok/s).
