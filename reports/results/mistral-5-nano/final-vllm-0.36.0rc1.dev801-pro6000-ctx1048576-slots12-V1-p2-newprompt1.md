# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 105.8 | 105.8 | 105.8 | 105.8 | 0.2 |
| 10 | 10 | 0 | 710.3 | 710.3 | 74.6 | 73.3 | 0.4 |
| 12 | 12 | 0 | 855.7 | 855.7 | 76.4 | 76.6 | 0.4 |

Maximum aggregate tok/s: 855.7 at level 12.
Peak aggregate mean: 855.7 tok/s at level 12.
Half-rate point: level 12 (level-1 per-request mean 105.8 tok/s, threshold 52.9 tok/s).
