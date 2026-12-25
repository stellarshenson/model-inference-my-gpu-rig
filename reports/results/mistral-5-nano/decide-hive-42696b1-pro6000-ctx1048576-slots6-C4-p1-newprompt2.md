# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 283.0 | 283.0 | 283.0 | 283.0 | 0.0 |
| 4 | 4 | 0 | 622.9 | 622.9 | 158.8 | 158.5 | 0.1 |
| 5 | 5 | 0 | 671.8 | 671.8 | 137.5 | 137.2 | 0.1 |
| 6 | 6 | 0 | 725.4 | 725.4 | 123.1 | 122.9 | 0.2 |

Maximum aggregate tok/s: 725.4 at level 6.
Peak aggregate mean: 725.4 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 283.0 tok/s, threshold 141.5 tok/s).
