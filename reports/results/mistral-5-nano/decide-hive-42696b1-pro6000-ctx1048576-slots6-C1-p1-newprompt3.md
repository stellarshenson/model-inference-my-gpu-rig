# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 219.6 | 219.6 | 219.6 | 219.6 | 0.0 |
| 4 | 4 | 0 | 523.8 | 523.8 | 136.7 | 137.4 | 0.1 |
| 5 | 5 | 0 | 595.6 | 595.6 | 120.1 | 120.1 | 0.1 |
| 6 | 6 | 0 | 641.9 | 641.9 | 110.2 | 108.5 | 0.2 |

Maximum aggregate tok/s: 641.9 at level 6.
Peak aggregate mean: 641.9 tok/s at level 6.
Half-rate point: level 6 (level-1 per-request mean 219.6 tok/s, threshold 109.8 tok/s).
