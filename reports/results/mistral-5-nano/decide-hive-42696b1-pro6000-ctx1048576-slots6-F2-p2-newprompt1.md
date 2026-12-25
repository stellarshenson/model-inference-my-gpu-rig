# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 255.2 | 255.2 | 255.2 | 255.2 | 0.0 |
| 4 | 4 | 0 | 529.1 | 529.1 | 135.7 | 136.0 | 0.1 |
| 5 | 5 | 0 | 647.5 | 647.5 | 131.4 | 131.3 | 0.1 |
| 6 | 6 | 0 | 653.1 | 653.1 | 119.3 | 113.4 | 0.2 |

Maximum aggregate tok/s: 653.1 at level 6.
Peak aggregate mean: 653.1 tok/s at level 6.
Half-rate point: level 5 (level-1 per-request mean 255.2 tok/s, threshold 127.6 tok/s).
