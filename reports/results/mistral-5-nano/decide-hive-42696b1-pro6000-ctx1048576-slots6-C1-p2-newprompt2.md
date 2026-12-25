# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 287.7 | 287.7 | 287.7 | 287.7 | 0.0 |
| 4 | 4 | 0 | 616.7 | 616.7 | 157.4 | 154.6 | 0.1 |
| 5 | 5 | 0 | 663.9 | 663.9 | 135.0 | 134.0 | 0.1 |
| 6 | 6 | 0 | 735.2 | 735.2 | 123.6 | 123.6 | 0.2 |

Maximum aggregate tok/s: 735.2 at level 6.
Peak aggregate mean: 735.2 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 287.7 tok/s, threshold 143.9 tok/s).
