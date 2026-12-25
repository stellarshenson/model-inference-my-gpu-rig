# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 247.0 | 247.0 | 247.0 | 247.0 | 0.0 |
| 4 | 4 | 0 | 506.4 | 506.4 | 133.9 | 134.6 | 0.1 |
| 5 | 5 | 0 | 560.9 | 560.9 | 116.1 | 115.5 | 0.1 |
| 6 | 6 | 0 | 619.0 | 619.0 | 105.1 | 105.1 | 0.1 |

Maximum aggregate tok/s: 619.0 at level 6.
Peak aggregate mean: 619.0 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 247.0 tok/s, threshold 123.5 tok/s).
