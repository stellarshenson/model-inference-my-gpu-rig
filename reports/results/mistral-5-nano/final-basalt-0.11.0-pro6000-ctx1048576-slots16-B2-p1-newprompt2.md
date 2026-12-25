# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 319.5 | 319.5 | 319.5 | 319.5 | 0.1 |
| 10 | 10 | 0 | 902.1 | 902.1 | 90.4 | 90.3 | 0.5 |
| 12 | 12 | 0 | 980.2 | 980.2 | 82.3 | 82.7 | 0.3 |

Maximum aggregate tok/s: 980.2 at level 12.
Peak aggregate mean: 980.2 tok/s at level 12.
Half-rate point: level 1 (level-1 per-request mean 319.5 tok/s, threshold 159.7 tok/s).
