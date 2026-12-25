# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 256.6 | 256.6 | 256.6 | 256.6 | 0.1 |
| 4 | 4 | 0 | 553.1 | 553.1 | 140.6 | 140.5 | 0.1 |
| 5 | 5 | 0 | 605.4 | 605.4 | 123.3 | 122.8 | 0.1 |
| 6 | 6 | 0 | 652.8 | 652.8 | 110.0 | 109.9 | 0.2 |

Maximum aggregate tok/s: 652.8 at level 6.
Peak aggregate mean: 652.8 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 256.6 tok/s, threshold 128.3 tok/s).
