# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 270.8 | 255.5 | 255.5 | 270.4 | 0.3 |
| 2 | 6 | 0 | 269.7 | 268.8 | 201.7 | 201.6 | 1.1 |
| 4 | 12 | 0 | 265.6 | 263.3 | 137.5 | 109.8 | 3.1 |
| 8 | 24 | 0 | 258.1 | 254.9 | 87.0 | 57.5 | 7.2 |
| 16 | 48 | 0 | 249.3 | 247.4 | 52.4 | 29.3 | 15.7 |
| 32 | 96 | 0 | 247.2 | 247.0 | 31.3 | 15.0 | 32.3 |

Maximum aggregate tok/s: 270.8 at level 1.
Peak aggregate mean: 268.8 tok/s at level 2.
Half-rate point: level 4 (level-1 per-request mean 255.5 tok/s, threshold 127.8 tok/s).
