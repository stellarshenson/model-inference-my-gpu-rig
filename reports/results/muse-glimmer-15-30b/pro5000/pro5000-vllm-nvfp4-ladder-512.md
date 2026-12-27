# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 661.5 | 620.4 | 620.4 | 600.7 | 0.1 |
| 2 | 6 | 0 | 1130.9 | 1122.4 | 579.0 | 579.5 | 0.1 |
| 4 | 12 | 0 | 2029.2 | 1942.5 | 511.1 | 507.9 | 0.1 |
| 8 | 24 | 0 | 2855.4 | 2668.4 | 350.1 | 356.0 | 0.2 |
| 16 | 48 | 0 | 3757.0 | 3735.7 | 239.6 | 239.3 | 0.3 |
| 32 | 96 | 0 | 4045.4 | 4029.8 | 131.5 | 128.8 | 0.5 |

Maximum aggregate tok/s: 4045.4 at level 32.
Peak aggregate mean: 4029.8 tok/s at level 32.
Half-rate point: level 8 (level-1 per-request mean 620.4 tok/s, threshold 310.2 tok/s).
