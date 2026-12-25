# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 197.0 | 187.9 | 187.9 | 187.9 | 0.0 |
| 2 | 6 | 0 | 322.3 | 301.6 | 152.4 | 158.9 | 0.0 |
| 4 | 12 | 0 | 548.9 | 540.4 | 136.6 | 137.1 | 0.0 |
| 8 | 24 | 0 | 840.8 | 836.8 | 107.2 | 106.7 | 0.0 |
| 16 | 48 | 0 | 1229.7 | 1208.4 | 77.7 | 77.5 | 0.0 |
| 32 | 96 | 0 | 1896.8 | 1873.5 | 60.3 | 60.2 | 0.0 |

Maximum aggregate tok/s: 1896.8 at level 32.
Peak aggregate mean: 1873.5 tok/s at level 32.
Half-rate point: level 8 (level-1 per-request mean 187.9 tok/s, threshold 94.0 tok/s).
