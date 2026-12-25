# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 243.1 | 242.2 | 242.2 | 242.2 | 0.0 |
| 4 | 8 | 0 | 541.4 | 533.8 | 135.7 | 135.9 | 0.1 |
| 5 | 10 | 0 | 583.5 | 578.7 | 117.9 | 117.5 | 0.1 |
| 6 | 12 | 0 | 637.5 | 637.2 | 108.6 | 108.4 | 0.1 |

Maximum aggregate tok/s: 637.5 at level 6.
Peak aggregate mean: 637.2 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 242.2 tok/s, threshold 121.1 tok/s).
