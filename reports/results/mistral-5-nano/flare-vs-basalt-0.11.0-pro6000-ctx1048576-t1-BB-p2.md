# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 278.8 | 278.8 | 278.8 | 278.8 | 0.1 |
| 12 | 12 | 0 | 660.1 | 660.1 | 58.6 | 58.2 | 0.7 |
| 14 | 14 | 0 | 695.0 | 695.0 | 52.9 | 52.7 | 0.2 |
| 16 | 16 | 0 | 787.0 | 787.0 | 51.0 | 51.0 | 0.2 |

Maximum aggregate tok/s: 787.0 at level 16.
Peak aggregate mean: 787.0 tok/s at level 16.
Half-rate point: level 1 (level-1 per-request mean 278.8 tok/s, threshold 139.4 tok/s).
