# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 103.6 | 103.0 | 103.0 | 103.0 | 0.3 |
| 10 | 20 | 0 | 724.0 | 711.1 | 75.0 | 75.1 | 0.8 |
| 12 | 24 | 0 | 831.2 | 825.1 | 72.1 | 72.5 | 0.9 |

Maximum aggregate tok/s: 831.2 at level 12.
Peak aggregate mean: 825.1 tok/s at level 12.
Half-rate point: level 12 (level-1 per-request mean 103.0 tok/s, threshold 51.5 tok/s).
