# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 108.6 | 108.6 | 108.6 | 108.6 | 0.3 |
| 10 | 10 | 0 | 711.4 | 711.4 | 75.2 | 75.3 | 0.5 |
| 12 | 12 | 0 | 831.8 | 831.8 | 74.9 | 74.3 | 0.5 |

Maximum aggregate tok/s: 831.8 at level 12.
Peak aggregate mean: 831.8 tok/s at level 12.
Half-rate point: level 12 (level-1 per-request mean 108.6 tok/s, threshold 54.3 tok/s).
