# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 255.9 | 242.9 | 242.9 | 242.2 | 0.0 |
| 2 | 6 | 0 | 265.9 | 262.5 | 131.3 | 130.7 | 0.0 |
| 4 | 12 | 0 | 445.7 | 418.7 | 104.8 | 101.6 | 0.1 |
| 8 | 24 | 0 | 614.3 | 580.5 | 72.7 | 72.7 | 0.1 |
| 16 | 48 | 0 | 611.6 | 558.5 | 51.0 | 45.6 | 4.1 |
| 32 | 96 | 0 | 633.0 | 594.4 | 36.6 | 28.9 | 11.0 |

Maximum aggregate tok/s: 633.0 at level 32.
Peak aggregate mean: 594.4 tok/s at level 32.
Half-rate point: level 2 (level-1 per-request mean 242.9 tok/s, threshold 121.5 tok/s).
