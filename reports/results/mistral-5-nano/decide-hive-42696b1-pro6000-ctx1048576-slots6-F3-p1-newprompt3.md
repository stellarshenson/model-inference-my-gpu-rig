# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 228.2 | 228.2 | 228.2 | 228.2 | 0.0 |
| 4 | 4 | 0 | 470.0 | 470.0 | 119.7 | 118.4 | 0.1 |
| 5 | 5 | 0 | 578.6 | 578.6 | 119.2 | 116.9 | 0.1 |
| 6 | 6 | 0 | 617.9 | 617.9 | 109.9 | 105.6 | 0.2 |

Maximum aggregate tok/s: 617.9 at level 6.
Peak aggregate mean: 617.9 tok/s at level 6.
Half-rate point: level 5 (level-1 per-request mean 228.2 tok/s, threshold 114.1 tok/s).
