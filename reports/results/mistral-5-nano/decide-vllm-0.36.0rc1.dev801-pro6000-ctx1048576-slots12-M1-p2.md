# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 103.5 | 102.8 | 102.8 | 102.8 | 0.2 |
| 8 | 16 | 0 | 617.7 | 606.3 | 78.3 | 78.5 | 0.8 |
| 9 | 18 | 0 | 642.2 | 639.8 | 73.8 | 74.1 | 0.8 |
| 10 | 20 | 0 | 715.8 | 707.7 | 73.4 | 73.5 | 0.8 |

Maximum aggregate tok/s: 715.8 at level 10.
Peak aggregate mean: 707.7 tok/s at level 10.
Half-rate point: level 10 (level-1 per-request mean 102.8 tok/s, threshold 51.4 tok/s).
