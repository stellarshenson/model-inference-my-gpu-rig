# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 498.7 | 463.9 | 463.9 | 476.3 | 0.1 |
| 2 | 6 | 0 | 492.8 | 491.3 | 368.5 | 367.9 | 0.6 |
| 4 | 12 | 0 | 487.0 | 485.2 | 253.0 | 202.0 | 1.6 |
| 8 | 24 | 0 | 480.2 | 476.7 | 162.3 | 107.3 | 3.8 |
| 16 | 48 | 0 | 469.7 | 465.6 | 98.7 | 55.1 | 8.3 |
| 32 | 96 | 0 | 460.5 | 460.0 | 58.3 | 27.9 | 17.3 |

Maximum aggregate tok/s: 498.7 at level 1.
Peak aggregate mean: 491.3 tok/s at level 2.
Half-rate point: level 4 (level-1 per-request mean 463.9 tok/s, threshold 231.9 tok/s).
