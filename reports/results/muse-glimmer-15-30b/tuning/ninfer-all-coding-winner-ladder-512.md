# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 416.4 | 406.9 | 406.9 | 413.2 | 0.1 |
| 2 | 6 | 0 | 414.5 | 413.1 | 310.0 | 309.5 | 0.7 |
| 4 | 12 | 0 | 409.8 | 407.7 | 212.5 | 170.0 | 1.9 |
| 8 | 24 | 0 | 402.8 | 399.2 | 135.9 | 89.9 | 4.5 |
| 16 | 48 | 0 | 392.3 | 389.5 | 82.5 | 46.1 | 9.9 |
| 32 | 96 | 0 | 387.6 | 387.3 | 49.1 | 23.5 | 20.5 |

Maximum aggregate tok/s: 416.4 at level 1.
Peak aggregate mean: 413.1 tok/s at level 2.
Half-rate point: level 4 (level-1 per-request mean 406.9 tok/s, threshold 203.5 tok/s).
