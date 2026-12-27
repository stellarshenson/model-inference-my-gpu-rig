# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 669.3 | 644.8 | 644.8 | 663.1 | 0.1 |
| 2 | 6 | 0 | 669.5 | 669.1 | 501.5 | 501.3 | 0.4 |
| 4 | 12 | 0 | 667.4 | 665.3 | 346.3 | 277.1 | 1.2 |
| 8 | 24 | 0 | 660.8 | 656.8 | 223.5 | 147.9 | 2.8 |
| 16 | 48 | 0 | 648.1 | 642.0 | 135.8 | 75.9 | 6.0 |
| 32 | 96 | 0 | 632.2 | 629.4 | 79.9 | 38.3 | 12.6 |

Maximum aggregate tok/s: 669.5 at level 2.
Peak aggregate mean: 669.1 tok/s at level 2.
Half-rate point: level 4 (level-1 per-request mean 644.8 tok/s, threshold 322.4 tok/s).
