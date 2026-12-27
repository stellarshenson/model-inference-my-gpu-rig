# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 215.7 | 208.1 | 208.1 | 213.4 | 0.3 |
| 2 | 6 | 0 | 394.6 | 386.2 | 193.9 | 193.8 | 0.3 |
| 4 | 12 | 0 | 538.8 | 521.5 | 133.0 | 132.8 | 0.8 |
| 8 | 24 | 0 | 712.9 | 697.6 | 89.0 | 90.0 | 1.5 |
| 16 | 48 | 0 | 776.6 | 760.5 | 48.6 | 48.9 | 3.2 |
| 32 | 96 | 0 | 737.9 | 714.4 | 23.1 | 23.3 | 6.3 |

Maximum aggregate tok/s: 776.6 at level 16.
Peak aggregate mean: 760.5 tok/s at level 16.
Half-rate point: level 4 (level-1 per-request mean 208.1 tok/s, threshold 104.0 tok/s).
