# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 700.7 | 661.5 | 661.5 | 643.3 | 0.1 |
| 2 | 6 | 0 | 1305.4 | 1289.3 | 655.0 | 647.5 | 0.1 |
| 4 | 12 | 0 | 2043.3 | 2031.1 | 542.3 | 539.1 | 0.1 |
| 8 | 24 | 0 | 3018.2 | 2928.2 | 391.3 | 392.6 | 0.2 |
| 16 | 48 | 0 | 3987.5 | 3937.2 | 261.9 | 265.2 | 0.2 |
| 32 | 96 | 0 | 4592.3 | 4547.0 | 151.4 | 151.4 | 0.4 |

Maximum aggregate tok/s: 4592.3 at level 32.
Peak aggregate mean: 4547.0 tok/s at level 32.
Half-rate point: level 8 (level-1 per-request mean 661.5 tok/s, threshold 330.8 tok/s).
