# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 472.5 | 424.1 | 424.1 | 471.6 | 0.2 |
| 2 | 6 | 0 | 810.4 | 800.5 | 400.4 | 397.9 | 0.0 |
| 4 | 12 | 0 | 1215.5 | 1195.4 | 299.9 | 303.6 | 0.0 |
| 8 | 24 | 0 | 1561.4 | 1498.7 | 193.6 | 198.4 | 0.1 |
| 16 | 48 | 0 | 1517.1 | 1492.7 | 97.8 | 97.8 | 0.2 |
| 32 | 96 | 0 | 1522.1 | 1500.8 | 49.0 | 48.5 | 0.4 |

Maximum aggregate tok/s: 1561.4 at level 8.
Peak aggregate mean: 1500.8 tok/s at level 32.
Half-rate point: level 4 (level-1 per-request mean 424.1 tok/s, threshold 212.0 tok/s).
