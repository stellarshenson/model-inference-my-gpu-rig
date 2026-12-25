# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 103.2 | 103.2 | 103.2 | 103.2 | 0.2 |
| 8 | 8 | 0 | 595.3 | 595.3 | 79.0 | 78.7 | 0.4 |
| 9 | 9 | 0 | 632.9 | 632.9 | 75.4 | 75.0 | 0.4 |
| 10 | 10 | 0 | 676.2 | 676.2 | 71.8 | 72.1 | 0.4 |

Maximum aggregate tok/s: 676.2 at level 10.
Peak aggregate mean: 676.2 tok/s at level 10.
Half-rate point: level 10 (level-1 per-request mean 103.2 tok/s, threshold 51.6 tok/s).
