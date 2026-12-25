# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 286.4 | 286.4 | 286.4 | 286.4 | 0.0 |
| 12 | 12 | 0 | 671.1 | 671.1 | 59.2 | 59.1 | 0.1 |
| 14 | 14 | 0 | 714.9 | 714.9 | 53.3 | 53.4 | 0.2 |
| 16 | 16 | 0 | 712.6 | 712.6 | 46.5 | 46.6 | 0.2 |

Maximum aggregate tok/s: 714.9 at level 14.
Peak aggregate mean: 714.9 tok/s at level 14.
Half-rate point: level 1 (level-1 per-request mean 286.4 tok/s, threshold 143.2 tok/s).
