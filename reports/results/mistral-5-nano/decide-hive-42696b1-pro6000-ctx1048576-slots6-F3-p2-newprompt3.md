# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 216.6 | 216.6 | 216.6 | 216.6 | 0.0 |
| 4 | 4 | 0 | 518.4 | 518.4 | 142.5 | 142.0 | 0.1 |
| 5 | 5 | 0 | 550.1 | 550.1 | 115.1 | 115.6 | 0.1 |
| 6 | 6 | 0 | 652.1 | 652.1 | 113.2 | 113.5 | 0.2 |

Maximum aggregate tok/s: 652.1 at level 6.
Peak aggregate mean: 652.1 tok/s at level 6.
Half-rate point: level 6 (level-1 per-request mean 216.6 tok/s, threshold 108.3 tok/s).
