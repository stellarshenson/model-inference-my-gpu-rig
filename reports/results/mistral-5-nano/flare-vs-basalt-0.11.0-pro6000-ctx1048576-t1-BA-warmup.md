# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 192.9 | 192.9 | 192.9 | 192.9 | 0.5 |
| 12 | 12 | 0 | 595.6 | 595.6 | 51.3 | 50.7 | 1.4 |
| 16 | 16 | 0 | 695.6 | 695.6 | 45.6 | 45.5 | 0.5 |

Maximum aggregate tok/s: 695.6 at level 16.
Peak aggregate mean: 695.6 tok/s at level 16.
Half-rate point: level 1 (level-1 per-request mean 192.9 tok/s, threshold 96.5 tok/s).
