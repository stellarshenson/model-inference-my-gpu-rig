# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 109.8 | 109.8 | 109.8 | 109.8 | 0.2 |
| 8 | 8 | 0 | 622.2 | 622.2 | 82.9 | 83.1 | 0.5 |
| 9 | 9 | 0 | 615.1 | 615.1 | 72.0 | 71.9 | 0.7 |
| 10 | 10 | 0 | 700.5 | 700.5 | 76.4 | 77.0 | 0.5 |
| 11 | 11 | 0 | 770.4 | 770.4 | 72.9 | 71.4 | 0.6 |
| 12 | 12 | 0 | 790.3 | 790.3 | 71.8 | 72.6 | 0.7 |

Maximum aggregate tok/s: 790.3 at level 12.
Peak aggregate mean: 790.3 tok/s at level 12.
Half-rate point: level 12 (level-1 per-request mean 109.8 tok/s, threshold 54.9 tok/s).
