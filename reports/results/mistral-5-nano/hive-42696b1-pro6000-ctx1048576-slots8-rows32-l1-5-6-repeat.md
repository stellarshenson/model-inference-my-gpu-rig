# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 228.6 | 185.6 | 185.6 | 172.1 | 0.1 |
| 5 | 15 | 0 | 553.1 | 493.6 | 100.3 | 109.8 | 0.1 |
| 6 | 18 | 0 | 591.2 | 551.5 | 95.2 | 94.5 | 0.1 |

Maximum aggregate tok/s: 591.2 at level 6.
Peak aggregate mean: 551.5 tok/s at level 6.
Half-rate point: level 6 (level-1 per-request mean 185.6 tok/s, threshold 92.8 tok/s).
