# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 238.0 | 206.2 | 206.2 | 212.6 | 0.0 |
| 4 | 12 | 0 | 533.0 | 491.6 | 125.9 | 129.4 | 0.1 |
| 5 | 15 | 0 | 557.4 | 548.0 | 111.7 | 111.8 | 0.1 |
| 6 | 18 | 0 | 600.1 | 566.8 | 96.5 | 99.6 | 0.1 |
| 8 | 24 | 0 | 640.5 | 614.3 | 78.2 | 80.3 | 0.1 |

Maximum aggregate tok/s: 640.5 at level 8.
Peak aggregate mean: 614.3 tok/s at level 8.
Half-rate point: level 5 (level-1 per-request mean 206.2 tok/s, threshold 103.1 tok/s).
