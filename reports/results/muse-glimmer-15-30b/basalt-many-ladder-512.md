# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 406.9 | 401.2 | 401.2 | 404.0 | 0.2 |
| 2 | 6 | 0 | 482.4 | 480.3 | 240.2 | 240.5 | 0.4 |
| 4 | 12 | 0 | 388.9 | 387.1 | 97.3 | 97.0 | 0.6 |
| 8 | 24 | 0 | 456.5 | 420.0 | 54.4 | 51.8 | 0.9 |
| 16 | 48 | 0 | 522.0 | 513.2 | 32.1 | 32.4 | 0.5 |
| 32 | 96 | 0 | 650.5 | 649.5 | 20.3 | 20.3 | 0.4 |

Maximum aggregate tok/s: 650.5 at level 32.
Peak aggregate mean: 649.5 tok/s at level 32.
Half-rate point: level 2 (level-1 per-request mean 401.2 tok/s, threshold 200.6 tok/s).
