# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 98.8 | 98.8 | 98.8 | 98.8 | 0.4 |
| 8 | 8 | 0 | 557.6 | 557.6 | 74.1 | 74.1 | 0.7 |
| 9 | 9 | 0 | 638.7 | 638.7 | 74.9 | 76.2 | 0.8 |
| 10 | 10 | 0 | 692.2 | 692.2 | 73.3 | 73.0 | 0.6 |

Maximum aggregate tok/s: 692.2 at level 10.
Peak aggregate mean: 692.2 tok/s at level 10.
Half-rate point: level 10 (level-1 per-request mean 98.8 tok/s, threshold 49.4 tok/s).
