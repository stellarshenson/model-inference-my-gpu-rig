# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 181.3 | 181.3 | 181.3 | 181.3 | 0.1 |
| 16 | 16 | 0 | 1182.2 | 1182.2 | 77.0 | 76.9 | 0.0 |
| 18 | 18 | 0 | 1257.2 | 1257.2 | 71.6 | 71.7 | 0.0 |
| 19 | 19 | 0 | 1223.0 | 1223.0 | 66.5 | 66.3 | 0.0 |
| 20 | 20 | 0 | 1289.8 | 1289.8 | 68.4 | 68.0 | 0.1 |

Maximum aggregate tok/s: 1289.8 at level 20.
Peak aggregate mean: 1289.8 tok/s at level 20.
Half-rate point: level 1 (level-1 per-request mean 181.3 tok/s, threshold 90.7 tok/s).
