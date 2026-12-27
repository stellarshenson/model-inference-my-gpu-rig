# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 257.1 | 251.5 | 251.5 | 256.2 | 0.2 |
| 2 | 6 | 0 | 463.9 | 462.2 | 231.2 | 231.1 | 0.2 |
| 4 | 12 | 0 | 988.2 | 987.6 | 250.3 | 247.2 | 0.2 |
| 8 | 24 | 0 | 1542.7 | 1536.5 | 193.7 | 192.3 | 0.3 |
| 16 | 48 | 0 | 1787.4 | 1769.5 | 111.1 | 110.6 | 0.6 |
| 32 | 96 | 0 | 2254.9 | 2088.2 | 66.0 | 64.7 | 1.1 |

Maximum aggregate tok/s: 2254.9 at level 32.
Peak aggregate mean: 2088.2 tok/s at level 32.
Half-rate point: level 8 (level-1 per-request mean 251.5 tok/s, threshold 125.7 tok/s).
