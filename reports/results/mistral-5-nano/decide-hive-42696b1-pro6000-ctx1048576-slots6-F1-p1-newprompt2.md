# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 273.1 | 273.1 | 273.1 | 273.1 | 0.0 |
| 4 | 4 | 0 | 551.2 | 551.2 | 142.7 | 141.6 | 0.1 |
| 5 | 5 | 0 | 622.3 | 622.3 | 126.1 | 124.5 | 0.1 |
| 6 | 6 | 0 | 673.1 | 673.1 | 115.1 | 114.9 | 0.2 |

Maximum aggregate tok/s: 673.1 at level 6.
Peak aggregate mean: 673.1 tok/s at level 6.
Half-rate point: level 4 (level-1 per-request mean 273.1 tok/s, threshold 136.6 tok/s).
