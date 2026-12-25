# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 203.1 | 203.1 | 203.1 | 203.1 | 0.3 |
| 2 | 2 | 0 | 224.4 | 224.4 | 112.4 | 112.4 | 0.2 |
| 32 | 32 | 0 | 702.1 | 702.1 | 22.1 | 22.0 | 2.0 |

Maximum aggregate tok/s: 702.1 at level 32.
Peak aggregate mean: 702.1 tok/s at level 32.
Half-rate point: level 2 (level-1 per-request mean 203.1 tok/s, threshold 101.5 tok/s).
