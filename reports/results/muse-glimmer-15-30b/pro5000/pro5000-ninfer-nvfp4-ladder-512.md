# Saturation benchmark

| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | per-request tok/s mean | per-request tok/s median | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 618.0 | 594.2 | 594.2 | 614.0 | 0.1 |
| 2 | 6 | 0 | 617.9 | 617.6 | 462.9 | 462.6 | 0.5 |
| 4 | 12 | 0 | 615.7 | 614.8 | 320.3 | 256.3 | 1.3 |
| 8 | 24 | 0 | 614.8 | 613.8 | 208.4 | 138.1 | 3.0 |
| 16 | 48 | 0 | 612.4 | 611.9 | 129.3 | 72.3 | 6.3 |
| 32 | 96 | 0 | 612.1 | 611.9 | 77.4 | 37.1 | 13.0 |

Maximum aggregate tok/s: 618.0 at level 1.
Peak aggregate mean: 617.6 tok/s at level 2.
Half-rate point: level 4 (level-1 per-request mean 594.2 tok/s, threshold 297.1 tok/s).
