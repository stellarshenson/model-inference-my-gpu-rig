# Configs

JSON config lists consumed by `run_matrix.py` - one file per benchmark matrix, one entry per worker subprocess, GPU pinned by UUID.

- `A5.json`, `E06.json`, `E09.json`, ... - named for the target GPU (A5 = RTX 5000 Ada) or the experiment round they drive
- `E25_H90_p4.json` / `E25_H90_p6.json` - per-card batch-window replication sweeps (round E25, hypothesis H90)
- each entry specifies model, quant scheme, compile mode, batch/seq shape and the output JSON path under `reports/results/`
