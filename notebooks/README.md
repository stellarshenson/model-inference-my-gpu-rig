# Notebooks

Motivating benchmark and analysis notebooks for the quantized-inference campaign. Authored at repo root - run them with the working directory set to the repo root (all `results/`, `models/`, `logs/` paths are root-relative).

- `01-kj-mmbert-multigpu-fp8-benchmark.ipynb` - the motivating experiment: mmBERT FP8 vs bf16 across all three GPUs; produced the baseline paradox (FP8 slower than bf16 eager) that launched the campaign
- `02-kj-quantized-inference-experiments.ipynb` - analysis notebook over the campaign's measured JSON in `results/`; per-round tables and figures
