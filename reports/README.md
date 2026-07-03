# Reports

Generated benchmark outputs and analysis for the quantized-inference campaign - the CDDS `reports/` directory.

- `results/` - measured JSON, one file per config, grouped by stack/regime (`qbench/`, `qvllm/`, `llamaserver/`, `qtrt/`, ...); index in `results/README.md`. Written by the workers via `--out`, read back for analysis
- `figures/` - generated plots and figures

Canonical interpretation of the numbers lives in `docs/experiments/quantized-inference-experiments.md`.
