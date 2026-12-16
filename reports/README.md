# Reports

Generated benchmark outputs and analysis for the quantized-inference campaign - the CDDS `reports/` directory.

- `results/` - measured JSON, one file per config, grouped by stack/regime (`qbench/`, `qvllm/`, `llamaserver/`, `qtrt/`, ...); index in `results/README.md`. Written by the workers via `--out`, read back for analysis
- `research/model-choices/` - the dated benchmark-by-model-type and best-model-now reports (2026-12-11)
- `figures/` - generated plots and figures

Canonical interpretation of the numbers lives in `docs/experiments/quantized-inference-experiments.md`.

Reports dated before 2026-12-13 name model paths in the former `/home/lab/models` store; local builds now live in the project's `models/` directory.
