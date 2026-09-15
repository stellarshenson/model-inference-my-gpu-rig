# Notebooks

Motivating benchmark and analysis notebooks for the quantized-inference campaign. Authored at repo root - run them with the working directory set to the repo root (all `results/`, `models/`, `logs/` paths are root-relative).

- `01-kj-mmbert-multigpu-fp8-benchmark.ipynb` - the motivating experiment: mmBERT FP8 vs bf16 across all three GPUs; produced the baseline paradox (FP8 slower than bf16 eager) that launched the campaign
- `02-kj-quantized-inference-experiments.ipynb` - analysis notebook over the campaign's measured JSON in `results/`; per-round tables and figures
- `03-kj-e30-degeneration-replay.ipynb` - E30: replays the degenerated DeepSeek Harness step-7 request against the Qwen3.8-Flash-Next server, one request change per variant and one server configuration per arm (`E30_REPLAY_ARM`); writes `reports/results/e30/degeneration-replay.json`; its last section is the prefix-cache fill probe (three identical requests per cache fill, the hit judged by MTP acceptance, per host driver version; checkpoint `tmp/e30-replay/fill-probe.jsonl`), which showed driver 596.72 corrupting cached Mamba states and driver 616.92 clean
