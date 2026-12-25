# Benchmark harness

Standalone benchmark workers and per-hypothesis drivers for the quantized-inference campaign. Run everything from the project root so `reports/results/`, `configs/`, `logs/`, `models/` and `vendor/` resolve.

- **`qbench_*.py`** - one worker per regime: `qbench_worker` (encoders), `qbench_decoder`, `qbench_vllm` / `qbench_vllm_*` (vLLM decode, embed, TP, PP, sweep), `qbench_llamaserver` (concurrent HTTP load), `qbench_kvdtype` / `qbench_prefixcache` (KV + APC), `qbench_sage` (quantized attention), `qbench_trt` (TensorRT), `qbench_alt` (gemlite/bnb/torchao-MX), `qbench_eagle3` / `qbench_ngram_*` / `qbench_spec_grid` / `qbench_h105` (speculation), `qbench_accuracy` (retrieval guardrail)
- **`run_matrix.py`** - orchestrator; one isolated subprocess per config, GPU pinned by UUID, per-config timeout; writes `reports/results/qbench/<id>.json`
- **`generate_configs.py`** - emits the per-GPU `configs/<GPU>.json` matrix lists
- **`run_*.sh`** - per-hypothesis drivers for rounds E23+; each `cd`s to the project root, pins the GPU, and calls the matching worker
- **`run_quality.py`** - fixed exact-answer quality set (`quality_items.jsonl`) against a chat endpoint, `--base-url` ending in `/v1`; optional `--reasoning-effort`; resumes from its CSV, writes `<out>` (column `finish_reason`: `length` marks an answer cut at the token limit) and `<out>.md`
- **`run_context_1m.py`** - one near-1M-token needle prompt sized to `--context`; records wall, TTFT, decode and prefill, writes `<out>` (JSON) and `<out>.md`
- **`claude-mistral-5-nano.sh`** - starts Claude Code against a running Mistral 5 Nano server, port 8110 by default, `MISTRAL_5_NANO_BASE_URL` for another one; one session with a file edit passed on 2026-12-25
- **`export_mmbert_onnx.py`**, **`bench_worker.py`** - ONNX export helper and the original pre-`qbench` encoder worker

Invocation: `python src/scripts/qbench_<regime>.py --out reports/results/<name>.json` with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<idx>` set first. Full method matrix and verdicts in [`../../docs/experiments/quantized-inference-experiments.md`](../../docs/experiments/quantized-inference-experiments.md).
