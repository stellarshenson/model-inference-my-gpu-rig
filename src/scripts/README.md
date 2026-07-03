# Benchmark harness

Standalone benchmark workers and per-hypothesis drivers for the quantized-inference campaign. Run everything from the project root so `reports/results/`, `configs/`, `logs/`, `models/` and `vendor/` resolve.

- **`qbench_*.py`** - one worker per regime: `qbench_worker` (encoders), `qbench_decoder`, `qbench_vllm` / `qbench_vllm_*` (vLLM decode, embed, TP, PP, sweep), `qbench_llamaserver` (concurrent HTTP load), `qbench_kvdtype` / `qbench_prefixcache` (KV + APC), `qbench_sage` (quantized attention), `qbench_trt` (TensorRT), `qbench_alt` (gemlite/bnb/torchao-MX), `qbench_eagle3` / `qbench_ngram_*` / `qbench_spec_grid` / `qbench_h105` (speculation), `qbench_accuracy` (retrieval guardrail)
- **`run_matrix.py`** - orchestrator; one isolated subprocess per config, GPU pinned by UUID, per-config timeout; writes `reports/results/qbench/<id>.json`
- **`generate_configs.py`** - emits the per-GPU `configs/<GPU>.json` matrix lists
- **`run_*.sh`** - per-hypothesis drivers for rounds E23+; each `cd`s to the project root, pins the GPU, and calls the matching worker
- **`export_mmbert_onnx.py`**, **`bench_worker.py`** - ONNX export helper and the original pre-`qbench` encoder worker

Invocation: `python src/scripts/qbench_<regime>.py --out reports/results/<name>.json` with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<idx>` set first. Full method matrix and verdicts in [`../../docs/experiments/quantized-inference-experiments.md`](../../docs/experiments/quantized-inference-experiments.md).
