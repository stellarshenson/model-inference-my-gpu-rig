# Results

Measured benchmark output - one JSON file per config, written by the worker that ran it. Regenerable artifacts; the canonical interpretation lives in `docs/experiments/quantized-inference-experiments.md`.

- `qbench/` - encoder quant matrix (`qbench_worker.py`): per GPU × model × quant × compile × batch/seq, the campaign's largest family
- `qdec/`, `qdecstat/` - decoder eager and static-KV benches (`qbench_decoder.py`, `qbench_decode_static.py`)
- `qalt/` - alternative quant backends: gemlite, bitsandbytes, torchao-MX (`qbench_alt.py`)
- `qsage/` - SageAttention quantized-attention runs (`qbench_sage.py`)
- `qtrt/` - TensorRT engine benches (`qbench_trt.py`)
- `qvllm/` - vLLM offline/serving benches (`qbench_vllm*.py`)
- `llamacpp/` - llama-bench / llama-batched-bench runs
- `llamaserver/` - llama-server concurrent HTTP load (`qbench_llamaserver.py`)
- `qbench/e*_*.json` - later-round (E23+) named artifacts: TP/PP/DP, MoE, speculation grids, frontier summaries
