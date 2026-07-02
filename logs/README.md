# Logs

Progress and stdout/stderr logs from benchmark runs.

- `bench-<gpu-index>-<gpu-uuid>.log` - full worker stdout/stderr for one GPU's FP8 mmBERT benchmark, produced by `01-kj-mmbert-multigpu-fp8-benchmark.ipynb`
- `matrix-{P4,P6,A5}*.log` / `e0*.log` - encoder/decoder quant matrix runs (rounds E01-E10), driven by `run_matrix.py`, `qbench_decoder.py`, `qbench_decode_static.py`, `qbench_accuracy.py`
- `e12-cudabuild-env.log`, `e12-smallpkgs-install.log`, `e12-vllm-install.log`, `e15-trt-install.log` - toolchain and package installs (conda gcc env, gemlite/hqq/bnb, vLLM venv, TensorRT venv)
- `e12-llamacpp-build.log` - llama.cpp source build (final successful configure + compile)
- `e12-gguf-*.log`, `e12-quant-ckpt-download.log`, `e13-7b-ckpt-download.log` - model downloads (GGUFs, GPTQ/AWQ/bf16 checkpoints)
- `e12-llamacpp-{p4,p6}.log`, `e12-llamacpp-a5-7b.log` - llama-bench / llama-batched-bench runs per GPU (results in `results/llamacpp/`)
- `e12-llamaserver-smoke.log` - llama-server --parallel smoke test (4 concurrent chat completions)
- `e12-gemlite-p6.log`, `e14-e15-p6.log` - gemlite/bitsandbytes matrix + retries and TRT chain on the PRO 6000 (results in `results/qalt/`, `results/qtrt/`)
- `e13-vllm-*.log` - vLLM benches on the PRO 4000: 0.5B quant matrix, bge-m3 embeddings, 7B rounds incl. toolchain-fix retries (results in `results/qvllm/`)
- `e15-trt-p6.log` - TensorRT engine build + bench (mmBERT fp16)
- `e16-vllm-72b-p6.log` - Qwen2.5-72B GPTQ-Int8 / FP8-dynamic serving on the PRO 6000
- `torchao-mx-sm120-smoke.log`, `torchao-mx-sm120-extra.log` - torchao 0.17 prototype MX formats (MXFP8/MXFP4/NVFP4) inference smoke test + bf16-vs-quant timing on the PRO 6000 (sm_120)
- `e17-specdecode-{noflagtype,smoke,defaults,baseline}.log` - llama-server (master b9859) speculative decoding smoke tests on the PRO 6000: -md without --spec-type (proves spec stays off), draft-simple n-max 16, draft-simple defaults, and no-draft baseline (Qwen2.5-7B q4_k_m target + 0.5B draft)
- `gptqmodel-sm120-smoke.log` - GPTQModel 7.1.0 backend matrix FIRST run - landed on the RTX 5000 Ada (sm_89) due to CUDA_VISIBLE_DEVICES=0 + FASTEST_FIRST ordering; kept as sm_89 control (marlin/triton/torch OK there too)
- `gptqmodel-sm120-smoke-blackwell.log`, `gptqmodel-sm120-smoke-blackwell2.log` - failed reruns: crt 13.3-vs-nvcc 13.0 header mismatch, then PYTHONNOUSERSITE breaking torch import
- `gptqmodel-sm120-smoke-blackwell3.log` - definitive backend matrix on RTX PRO 4000 Blackwell (sm_120): MARLIN/TRITON/TORCH/AUTO OK, MACHETE refused (SM90-only gate)
- `gptqmodel-sm120-exllamav2-retry.log`, `gptqmodel-sm120-exllamav2-final.log` - exllamav2 JIT debug + final OK on sm_120 after adding nvidia-cuda-crt/runtime/cccl 13.0 headers to the venv
- `gptqmodel-sm120-perf.log` - decode tok/s comparison on sm_120 (Qwen2.5-0.5B GPTQ-Int4, batch 1): exllamav2 41.8 > marlin 32.6 > triton 23.1 > torch 17.5
