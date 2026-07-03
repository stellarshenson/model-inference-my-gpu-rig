# R4 - Decoder serving: vLLM quant ladder (12,528 tok/s b128)

From the campaign SOTA design ([`../quantized-inference-sota.md`](../quantized-inference-sota.md)); evidence rounds E13, E16-E17, E19, E26 in the [experiments log](../experiments/quantized-inference-experiments.md). Needs the [r0 toolchain env](r0-toolchain-env.md) on a bare host.

Serve, never HF transformers - vLLM bf16 alone is 4x the best compiled HF decode path. Pick the quant by what exists for your model, in this order:

```python
from vllm import LLM
llm = LLM(model="Qwen/Qwen3-8B-NVFP4", ...)                      # 1. NVFP4 checkpoint: 12,528 tok/s b128
llm = LLM(model=name, quantization="fp8", ...)                   # 2. no checkpoint needed: +71-81% batched
llm = LLM(model="Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4", ...)       # 3. int4 ckpt: best bs=1 latency (2.8x bf16 at 7B)
```

- **Keep prefix caching on** (default): 4.26x wall-clock, 12.5x lower TTFT on shared-prefix workloads
- **fp8 KV** (`kv_cache_dtype="fp8"`) - only for context length (1.99x KV room, +1-3% speed); quality-gate per checkpoint - it garbled a fp8-dynamic 72B here
- **MoE fp8 on sm_120** - add `VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0` (DeepGEMM raises "Unknown SF transformation")
- **Operating point** - continuous batching pays from ~b16; at bs=1 vLLM ≈ llama.cpp (224 vs 213-226 at 7B) - concurrency is the reason to run vLLM
- **72B on 96 GB** - `RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic` at `gpu_memory_utilization=0.92`: 19.2 bs=1 / 275 b16
