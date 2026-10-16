# Recipes

Standalone copy-paste recipes for the campaign's winning configurations - each md is self-contained: headline number, the verbatim tested incantation, operating points, portability notes. Extracted from the SOTA appendix ([`../quantized-inference-sota.md`](../quantized-inference-sota.md)); evidence per recipe in [`../experiments/quantized-inference-experiments.md`](../experiments/quantized-inference-experiments.md).

- `r0-toolchain-env.md` - JIT toolchain env for a bare host (conda-forge CUDA + gcc in one persistent env); prerequisite for every vLLM recipe here
- `r1-encoder-compile-quant.md` - encoder throughput: torch.compile + int8-dynamic/MXFP8 (771k tok/s record)
- `r2-encoder-flex-attention.md` - encoder long sequences: flex_attention at s1024+ (1.48x sdpa)
- `r3-encoder-aoti-package.md` - warmup-free encoder deployment: AOTI `.pt2` (747k tok/s, zero JIT)
- `r4-vllm-serving-quant-ladder.md` - decoder serving: vLLM NVFP4 → fp8 → int4 (12,528 tok/s b128)
- `r5-llamacpp-local-endpoint.md` - single-stream + small-team endpoint: llama.cpp / llama-server
- `r6-moe-120b.md` - the 120B capacity class on one card + expert spill on 24 GB
- `r7-dual-card-capacity.md` - pooling two cards for capacity: layer split > 96 GB, uneven PP-2
- `r8-speculative-decoding.md` - the two speculation cases that pay: EAGLE-3 and verbatim-copy
- `r9-llamacpp-build-recipe.md` - llama.cpp CUDA source build for a host with no system toolchain (the build side; r5 is the run side)
- `r10-qwen38-flash-next-vllm.md` - Qwen3.8-Flash-Next 180B on one 96 GB card at 262k context: vLLM 0.31.0 with the embedding table in pinned host RAM, MTP speculative decoding (101.6 tok/s bs=1 in one smoke run; 89.3 measured on the earlier nightly)
- `r11-qwen38-flash-next-freetoken.md` - Qwen3.8-Flash-Next on one 96 GB card with FreeToken, the Star Colonel's recommendation: every expert in the GPU cache, table read from disk (87.2 tok/s bs=1, no patch)
- `r12-claude-code-local-model.md` - Claude Code on a local model, general launcher recipe for any model: template script, the rule for each value, traps (the filled-in Qwen3.8 launcher is in r10 and r13)
- `r13-qwen38-flash-next-strata.md` - Qwen3.8-Flash-Next on one 96 GB card with Strata, serving Claude Code: IQ3_S GGUF, every expert in VRAM, MTP draft (about 180 tok/s bs=1, 262k context)

Two globals apply everywhere: pin the GPU with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<nvidia-smi idx>` *before* importing torch or launching an engine, and on a bare host export the r0 env before any vLLM launch.
