# Quantized Inference Speedups - Literature Grounding

Cited synthesis of the documented mechanisms behind quantized transformer inference speed, used to pre-register the hypotheses in [`experiments/quantized-inference-experiments.md`](experiments/quantized-inference-experiments.md). Focus: why naive FP8/INT8 is often slower than bf16 on small encoders, and the levers that make quantization truly faster on Ada (sm_89) and Blackwell (sm_120) GPUs.

## Why quantization is often slower for small models

Quantization trades a smaller/faster GEMM against extra quant/dequant/scale kernel traffic. torchao's roofline gives the break-even: a quantized path wins only when the fused quant kernel is cheaper than the bf16 activation read (moves `M*K*1.5` vs `M*K*2` bytes) AND `fp8_gemm_time < bf16_gemm_time` (fp8 tensor core ≈ 2x bf16 peak).

- **Small GEMMs are memory-bound** - the tiny arithmetic saving is swamped by quant/scale kernel launches and extra memory round-trips
- **Observed ≪ roofline** - torchao B200 microbenchmark: at M=K=N=1024, mxfp8 = 0.96x (slower), nvfp4 = 0.46x; only at 16384³ does it reach 1.81x / 2.77x [ref1]
- **Speedup grows with MKN** - "expect the observed speedup from inference quantization to increase as MKN increases" [ref1]
- **Batch axis** - "smaller batch sizes are memory-bound, larger batch sizes become compute-bound" [ref2]

## torch.compile fusion is the enabler

In eager mode torchao inserts separate quantize/dequantize kernels around each matmul, so small models regress. `torch.compile` (Inductor) fuses dequant/scale into the GEMM prologue/epilogue, collapsing kernels and removing the extra memory round-trip.

- **HF realizes speedup only when compiled** - torchao integration uses static-cache auto-compile "to get speed up"; recompiles when batch size or length changes [ref3]
- **Static shapes required** - dynamic batch/seq triggers recompilation or graph breaks that erase the gain [ref3]

## Method → regime map

- **Weight-only W8A16 / W4A16** (`Int8WeightOnlyConfig`, `Int4WeightOnlyConfig`, `Float8WeightOnlyConfig`) - `input_bf16 @ weight_intX`, matmul stays high precision → shrinks weight bytes, helps memory-bound bs≈1 latency, NOT throughput [ref1]
- **Dynamic-activation W8A8** (`Int8DynamicActivationInt8WeightConfig`, `Float8DynamicActivationFloat8WeightConfig`) - `to_fp8(input) @ to_fp8(weight)`, matmul runs low precision → the only path that accelerates compute, the throughput lever [ref1]
- **Static-activation** - precomputed scales, edges out dynamic at equal shape (roofline 0.55x vs 0.46x at 1024³) [ref1]

Documented numbers: H100 fp8-dynamic prefill 1.464x / decode 1.214x, but int8 weight-only decode 0.652x (slower than bf16) [ref1]. int4 weight-only 1.95x at bs=1 falls to 1.16x at bs=32, while fp8-dynamic grows to 1.28x at bs=32 [ref2]. int4 weight-only 1.73x on Gemma3-12B, fp8-dynamic 1.5-1.6x on gemma-3-27b, both H100 [ref4].

## FP8 on Ada vs Blackwell

- **Both have FP8 tensor cores** - e4m3 (±448, weights/forward) and e5m2 (±57344); `Float8DynamicActivationFloat8WeightConfig` needs only CUDA ≥ 8.9 (Ada) [ref1][ref5]
- **Consumer Blackwell caveat** - torchao gates mxfp8/nvfp4 block-scaling to SM100+ (datacenter), so on sm_120 plain fp8-rowwise is the safe path [ref1]
- **Closest analog is a warning** - dynamic FP8 reported slower than bf16 on RTX 5090 sm_120 [ref6]; blockwise FP8 GEMM slower than FP16 on B200 in most shapes [ref7]
- **Scaling cost** - per-tensor cheapest, per-row/per-token adds a reduction; on small GEMMs the reduction is a large fraction of cost

## Orthogonal levers

- **Larger batch/sequence** - pushes GEMM compute-bound so fp8's 2x roofline is reachable [ref1]
- **Bigger model** - larger K,N per linear amortizes quant overhead; crossover to >1.0x appears earlier for 560M than 150M
- **CUDA graphs / `reduce-overhead`** - removes per-kernel launch overhead in the launch-bound bs≈1 regime; helps bf16 too, shrinking quant's relative edge [ref2]
- **SDPA / FlashAttention** - linear quant does not touch attention; attention stays bf16 and is an Amdahl floor on any linear-quant speedup [ref1]

## Bibliography

<span id="ref1">ref1</span> - torchao inference workflow + roofline: [github.com/pytorch/ao/blob/main/docs/source/workflows/inference.md](https://github.com/pytorch/ao/blob/main/docs/source/workflows/inference.md)
<span id="ref2">ref2</span> - PyTorch blog, accelerating LLM inference (GemLite/SGLang batch scaling): [pytorch.org/blog/accelerating-llm-inference](https://pytorch.org/blog/accelerating-llm-inference/)
<span id="ref3">ref3</span> - HF Transformers torchao integration: [huggingface.co/docs/transformers/main/en/quantization/torchao](https://huggingface.co/docs/transformers/main/en/quantization/torchao)
<span id="ref4">ref4</span> - torchao README benchmarks: [github.com/pytorch/ao/blob/main/README.md](https://github.com/pytorch/ao/blob/main/README.md)
<span id="ref5">ref5</span> - NVIDIA FP8 introduction: [developer.nvidia.com/blog/floating-point-8-an-introduction-to-efficient-lower-precision-ai-training](https://developer.nvidia.com/blog/floating-point-8-an-introduction-to-efficient-lower-precision-ai-training/)
<span id="ref6">ref6</span> - vLLM issue #28234, dynamic FP8 slower than bf16 on RTX 5090 sm_120: [github.com/vllm-project/vllm/issues/28234](https://github.com/vllm-project/vllm/issues/28234)
<span id="ref7">ref7</span> - flashinfer issue #2146, blockwise FP8 GEMM slower than FP16 on B200: [github.com/flashinfer-ai/flashinfer/issues/2146](https://github.com/flashinfer-ai/flashinfer/issues/2146)
