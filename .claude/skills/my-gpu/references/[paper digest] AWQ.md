# AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration

Lin et al., 2023, MLSys 2024 (Best Paper Award)

**Paper**: https://arxiv.org/abs/2306.00978

Post-training W4/W3 weight-only quantization that protects the ~1% salient weight channels by per-channel scaling instead of mixed precision, selecting them by activation magnitude rather than weight magnitude. No backpropagation or layer reconstruction, so it overfits the calibration set far less than GPTQ; shipped with the TinyChat W4A16 inference engine and adopted by vLLM, TensorRT-LLM, HF Transformers, and LMDeploy.

## Key facts

- **Salient channels are activation-defined** - keeping 0.1-1% of channels in FP16 chosen by activation magnitude drops OPT-6.7B INT3-g128 perplexity 43.2 → 13.0; choosing them by weight magnitude or randomly barely helps
- **Scaling replaces mixed precision** - multiplying a salient channel by s > 1 (inverse-scaled into the previous op) shrinks its relative quantization error by ~1/s since the group scale Δ rarely changes; s = 2 is the sweet spot (OPT-6.7B PPL 23.54 → 11.92), larger s starts hurting non-salient channels
- **One-hyperparameter search** - per-input-channel scale s = s_X^α with α grid-searched over [0, 1] (20 points) to minimize per-layer output MSE; no gradients, no weight reconstruction
- **Quality vs GPTQ** - Llama-2-7B INT4-g128 WikiText-2 PPL: FP16 5.47, RTN 5.73, GPTQ 5.69, GPTQ-with-reorder 5.63, AWQ 5.60; AWQ wins or ties at every LLaMA/Llama-2 size 7B-70B at both INT3 and INT4
- **Data efficiency** - reaches better PPL with a 10x smaller calibration set than GPTQ (16 vs 192 sequences); cross-distribution calibration (PubMed↔Enron) costs AWQ +0.5-0.6 PPL vs +2.3-4.9 for GPTQ
- **Generalizes without retraining** - works on instruction-tuned (Vicuna), MoE (Mixtral-8x7B), code/math (CodeLlama MBPP, GSM8K), and multimodal models (OpenFlamingo-9B 32-shot COCO degradation 4.57 → 1.17 vs FP16; VILA lossless on 11 VLM benchmarks) - first low-bit VLM study
- **Roofline rationale** - bs=1 generation has arithmetic intensity ≈1 FLOP/byte vs the ~165 needed to saturate an RTX 4090, and weight access dominates memory traffic (79x activations in attention, 1700x in FFN); W4A16 cuts weight traffic 4x, raising the memory-bound ceiling 4x
- **TinyChat speedup** - on-the-fly dequantization fused into GEMM/GEMV kernels plus SIMD-aware weight packing gives 3.2-3.3x average over HF FP16 (up to 3.9x on RTX 4090, 3.5x on Jetson Orin); runs Llama-2-70B on a single 64GB Orin
- **Orthogonal to GPTQ** - AWQ scaling then GPTQ reconstruction stacks: INT2-g64 OPT-6.7B PPL 16.65 (GPTQ) → 15.71 (AWQ+GPTQ)

## Relevance to this campaign

- AWQ is the activation-aware W4A16 alternative to GPTQ in the vLLM quant comparisons behind the campaign records (GPTQ-int4 vLLM bs=1 218.9 tok/s, b128 9,716 tok/s); the paper's Table 4 shows AWQ vs GPTQ quality gaps are ~0.03-0.09 PPL at INT4-g128, so on this hardware the serving kernel, not the W4 algorithm, decides throughput
- The paper's roofline analysis (bs=1 arithmetic intensity ≈1, weight traffic dominant) is the mechanism behind every confirmed bs=1 win here: llama.cpp Q4_K_M 213 tok/s and GPTQ-int4 218.9 tok/s track the ~4x memory-traffic cut, and it predicts W4 gains evaporate at b128 where NVFP4 compute paths win (12,528 tok/s)
- Supports the campaign verdict that weight quantization, not off-the-shelf speculation, is the dependable bs=1 lever: E17-H52/E22 speculation configs all lost (best 0.49x) while quantization delivered its predicted speedup; only the trained EAGLE-3 head (E25-H86, 2.0-2.11x) beat it, and that stacks on top of a quantized target in principle
- AWQ's calibration story (16 sequences, no backprop, robust to distribution shift) makes it the low-risk route if the campaign ever self-quantizes a model to W4 for vLLM instead of pulling a prebuilt GPTQ/NVFP4 checkpoint
- TinyChat's fused dequant + kernel-fusion lesson (FP16 kernel time ~0.01 ms on a 4090, comparable to launch overhead) is the same kernel-launch tax E29-H102 probes for draft models via CUDA graphs
