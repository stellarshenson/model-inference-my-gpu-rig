# Introducing NVFP4 for Efficient and Accurate Low-Precision Inference

Eduardo Alvarez et al., 2025, NVIDIA Developer Technical Blog (Jun 24, 2025)

**Paper**: https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/<br>
**Companion paper (pretraining)**: https://arxiv.org/abs/2509.25149 - "Pretraining Large Language Models with NVFP4", NVIDIA, 2025

NVFP4 is NVIDIA's 4-bit floating point format introduced with the Blackwell GPU architecture, executed natively by fifth-generation Blackwell tensor cores. It fixes MXFP4's main accuracy weakness with smaller blocks and fractional (non-power-of-two) scale factors, giving near-FP8 accuracy at ~4.5 bits per value.

## Key facts

- **Element format** - E2M1 (1 sign, 2 exponent, 1 mantissa bits); representable magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6 (range approx -6 → +6)
- **Two-level scaling** - one FP8 E4M3 scale per 16-value micro-block, plus one FP32 per-tensor second-level scale that re-centers the distribution so blocks fit the E4M3 scale range
- **vs MXFP4** - block size halved (16 vs 32 values) and E4M3 fractional scales replace MXFP4's E8M0 power-of-two scales; E8M0 snaps to nearest 2^n causing large amax error, E4M3 minimizes summed block error (blog example: 0.08 average MSE with E4M3)
- **Storage cost** - 4 bits per value + one FP8 scale per 16 values ≈ 4.5 bits/value, + one FP32 scalar per tensor
- **Memory footprint** - ~3.5x smaller than FP16, ~1.8x smaller than FP8
- **Accuracy** - DeepSeek-R1-0528 PTQ from FP8 → NVFP4: ≤1% degradation across seven language-modeling evals; AIME 2024 was 2% better in NVFP4
- **Hardware scaling** - Blackwell 5th-gen tensor cores handle element grouping, dynamic scaling, and 4-bit matrix ops in hardware (MXFP4 and NVFP4 both hardware-scaled; plain FP4 E2M1 needs software scaling)
- **Energy** - up to 25x (Blackwell) / 50x (Blackwell Ultra) energy efficiency per token vs H100 baseline (GPT-MoE 1.8T)
- **Tooling** - quantize via TensorRT Model Optimizer or LLM Compressor (PTQ and QAT); deploy via TensorRT-LLM or vLLM (early NVFP4 support), SGLang upcoming; prequantized NVFP4 checkpoints on Hugging Face (DeepSeek-R1-0528, Llama 3, FLUX.1-dev)
- **Companion arXiv paper (2509.25149)** - stable NVFP4 pretraining recipe: Random Hadamard transforms to bound block outliers, 2D quantization consistent across forward/backward, stochastic rounding, selective high-precision layers; 12B model trained on 10T tokens matches FP8 baseline loss and downstream accuracy - longest publicly documented 4-bit training run

## Relevance to this campaign

- NVFP4 holds this campaign's decoder throughput record: RedHatAI Qwen3-8B-NVFP4 in vLLM → 12,528 tok/s at b128 on P6 (RTX PRO 6000 Blackwell); sm_120 has the native FP4 tensor cores this format was designed for
- Hardware-scaled 16-value micro-blocks explain why NVFP4 outruns weight-only GPTQ-int4 in vLLM at batch (9,716 tok/s b128) - int4 weights must be dequantized to compute, NVFP4 matmuls run directly on 4-bit tensor cores
- The ≤1% PTQ accuracy claim is why the campaign treats off-the-shelf NVFP4 checkpoints as drop-in: no QAT round was needed to hit the record
- E24 (MXFP4 gpt-oss, in flight) is the direct format comparison: same E2M1 elements, but 32-value blocks with E8M0 power-of-two scales - the exact design NVFP4's E4M3/16-value scheme was built to beat
- Candidate for the H105 stacked recipe: E25-H86 confirmed EAGLE-3 speculation 2.0-2.11x at bs=1 on bf16 Qwen3-8B (87.1 → 184.0 tok/s); stacking the trained EAGLE-3 head on the NVFP4 target is the natural next combination
- The 1.8x memory saving vs FP8 also bears on the fp8 KV cache round (H91) - weight and cache compression are independent levers on the same memory-bandwidth budget
