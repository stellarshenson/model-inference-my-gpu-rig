# GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers

Frantar et al., 2022, ICLR 2023

**Paper**: https://arxiv.org/abs/2210.17323

One-shot weight-only post-training quantization using approximate second-order (Hessian) information to push LLMs to 3-4 bits per weight with negligible perplexity loss. This is the W4 PTQ method behind `-GPTQ-Int4` checkpoints, including the campaign's vLLM workhorse Qwen2.5-7B-Instruct-GPTQ-Int4.

## Key facts

- **Objective** - layer-wise reconstruction: per linear layer, find quantized Ŵ minimizing ||WX - ŴX||² over a fixed grid, using a small calibration set; standard uniform per-row asymmetric min-max grid
- **Method** - builds on OBQ (Optimal Brain Quantization) with 3 changes giving >3 orders of magnitude speedup: quantize all rows in the same fixed column order (greedy order barely helps on large layers), lazy batched updates over B=128 column blocks (fixes low compute-to-memory ratio on GPU), Cholesky reformulation of the inverse Hessian (fixes numerical collapse that near-certainly hits models >few B params)
- **Cost** - runtime drops from OBQ's O(d_row·d_col³) to O(max{d_row·d_col², d_col³}); OPT-175B quantizes in 4.2 h, BLOOM-176B in 3.8 h, each on a single A100 80GB; 1-3B models take minutes
- **Calibration** - 128 random 2048-token segments from C4; no task-specific data, so results are effectively zero-shot
- **Accuracy** - OPT-175B 4-bit WikiText2 perplexity 8.37 vs 8.34 FP16 (0.03 loss) while RTN gives 10.54; at 3-bit RTN collapses (7.3e3) but GPTQ holds 8.68
- **Grouping** - compatible with any grid; at 3-bit, group-size 1024 (~0.02 extra bits) improves perplexity ~0.2 and group-size 128 (~0.15 extra bits) another ~0.1, landing 0.1-0.3 off FP16
- **Extreme quantization** - 2-bit at group-size 32 (~2.6 bits effective) is only slightly worse than vanilla 3-bit; ternary (-1, 0, +1) at group-size 8 reaches 9.20 WikiText2 PPL on OPT-175B
- **Speedups** - custom quantized-weight × FP16-vector kernels dequantize on the fly: 3.25x per-token generation on A100 (230 → 71 ms), 4.5x on A6000 (589 → 130 ms); 3-bit OPT-175B fits a single 80GB A100 (5 GPUs → 1)
- **Limitations (stated)** - gains come purely from reduced memory movement, no computational reduction (no mixed FP16×INT4 hardware ops on mainstream architectures at publication); activations stay FP16

## Relevance to this campaign

- Direct ancestor of the vLLM workhorse: Qwen2.5-7B-Instruct-GPTQ-Int4 holds in-session records of 218.9 tok/s bs=1 and 9,716 tok/s b128 on the P6
- Explains the bs=1 win: generative decode is matrix-vector and memory-bandwidth bound - W4 cuts weight traffic ~4x, exactly the mechanism the paper's kernels exploit; same physics as llama.cpp Q4_K_M at 213 tok/s bs=1
- Explains why GPTQ-int4 trails NVFP4 at batch (9,716 vs 12,528 tok/s b128): the paper states GPTQ yields no computational reduction - at high batch the workload turns compute-bound, where Blackwell's native FP4 tensor cores pay off and dequantize-to-bf16 does not
- Weight-only W4 stacks with, but does not depend on, speculation: the memory-bound decode regime GPTQ targets is the same regime where off-the-shelf speculation lost (E17-H52, E22, E23-H79) and only the trained EAGLE-3 head won (E25-H86, 2.0-2.11x bs=1)
- Calibration recipe (128 × 2048-token C4 samples, layer-by-layer, single GPU, hours not days) is the template if the campaign ever quantizes its own checkpoint instead of pulling a prebuilt one
