# SageAttention: Accurate 8-Bit Attention for Plug-and-play Inference Acceleration

Zhang et al., 2024, ICLR 2025 (arXiv 2410.02367)

**Paper**: https://arxiv.org/abs/2410.02367

Post-training INT8 quantization of the attention operator itself - not the linear layers - applied plug-and-play at inference with no retraining. Matters because attention is O(N²) and dominates latency at long sequences, so it becomes the Amdahl floor once linear layers are already quantized.

## Key facts

- **Problem** - existing quantization targets linear layers only; attention stays fp16/bf16, and its O(N²) cost dominates all other ops past ~8K tokens (paper Figure 2, up to 8K-128K contexts)
- **Naive INT8 fails** - directly quantizing Q, K, P, V to 8-bit: Unidiffuser generates completely blurry images, Llama2 drops to 25.5% MMLU (random guessing)
- **C1: K channel outliers** - each token's key = one large bias shared by all tokens + a small token-wise signal; fix is smoothing γ(K) = K - mean(K) across tokens, which leaves softmax output unchanged and costs <0.2% speed
- **C2: PV quantization** - INT8 for (P̃, V) is unacceptable in worst layers (cos sim 56.4%); fix keeps P̃, V in FP16 with an FP16 accumulator - 2x faster than FP32 accumulation on RTX4090/3090 with zero measured accuracy loss vs FP32
- **INT8 over FP8** - on RTX4090/3090 INT8 matmul is 4x FP16 and 2x FP8 throughput, and INT8 Q, K is also more accurate than E4M3/E5M2 (avg cos sim 99.94% vs 99.81%)
- **Kernel** - Triton, FlashAttention2-style tiling, quantization fused into RoPE; peak 341 TOPS on RTX4090 at headdim=64 = 52% of theoretical INT8 throughput, vs 165 TOPS for FlashAttention2
- **Speed** - kernel 2.1x FlashAttention2 and 2.7-2.9x xformers; real attention-op speedup 2.83x average in model shapes (CogvideoX 2.01x, Llama2 1.77x, UltraPixel 2.14x, Unidiffuser 2.34x, TIMM 5.89x); end-to-end CogvideoX 1.35x (90s → 67s)
- **Accuracy** - end-to-end metric loss ~0.2% average across Llama2, CogvideoX, Unidiffuser, UltraPixel; some TIMM metrics exceed full precision (Sketch 45.78% vs 45.32%)
- **Adaptive quantization** - four kernel variants (per-token/per-block Q, K x FP16/INT8 PV); per-layer selection uses the faster INT8-PV kernel only where its cos sim > 99.8%, gaining 11.7% attention speed at no metric loss
- **FlashAttention3 contrast** - FA3's FP8 mode is Hopper-exclusive and degrades accuracy badly (Unidiffuser FID 394 vs 163 full-precision); SageAttention runs on consumer Ampere/Ada

## Relevance to this campaign

- Tested via qbench_sage.py: attention is the Amdahl floor the encoder rounds kept hitting - the mmBERT MXFP8+torch.compile 771k tok/s record (P6) quantizes linear layers, leaving attention as exactly the residual high-precision cost this paper attacks
- Hardware caveat: the INT8-over-FP8 choice is grounded in RTX4090/3090 tensor-core ratios (INT8 = 2x FP8); Blackwell sm_120 (P6/P4) has native FP8/FP4 rates, so the format tradeoff must be re-measured on this workstation, not assumed
- Orthogonal to speculation: plug-and-play with no training, unlike E25-H86's trained EAGLE-3 head (2.0-2.11x bs=1 on Qwen3-8B) - a candidate ingredient for the H105 stacked recipe
- Complementary to fp8 KV cache (H91): SageAttention quantizes Q/K at compute time via K-smoothing (subtract token mean); KV-cache fp8 quantizes storage - the K-smoothing trick is the transferable idea
- Expectation-setting: 2.1x kernel gain over FA2 shrinks to 1.77-2.34x real attention speedup and 1.35x end-to-end (CogvideoX) - Amdahl bounds apply inside attention acceleration too
