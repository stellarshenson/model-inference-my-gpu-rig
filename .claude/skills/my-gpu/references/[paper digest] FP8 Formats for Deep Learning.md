# FP8 Formats for Deep Learning

Micikevicius et al., 2022, arXiv (NVIDIA / Arm / Intel joint proposal)

**Paper**: https://arxiv.org/abs/2209.05433

Defines the two 8-bit floating point interchange encodings - E4M3 and E5M2 - that became the hardware FP8 standard (Hopper/Blackwell tensor cores, vLLM fp8 checkpoints and KV cache). Shows FP8 training matches 16-bit baselines with unchanged hyperparameters up to GPT 175B, and that E4M3 post-training quantization holds accuracy where int8 fails.

## Key facts

- **Two encodings** - E4M3 (4 exponent bits, 3 mantissa) for weights and activations, E5M2 (5 exponent, 2 mantissa) for gradients; some nets train with one type but the both-types split matches prior hybrid-FP8 findings
- **E4M3 range trick** - drops infinities and keeps a single NaN mantissa pattern (S.1111.111), reclaiming bit patterns to extend max normal from 240 → 448 (1.75 × 2^8), i.e. 17 → 18 binades; min normal 2^-6, min subnormal 2^-9, bias 7
- **E5M2 is IEEE-like** - keeps infinities and NaNs per IEEE 754 (half precision with fewer mantissa bits); max normal 57,344 (1.75 × 2^15), min normal 2^-14, min subnormal 2^-16, bias 15, 32 binades with subnormals
- **Scaling in software, not exponent bias** - both formats keep IEEE-like biases (7 / 15); per-tensor scaling factors (any real value) are preferred over programmable bias (powers of 2 only), because some networks need per-tensor adjustment
- **Overflow → saturate** - values exceeding max are saturated to max representable; FP16-style update skipping on overflow is a poor fit for FP8's narrower range
- **Training parity** - FP8 training (GEMM inputs clipped to FP8, outputs kept wider) matches FP16/bf16 baselines within run-to-run noise across CNNs, GNMT, Transformer-XL, and GPT 126M → 175B (175B: 6.68 vs 6.65 perplexity at 75% training); only MobileNet v2 shows a gap (71.04 vs 71.65 top-1)
- **E4M3 PTQ beats int8** - BERT Base SQuAD F1: 88.09 (E4M3) vs 76.89 (int8) vs 88.19 (fp16); GPT3 6.7B wikitext103 perplexity: 8.41 vs 10.29 vs 8.51 - FP8 inference of 16-bit-trained models needs no QAT
- **Per-tensor scaling becomes mandatory as more tensors go FP8** - casting only GEMM inputs to E4M3 works with a single exponent bias in [7, 10]; adding residual connections breaks every single-bias choice (best 12.59 vs 10.19 bf16 perplexity), while per-channel weight + per-tensor activation calibration recovers 10.29 / 10.44

## Relevance to this campaign

- Defines the E4M3 encoding underlying the fp8-dynamic encoder recipe (per-tensor dynamic scaling of weights/activations is exactly the paper's software-scaling scheme) and the MXFP8 path behind the encoder record (mmBERT MXFP8+torch.compile, 771k tok/s on P6)
- The FP8 72B checkpoint round (H78) rests on the paper's PTQ result - E4M3 retains accuracy where int8 degrades, so 16-bit-trained checkpoints can be served in FP8 without QAT
- fp8_e4m3 KV cache (H91, in flight) uses the paper's saturating, no-infinity E4M3 - and its Section 4.3 warning applies directly: quantizing tensors beyond GEMM inputs needs per-tensor scaling, no single bias suffices
- E4M3-for-forward / E5M2-for-gradients split is inference-irrelevant here - all campaign FP8 use (encoder recipes, KV cache, checkpoints) is E4M3 territory
