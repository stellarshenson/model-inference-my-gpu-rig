# Microscaling Data Formats for Deep Learning

Rouhani et al., 2023, arXiv preprint (OCP MX Alliance - Microsoft, AMD, Intel, Meta, NVIDIA, Qualcomm)

**Paper**: https://arxiv.org/abs/2310.10537

Defines the OCP Microscaling (MX) block data formats - one shared 8-bit power-of-two scale over a block of 32 narrow-precision elements - and validates them on 20+ inference and training benchmarks. This is the format spec behind MXFP8 (torchao encoder path) and MXFP4 (gpt-oss weight format).

## Key facts

- **MX block** - k=32 elements sharing one E8M0 scale (8-bit exponent, power of two); value of element i is X * P_i; scale overhead 8/32 = 0.25 bit per element
- **Concrete formats** - MXFP8 (FP8 E4M3 or E5M2), MXFP6 (FP6 E2M3 or E3M2), MXFP4 (FP4 E2M1), MXINT8; all use block size 32 and E8M0 scale, whose exponent range is a superset of FP32's
- **Conversion** - shared_exp = floor(log2(max|V_i|)) - emax_elem, X = 2^shared_exp; out-of-range normals clamp to max representable; FP32 subnormal inputs → 0; round-half-to-nearest-even for inference, round-half-away-from-zero for training
- **Transpose is non-commutative with quantization** - the scale axis flips, so MX training stores quantized W and W^T as two separate tensors
- **MXINT8 direct-cast ≈ FP32** - matched baseline within bootstrap std dev on all GPT3-175B and LLaMA-7B tasks; drop-in, no calibration
- **MXFP8 direct-cast** - E4M3 variant beats E5M2 for inference; near-FP32 across translation, BERT, ViT, wav2vec, DLRM (BERT-Large F1 93.43 vs 93.47 FP32)
- **MXFP6 E2M3** - close-to-parity with FP32 after quantization-aware finetuning; one-pass error-diffusion PTQ (GPFQ-derived) also closes most of the direct-cast gap
- **MXFP4 direct-cast is lossy** - LLaMA-7B wikitext ppl 27.2 vs 9.49 FP32; mixed-precision MXFP4 weights + MXFP6/MXFP8 activations recovers to 11.1 / 11.5
- **Sub-8-bit training first** - MXFP6 E3M2 for weights, activations AND gradients matches FP32 loss on GPT 20M → 1.5B (2.75 vs 2.74 at 1.5B) with unchanged hyperparameters
- **MXFP4-weight training** - MXFP4 weights + MXFP6 E3M2 activations/gradients trains with only minor loss penalty (1.5B: 2.76 vs 2.74)
- **Emulation library** - custom PyTorch CUDA extension at github.com/microsoft/microscaling; all results reproducible on pre-MX hardware

## Relevance to this campaign

- Defines MXFP8 exactly as consumed by torchao in the encoder record: mmBERT MXFP8 + torch.compile 771k tok/s on P6 (E2x rounds); Blackwell sm_120 tensor cores implement these MX formats natively
- The paper's MXFP8-E4M3 near-FP32 direct-cast result is why the encoder MXFP8 recipe needs no calibration or accuracy sweep - drop-in quantization is the documented behavior
- MXFP4 (E2M1 elements + E8M0 block-32 scale) is the gpt-oss weight format under test in E24; the paper shows MXFP4 as a trained-in weight format costs only minor loss, while direct-cast MXFP4 is lossy - gpt-oss is the trained-in case
- Contrast with the decoder record path: NVFP4 (vLLM, 12,528 tok/s b128) uses 16-element blocks with FP8 E4M3 scales vs MX's 32-element E8M0 - same block-scaling idea, different spec
- Orthogonal to speculation (E17/E22/E23/E25): MX is a compute/storage-format lever and does not touch the per-step draft-verify serialization mechanism refuted in E23-H79
