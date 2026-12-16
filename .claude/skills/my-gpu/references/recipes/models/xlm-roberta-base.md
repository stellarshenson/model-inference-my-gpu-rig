---
name: xlm-roberta-base
description: "Use when the fp8 versus int8 quantization crossover for small encoders is the question, or an XLM-R encoder is named: XLM-R base (xlm-roberta-base, FacebookAI xlm-roberta-base, the same-architecture crossover probe), where torchao fp8-dynamic + sdpa + compile on the PRO 6000 is the winner."
---

# XLM-R base on this rig

`FacebookAI/xlm-roberta-base` is a 278M-parameter XLM-R encoder, used here as the same-architecture crossover probe for the fp8-versus-int8 quant boundary. On the PRO 6000 at b32 s256 with sdpa + compile, fp8-dynamic wins at 1,234,927 tok/s (1.307x bf16, 1.18x int8-dynamic), which places the fp8 crossover below 280M. Last changed: 2026-12-06.

## Pick

| Workload | Setup | Measured here | Target or bar | Section |
|---|---|---|---|---|
| Throughput, b32 s256 | torchao 0.17.0 fp8-dynamic + sdpa + compile, PRO 6000 | 1,234,927 tok/s | 1.05x int8-dynamic; result 1.18x | [Setup 1](#setup-1---torch-2120-fp8-dynamic-sdpa-compile-pro-6000) |

## Model

- Checkpoint - `FacebookAI/xlm-roberta-base`, XLM-R encoder, 278M parameters
- Revision, local path and NAS path - not recorded in the sources for this file
- License - not recorded in the sources for this file
- Published quality - not recorded in the sources for this file

## Setup 1 - torch 2.12.0 fp8-dynamic, sdpa, compile, PRO 6000

Status: winner for throughput

### Serve

No verbatim command is recorded; the measured configuration is fp8-dynamic (`Float8DynamicActivationFloat8WeightConfig`) + `attn_implementation="sdpa"` + default `torch.compile`, fixed b32 s256, on the PRO 6000 (E27-H98).

### Measured

| Method | Tokens/s | Gpu time | Vs bf16 | Vs int8-dynamic | Fidelity | Peak VRAM | Hypothesis |
|---|---:|---:|---:|---:|---|---:|---|
| bf16 + sdpa + compile | 945,000 | 8.67 ms | 1.000x | - | - | 694 MiB | E27-H98 |
| int8-dynamic + sdpa + compile | 1,046,422 | 7.83 ms | 1.107x | 1.000x | cosine 0.99987 | 803 MiB | E27-H98 |
| fp8-dynamic + sdpa + compile | 1,234,927 | 6.63 ms | 1.307x | 1.180x | cosine 0.99995 | 568 MiB | E27-H98 |

- The fp8/int8 ratio of 1.180x is far outside the pre-assigned 1.00-1.05x dead zone and above the naive-interpolation 0.83x, so the crossover sits below 280M within one architecture (E27-H98)
- The 280M result even exceeds the recorded 560M endpoint of 1.146x, mildly non-monotonic, with both points far above the 1.05x bar (E27-H98)
- Peak VRAM orders fp8 568 < bf16 694 < int8 803 MiB (E27-H98)
- E09-H29's 280M null on mDeBERTa was therefore an architecture effect (disentangled attention), not a size effect (E27-H98 verdict)

### Traps

- The `to_mx` contiguity assert is structural on XLM-R-family encoders; MXFP8 needs a shim (E27-H97). fp8-dynamic needs no shim
- The HF cache needed a full `snapshot_download` to heal a `FacebookAI`/`facebookAI` case split before the offline run could start (E27-H98 side note)

## Tested, no gain

None - the quant ladder was measured as a crossover probe; the losing int8 arm is recorded above as the comparison point.

## Under test

None - every ledger hypothesis registered for this model has a verdict.

## Not measured or blocked

| Setup | Reason | Hypothesis |
|---|---|---|
| MXFP8-dynamic | torchao's `to_mx` contiguity assert fires on the XLM-R pooler slice; needs the shim measured on bge-m3 | E27-H97 |
| Long-sequence and latency variants | not measured for this probe; the model is a throughput crossover only | none |

## Sources

- [docs/quantized-inference-sota.md](../../quantized-inference-sota.md), Pipeline, Performance, Setup, Limitations
- my-gpu SKILL snapshot, Recipe - encoders (embeddings)
- Ledger [docs/experiments/quantized-inference-experiments.md](../../experiments/quantized-inference-experiments.md) - E27-H97, E27-H98
