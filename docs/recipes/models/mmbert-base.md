---
name: mmbert-base
description: "Use when encoder throughput, the fastest encoder, long sequences, single-batch latency or a package with no compile warmup is needed with mmBERT-base (mmBERT, mmBERT-150M, ModernBERT encoder): torchao int8-dynamic + sdpa + compile on the PRO 6000, the MXFP8-dynamic throughput record, bf16 flex_attention for long sequences, and the AOTInductor .pt2 package."
---

# mmBERT-base on this rig

mmBERT-base (mmBERT-150M) is a ModernBERT encoder with 22 layers, hidden size 768, 12 heads, vocabulary 256,000 and maximum position 8,192. On the PRO 6000 the throughput record is 771,349 tok/s (771k) with MXFP8-dynamic at b32 s256 (cosine 0.970), the best faithful configuration is int8-dynamic at 748,662 tok/s (cosine 0.998), long sequences take bf16 with flex_attention at 701,553 tok/s, and the AOTI `.pt2` package serves at 746,872 tok/s (747k) with no JIT warmup. Last changed: 2026-12-06.

## Pick

| Workload | Setup | Measured here | Target or bar | Section |
|---|---|---|---|---|
| Throughput, best faithful | torchao int8-dynamic + sdpa + compile, PRO 6000 | 748,662 tok/s | 2.86x eager bf16, cosine >= 0.99 | [Setup 2](#setup-2---torchao-0170-int8-dynamic-all-cards) |
| Throughput record, PRO 6000 | torchao MXFP8-dynamic + sdpa + compile | 771,349 tok/s | 2.95x eager bf16, cosine 0.970 - task gate before production | [Setup 3](#setup-3---torchao-0170-mxfp8-dynamic-pro-6000) |
| Long sequences, s1024+ | bf16 + flex_attention + compile | 701,553 tok/s | 1.48x sdpa at s1024 | [Setup 4](#setup-4---bf16-flex_attention-pro-6000-s1024) |
| No compile warmup | AOTInductor `.pt2` package | 746,872 tok/s | >= 711k tok/s, cold load under 20 s | [Setup 5](#setup-5---aotinductor-pt2-pro-6000) |
| Single-batch latency | torchao int8-dynamic + CUDA graphs | 1.00 ms per batch | 4x lower than bf16's 3.98 ms | [Setup 2](#setup-2---torchao-0170-int8-dynamic-all-cards) |

## Model

- Checkpoint - `jhu-clsp/mmBERT-base`, ModernBERT encoder, 22 layers, hidden 768, 12 heads, vocabulary 256,000, maximum position 8,192, 1.23 GB fp32 `pytorch_model.bin` (E01-H1 experiment)
- Revision, local path and NAS path - not recorded in the sources for this file
- License - not recorded in the sources for this file
- Published quality - not recorded in the sources for this file

## Setup 1 - torch 2.12.0, compiled bf16, all cards

Status: baseline - the fastest bf16 configuration; on the Ada card it is also the winner, because quantization adds nothing there

### Serve

No verbatim command is recorded for the bf16-only arm. The harness is `qbench_worker.py` driven by `run_matrix.py`, one subprocess per configuration with the GPU pinned by UUID; load is `AutoModel.from_pretrained(name, config=cfg, torch_dtype=torch.bfloat16, attn_implementation="sdpa")` with `cfg.reference_compile = False` on ModernBERT, then `torch.compile(model)` in default mode (E01-H1, E02-H7, E05-H16).

### Measured

mmBERT-150M, b32 s256, tokens/s:

| Configuration | PRO 6000 | PRO 4000 | RTX 5000 Ada | Fidelity | Hypothesis |
|---|---:|---:|---:|---|---|
| fp32 eager (floor) | 96,971 | 37,853 | 24,082 | 1.0000 | E01-H1 |
| bf16 eager (reference) | 261,642 | 98,098 | 50,764 | 1.0000 | E01-H1 |
| fp16 eager | 256,402 | 105,390 | 60,143 | 1.0000 | E01-H2 |
| bf16 + compile | 558,043 | - | - | 1.0000 | E02-H7 |
| bf16 + sdpa + compile | 645,187 | - | - | 1.0000 | E05-H16 |

- bf16/fp32 is 2.70x on the PRO 6000, 2.59x on the PRO 4000 and 2.11x on the Ada card; fidelity 1.0000 (E01-H1)
- fp16/bf16 is 0.98x on the PRO 6000, 1.07x on the PRO 4000 and 1.18x on the Ada card; fidelity 1.0000 (E01-H2)
- compile alone is 2.13x on the PRO 6000, 2.08x on the PRO 4000 and 2.29x on the Ada card against eager bf16; fidelity 1.0000 (E02-H7)
- sdpa without compile is slower than eager on this model (see Tested, no gain); with compile, sdpa adds 1.16x over compiled bf16 (E05-H16)
- Plain `mode="max-autotune"` on bf16 compiles clean on sm_120 and pays +8.2%: bf16 + sdpa 637,321 → 689,576 tok/s at b32, spread under 0.3% over 4 runs per arm; the exact E06-H22 bf16-eager config reaches 622,818 tok/s (E25-H89)

### Traps

- ModernBERT hang - the default `reference_compile=True` starts a `torch.compile` on the first forward that hangs for minutes; set `config.reference_compile = False`
- Fixed input shapes are mandatory - padding every batch to one (batch, seq) is part of the measurement; dynamic shapes recompile and erase the win

## Setup 2 - torchao 0.17.0 int8-dynamic, all cards

Status: winner for throughput, best faithful configuration (2.86x eager bf16 at cosine 0.998)

### Serve

```python
import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import torch
from transformers import AutoModel, AutoConfig

cfg = AutoConfig.from_pretrained(name)
if hasattr(cfg, "reference_compile"):
    cfg.reference_compile = False            # ModernBERT: without this the first forward hangs
model = AutoModel.from_pretrained(name, config=cfg, torch_dtype=torch.bfloat16,
                                  attn_implementation="sdpa").cuda().eval()

from torchao.quantization import quantize_, Int8DynamicActivationInt8WeightConfig
quantize_(model, Int8DynamicActivationInt8WeightConfig())        # safe default, cosine 0.998
# record on sm_120 instead:  from torchao.prototype.mx_formats import MXDynamicActivationMXWeightConfig
#                            quantize_(model, MXDynamicActivationMXWeightConfig())
model = torch.compile(model)                 # default mode; NOT max-autotune on quant paths
```

The block is the r1 recipe verbatim.

### Measured

| Configuration | Tokens/s | Vs eager bf16 | Vs compiled bf16 | Fidelity | Hypothesis |
|---|---:|---:|---:|---|---|
| int8-dynamic + compile | 673,197 | 2.57x | 1.21x | 0.9980 | E02-H8 |
| int8-dynamic + sdpa + compile | 748,662 | 2.86x | 1.34x | 0.9980 | E06-H21 |
| int8-dynamic + sdpa + compile, b128 | 654,000 | - | - | - | E06-H21 |
| int8-dynamic + `compile(mode="reduce-overhead")`, bs=1 | 1.00 ms per batch | - | - | - | E05-H17 |

- Per card, int8-dynamic + compile: PRO 6000 673,197 (2.57x eager, 1.21x compiled bf16), PRO 4000 230,000, RTX 5000 Ada 116,000; the shipped recipe reaches 2.35x on the PRO 4000, 2.57x on the PRO 6000 and 2.28x on the Ada card, fidelity >= 0.998 (E05-H18, E05-H19, Throughput and footprint)
- The quant compute win is Blackwell-only: int8-dynamic over compiled bf16 is +13% on the PRO 4000, +21% on the PRO 6000 and +0% on the Ada card (115,853 vs 116,054 tok/s), E05-H18
- Batch frontier, int8-dynamic / compiled bf16: b4 0.30x, b8 0.99x, b16 1.09x, b32 1.21x peak, b64 1.18x, b128 1.05x - the quant win is a batch window from about b8 to b64, and below b8 even compiled quant loses (E06-H23)
- The window is invariant across model and card: arm (b) of E25-H90 on the PRO 4000 peaks at b16 with 1.37x (b4 0.96x, b8 1.30x, b32 1.13x, b64 1.06x, b128 1.07x, b256 1.06x); the bge-m3 arm peaks at b32 with 1.33x
- Plain max-autotune on the int8 path gives 735,429 → 756,255 tok/s (+2.8%), which is not worth the mode; the Triton backend gate breaks MXFP8 with `NoValidChoicesError` and regresses int8-dynamic to 729,674 tok/s (E25-H89)
- bs=1 latency - bf16 default compile 3.98 ms, int8-dynamic + reduce-overhead 1.00 ms, 4.0x faster than bf16 default (E05-H17)

### Traps

- Eager quantization always loses: int8-dynamic eager is 0.19x on the PRO 4000, 0.07x on the PRO 6000 and 0.29x on the Ada card; compile is the precondition, not an add-on (E01-H5)
- int8-weight-only under compile collapses to 6,918 tok/s, 0.01x compiled bf16, from a bad Inductor unpack kernel on sm_120 (E02-H10)
- Keep max-autotune off the quant paths; it buys +2.8% at most on int8 and its backend gates are harmful (E25-H89)
- Below b8 the quant path loses to compiled bf16 even with compile; size the batch into b8-b64, peak b32 (E06-H23)
- Model size picks the format at the family level - int8-dynamic below about 280M and fp8-dynamic from about 280M up - with the boundary measured on the encoder family and kept in [quantized-inference-sota.md](../../quantized-inference-sota.md); it does not apply to DeBERTa (E09-H29)

## Setup 3 - torchao 0.17.0 MXFP8-dynamic, PRO 6000

Status: winner for the throughput record on the PRO 6000 (771,349 tok/s at cosine 0.9696, below the 0.99 gate - run a task-accuracy check before production)

### Serve

Same block as Setup 2 with the two commented lines activated:

```python
from torchao.prototype.mx_formats import MXDynamicActivationMXWeightConfig
quantize_(model, MXDynamicActivationMXWeightConfig())
```

### Measured

| Measure | Result | Source |
|---|---|---|
| MXFP8-dynamic + sdpa + compile | 771,349 tok/s = 2.95x eager bf16, 1.38x compiled bf16 | SOTA Performance table, E19-H72 |
| Fidelity | cosine 0.9696 (int8-dynamic same harness 0.9755) | E19-H72 |
| int8-dynamic same harness | 647,498 tok/s; MXFP8 is +19% | E19-H72 |
| NVFP4 same harness | 453,302 tok/s = 0.70x int8-dynamic, cosine 0.8907 | E19-H72 |
| Card dependence, int8-dyn = 1.0 | PRO 6000 MXFP8 1.19x, NVFP4 0.70x; PRO 4000 NVFP4 1.43x, MXFP8 1.14x | SOTA Performance table |
| Max-autotune on MXFP8 | 771,776 → 790,716 tok/s on means (+2.5%); one 806,523 draw, paired re-run 783,114 vs 783,150; variance about 6%; no repeatable record | E25-H89 |

- The record is card-dependent: MXFP8 leads on the 188-SM PRO 6000 and NVFP4 leads on the small PRO 4000; do not transfer the recipe between cards without re-measuring (SOTA Limitations)
- MXFP8 sits between int8 and fp4 on fidelity (0.9696), so it ships only with a task-accuracy pass

### Traps

- A TRITON-only autotune gate breaks MXFP8 outright - the block-scaled GEMM has no Triton template and ATEN is the only backend (E25-H89)
- torchao's MXFP4 is hard-gated to B200/B300 ("only supported for CUDA for B200/B300"); MXFP8 and NVFP4 are the consumer-Blackwell formats (SOTA Limitations)

## Setup 4 - bf16 flex_attention, PRO 6000, s1024

Status: winner for long sequences (s1024 and above)

### Serve

The working pattern from r2:

- Register a flex forward that mirrors the model's sdpa attention (same q/k/v/rotary handling) but calls `transformers.integrations.flex_attention.compile_friendly_flex_attention`
- Pre-create the block mask with `torch.nn.attention.flex_attention.create_block_mask` per (batch, seq) outside the compiled region and stash it on the attention module - `create_block_mask` must never run under `torch.compile`
- Swap the attention implementation - set `config._attn_implementation = "flex_attention"` on the model and every layer, then `torch.compile` as usual

### Measured

| Measure | Result | Source |
|---|---|---|
| bf16 + flex, s1024 b32 | 701,553 tok/s vs 473,567 sdpa (474k in r2) = 1.48x sdpa, 2.20x the recorded 319k anchor | E26-H95, r2 |
| b8 pair | 705,671 tok/s = 1.54x its sdpa pair | E26-H95 |
| In-session eager reproduction | 325,029 tok/s, +1.8% over the recorded anchor | E26-H95 |
| Layer split | 14 local / 8 global, sliding window 64 per side (config `local_attention` 128) | E26-H95 |
| Block sparsity | 89.1% on local layers, 62.5% on global layers | E26-H95 |
| s256 control | flex about sdpa (+5.6%), block sparsity 0% | E26-H95 |
| Fidelity | cosine 1.0000, min 0.99996 | E26-H95 |
| int8-dynamic under flex, s1024 | 667,162 tok/s = 0.951x bf16+flex | E26-H95 |

### Traps

- Quantization does not stack on the flex path: once attention is nearly free, the hidden-768 GEMMs' dynamic-quant overhead is no longer repaid (int8 0.951x)
- The win is sparsity-driven, not a generic flex win; the s256 control shows block masks 128 tokens wide are too coarse under the window
- Portability - the win needs a sliding-window/block-sparse attention pattern (ModernBERT-class); dense-attention models gain less

## Setup 5 - AOTInductor .pt2, PRO 6000

Status: winner for no-warmup deployment (746,872 tok/s, above the 711k bar; cold load 9.76 s misses the under-5 s tiebreaker, far under the 20 s kill)

### Serve

```python
# package once (wrap the model so export sees a tensor, not a ModelOutput dataclass)
ep = torch.export.export(wrapped_model, (input_ids, attention_mask))   # fixed b32 s256
path = torch._inductor.aoti_compile_and_package(ep, package_path="encoder_int8dyn_b32s256.pt2")

# serve anywhere (same torch major, same GPU arch)
model = torch._inductor.aoti_load_package("encoder_int8dyn_b32s256.pt2")
```

### Measured

| Measure | Result | Source |
|---|---|---|
| Three fresh-process loads | 748,453 / 748,654 / 743,509 tok/s, mean 746,872 | E26-H94 |
| First inference | 0.12-0.20 s | E26-H94 |
| Fidelity | cosine 0.9981 mean / 0.9979 min vs bf16 | E26-H94 |
| In-session JIT re-baseline | 734,673 tok/s; recorded anchor 748,662 | E26-H94 |
| Cold load | 9.844 / 9.774 / 9.668 s, mean 9.76 s | E26-H94 |
| Artifact | 482 MiB `.pt2`, built in 52.3 s total (9.4 export + 42.8 compile); about 483 MB in r3 | E26-H94 |
| Against TRT fp16 | 1.11x the 671,771 tok/s engine (672k in r3) | E26-H94, E15-H47 |

- The package captures the int8-dynamic + sdpa graph; build the model first per Setup 2
- Throughput and displacement are confirmed, but the under-5 s cold-load tiebreaker is refuted at about 9.8 s, dominated by unpacking the 482 MiB artifact

### Traps

- The `.pt2` is architecture-specific (sm_120 here); re-package per GPU architecture and per fixed shape
- The AOTI C++/CUDA compile needs the pip-cu13 `CUDA_HOME` plus the conda gcc 13 `-ccbin` env from [llamacpp-build.md](../shared/llamacpp-build.md); base torch has no `CUDA_HOME` wired

## Setup 6 - torchao 0.17.0 NVFP4-dynamic, PRO 6000 and PRO 4000

Status: recorded - not recommended (cosine 0.8907 on the PRO 6000 is below the 0.99 gate; it leads on the PRO 4000 throughput-wise but needs a task-accuracy waiver)

### Serve

No verbatim command is recorded for the NVFP4 arm; the measured configuration is NVFP4-dynamic + sdpa + compile in the same harness as Setup 2 (E19-H72, E27-H99).

### Measured

| Measure | Result | Source |
|---|---|---|
| PRO 6000, NVFP4-dynamic + sdpa + compile | 453,302 tok/s = 1.73x eager bf16, 0.81x compiled bf16 | SOTA Performance table |
| PRO 6000 fidelity | cosine 0.8907 | SOTA Performance table, E19-H72 |
| PRO 4000, NVFP4 vs int8-dynamic | 388,669 vs 272,576 = 1.43x; MXFP8 309,574 between | E19-H72 |
| PRO 4000 re-baselines, torchao 0.17.0 | int8-dynamic 265,125 at cosine 0.9981; full NVFP4 338,725 at cosine 0.9870 | E27-H99 |
| Hybrid MLP-fp4 / attention-int8 | 322,480 tok/s = 1.216x int8-dynamic, cosine 0.9894 mean / 0.9880 min | E27-H99 |
| MLP-only fp4, attention bf16 | 318,370 tok/s = 1.201x int8-dynamic, cosine 0.9917 | E27-H99 |

- The torchao 0.17.0 numerics improved materially: full NVFP4 measured cosine 0.9870 at lower throughput than the 0.8907-era run (E27-H99)
- The registered hybrid inverted its own mechanism: MLP-fp4 alone costs 0.0083 cosine, attention-int8 adds only 0.0023 more; mlp-only (attention bf16) is the first sub-int8 config to clear 0.99, at 1.201x int8-dynamic, a borderline unregistered candidate (E27-H99)

### Traps

- fp4 breaks the 0.99 fidelity floor (0.89-0.91 across encoders); it ships only behind a task-accuracy waiver

## Setup 7 - TensorRT 11.1 engines, PRO 6000

Status: recorded - not recommended (the fp16 engine is below the torch path; the int8 QDQ engine is fast but a fidelity kill)

### Serve

No verbatim command is recorded in the sources; the engines were built by `qbench_trt.py` and `export_mmbert_onnx.py` from the fp16 ONNX export, and the int8 engine from a modelopt-calibrated QDQ ONNX (E15-H47, E27-H96).

### Measured

| Measure | Result | Source |
|---|---|---|
| TRT fp16 engine | 671,771 tok/s (12.19 ms) vs compiled bf16 about 603k (+11%), 0.90x the 748k int8 record | E15-H47 |
| In-session fp16 re-baseline | 682,920 tok/s (12.00 ms) | E27-H96 |
| TRT int8 QDQ engine | 735,424 tok/s (11.14 ms) = +7.7% over the fp16 re-baseline | E27-H96 |
| int8 QDQ fidelity | cosine 0.764 mean / 0.752 min, against a >= 0.99 gate | E27-H96 |
| fp16 fidelity | cosine 0.99999 through the identical harness | E27-H96 |
| Calibration cost | 256 batches, about 1,126 s; 395 Q + 395 DQ nodes over 263 ops / 133 MatMuls | E27-H96 |
| Engine build | 31.6 s on sm_120 | E27-H96 |

### Traps

- TRT 10 and later removed implicit quantization; int8 needs a QDQ-annotated ONNX through the nvidia-modelopt calibration pipeline
- Static-activation int8 QDQ with default MHA/attention-BMM quantization collapses ModernBERT embedding fidelity where torch int8-dynamic held >= 0.993

## Setup 8 - torch eager quant and alternative kernels, all cards

Status: recorded - not recommended (every eager quant path and every alternative torch kernel loses to the compiled paths above)

### Serve

No verbatim command is recorded; each method was swapped into the `qbench_worker.py` harness at fixed mmBERT-base, b32 s256, one subprocess per config (E01, E02, E14).

### Measured

| Method | Result | Source |
|---|---|---|
| transformers FineGrainedFP8, eager | 0.57x (P4), 0.54x (P6), 0.66x (A5) bf16 | E01-H3 |
| torchao int8-dynamic, eager | 0.19x (P4), 0.07x (P6), 0.29x (A5) bf16 | E01-H5 |
| torchao fp8-dynamic, eager | 0.85x (P4), 0.52x (P6), 0.84x (A5) bf16 | E01-H6 |
| torchao int8 weight-only, eager | 0.73x (P4), 0.81x (P6), 0.94x (A5) bf16; fidelity 0.9994 | E01-H4 |
| fp8 weight-only + compile | 552,836 tok/s = 0.99x compiled bf16 | E02-H10 |
| int8 weight-only + compile | 6,918 tok/s = 0.01x compiled bf16 | E02-H10 |
| fp8-dynamic + compile | 335,806 tok/s = 0.60x compiled bf16, 1.28x eager bf16 | E02-H9 |
| gemlite W4A16, encoder | 529k tok/s after loading in fp16 and setting `CC`/`CXX` | E14-H42 |
| gemlite configs vs int8-dynamic, compiled | ao-int8dyn 664,875 > bf16 602,962 > gem-int4w 529,095 > gem-int8w 466,997 > gem-int4a8 424,600 | E14-H44 |

### Traps

- gemlite needs the model loaded in fp16, not bf16 - it dequantizes to fp16 and bf16 activations fail `tl.dot` with "Both operands must be same dtype"; Inductor's Triton launcher also needs a real compiler in `CC`/`CXX` (E14-H42)
- Weight-only quant keeps the matmul in bf16, so it is a memory lever at best, never a throughput lever

## Tested, no gain

| Lever | Result | Hypothesis | Verdict |
|---|---|---|---|
| fp8-dynamic as the small-model throughput win | 335,806 tok/s = 0.60x compiled bf16 | E02-H9 | Refuted |
| Larger batch widens the quant win | ratio 1.21x at b32 → 1.05x at b128; absolute 673k → 553k int8, 558k → 525k bf16 | E03-H11 | Refuted |
| Longer sequence widens the quant win | ratio 1.21x at s256 → 1.06x at s1024; bf16 558k → 319k as attention dominates | E03-H12 | Refuted (null) |
| int8-dynamic at 560M beats the 150M ratio | 1.16x at 560M vs 1.21x at 150M | E04-H13 | Refuted |
| sdpa without compile | 169,901 vs eager 261,642 = 0.65x | E05-H16 | Refuted for eager; sdpa+compile is the win |
| CUDA graphs alone on bf16 | 4.67 ms vs default compile 3.98 ms | E05-H17 | Refuted; kept for int8 (1.00 ms) |
| max-autotune on the quant paths | int8 +2.8%, MXFP8 +2.5%; TRITON gate breaks MXFP8, no-graphs mode regresses both | E25-H89 | Partial; no gain on quantized encoders |
| TRT int8 QDQ engine | 735,424 tok/s but cosine 0.764 | E27-H96 | Refuted |
| NVFP4 hybrid attention rescue | 322,480 tok/s = 1.216x int8-dynamic but cosine 0.9894, below the 0.99 gate | E27-H99 | Refuted |
| Batch-window shift with model or card | PRO 4000 peak b16 1.37x, bge-m3 P6 peak b32 1.33x; neither shifts outside b16-b64 | E25-H90 | Refuted; the b8-b64 window stands |

## Under test

None - every ledger hypothesis registered for this model has a verdict.

## Not measured or blocked

| Setup | Reason | Hypothesis |
|---|---|---|
| torchao MXFP4 in plain torch | hard-gated to B200/B300 on sm_120 | none |
| TRT int8 without MHA/BMM QDQ | not registered; named as the unrun follow-up that might lift the 0.764 cosine | E27-H96 |
| MXFP8 on XLM-R-style encoders | needs a one-line `to_mx` contiguity shim; structural for that architecture, not measured as needed on ModernBERT | E27-H97 |

## Sources

- Snapshot old recipes r1, r2, r3 under `tmp/workflows/recipes-per-model/before/docs-recipes/`
- [docs/quantized-inference-sota.md](../../quantized-inference-sota.md), Pipeline, Performance, Setup, Limitations, Conclusions
- my-gpu SKILL snapshot, Recipe - encoders (embeddings), and Model-loading quirks
- `reports/results/qacc-mmbert.json` - retrieval quality per method, 80 documents
- Ledger [docs/experiments/quantized-inference-experiments.md](../../experiments/quantized-inference-experiments.md) - E01-H1 to E06-H23, E19-H72, E25-H89, E25-H90, E26-H94, E26-H95, E27-H96, E27-H99
