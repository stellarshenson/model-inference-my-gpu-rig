---
name: bge-m3
description: "Use when embedding throughput or an embedding serving API is needed with bge-m3 (BAAI bge-m3, XLM-R encoder, dense embeddings, CLS pooling): torchao fp8-dynamic + sdpa + compile on the PRO 6000 is the winner, MXFP8-dynamic the alternative, and vLLM embedding serving on the PRO 4000 loses to the torch path."
---

# bge-m3 on this rig

BAAI's bge-m3 is a roughly 560M-parameter XLM-R encoder that produces dense embeddings with CLS pooling. On the PRO 6000 the throughput winner is fp8-dynamic + sdpa + compile at 386,240 tok/s (1.33x compiled bf16, cosine 0.9931); MXFP8 with a contiguity shim reaches 423,087 tok/s, 1.46% more and inside run-to-run drift; vLLM embedding serving loses to the fixed-shape torch path. Last changed: 2026-12-06.

## Pick

| Workload | Setup | Measured here | Target or bar | Section |
|---|---|---|---|---|
| Throughput, b32 s256 | torchao 0.17.0 fp8-dynamic + sdpa + compile, PRO 6000 | 386,240 tok/s | 1.33x compiled bf16, lowest VRAM | [Setup 1](#setup-1---torchao-0170-fp8-dynamic-pro-6000) |
| Throughput alternative | MXFP8-dynamic with the `to_mx` contiguity shim | 423,087 tok/s (+1.46% in-session, inside drift) | beat fp8-dynamic by >= 5%; it did not | [Setup 2](#setup-2---torchao-0170-mxfp8-dynamic-with-the-contiguity-shim-pro-6000) |
| Embedding serving API | vLLM 0.24.0 fp8, PRO 4000 | 189,095 real tok/s at c128 | 1.2x the torch real-token rate (266,559); it reaches 0.851x | [Setup 5](#setup-5---vllm-0240-fp8-embedding-serving-pro-4000) |

## Model

- Checkpoint - `BAAI/bge-m3`, XLM-R encoder, about 560M parameters, dense embeddings with CLS pooling (the pooler reads `sequence_output[:, 0]`, E27-H97), 1024-wide pooler input
- Revision, local path and NAS path - not recorded in the sources for this file
- License - not recorded in the sources for this file
- Published quality - not recorded in the sources for this file; the retrieval numbers below are measured here

## Setup 1 - torchao 0.17.0 fp8-dynamic, PRO 6000

Status: winner for throughput (1.33x compiled bf16, cosine 0.9931, lowest peak VRAM)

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

The block is the r1 recipe verbatim; for this model the fp8-dynamic method replaces the int8 line: `Float8DynamicActivationFloat8WeightConfig` instead of `Int8DynamicActivationInt8WeightConfig` (r1, E04-H14).

### Measured

bge-m3, b32 s256, PRO 6000, compiled:

| Method | Tokens/s | Vs compiled bf16 | Fidelity | Hypothesis |
|---|---:|---:|---|---|
| fp8-dynamic + compile | 386,240 | 1.33x | cosine 0.9931 | E04-H14 |
| int8-dynamic + compile | 337,019 | 1.16x | cosine 0.9931 | E04-H14 |
| fp8-dynamic in-session re-baseline | 416,998 | - | cosine 0.9962 | E27-H97 |
| bf16 in-session | 315,059 | - | - | E27-H97 |
| fp8-dynamic in-session re-baseline, E27-H100 corpus | 416,471 padded tok/s | - | - | E27-H100 |

- fp8-dynamic is 1.15x int8-dynamic here and has the lowest peak VRAM: 978 MiB vs 1,243 MiB bf16 (E04-H14, Throughput and footprint)
- Batch frontier for fp8-dynamic / bf16 with compile + sdpa on the PRO 6000: b4 0.55x, b8 0.71x, b16 1.21x, b32 1.33x peak, b64 1.31x, b128 1.28x, b256 1.32x - a flat 1.28-1.33x plateau from b32 up (E25-H90)
- On the 24 GB PRO 4000 at b64 s512, bf16 peaks at 2,491 MiB (far under the card) and int8-dynamic + compile reaches 88,647 tok/s = 1.45x the bf16 61,132 tok/s at the same shape (E05-H20)
- The format crossover is about 280M: fp8-dynamic loses at 150M (0.60x compiled bf16) and wins at 560M (1.33x); int8-dynamic does not grow with model size (1.16x at 560M vs 1.21x at 150M), E02-H9, E04-H13, E04-H14
- Plain max-autotune stays off the quant path; the Triton backend gate breaks block-scaled formats but fp8-dynamic needs no gate (E25-H89)

Task accuracy, retrieval over 80 documents, Recall@1 / MRR / top-1 agreement vs bf16 (E10, `reports/results/qacc.json`):

| Method | Recall@1 | MRR | Top-1 agreement |
|---|---:|---:|---:|
| bf16 | 0.713 | 0.768 | 1.000 |
| int8-dynamic | 0.725 | 0.782 | 0.938 |
| fp8-dynamic | 0.738 | 0.783 | 0.863 |
| int8-weight-only | 0.725 | 0.780 | 0.988 |

### Traps

- Fixed shapes are mandatory - the compiled path pads every batch to one (batch, seq); dynamic shapes recompile and erase the win
- Never quantize eagerly - int8-dynamic eager is 0.07x bf16 on the PRO 6000 (E01-H5); compile is the precondition
- fp8 KV and other decoder levers do not apply to this embedding workload

## Setup 2 - torchao 0.17.0 MXFP8-dynamic with the contiguity shim, PRO 6000

Status: recorded - not recommended over fp8-dynamic (1.46% faster in-session, inside drift, and it needs a monkeypatch)

### Serve

The torchao `to_mx` contiguity assert fires at the XLM-R pooler slice `sequence_output[:,0]` feeding the quantized `pooler.dense`; a monkeypatch of the module-global `to_mx` that contiguates `data_hp` before delegating clears it and is numerically a no-op, because `to_mx` reshapes immediately after the assert (E27-H97).

### Measured

| Measure | Result | Source |
|---|---|---|
| MXFP8 + shim | 423,087 tok/s at cosine 0.9957, gpu 19.36 ms, peak 1,028 MiB | E27-H97 |
| Paired fp8-dynamic | 416,998 tok/s at cosine 0.9962 | E27-H97 |
| Paired bf16 | 315,059 tok/s | E27-H97 |
| MXFP8 / fp8-dynamic | 1.0146x; MXFP8 / bf16 1.34x | E27-H97 |
| Against the stale recorded fp8-dynamic 386,240 | reads +9.5%; the in-session re-baseline is +7.9% over recorded | E27-H97 |

### Traps

- The non-contiguity is structural on XLM-R-family models, not bge-specific; any MXFP8 run there needs the shim (E27-H97)
- The margin is inside drift, so fp8-dynamic stays the recipe on simplicity

## Setup 3 - torchao 0.17.0 NVFP4-dynamic, PRO 6000 and PRO 4000

Status: recorded - not recommended (slower than fp8-dynamic on the PRO 6000; card-dependent like all block-scaled formats)

### Serve

No verbatim command is recorded; the measured configuration is NVFP4-dynamic in the same sdpa + compile harness (E19-H72).

### Measured

| Measure | Result | Source |
|---|---|---|
| PRO 6000, NVFP4 vs fp8-dynamic | 274k vs 389k tok/s | E19-H72 |
| PRO 4000, NVFP4 vs int8-dynamic | 183k vs 132k tok/s | E19-H72 |

### Traps

- Block-scaled winners are card-dependent - MXFP8 leads on the PRO 6000, NVFP4 on the PRO 4000; do not transfer the recipe without re-measuring (SOTA Limitations)

## Setup 4 - torchao int8 weight-only, PRO 6000

Status: recorded - memory lever only, never a throughput lever

### Serve

No verbatim command is recorded; the method is `torchao` int8 weight-only (W8A16) applied at load (E01-H4, E04-H15).

### Measured

| Measure | Result | Source |
|---|---|---|
| Weights-resident memory | 796 vs 1,083 MiB bf16 = 0.73x | E04-H15 |
| Throughput, eager | <= bf16; the weight-only matmul stays bf16 | E01-H4 |
| Fidelity | cosine 0.9994 | E01-H4 |

### Traps

- Only Linear weights quantize; embeddings and norms stay bf16, so the footprint cut is 0.73x, not 0.5x (E04-H15)

## Setup 5 - vLLM 0.24.0 fp8 embedding serving, PRO 4000

Status: recorded - not recommended (0.851x the torch real-token rate; vLLM embedding stays a convenience API)

### Serve

No verbatim command is recorded; the measured configuration is vLLM 0.24.0 with `quantization="fp8"` on a pooling runner (E27-H100), and the P4 embedding bench in `reports/results/qvllm/P4-bgem3-embed-fp8.json`.

### Measured

| Measure | Result | Source |
|---|---|---|
| vLLM fp8, real tokens at c128 | 189,095 tok/s (150,479 at c32, 185,636 at c64) | E27-H100 |
| Torch fp8 fixed-shape, real tokens | 222,133 by arithmetic from 416,471 padded over a 136.5-token mean corpus | E27-H100 |
| Ratio | 0.851x torch; 0.709x the 266,559 bar | E27-H100 |
| Corpus | 247 passages, mean 136.5 tokens, 33,726 real tokens | E27-H100 |
| Cross-stack fidelity | CLS cosine 0.9973 mean / 0.9961 min | E27-H100 |
| P4 embedding bench, prompt 256 / 256 prompts | bf16 81,790.66 tok/s, fp8 113,722.92 tok/s | `reports/results/qvllm/P4-bgem3-embed-bf16.json`, `P4-bgem3-embed-fp8.json` |

### Traps

- vLLM logs "Pooling models do not support full cudagraphs" and forces PIECEWISE capture, a structural cap on the embed path (E27-H100)
- About 47% padding waste in the fixed-shape torch path is still cheaper than vLLM's pooling-runner serving overhead on this card

## Tested, no gain

| Lever | Result | Hypothesis | Verdict |
|---|---|---|---|
| vLLM fp8 embedding serving beats torch fixed shapes | 189,095 real tok/s = 0.851x torch and 0.709x the bar | E27-H100 | Refuted |
| Batch-window shift with model or card | fp8 peak at b32, 1.33x, dead centre of the b16-b64 window | E25-H90 | Refuted |
| Bigger model gives a bigger int8-dynamic win | 1.16x at 560M vs 1.21x at 150M | E04-H13 | Refuted |
| int8-dynamic matches fp8-dynamic at scale on sm_120 | fp8-dynamic 386,240 vs int8 337,019 = 1.15x for fp8 | E04-H14 | Refuted |

## Under test

None - every ledger hypothesis registered for this model has a verdict.

## Not measured or blocked

| Setup | Reason | Hypothesis |
|---|---|---|
| MXFP8 without the contiguity shim | torchao's `to_mx` assert fires at the XLM-R pooler slice; structural non-contiguity | E27-H97 |

## Sources

- Snapshot old recipes r1 and r3 under `tmp/workflows/recipes-per-model/before/docs-recipes/` (shared encoder method; this model has no old recipe of its own)
- [docs/quantized-inference-sota.md](../../quantized-inference-sota.md), Pipeline, Performance, Limitations
- my-gpu SKILL snapshot, Recipe - encoders (embeddings)
- `reports/results/qacc.json`, `reports/results/qvllm/P4-bgem3-embed-bf16.json`, `reports/results/qvllm/P4-bgem3-embed-fp8.json`
- Ledger [docs/experiments/quantized-inference-experiments.md](../../experiments/quantized-inference-experiments.md) - E04-H14, E04-H15, E05-H20, E25-H90, E27-H97, E27-H99, E27-H100
