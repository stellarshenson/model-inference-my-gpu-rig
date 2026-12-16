---
name: qwen25-05b-instruct
description: "Use when a tiny fast model is needed for a raw single stream, multi-agent high concurrency, or as the draft model for verbatim-copy speculative decoding: Qwen2.5-0.5B-Instruct (Qwen2.5 0.5B draft) on llama.cpp Q4_K_M on the PRO 4000, vLLM fp8 at batch 64, and the Q8_0 GGUF draft for the 7B target."
---

# Qwen2.5-0.5B-Instruct on this rig

`Qwen/Qwen2.5-0.5B-Instruct` is a 630M-parameter dense instruction decoder. On the PRO 4000 llama.cpp Q4_K_M decodes 584.27 tok/s for one user, vLLM fp8 reaches 20,125 tok/s aggregate at batch 64, and the Q8_0 GGUF serves as the draft that makes verbatim-copy speculation pay 1.72x on the 7B target. Last changed: 2026-12-06.

## Pick

| Workload | Setup | Measured here | Target or bar | Section |
|---|---|---|---|---|
| Single user, raw single stream | llama.cpp 4fc4ec5 Q4_K_M, PRO 4000 | 584.27 tok/s | no engine, instant start | [Setup 1](#setup-1---llamacpp-4fc4ec5-gguf-quants-pro-4000-and-pro-6000) |
| Multi-agent, high concurrency | vLLM 0.24.0 fp8, PRO 4000 | 20,124.63 tok/s at batch 64 | 10x bs=1; result 31.6x bf16 | [Setup 2](#setup-2---vllm-0240-fp8-pro-4000) |
| Draft for verbatim-copy speculation | llama.cpp Q8_0 GGUF draft on the 7B target | 1.72x single-stream at n-max 32 | only for output that copies long spans | [Setup 3](#setup-3---llamacpp-draft-for-7b-copy-work-speculation-pro-6000-and-pro-4000) |

## Model

- Checkpoints - `Qwen/Qwen2.5-0.5B-Instruct` (bf16 base), `Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4`, `Qwen/Qwen2.5-0.5B-Instruct-AWQ`, and GGUF `Qwen/Qwen2.5-0.5B-Instruct-GGUF` in Q4_K_M, Q8_0 and F16
- Parameters and files - 630,167,424 parameters; q4_k_m 485,452,288 B, q8_0 675,710,816 B, fp16 1,260,477,952 B (E12-H34 experiment)
- License - Apache-2.0 for the official Qwen-team quantizations (E12 ledger)
- Revision, local path and NAS path - not recorded in the sources for this file
- Published quality - not recorded in the sources for this file

## Setup 1 - llama.cpp 4fc4ec5, GGUF quants, PRO 4000 and PRO 6000

Status: winner for single user (raw single stream, no engine)

### Serve

The r9 build-verification block, verbatim:

```bash
B=llama.cpp/build/bin
$B/llama-cli --list-devices
# CUDA0: NVIDIA RTX 5000 Ada Generation ...
# CUDA1: NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition ...
# CUDA2: NVIDIA RTX PRO 4000 Blackwell ...

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<idx> $B/llama-bench \
  -m qwen2.5-0.5b-instruct-q4_k_m.gguf -p 512 -n 128 -fa 1
```

Build the binaries first per [llamacpp-build.md](../shared/llamacpp-build.md).

### Measured

tg128 decode / pp512 prefill, tokens/s, build 4fc4ec5 (E12-H33, E12-H34):

| Quant | PRO 4000 tg128 | PRO 4000 pp512 | PRO 6000 tg128 | PRO 6000 pp512 |
|---|---:|---:|---:|---:|
| Q4_K_M | 584.27 | 44,099.2 | 688.1 | 54,645.46 |
| Q8_0 | 477.58 | 44,651.35 | 685.04 | 58,151.94 |
| F16 | 375.75 | 42,169.23 | 625.0 | 66,033.57 |

- The quant ordering on decode is Q4_K_M > Q8_0 > F16; at 0.5B the PRO 6000 gain is only +10% (688 vs 625), because launch overhead dominates on the big card (E12-H34)
- Both PRO Blackwell cards initialize and run the full Q4_K_M/Q8_0/F16 suite without CUTLASS kernel errors (E12-H33)
- The SOTA cross-stack table records llama.cpp Q4_K_M 584 and F16 376 tok/s at 0.5B on the PRO 4000
- RTX 5000 Ada verification from the r9 build: tg128 Q4_K_M 242, Q8_0 228, F16 146 tok/s; pp512 inverts - F16 31.0k, Q8_0 29.7k, Q4_K_M 22.4k - so interactive decode takes Q4_K_M/Q8_0 and bulk prefill takes higher precision
- Prefill inverts the decode ordering on every card: fewer bytes win decode, more precision wins compute-bound prefill

### Traps

- GPU enumeration - llama.cpp lists CUDA devices fastest-first, not PCI order; always pin with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<nvidia-smi index>`
- The Ada decode numbers are lower bounds - a foreign workload shared the RTX 5000 Ada during the run (SOTA Limitations)

## Setup 2 - vLLM 0.24.0 fp8, PRO 4000

Status: winner for multi-agent (highest aggregate at batch 64)

### Serve

No verbatim command is recorded; the measured configuration is vLLM 0.24.0 with `quantization="fp8"` on the PRO 4000, prompt 256, gen 128, 64 prompts (E13-H38, `reports/results/qvllm/P4-qwen05b-fp8.json`).

### Measured

| Measure | Result | Vs bf16 | Source |
|---|---|---|---|
| bs=1 decode | 453.31 tok/s | +21% | E13-H38 |
| batch-64 aggregate | 20,124.63 tok/s | +71% | E13-H38 |
| Engine init | 23.5 s | - | `P4-qwen05b-fp8.json` |

### Traps

- No checkpoint is needed - fp8 quantizes at load (E13-H38)
- vLLM is not on the Ada card's path here; the measurements are PRO 4000 only

## Setup 3 - llama.cpp draft for 7B copy-work speculation, PRO 6000 and PRO 4000

Status: winner for verbatim-copy speculation as the draft model (the 0.5B Q8_0 GGUF drafted for the 7B target)

### Serve

The r8 copy-work command, verbatim:

```bash
# (b) verbatim-copy workloads - generic 0.5B draft isolated on a second card: 1.72x single-stream
$B/llama-server -m qwen2.5-7b-instruct-q4_k_m.gguf -ngl 99 -fa on \
  -md qwen2.5-0.5b-instruct-q8_0.gguf -ngld 99 -dev CUDA1 -devd CUDA0 \
  --spec-type draft-simple --spec-draft-n-max 32 --spec-draft-p-min 0.0 \
  --parallel 1 --ctx-size 8192
```

### Measured

| Measure | Result | Source |
|---|---|---|
| Verbatim-copy, n-max 32, draft isolated on the PRO 4000 | 393.5 tok/s per stream = 1.723x the 228.4 no-spec baseline, acceptance 0.938 | E29-H105 |
| Verbatim-copy, n-max 16 | 353.1 tok/s = 1.546x (1.55x in r8), acceptance 0.969 | E29-H105 |
| Verbatim-copy, p8 co-resident | 598.9 tok/s aggregate = 1.213x (1.21x in r8) the 493.7 baseline | E29-H105 |
| Generic draft on prose, ungated | 57.5 tok/s = 0.25x the 226 baseline | E17-H52 |
| Generic draft on prose, gated p-min 0.75 | 109.8 tok/s = 0.49x | E17-H52 |

- The draft is launch-bound at about 685 tok/s, only 3x the 7B's 226; drafting 16 tokens costs about 23 ms against a 4.4 ms target step, which is why prose loses (E17-H52)
- Copy-work settings invert the prose lore: loose gate `p-min 0` plus long drafts `n-max 32` win because acceptance 0.94-0.97 amortizes the draft forward; mixed copy work is parity (0.98x) (r8, E29-H105)
- Only where output copies long verbatim spans - quote extraction, echo/reformat (r8)

### Traps

- Gate on the workload: prose with this draft is structurally closed (best stacked 0.613x at p1, 0.473x at p8; E29-H105)
- The vLLM draft-model cross-arm is unavailable on the registered pair - vLLM 0.24's hard vocabulary guard rejects a GPTQ-Int4 target with a padded `lm_head` of 152064 against the draft's 151936, with no bypass flag (E29-H105)

## Setup 4 - vLLM 0.24.0 AWQ-int4, PRO 4000

Status: recorded - best vLLM single-stream number, but below the fp8 aggregate

### Serve

No verbatim command is recorded; the measured configuration is the `awq_marlin` kernel on the PRO 4000 (E13-H40, `reports/results/qvllm/P4-qwen05b-awq.json`).

### Measured

| Measure | Result | Vs bf16 | Source |
|---|---|---|---|
| bs=1 decode | 494.85 tok/s | +33% | E13-H40 |
| batch-64 aggregate | 18,847.86 tok/s | +60% | E13-H40 |

- AWQ-int4 is the bs=1 decode winner among the vLLM methods at 0.5B, 5.2x the best HF transformers path (95 tok/s compiled bf16), E13-H40

### Traps

- AWQ wins single-stream; fp8 wins the batched aggregate - pick by workload

## Setup 5 - vLLM 0.24.0 GPTQ-int4, PRO 4000

Status: recorded

### Serve

No verbatim command is recorded; the measured configuration is the GPTQ-Int4 checkpoint through vLLM's Marlin/Machete kernel family on the PRO 4000 (E13-H39, `reports/results/qvllm/P4-qwen05b-gptq.json`).

### Measured

| Measure | Result | Vs bf16 | Source |
|---|---|---|---|
| bs=1 decode | 469.83 tok/s | +26% | E13-H39 |
| batch-64 aggregate | 18,451.62 tok/s | +57% | E13-H39 |

### Traps

- None beyond the engine setup; int4 runs on sm_120 only through vLLM's Marlin-family kernels, not in plain torch (E13-H39, E14-H43)

## Setup 6 - vLLM 0.24.0 bf16, PRO 4000

Status: recorded - the bf16 reference for the vLLM comparison

### Serve

No verbatim command is recorded; the measured configuration is vLLM 0.24.0 bf16 on the PRO 4000 (E13-H41, `reports/results/qvllm/P4-qwen05b-bf16.json`).

### Measured

| Measure | Result | Source |
|---|---|---|
| bs=1 decode | 373.30 tok/s | E13-H41 |
| batch-64 aggregate | 11,789.49 tok/s | E13-H41 |
| Batch-64 / bs=1 | 31.6x | E13-H41 |

- Continuous batching is the first-order lever (31.6x) and quantization multiplies it (1.2-1.7x) - the two stack (E13-H41)

### Traps

- Benchmark rule - report the aggregate on the same basis; a gen-only wall-clock division undercounts the server's real work (E17-H49)

## Setup 7 - HF transformers bf16 + compile, PRO 6000

Status: recorded - not a serving stack (vLLM bf16 alone is 4x its best compiled decode path)

### Serve

No verbatim command is recorded; the measured configuration is HF transformers bf16 with `torch.compile` at bs=1 decode (E14-H43).

### Measured

| Measure | Result | Source |
|---|---|---|
| HF bf16 + compile, bs=1 | 95.1 tok/s | E14-H43 |
| HF bf16 eager, bs=1 | 44.4 tok/s | E14-H43 |
| SOTA cross-stack row | HF bf16 + compile 95 / - | SOTA Performance table |

### Traps

- HF transformers is not a serving stack here - vLLM bf16 alone is 4x its best compiled decode path (SOTA Conclusions)

## Setup 8 - gemlite and bitsandbytes, PRO 6000

Status: recorded - not recommended (every config loses to bf16 decode)

### Serve

No verbatim command is recorded; gemlite W4A16 and the bnb int8/nf4 methods were swapped into the decode harness at bs=1 (E14-H42, E14-H43, E14-H45).

### Measured

bs=1 decode, PRO 6000, tok/s:

| Method | Eager | Compiled |
|---|---:|---:|
| gem-int4 weight-only | 19.1 | 30.5 |
| gem-int8 weight-only | 20.1 | 30.2 |
| gem-int4-act8 | 16.6 | 21.7 |
| bf16 reference | 44.4 | 95.1 |

- bitsandbytes - bnb-int8 6.9 tok/s (0.16x bf16 eager), bnb-nf4 34.8 tok/s (0.78x); both correct, both slower (E14-H45)

### Traps

- gemlite needs the model loaded in fp16, not bf16 (bf16 activations fail `tl.dot` with "Both operands must be same dtype"), and Inductor's Triton launcher needs a real compiler in `CC`/`CXX` (E14-H42)
- Per-token launch overhead swamps the bandwidth saving at this scale (E14-H43)

## Tested, no gain

| Lever | Result | Hypothesis | Verdict |
|---|---|---|---|
| gemlite int4 weight-only for bs=1 decode | Every config loses by 3x: gem-int4w 19.1 eager / 30.5 compiled vs bf16 44.4 / 95.1 | E14-H43 | Refuted |
| bitsandbytes as a speed lever | bnb-int8 6.9 tok/s (0.16x), bnb-nf4 34.8 tok/s (0.78x) | E14-H45 | Confirmed not a speed lever |

## Under test

None - every ledger hypothesis registered for this model has a verdict.

## Not measured or blocked

| Setup | Reason | Hypothesis |
|---|---|---|
| NVFP4 checkpoint | no NVFP4 checkpoint exists for 0.5B in the sources | none |
| vLLM draft-model arm | vocabulary guard rejects the pair (target 152064 vs draft 151936), no bypass flag | E29-H105 |

## Sources

- Snapshot old recipe r8, case (b), the 0.5B draft; and r9, verify measurements on Qwen2.5-0.5B
- [docs/quantized-inference-sota.md](../../quantized-inference-sota.md), Pipeline, Performance, Setup
- my-gpu SKILL snapshot, Recipe - language models (decoders)
- `reports/results/qvllm/P4-qwen05b-bf16.json`, `P4-qwen05b-fp8.json`, `P4-qwen05b-gptq.json`, `P4-qwen05b-awq.json`; `reports/results/llamacpp/P4-qwen-bench.json`, `P6-qwen-bench.json`
- Ledger [docs/experiments/quantized-inference-experiments.md](../../experiments/quantized-inference-experiments.md) - E12-H33, E13-H38, E13-H39, E13-H40, E13-H41, E14-H42 to E14-H45
- r9's build side is carried by [llamacpp-build.md](../shared/llamacpp-build.md) per the plan: Python 3.12 venv, CUDA wheels 13.3 (nvcc `13.3.r13.3/compiler.38244171_0`), conda-forge gcc 13.4 (the default gcc 15 is rejected), cmake 4.3.4, WSL2 kernel 6.18, `CMAKE_CUDA_ARCHITECTURES='89-real;120'`, build master `4fc4ec5` (2026-07-01), and the `x86_64` cross linker's build that reaches 100% then fails the final link
