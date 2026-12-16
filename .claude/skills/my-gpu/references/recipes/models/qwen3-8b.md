---
name: qwen3-8b
description: "Use when an 8B dense model must serve multi-agent high concurrency or one user, or one user with a trained EAGLE-3 speculator head on prose: Qwen3-8B (Qwen3 8B) on vLLM NVFP4 on the PRO 6000, and vLLM bf16 with the EAGLE-3 draft head."
---

# Qwen3-8B on this rig

`Qwen/Qwen3-8B` is an 8B-parameter dense decoder with a published NVFP4 checkpoint and a published EAGLE-3 draft head. On the PRO 6000 vLLM NVFP4 reaches 12,528 tok/s aggregate at batch 128 (the study's best serving number) and 183.3 tok/s single-stream, while the EAGLE-3 head lifts bf16 single-stream decode 2.11x to 184.0 tok/s mean. Last changed: 2026-12-06.

## Pick

| Workload | Setup | Measured here | Target or bar | Section |
|---|---|---|---|---|
| Single user, no speculator | vLLM 0.24.0 NVFP4, PRO 6000 | 183.3 tok/s bs=1 | at least int4-marlin parity; result parity | [Setup 1](#setup-1---vllm-0240-nvfp4-pro-6000) |
| Single user, trained head | vLLM 0.24.0 bf16 + EAGLE-3 k=6, PRO 6000 | 184.0 tok/s mean (196.5 median) | 1.6-2.2x the no-spec baseline; result 2.11x | [Setup 2](#setup-2---vllm-0240-bf16-with-the-eagle-3-head-pro-6000) |
| Multi-agent, high concurrency | vLLM 0.24.0 NVFP4, PRO 6000 | 12,528 tok/s at batch 128 | 1.34x GPTQ-int4; result 12,528 vs 9,355 | [Setup 1](#setup-1---vllm-0240-nvfp4-pro-6000) |

## Model

- Checkpoints - `Qwen/Qwen3-8B` (bf16), an NVFP4 checkpoint recorded as `Qwen/Qwen3-8B-NVFP4` in r4 and measured as `RedHatAI/Qwen3-8B-NVFP4` in `reports/results/qvllm/P6-qwen3-8b-nvfp4.json`, and the EAGLE-3 head `RedHatAI/Qwen3-8B-speculator.eagle3`
- Revision, local path and NAS path - not recorded in the sources for this file
- License - not recorded in the sources for this file
- Published quality - not recorded in the sources for this file

## Setup 1 - vLLM 0.24.0 NVFP4, PRO 6000

Status: winner for multi-agent, and for single user without a speculator

### Serve

The r4 ladder line, verbatim:

```python
from vllm import LLM
llm = LLM(model="Qwen/Qwen3-8B-NVFP4", ...)                      # 1. NVFP4 checkpoint: 12,528 tok/s b128
```

Set `VLLM_WSL2_ENABLE_PIN_MEMORY=1` before the launch, or the NVFP4 path fails with "UVA is not available" (E19-H59).

### Measured

| Measure | Result | Source |
|---|---|---|
| Batch-128 aggregate | 12,528 tok/s | E19-H60, `P6-qwen3-8b-nvfp4.json` |
| bs=1 decode | 183.3 tok/s | E19-H60, `P6-qwen3-8b-nvfp4.json` |
| Engine init | 248.4 s | `P6-qwen3-8b-nvfp4.json` |
| Against GPTQ-int4 Qwen2.5-7B at batch 128 | 12,528 vs 9,355 = 1.34x on a 14% bigger model | E19-H60 |

- NVFP4 is the study's best serving throughput: W4A4 quantizes activations too, so batched and prefill compute halves against Marlin's W4A16 (E19-H60)
- At bs=1 it is per-parameter parity with GPTQ-int4 (183 vs 224 tok/s, 183 x 8.2/7.6 is about 197) - bandwidth, not compute, rules there (E19-H60)
- The checkpoint auto-detects as compressed-tensors and serves on the PRO 6000; the wheel ships SM120 CUTLASS FP4 kernels, `cutlass_scaled_mm_supports_fp4(120)=True` (E19-H59)

### Traps

- On WSL2 the NVFP4 path allocates UVA buffers; `VLLM_WSL2_ENABLE_PIN_MEMORY=1` is required (E19-H59)
- Export the toolchain env before any vLLM launch - [toolchain-env.md](../shared/toolchain-env.md)

## Setup 2 - vLLM 0.24.0 bf16 with the EAGLE-3 head, PRO 6000

Status: winner for single user with the published head (2.11x on prose at bs=1)

### Serve

The r8 EAGLE-3 block, verbatim:

```python
# (a) trained head - vLLM EAGLE-3: 2.11x on prose bs=1 (Qwen3-8B, acceptance length 2.64)
llm = LLM(model="Qwen/Qwen3-8B", dtype="bfloat16",
          speculative_config={"method": "eagle3",
                              "model": "RedHatAI/Qwen3-8B-speculator.eagle3",
                              "num_speculative_tokens": 6})       # k=6 was the optimum (k=4/6/8 swept)
```

### Measured

| k | Mean tok/s | Median tok/s | Vs no-spec | Mean accepted length | Source |
|---:|---:|---:|---|---|---|
| no spec | 87.1 | - | 1.00x | - | E25-H86 |
| 4 | 174.7 | - | 2.00x | 2.50 | E25-H86 |
| 6 | 184.0 | 196.5 | 2.11x | 2.64 | E25-H86 |
| 8 | 172.9 | - | 1.98x | 2.71 | E25-H86 |

- The in-run no-spec bf16 baseline is 87.1 mean tok/s; bf16 Qwen3-8B is weight-bandwidth-bound, far below the 183.3 NVFP4 anchor (E25-H86)
- Accepted length is the mechanism check: `>= 2.5` separates a trained head from the off-the-shelf band, and k=6 clears it at 2.64 (E25-H86)
- Per-position acceptance decays steeply at k=6: 282/172/95/66/53/40 acceptances by draft position over 391 drafts, which is why k=6 beats k=8 (E25-H86)
- k=8 keeps the highest acceptance length (2.71) but aggregate falls to 159.6 tok/s as rejected drafts burn verify work (E25-H86)
- Per-prompt spread is wide: 119-258 tok/s at k=6, so acceptance is content-dependent even within one essay corpus (E25-H86)
- This is the first speculation win of the campaign; the blanket "speculation always loses" rule is overturned for trained heads at bs=1, scoped to a trained EAGLE-3 head on its exact target (E25-H86)

### Traps

- Generic off-the-shelf drafts stay closed on prose: the best stacked generic configuration is 0.61x no-spec (E29-H105)
- The head must be published per target; without one, train a head or fall back to no-spec (r8)

## Setup 3 - SGLang 0.5.14 NVFP4, PRO 6000

Status: recorded - not recommended (0.70x vLLM at bs=1, and the most fragile dependency web of the study)

### Serve

No verbatim command is recorded; the measured configuration is SGLang 0.5.14 serving the NVFP4 checkpoint over HTTP on the PRO 6000 (E18-H57, `reports/results/qvllm/P6-sglang-qwen3-8b-nvfp4.json`).

### Measured

| Measure | Result | Source |
|---|---|---|
| bs=1 | 128.84 tok/s | `P6-sglang-qwen3-8b-nvfp4.json` |
| c64 aggregate | 1,031.49 tok/s | `P6-sglang-qwen3-8b-nvfp4.json` |

- SGLang serves NVFP4 on sm_120 but at 0.70x vLLM's bs=1 in the default config (SOTA FAQ, E18-H57)

### Traps

- vLLM remains the serving default on this class of machine by elimination as much as by merit: TensorRT-LLM deadlocks in `MPI_Init` under Docker/WSL2, and MLC-LLM's wheel chain is broken out of the box (SOTA FAQ)

## Tested, no gain

None - no lever for this model was refuted or killed; the SGLang alternative is recorded above as an engine with a lower measured number.

## Under test

None - every ledger hypothesis registered for this model has a verdict.

## Not measured or blocked

| Setup | Reason | Hypothesis |
|---|---|---|
| EAGLE-3 on top of the NVFP4 checkpoint | the head was measured on bf16 only; no NVFP4-plus-head run exists in the sources | E25-H86 |

## Sources

- Snapshot old recipes r4 (NVFP4 part) and r8 (EAGLE-3 part) under `tmp/workflows/recipes-per-model/before/docs-recipes/`
- [docs/quantized-inference-sota.md](../../quantized-inference-sota.md), Pipeline, Performance
- my-gpu SKILL snapshot, Recipe - language models (decoders)
- `reports/results/qvllm/P6-qwen3-8b-nvfp4.json`, `P6-sglang-qwen3-8b-nvfp4.json`
- Ledger [docs/experiments/quantized-inference-experiments.md](../../experiments/quantized-inference-experiments.md) - E18-H57, E19-H59, E19-H60, E25-H86
