---
name: qwen3-30b-a3b
description: "Use when a small mixture-of-experts model must serve one user fast or multi-agent high concurrency: Qwen3-30B-A3B (Qwen3 30B-A3B, MoE with 3.3B active parameters) on llama.cpp Q4_K_M on the PRO 6000 for one user and vLLM FP8 at batch 128 for many users."
---

# Qwen3-30B-A3B on this rig

`Qwen/Qwen3-30B-A3B` is a 30.5B-parameter mixture of experts with 128 experts, 8 active and about 3.3B active parameters. On the PRO 6000 llama.cpp Q4_K_M decodes 282.98 tok/s for one user (4.60x a dense 32B at matched file bytes), vLLM FP8 scales to 9,433 tok/s aggregate at batch 128, and two-card TP-2 or EP-2 lands at about half the single card. Last changed: 2026-12-06.

## Pick

| Workload | Setup | Measured here | Target or bar | Section |
|---|---|---|---|---|
| Single user | llama.cpp 4fc4ec5 Q4_K_M, PRO 6000 | 282.98 tok/s tg128 | >= 280 tok/s and >= 5x a dense 32B; ratio 4.60x fails the second leg | [Setup 1](#setup-1---llamacpp-4fc4ec5-gguf-q4_k_m-pro-6000) |
| Multi-agent, high concurrency | vLLM 0.24.0 FP8, PRO 6000 | 9,433 tok/s at batch 128 | dense-at-matched-active scaling; result 52.68x vs 51.94x | [Setup 2](#setup-2---vllm-0240-fp8-pro-6000) |

## Model

- Checkpoints - `Qwen/Qwen3-30B-A3B-FP8`, about 31 GB pre-quantized; GGUF `unsloth/Qwen3-30B-A3B-GGUF`, file `Qwen3-30B-A3B-Q4_K_M.gguf`, about 18.6 GB (18.55 GB on disk in the E24-H80 comparison); the dense control is `bartowski/Qwen2.5-32B-Instruct-GGUF` Q4_K_M at 19.85 GB
- Architecture - 128 experts, 8 active, about 3.3B active of 30.5B total
- License - Apache-2.0 for the base model, GGUF requantized by unsloth (E24-H80 ledger)
- Revision, local path and NAS path - not recorded in the sources for this file
- Published quality - not recorded in the sources for this file

## Setup 1 - llama.cpp 4fc4ec5, GGUF Q4_K_M, PRO 6000

Status: winner for single user

### Serve

No verbatim command is recorded; the measured configuration is `llama-bench` tg128/pp512, bs=1, `-fa 1 -ngl 99`, 5 repetitions, on the PRO 6000 (E24-H80). The GGUF loads at `models/gguf/qwen3-30b-a3b/`.

### Measured

| Measure | Qwen3-30B-A3B Q4_K_M | Dense Qwen2.5-32B Q4_K_M | Source |
|---|---:|---:|---|
| tg128 bs=1 | 282.98 tok/s (first rep a cold-cache outlier at 240.8; warm-4 mean 293.6) | 61.50 tok/s, stddev 0.22 | E24-H80 |
| pp512 | 8,320 tok/s | 2,681 tok/s | E24-H80 |
| File size on disk | 18.55 GB | 19.85 GB | E24-H80 |

- At near-identical file size the two models decode 4.60x apart (4.77x warm), so decode bills only active experts and the bytes-moved law extends from quant level to MoE architecture (E24-H80)
- The dense control implies 1.22 TB/s effective bandwidth; the A3B moves about 4.31 GB per token effective against the about 2.0 GB naive active-param ideal - a 2.15x routed-expert scatter tax (E24-H80)
- Bars: active-param speed at 282.98 clears the 280 tok/s leg, the 5x separation leg fails at 4.60x, and the 213 tok/s kill does not trigger; the verdict is Partial (E24-H80)
- The SOTA active-param law records the same separation: 4.60x a dense 32B at matched file bytes, with the batching-first law transferring unchanged (MoE b128/b1 52.7x, E24-H80, E24-H84)

### Traps

- The 4.6x advantage is not the naive 4x-plus-active-param ideal - routed-expert scatter costs about 2.15x, so size expectations from active parameters alone will overshoot
- GPU enumeration - llama.cpp lists CUDA devices fastest-first, not PCI order; pin with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<nvidia-smi index>`

## Setup 2 - vLLM 0.24.0 FP8, PRO 6000

Status: winner for multi-agent (batching transfers to MoE without qualification)

### Serve

No verbatim command is recorded; the measured configuration is vLLM 0.24.0 offline throughput, 512-token input / 128-token output, greedy, one engine start per model, `gpu_memory_utilization=0.85` (E24-H84). The sm_120 MoE FP8 path requires `VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0`.

### Measured

| Batch | Qwen3-30B-A3B FP8 tok/s | Dense Qwen3-4B fp8 tok/s | Source |
|---:|---:|---:|---|
| 1 | 179.1 | 210.7 | E24-H84 |
| 8 | 1,280 | 1,628 | E24-H84 |
| 32 | 3,665 | 5,297 | E24-H84 |
| 64 | 6,232 | 8,300 | E24-H84 |
| 128 | 9,433 | 10,944 | E24-H84 |

- MoE b128/b1 is 52.68x against the dense control's 51.94x; the MoE/dense ratio is 1.014, so expert de-amortization is negligible and the curve keeps climbing steeply through b32 (E24-H84)
- The dense control clears its 22x saturation floor at 51.9x, overshooting even the 30-42x sanity gate - dense Qwen3-4B fp8 is still strongly scaling at b128 (E24-H84)
- The measurement reproduces a same-day prior run within noise (dense 51.0x → 51.9x, MoE 52.8x → 52.7x), E24-H84
- DeepGEMM raises "Unknown SF transformation" on sm_120, so the MoE runs on the Triton/CUTLASS FP8 fallback under the two environment variables (E24-H84)

### Traps

- The two DeepGEMM environment variables are required; without them the FP8 MoE path fails at startup (E24-H84, r6)
- The 512/128 short-window shape is prefill-heavy, which limits the decode-phase expert-read pressure a MoE batching test would want (E24-H84 caveat)

## Setup 3 - vLLM 0.24.0 TP-2 and EP-2, PRO 6000 and PRO 4000

Status: recorded - not recommended (both two-card splits land at about half the single 96 GB card)

### Serve

No verbatim command is recorded; the measured configuration is vLLM 0.24.0 with `VLLM_WSL2_ENABLE_PIN_MEMORY=1 NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0`, `/dev/shm` remounted to 4G, `gpu_memory_utilization` about 0.85, arms plain TP=2 and TP=2 with `--enable-expert-parallel`, control single-GPU PRO 6000 (E24-H85).

### Measured

| Arm | Batch-64 aggregate | Vs the single card |
|---|---:|---|
| Single PRO 6000 control | 6,403.3 tok/s (b1 179.1) | 1.000x |
| TP-2 | 3,302.4 tok/s | 0.516x |
| TP-2 + expert parallel | 3,174.1 tok/s | 0.496x |

- EP/TP is 0.961x at b64 (0.979x at b1); the kill line EP `<= 1.0x` TP fired (E24-H85)
- NCCL confirms host-staged transport: "P2P is disabled between connected GPUs 0 and 1", channels via SHM; under SHM staging EP's smaller all-to-all payload drowns in the same PCIe-through-host tax, and both runs are paced by the slower 24 GB card (E24-H85)
- A first bare-env launch died in FlashInfer JIT with no nvcc; the registered run exports the full toolchain recipe - see [toolchain-env.md](../shared/toolchain-env.md) (E24-H85)

### Traps

- Never split this MoE across the pair for speed; only capacity pooling patterns survive the no-P2P wall on this host (E24-H85, [quantized-inference-sota.md](../../quantized-inference-sota.md))

## Tested, no gain

| Lever | Result | Hypothesis | Verdict |
|---|---|---|---|
| Expert de-amortization under batching | MoE b128/b1 52.68x vs dense 51.94x, ratio 1.014, no flattening by b32 | E24-H84 | Refuted |
| Expert-parallel across two cards | EP/TP 0.961x at b64; both splits about 0.5x the single card | E24-H85 | Refuted |

## Under test

None - every ledger hypothesis registered for this model has a verdict.

## Not measured or blocked

| Setup | Reason | Hypothesis |
|---|---|---|
| llama-server slots for this model | not run; the single-stream and vLLM paths are measured, the serving-slot path is not | none |
| Long-window decode benchmark | the registered batching run is 512-in / 128-out, prefill-heavy; decode-heavy shapes are unmeasured | E24-H84 |

## Sources

- Snapshot old recipe r6, the Qwen3-30B-A3B comparison
- [docs/quantized-inference-sota.md](../../quantized-inference-sota.md), Performance - the active-param law and the batching-first law; Setup - Models
- my-gpu SKILL snapshot, Recipe - MoE decoders
- Ledger [docs/experiments/quantized-inference-experiments.md](../../experiments/quantized-inference-experiments.md) - E24-H80, E24-H84, E24-H85
