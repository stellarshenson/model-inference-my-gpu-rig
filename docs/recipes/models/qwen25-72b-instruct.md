---
name: qwen25-72b-instruct
description: "Use when a 72B dense model must serve one user, a small team on 8 slots, or multi-agent high concurrency on one card or two cards: Qwen2.5-72B-Instruct (Qwen2.5 72B, 73B dense) on llama.cpp Q4_K_M on the PRO 6000, vLLM FP8-dynamic, and vLLM PP-2 with an uneven layer partition over the PRO 6000 and PRO 4000."
---

# Qwen2.5-72B-Instruct on this rig

`Qwen/Qwen2.5-72B-Instruct` is a 73B-parameter dense instruction decoder that does not fit the 96 GB card in fp16. On the PRO 6000 llama.cpp Q4_K_M decodes 28.5 tok/s for one user (1.48x the fp8 checkpoint), vLLM FP8-dynamic serves 275 tok/s at batch 16 on one card, and uneven PP-2 with the PRO 4000 reaches 831.8 tok/s at batch 64. Last changed: 2026-12-06.

## Pick

| Workload | Setup | Measured here | Target or bar | Section |
|---|---|---|---|---|
| Single user | llama.cpp 4fc4ec5 Q4_K_M, PRO 6000 | 28.5 tok/s bs=1 | beat vLLM fp8's 19.2; result 1.48x | [Setup 1](#setup-1---llamacpp-4fc4ec5-gguf-q4_k_m-pro-6000) |
| Small team, 8 slots | llama-server 4fc4ec5 Q4_K_M, PRO 6000 | 56.01 tok/s aggregate, 8.78 per stream | 8.8 per stream from a 28.2 single stream | [Setup 1](#setup-1---llamacpp-4fc4ec5-gguf-q4_k_m-pro-6000) |
| Multi-agent, one card | vLLM 0.24.0 FP8-dynamic, PRO 6000 | 275 tok/s at batch 16 | interactive serving of a capacity-bound model | [Setup 2](#setup-2---vllm-0240-fp8-dynamic-pro-6000) |
| Multi-agent, two cards, batch 32+ | vLLM 0.24.0 PP-2 with `VLLM_PP_LAYER_PARTITION=64,16`, PRO 6000 and PRO 4000 | 447.9 tok/s at b32, 831.8 at b64 | beat the 275 solo record; result 3.0x | [Setup 3](#setup-3---vllm-0240-pp-2-with-an-uneven-layer-partition-pro-6000-and-pro-4000) |

## Model

- Checkpoints - `RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic`, `Qwen/Qwen2.5-72B-Instruct-GPTQ-Int8`, and GGUF `Qwen/Qwen2.5-72B-Instruct-GGUF` Q4_K_M
- Parameters and files - 72,957,861,888 parameters; GGUF Q4_K_M 44,004,474,880 B as a 12-part split (`P6-qwen72b-q4-bench.json`)
- License - not recorded in the sources for this file
- Revision, local path and NAS path - not recorded in the sources for this file
- Published quality - not recorded in the sources for this file

## Setup 1 - llama.cpp 4fc4ec5, GGUF Q4_K_M, PRO 6000

Status: winner for single user and for a small team at 8 slots

### Serve

The r5 run-side command, verbatim:

```bash
B=vendor/llama.cpp/build/bin
# single stream (7B: 213 tok/s P6; 72B: 28.5 tok/s - beats vLLM fp8's 19.2)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $B/llama-cli -m model-q4_k_m.gguf -ngl 99 -fa on
```

The small-team form is the r5 llama-server command in [qwen25-7b-instruct.md](qwen25-7b-instruct.md) Setup 2, with the same 12-part 72B GGUF.

### Measured

| Measure | Result | Source |
|---|---|---|
| llama-bench tg128, bs=1 | 28.48 tok/s | `P6-qwen72b-q4-bench.json` |
| llama-bench pp512 | 1,235.09 tok/s | `P6-qwen72b-q4-bench.json` |
| llama-server p1 per-stream | 28.16 tok/s (aggregate 25.79) | `P6-72bq4-p1-base.json` |
| llama-server p8 | 56.01 tok/s aggregate, 8.78 per stream, p50 and p95 14.1 s | `P6-72bq4-p8.json`, E22-H73 |

- Q4_K_M moves about 1.75x fewer bytes than fp8 and the real decode advantage is 1.48x: 28.5 vs vLLM FP8-dynamic's 19.2 tok/s - single-stream decode is pure weight bandwidth (SOTA Pipeline)
- p8 slots scale the single stream to 56 tok/s aggregate (8.8 per stream); the SOTA serving-layer paragraph records the same point (SOTA Performance)
- fp16 does not fit - about 145 GB against a 96 GB card; quantization is the capacity enabler, not an optimization

### Traps

- GPU enumeration - llama.cpp lists CUDA devices fastest-first, not PCI order; always pin with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<nvidia-smi index>`

## Setup 2 - vLLM 0.24.0 FP8-dynamic, PRO 6000

Status: winner for multi-agent on one card

### Serve

No complete command is recorded; the r4 bullet gives the model and the engine setting: `RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic` at `gpu_memory_utilization=0.92` (r4, E16-H48).

### Measured

| Measure | Result | Source |
|---|---|---|
| bs=1 decode | 19.2 tok/s | E16-H48 |
| Batch-16 aggregate | 275 tok/s | E16-H48 |
| VRAM at 0.92 | about 77 GB | E16-H48 |
| Load time | about 1 min from cache | E16-H48 |

- Both quantized 72B checkpoints load within the 96 GB card at `gpu_memory_utilization=0.92`; FP8-dynamic edges GPTQ-Int8 on both metrics (E16-H48)
- Against llama.cpp Q4_K_M the vLLM fp8 path is slower single-stream (19.2 vs 28.5) but is the base for the high-concurrency PP-2 arm

### Traps

- fp8 KV cache is capacity-only and checkpoint-intolerant here: `kv_cache_dtype="fp8"` buys 1.99x KV room and +1.2-3.0% throughput, but on this fp8-dynamic checkpoint every sampled output garbled (E26-H91); treat it as a context-length lever with a mandatory per-checkpoint quality check
- Export the toolchain env before any vLLM launch - [toolchain-env.md](../shared/toolchain-env.md)

## Setup 3 - vLLM 0.24.0 PP-2 with an uneven layer partition, PRO 6000 and PRO 4000

Status: winner for multi-agent at batch 32 and above (b16 and below stays single-card)

### Serve

The r7 block, verbatim:

```bash
# high-concurrency 72B: uneven pipeline parallelism (448 b32 / 832 b64 vs 275 solo)
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,0     # big card = stage 0
export VLLM_PP_LAYER_PARTITION=64,16                             # 80 layers split by VRAM ratio
export NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0              # WSL2 dual-card NCCL
# + r0 env; then: LLM(model=..., pipeline_parallel_size=2, gpu_memory_utilization=0.92)
```

### Measured

| Batch | Aggregate tok/s | Vs the 275 solo record | Source |
|---:|---:|---|---|
| b1 | 15.0 | - | E23-H78 |
| b16 | 227.9 | slower than solo | E23-H78 |
| b32 | 447.9 | 1.63x | E23-H78 |
| b64 | 831.8 | 3.0x | E23-H78 |

- vLLM placed 64 layers (about 66 GB) on the PRO 6000 rank 0 and 16 layers (about 19 GB) on the PRO 4000 rank 1 at `gpu_memory_utilization=0.92`; engine init 144.6 s (E23-H78)
- The pre-registered same-batch comparison is decisive: PP-2 at b16 is 227.9, below the 275 solo record, so the win is purely KV headroom at higher sustainable concurrency, from b32 up (E23-H78)
- bs=1 is 15.0 tok/s, at the low edge of the predicted 15-19 band - the pipeline bubble costs a little (E23-H78)
- The PRO 4000 stage fits only because 16 of the 80 fp8 layers move there; the pair shares no GPU P2P, so only per-token activations cross the host-staged link (E23-H74, E23-H78)
- Replication - two independent servers, one per card, plus client-side routing, is the only near-lossless two-card speed mode at 0.98x the matched sum (E23-H76)

### Traps

- Deploy PP-2 only for b32-and-above serving; b16 and below stays single-card, where it is faster
- Dual-card vLLM on WSL2 needs `NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0` and `/dev/shm` of at least 4 GiB, on top of the pin-memory flag

## Setup 4 - vLLM 0.24.0 GPTQ-Int8, PRO 6000

Status: recorded - second to FP8-dynamic on both metrics

### Serve

No complete command is recorded; the r4 bullet and E16-H48 record the checkpoint `Qwen/Qwen2.5-72B-Instruct-GPTQ-Int8` at `gpu_memory_utilization=0.92`.

### Measured

| Measure | Result | Source |
|---|---|---|
| bs=1 decode | 17.9 tok/s | E16-H48 |
| Batch-16 aggregate | 255 tok/s | E16-H48 |
| VRAM at 0.92 | about 77 GB | E16-H48 |

### Traps

- None beyond the engine setup; the checkpoint is a capacity path, not a speed path

## Tested, no gain

| Lever | Result | Hypothesis | Verdict |
|---|---|---|---|
| Speculation on a slow 72B target with the 0.5B draft | 27.7 vs 28.2 tok/s per stream = 0.98x; acceptance, not draft:target speed ratio, binds | E22-H73 | Refuted |
| fp8 KV cache as a throughput lever | 1.99x KV room for +1.2-3.0% throughput, but every sampled output garbled on this checkpoint | E26-H91 | Refuted |
| TP-2 speed across the pair | TP-2 0.5-0.6x the solo card; EP-2 0.96x plain TP-2 (0.961x in the E24 result, measured on Qwen3-30B-A3B); no P2P under WSL2 | E23-H74, E23-H75, E24-H85 | Refuted |

## Under test

None - every ledger hypothesis registered for this model has a verdict.

## Not measured or blocked

| Setup | Reason | Hypothesis |
|---|---|---|
| fp16 | about 145 GB, does not fit the 96 GB card | none |
| PP-2 for models other than the FP8-dynamic 72B | not measured; the partition is sized to this checkpoint's 80 layers | none |

## Sources

- Snapshot old recipes r4 (vLLM quant ladder, 72B part), r5 (llama.cpp, 72B part), r7 (dual-card capacity, uneven PP-2 part) under `tmp/workflows/recipes-per-model/before/docs-recipes/`
- [docs/quantized-inference-sota.md](../../quantized-inference-sota.md), Pipeline, Performance, Setup
- my-gpu SKILL snapshot, Recipe - language models (decoders) and Recipe - beyond one card
- `reports/results/qvllm/P6-qwen72b-fp8.json`, `P6-qwen72b-gptq8.json`; `reports/results/llamacpp/P6-qwen72b-q4-bench.json`; `reports/results/llamaserver/P6-72bq4-p1-base.json`, `P6-72bq4-p8.json`
- Ledger [docs/experiments/quantized-inference-experiments.md](../../experiments/quantized-inference-experiments.md) - E16-H48, E22-H73, E23-H74, E23-H75, E23-H76, E23-H78, E24-H85, E26-H91
