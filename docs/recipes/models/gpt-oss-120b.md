---
name: gpt-oss-120b
description: "Use when choosing gpt-oss-120b (gpt-oss, OpenAI 120B mixture-of-experts in native MXFP4) for a MoE model that fits one card, one user, multi-agent serving at 8 slots, or a 24 GB card with expert spill: llama.cpp and llama-server MXFP4 GGUF on the PRO 6000, --n-cpu-moe on the PRO 4000; vLLM MARLIN mxfp4 as a class probe."
---

# gpt-oss-120b on this rig

OpenAI's 120B-parameter mixture-of-experts model with 5.1B active parameters, shipped in native MXFP4 at about 4.25 bpw. On the PRO 6000 it decodes at 242 tok/s for one user and 387 tok/s aggregate at 8 slots through llama.cpp; on the 24 GB PRO 4000 expert spill keeps it interactive at 32.4 tok/s. Last changed: 2026-12-06.

## Pick

| Workload | Setup | Measured here | Target or bar | Section |
|---|---|---|---|---|
| Single user, 96 GB card | llama.cpp MXFP4, PRO 6000 | 242.19 tok/s bs=1 | 3x the dense 72B's 28.5 (bar 85.5); result 8.5x | [Setup 1](#setup-1---llamacpp-4fc4ec5-mxfp4-gguf-pro-6000) |
| Multi-agent, 8 slots | llama-server MXFP4, PRO 6000 | 387.12 tok/s aggregate at p8 | >= 300 tok/s | [Setup 1](#setup-1---llamacpp-4fc4ec5-mxfp4-gguf-pro-6000) |
| Single user, 24 GB card | llama.cpp `--n-cpu-moe 24`, PRO 4000 | 32.35 tok/s bs=1 | >= 10 tok/s interactive | [Setup 2](#setup-2---llamacpp-4fc4ec5-mxfp4-gguf-pro-4000-24-gb) |
| vLLM serve of the same class | vLLM 0.24.0 MARLIN mxfp4, PRO 6000 | 248.5 tok/s bs=1, 8,232.3 tok/s b64 (gpt-oss-20b) | class probe, not the 120B | [Setup 3](#setup-3---vllm-0240-marlin-mxfp4-pro-6000) |

## Model

- Checkpoints and builds - `openai/gpt-oss-120b` base model, about 63 GB, 5.1B active, native MXFP4 at about 4.25 bpw; GGUF from `ggml-org/gpt-oss-120b-GGUF`, three shards `gpt-oss-120b-mxfp4-0000{1,2,3}-of-00003.gguf`, local path `models/gguf/gpt-oss-120b/` (E24-H81 experiment)
- vLLM class probe - `openai/gpt-oss-20b`, native MXFP4, 12.82 GiB, 3.6B active (E24-H82 experiment)
- License - not recorded in the sources for this file
- Published quality - not recorded in the sources for this file
- NAS path and revision - not recorded in the sources for this file

## Setup 1 - llama.cpp 4fc4ec5, MXFP4 GGUF, PRO 6000

Status: winner for single user and for multi-agent at 8 slots

### Serve

```bash
B=vendor/llama.cpp/build/bin
# one 96 GB card, fully resident (60.6 GB): 242 tok/s bs=1, 387 aggregate p8
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $B/llama-server \
  -m gpt-oss-120b-mxfp4-00001-of-00003.gguf -ngl 99 -fa on --parallel 8 --ctx-size 16384
```

The command is the r6 server incantation verbatim. The 242.19 tok/s single-stream number was measured with `llama-bench` tg128 at `-fa 1 -ngl 99`; the source records the flags, not a full command line.

### Measured

| Date | Measure | Result | Source |
|---|---|---|---|
| 2026-07 | Resident memory, bs=1 arm | 60,648 MiB of 97,887 | E24-H81 |
| 2026-07 | tg128 bs=1 | 242.19 tok/s, stddev 1.9 | E24-H81 |
| 2026-07 | pp512 | 6,766 tok/s | E24-H81 |
| 2026-07 | llama-server p8, q8_0 KV, ctx 16384 | 387.12 tok/s aggregate, per-stream median 63.3, p50 latency 2.62 s, 61,070 MiB | E24-H81 |

- The dense 72B Q4_K_M baseline is 28.5 tok/s bs=1 and 56 tok/s p8 aggregate (E22-H73); 242.19 is 8.50x the single-stream baseline, above the registered 3x bar (85.5 tok/s)
- Active-param context, measured on the Qwen3-30B-A3B sibling - decode bills only active experts: 4.6x (4.60x in the ledger) a dense 32B at matched file bytes (283 vs 61.5 tok/s) with a ~2.15x routed-expert scatter tax, and batching transfers unchanged (MoE b128/b1 52.7x, E24-H80 and E24-H84)
- The SOTA doc carries the cross-model rule: [quantized-inference-sota.md](../../quantized-inference-sota.md)

### Traps

- GPU enumeration - llama.cpp lists CUDA devices fastest-first, not PCI order; always pin with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<nvidia-smi index>`

## Setup 2 - llama.cpp 4fc4ec5, MXFP4 GGUF, PRO 4000 (24 GB)

Status: winner for single user on the 24 GB card (expert spill); recorded for the 96 GB card

### Serve

```bash
B=vendor/llama.cpp/build/bin
# 24 GB card - spill experts to host RAM: full offload 24.3 tok/s, best 32.4 at ncmoe=24
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 $B/llama-bench \
  -m gpt-oss-120b-mxfp4-00001-of-00003.gguf -ngl 99 --n-cpu-moe 24 -fa 1 -p 512 -n 128
```

### Measured

| `--n-cpu-moe` | tg128 tok/s | pp512 tok/s | VRAM | Source |
|---:|---:|---:|---:|---|
| 36 (full offload) | 24.31 | 274.6 | 2,564 MiB | E24-H83 |
| 30 | 28.53 | 318.2 | 12,272 MiB | E24-H83 |
| 24 | 32.35 | 379.0 | 21,890 MiB | E24-H83 |
| 18 | 17.88 | 178.4 | 24,104 MiB | E24-H83 |

- Decode rises roughly linearly at about 0.67 tok/s per expert layer returned to VRAM (about 1.6 GB per layer) from full offload to ncmoe=24
- ncmoe=18 needs about 30 GB of experts resident; the card tops out at 24,466 MiB and CUDA VMM oversubscription absorbs the overflow by thrashing instead of erroring - decode falls to 0.55x the ncmoe=24 point, and the round's headline records the extreme cliff at 0.36 tok/s
- No WSL2 pinned-memory failure at any measured point

### Traps

- The spill rule - keep GPU residency at or below about 90% of VRAM; oversubscribing crosses a silent VMM-thrash cliff rather than raising an out-of-memory error

## Setup 3 - vLLM 0.24.0, MARLIN mxfp4, PRO 6000

Status: recorded - measured on the gpt-oss-20b class probe, not on the 120B; the 120B escalation was skipped

### Serve

No verbatim serve command is recorded in the evidence. The measured configuration was vLLM 0.24.0 in `~/venvs/vllm` with `VLLM_WSL2_ENABLE_PIN_MEMORY=1` and the FAQ toolchain env, serving `openai/gpt-oss-20b`; the engine log line is `INFO 07-02 21:59:58 [mxfp4.py:513] Using 'MARLIN' Mxfp4 MoE backend.` (E24-H82).

### Measured

| Measure | Result | Source |
|---|---|---|
| bs=1 decode | 248.5 tok/s | E24-H82 |
| b64 aggregate | 8,232.3 tok/s | E24-H82 |
| Engine init | 58.8 s | E24-H82 |
| Attention backend | TRITON_ATTN | E24-H82 |
| llama.cpp cross-check on the same 20b GGUF | tg128 306.8, pp512 16,311 | E24-H82 |

- The MXFP4 B200/B300 gate is torchao-local, not an sm_120 hardware wall: vLLM dispatches the checkpoint through its MARLIN W4A16 fallback, and llama.cpp carries its own MXFP4 CUDA path (E24-H82)
- r6 records the same class point as 248.5 bs=1 and 8,232 b64; this file quotes the ledger's 8,232.3 from the same run
- On sm_120 a MoE FP8 path needs `VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0`, because DeepGEMM raises "Unknown SF transformation" (r6 and E24-H84)

### Traps

- The toolchain env is required on this bare WSL host before any vLLM launch - see [toolchain-env.md](../shared/toolchain-env.md)
- The number above is a class probe; the 120B checkpoint was never served through vLLM here

## Tested, no gain

| Lever | Result | Hypothesis | Verdict |
|---|---|---|---|
| Dual-card MoE (TP-2 or EP-2) | Both configs land at about 0.5x the single 96 GB card; EP-2 is 0.961x plain TP-2; NCCL confirms host-staged transport, "P2P is disabled between connected GPUs 0 and 1" - the r7 dual-card capacity rule | E24-H85 | Refuted |

## Under test

None - every ledger hypothesis registered for this model and its class has a verdict.

## Not measured or blocked

| Setup | Reason | Hypothesis |
|---|---|---|
| vLLM serving of the 120B checkpoint itself | The about 63 GB checkpoint was not cached; the escalation from the 20b probe was skipped, and llama.cpp covers the 120B | E24-H82 |
| Dual-card MoE at 120B scale | The dual-card verdict was measured on Qwen3-30B-A3B; no 120B pair run exists in the sources | E24-H85 |

## Sources

- Snapshot old recipe r6, `tmp/workflows/recipes-per-model/before/docs-recipes/r6-moe-120b.md`
- [docs/quantized-inference-sota.md](../../quantized-inference-sota.md), Pipeline and Performance sections
- my-gpu SKILL snapshot, Recipe - MoE decoders; the skill copy is regenerated from this folder by `/export-as-skill`
- Ledger [docs/experiments/quantized-inference-experiments.md](../../experiments/quantized-inference-experiments.md) - E24-H80, E24-H81, E24-H82, E24-H83, E24-H84, E24-H85
