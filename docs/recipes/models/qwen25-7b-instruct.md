---
name: qwen25-7b-instruct
description: "Use when a small dense 7B model must serve one user, multi-agent high concurrency, a small-team endpoint on 8 to 32 slots, or verbatim-copy output with a draft model: Qwen2.5-7B-Instruct (Qwen2.5 7B) on vLLM GPTQ-Int4 on the PRO 6000, llama-server slots, and the llama.cpp Q4_K_M target with the 0.5B Q8_0 draft."
---

# Qwen2.5-7B-Instruct on this rig

`Qwen/Qwen2.5-7B-Instruct` is a 7.6B-parameter dense instruction decoder. On the PRO 6000 vLLM GPTQ-Int4 decodes 224.36 tok/s for one user and 9,355.40 tok/s aggregate at batch 128, llama.cpp Q4_K_M matches single-stream at 212.85 tok/s and reaches 3,316.53 tok/s aggregate at B32, and the 0.5B draft makes verbatim-copy speculation pay 1.72x. Last changed: 2026-12-06.

## Pick

| Workload | Setup | Measured here | Target or bar | Section |
|---|---|---|---|---|
| Single user | vLLM 0.24.0 GPTQ-Int4, PRO 6000 | 224.36 tok/s bs=1 | llama.cpp Q4_K_M 212.85 within 5% | [Setup 3](#setup-3---vllm-0240-gptq-int4-pro-6000-and-pro-4000) |
| Multi-agent, high concurrency | vLLM 0.24.0 GPTQ-Int4, PRO 6000 | 9,355.40 tok/s at batch 128 | beat llama-server's 1,140.15 at p32; result about 8x | [Setup 3](#setup-3---vllm-0240-gptq-int4-pro-6000-and-pro-4000) |
| Small-team endpoint, 8-32 slots | llama-server 4fc4ec5, PRO 6000 | 1,140.15 tok/s aggregate at p32; 831.54 at p16 | 70-78% of engine throughput on a total-token basis | [Setup 2](#setup-2---llama-server-4fc4ec5-slots-and-q8_0-kv-pro-6000-and-pro-4000) |
| Verbatim-copy output | llama.cpp Q4_K_M target with the 0.5B Q8_0 draft, draft on the PRO 4000 | 393.5 tok/s per stream = 1.723x no-spec | only where output copies long spans | [Setup 4](#setup-4---llamacpp-q4_k_m-target-with-the-05b-draft-pro-6000-and-pro-4000) |

## Model

- Checkpoints - `Qwen/Qwen2.5-7B-Instruct` (bf16), `Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4`, GGUF `Qwen/Qwen2.5-7B-Instruct-GGUF` in Q4_K_M, Q8_0 and F16, and an EXL3 4.0bpw build
- Parameters and files - 7,615,616,512 parameters; q4_k_m 4,683,073,632 B as a 2-part split (3,993,201,344 + 689,872,288), q8_0 8,092,571,648 B as 3 parts, fp16 15,231,899,648 B as 4 parts (E12-H34 experiment)
- License - Apache-2.0 for the official Qwen-team quantizations (E12 ledger)
- Revision, local path and NAS path - not recorded in the sources for this file
- Published quality - not recorded in the sources for this file

## Setup 1 - llama.cpp 4fc4ec5, GGUF quants, PRO 6000 and PRO 4000

Status: winner for single user without an engine (212.85 tok/s, instant start, tiny footprint); tied with vLLM within 5%

### Serve

The r5 run-side command, verbatim:

```bash
B=vendor/llama.cpp/build/bin
# single stream (7B: 213 tok/s P6; 72B: 28.5 tok/s - beats vLLM fp8's 19.2)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $B/llama-cli -m model-q4_k_m.gguf -ngl 99 -fa on
```

### Measured

tg128 decode / pp512 prefill, tokens/s, build 4fc4ec5 (E12-H34):

| Quant | PRO 6000 tg128 | PRO 6000 pp512 | PRO 4000 tg128 | PRO 4000 pp512 |
|---|---:|---:|---:|---:|
| Q4_K_M | 212.85 | 11,923.96 | 110.12 | 5,154.70 |
| Q8_0 | 163.82 | 12,769.38 | 73.36 | 5,489.06 |
| F16 | 93.63 | 11,170.82 | 40.97 | 5,032.59 |

- Q4_K_M is 2.27x F16 on the PRO 6000 at bs=1; smaller weights win because single-stream decode is pure weight bandwidth (E12-H34)
- RTX 5000 Ada, contended - Q4_K_M 38.88 tok/s, Q8_0 23.73 tok/s; pp512 Q4_K_M 3,501.02, Q8_0 3,506.56 (lower bounds, a foreign workload shared the card)
- Batched, `llama-batched-bench` on the PRO 6000, pp512 / tg128, Q4_K_M aggregate: B1 223.73 → B2 391.19 → B4 554.59 → B8 626.53 → B16 2,075.42 → B32 3,316.53 tok/s, 14.8x from B1 to B32 (E12-H36)
- Q8_0 reaches 2,923.10 tok/s at B32; F16 reaches 1,191.52 at B16; scaling is stepped, with a kernel regime switch at B16 that triples throughput (E12-H36)
- Q4_K_M has a local dip at exactly B8 (626.53 vs Q8_0's 790.37); serving about 8 streams, use Q8_0 or size slots to 16 (r5, E12-H36)
- r9 records the same batched sweep rounded: 224 tok/s at B1 → 555 at B4 → 2,075 at B16 → 3,317 at B32 (14.8x), with the Q4 dip at exactly B8 at 627 against Q8_0's 790

### Traps

- GPU enumeration - llama.cpp lists CUDA devices fastest-first, not PCI order; always pin with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<nvidia-smi index>`
- The Q4 batch dip at B8 - either use Q8_0 there or size slots to 16

## Setup 2 - llama-server 4fc4ec5, slots and q8_0 KV, PRO 6000 and PRO 4000

Status: winner for small-team endpoint (8-32 slots); 70-78% of engine aggregate, instant start and a tiny footprint

### Serve

The r5 small-team command, verbatim:

```bash
# small-team endpoint: slots + quantized KV (70-78% of engine throughput)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $B/llama-server -m model-q4_k_m.gguf \
  -ngl 99 -fa on --parallel 16 --ctx-size 32768 \
  --cache-type-k q8_0 --cache-type-v q8_0 --host 0.0.0.0 --port 8080
```

The build needs `GGML_CUDA_FA_ALL_QUANTS=ON` for the q8_0 KV cache; see [llamacpp-build.md](../shared/llamacpp-build.md).

The r9 batched-verification block, verbatim (4 concurrent OpenAI-style chat requests served correctly, health endpoint ok):

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $B/llama-server \
  -m model.gguf -ngl 99 -fa 1 \
  --parallel 8 --ctx-size 32768 \
  --host 0.0.0.0 --port 8080
```

### Measured

PRO 6000, Q4_K_M, gen-only aggregate and per-stream median, from `reports/results/llamaserver/`:

| Slots | KV | Aggregate tok/s | Per stream tok/s | p50 / p95 latency | Hypothesis |
|---:|---|---:|---:|---|---|
| p1 | f16 | 193.36 | 213.25 | 0.65 / 0.68 s | E17-H49 |
| p8 | f16 | 495.80 | 69.88 | 2.01 / 2.23 s | E17-H50 |
| p16 | f16 | 831.54 | 59.43 | 2.74 / 3.16 s | E17-H50 |
| p32 | f16 | 1,140.15 | 41.29 | 3.55 / 4.02 s | E17-H50 |
| p16 | q8_0 | 780.38 | 59.11 | 2.94 / 3.29 s | E17-H51 |
| p32 | q8_0 | 1,099.44 | 40.14 | 3.67 / 4.48 s | E17-H51 |

- Slot scaling is monotone p8 496 → p16 831 → p32 1,140 gen tok/s; per-stream degrades 70 → 59 → 41, p95 latency 2.2 → 3.2 → 4.0 s (E17-H50)
- q8_0 KV halves KV bytes for 4-6% throughput: p16 -6.2% (780 vs 831), p32 -3.6% (1,099 vs 1,140) (E17-H51)
- On the 24 GB PRO 4000, p16 with q8_0 KV serves 504.99 tok/s aggregate (505 in r5) at 37.42 per stream (SOTA Pipeline, `P4-7bq4-p16-kvq8.json`)
- On a total-token basis llama-server delivers 70-78% of the raw engine aggregate: p16 4,158 tok/s = 70.4% of B16's 5,909, p32 5,701 = 77.5% of B32's 7,356; the gen-only division (831 / 1,140) reads 35-40% because client wall time includes prefilling 512-token prompts (E17-H49)
- `--ctx-size` divides across slots; continuous batching is on by default in current builds (r5, r9)

### Traps

- Report serving throughput on a total-token basis, or it reads about 2x worse than it is (E17-H49)
- 24 GB card - 16 users at reading speed is the practical ceiling; larger slot counts need the bigger card (r5, SOTA)

## Setup 3 - vLLM 0.24.0 GPTQ-int4, PRO 6000 and PRO 4000

Status: winner for single user and for multi-agent high concurrency

### Serve

No verbatim command is recorded; the measured configuration is vLLM 0.24.0 serving `Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4` through the Marlin kernel family (E13-H39, E17-H53, `reports/results/qvllm/P6-qwen7b-gptq.json`). The r4 ladder line is `llm = LLM(model="Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4", ...)`, with the harness arguments elided in the source.

### Measured

| Measure | PRO 6000 | PRO 4000 | Source |
|---|---:|---:|---|
| bs=1 decode | 224.36 tok/s | 115.74 tok/s | E17-H53, E13-H39 |
| Batched aggregate | 9,355.40 tok/s at batch 128 | 2,786.16 tok/s at batch 32 | E17-H53, E13-H39 |
| Engine init | 49.4 s | 36.9 s | `P6-qwen7b-gptq.json`, `P4-qwen7b-gptq.json` |

- GPTQ-int4 is 2.8x bf16 at 7B on bs=1 latency (r4, E13-H39)
- Against llama.cpp Q4_K_M, vLLM is 224.4 vs 213-226 tok/s on the PRO 6000, inside 5% - bs=1 decode is bandwidth-bound and stack-agnostic (E21-H66)
- Against llama-server's best slots config (p32, 1,140 gen tok/s), vLLM's 9,355 at batch 128 is roughly an 8x gap at scale; continuous batching plus PagedAttention is the throughput machine (E17-H53)
- Keep vLLM prefix caching on: 4.26x wall-clock and 12.5x lower TTFT at hit-fraction 0.925 on a shared-system-prompt workload (r4, E26-H92); the cross-model rule lives in [quantized-inference-sota.md](../../quantized-inference-sota.md)
- llama-server's compensations are near-instant model load against vLLM's 49 s engine init, GGUF-only weights and a trivially small footprint (E17-H53)

### Traps

- On a bare WSL host, export the toolchain env before any vLLM launch - [toolchain-env.md](../shared/toolchain-env.md)
- The 2.8x int4 win lives in the serving engine, not in torch; a correct hand-built Marlin still loses outside an engine (E28-H101, SOTA Conclusions)

## Setup 4 - llama.cpp Q4_K_M target with the 0.5B draft, PRO 6000 and PRO 4000

Status: winner for verbatim-copy output (the only speculation configuration that pays on this target)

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
| Verbatim-copy, n-max 16 | 353.1 tok/s = 1.546x, acceptance 0.969 | E29-H105 |
| Verbatim-copy, p8 co-resident | 598.9 tok/s aggregate = 1.213x the 493.7 baseline (1.21x in r8) | E29-H105, r8 |
| Copy-mix median | 0.977x (verbatim 1.55x, JSON-entity 0.98x, summarize-cite 0.37x) | E29-H105 |
| Prose, best stacked p1 | 0.613x no-spec (0.61x in r8) | E29-H105 |
| Prose, p8 | 0.473x | E29-H105 |

- The copy-work settings invert the prose lore: loose gate `p-min 0` plus long drafts `n-max 32` win because acceptance 0.94-0.97 amortizes the draft forward; greedy sampling on both sides always helps (r8)
- The win exists only where output copies long verbatim spans - quote extraction, echo/reformat; prose is a loss (r8, E29-H105)
- The law behind the two paying cases lives in [speculative-decoding.md](../shared/speculative-decoding.md)

### Traps

- Never combine a standalone draft with batch serving on one GPU - the draft occupies the compute continuous batching needs; p8 with the gated draft is 0.24x the p8 baseline (E22-H71)
- The vLLM draft-model cross-arm is unavailable on this pair: vLLM 0.24's vocabulary guard rejects the GPTQ-Int4 target with a padded `lm_head` of 152064 against the draft's 151936, with no bypass flag (E29-H105)

## Setup 5 - vLLM 0.24.0 fp8, PRO 4000

Status: recorded

### Serve

No verbatim command is recorded; the measured configuration is vLLM 0.24.0 with `quantization="fp8"` on the PRO 4000 (E13-H38, `reports/results/qvllm/P4-qwen7b-fp8.json`).

### Measured

| Measure | Result | Source |
|---|---|---|
| bs=1 decode | 71.93 tok/s | E13-H38 |
| Batched aggregate | 2,109.31 tok/s | E13-H38 |
| Engine init | 27.8 s | `P4-qwen7b-fp8.json` |

### Traps

- On-the-fly fp8 needs no checkpoint; it is the batched-throughput option when no int4 checkpoint exists (r4, E13-H38)
- r4 records fp8 at +71-81% over bf16 batched on the quant ladder; the 0.5B measurement here is +71% at batch 64

## Setup 6 - vLLM 0.24.0 bf16, PRO 4000

Status: recorded - the bf16 reference

### Serve

No verbatim command is recorded; the measured configuration is vLLM 0.24.0 bf16 on the PRO 4000 (E13, `reports/results/qvllm/P4-qwen7b-bf16.json`).

### Measured

| Measure | Result | Source |
|---|---|---|
| bs=1 decode | 41.28 tok/s | `P4-qwen7b-bf16.json` |
| Batched aggregate | 1,167.36 tok/s at batch 32 | `P4-qwen7b-bf16.json` |

### Traps

- vLLM bf16 alone is 4x the best compiled HF decode path (SOTA Conclusions)

## Setup 7 - ExLlamaV3 0.0.43 EXL3 4.0bpw, PRO 6000

Status: recorded - not recommended (63-83 tok/s including prefill, far off the vLLM and llama.cpp winners)

### Serve

No verbatim command is recorded; the measured configuration is the exllamav3 v0.0.43 wheel in a torch 2.11 venv, loading the Qwen2.5-7B EXL3 4.0bpw build on the PRO 6000 (E18-H54).

### Measured

| Measure | Result | Source |
|---|---|---|
| Decode including prefill | about 63-83 tok/s | E18-H54 |
| Kernels | sm_120-native (`CC_BLACKWELL` device class, 12.0 SASS) | E18-H54 |

### Traps

- The hard flash-attn dependency has no prebuilt wheel for torch 2.11+cu13 on this host; the fallback Triton-paged attention path is slow (E18-H54)
- The formatron filter needed a stub over a pydantic conflict; exllamav2 was archived in March 2026 (E18-H54)

## Tested, no gain

| Lever | Result | Hypothesis | Verdict |
|---|---|---|---|
| Generic 0.5B draft for single-stream 7B prose | ungated 57.5 tok/s = 0.25x the 226 baseline; gated p-min 0.75 109.8 = 0.49x; the draft is launch-bound at about 685 tok/s, 3x the target | E17-H52 | Refuted |
| Speculation under batch serving | p8 gated draft 105.6 vs 435.0 tok/s = 0.24x; per-stream 14.5 vs 66.8; p95 11.2 vs 2.6 s | E22-H71 | Refuted |
| Speculation on a slow 72B target at 24x draft ratio | 27.7 vs 28.2 tok/s per stream = 0.98x; acceptance, not speed ratio, binds | E22-H73 | Refuted |
| CUDA-graph capture on the draft path | graphs already engage: 128.4 tok/s with graphs vs 81.5 without (0.557x vs 0.354x no-spec); disabling graphs costs the spec path 36.5% | E29-H102 | Refuted |
| Draft host-thread scheduling | poll -0.6%, prio -0.1%, affinity -0.7%, combined -0.7% on 130.0 tok/s (0.575x no-spec); acceptance byte-identical | E29-H103 | Refuted |
| Acceptance calibration frontier | full 32-point grid (gate x length x sampling) tops out at 121.2 tok/s = 0.536x the 226 baseline (0.54x in r8) and 0.519x the temp-matched 233.7 | E29-H104 | Refuted |
| EXL3 4.0bpw as the single-stream stack | 63-83 tok/s including prefill; no matching flash-attn wheel | E18-H54 | Confirmed kernels run, performance inconclusive-low |

## Under test

None - every ledger hypothesis registered for this model has a verdict.

## Not measured or blocked

| Setup | Reason | Hypothesis |
|---|---|---|
| vLLM draft-model speculative arm | vocabulary guard rejects the pair (target 152064 vs draft 151936), no bypass flag | E29-H105 |
| EXL3 with a matching flash-attn wheel | no prebuilt wheel for torch 2.11+cu13 on this host | E18-H54 |
| vLLM fp8 and bf16 on the PRO 6000 | the cross-stack table leaves those cells blank; only the PRO 4000 was measured | none |

## Sources

- Snapshot old recipes r4 (vLLM quant ladder), r5 (llama.cpp run side), r8 (copy-work target), r9 (batched measurements) under `tmp/workflows/recipes-per-model/before/docs-recipes/`
- [docs/quantized-inference-sota.md](../../quantized-inference-sota.md), Pipeline, Performance, Setup
- my-gpu SKILL snapshot, Recipe - language models (decoders)
- `reports/results/qvllm/P4-qwen7b-bf16.json`, `P4-qwen7b-fp8.json`, `P4-qwen7b-gptq.json`, `P6-qwen7b-gptq.json`; `reports/results/llamacpp/` (`P4-qwen-bench.json`, `P6-qwen-bench.json`, `P6-qwen7b-q4-batched.txt`, `P6-qwen7b-q8-batched.txt`, `P6-qwen7b-fp16-batched.txt`); `reports/results/llamaserver/`
- Ledger [docs/experiments/quantized-inference-experiments.md](../../experiments/quantized-inference-experiments.md) - E12-H34, E12-H36, E17-H49, E17-H50, E17-H51, E17-H52, E17-H53, E21-H66, E22-H71, E22-H73, E29-H102 to E29-H105
- r9's build side is carried by [llamacpp-build.md](../shared/llamacpp-build.md) per the plan: Python 3.12 venv, CUDA wheels 13.3 (nvcc `13.3.r13.3/compiler.38244171_0`), conda-forge gcc 13.4 (the default gcc 15 is rejected), cmake 4.3.4, WSL2 kernel 6.18, `CMAKE_CUDA_ARCHITECTURES='89-real;120'`, build master `4fc4ec5` (2026-07-01), and the `x86_64` cross linker's build that reaches 100% then fails the final link
