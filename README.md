![Language models and coders, decision models, media models, voice models and music models](.images_model_inference_my_gpu_rig/model_inference_my_gpu_rig.svg)

# model-inference-my-gpu-rig

The measured best setup for serving transformer models on one WSL2 workstation with three Blackwell cards, recorded as one recipe per model.

- [Headline results](#headline-results) - the measured numbers of every model
- [Project structure](#project-structure) - every folder, what belongs there, what creates it and what removes it
- [Choosing and running a model](#choosing-and-running-a-model)
- [How a model is researched](#how-a-model-is-researched) - the skill `/research-model`

## The rig

- Three cards, pinned with `CUDA_DEVICE_ORDER=PCI_BUS_ID` so CUDA indices match nvidia-smi
- RTX PRO 4000 Blackwell - 24 GB, sm_120, nvidia-smi index 0, drives the display
- RTX PRO 6000 Blackwell Max-Q - 96 GB, sm_120, nvidia-smi index 1
- RTX PRO 5000 72GB Blackwell - 72 GB, sm_120, nvidia-smi index 2
- Host - Threadripper PRO 7975WX, 503 GiB RAM, driver 621.14, WSL2
- One GPU experiment runs at a time, gated on CUDA free memory read from `cudaMemGetInfo` in a fresh process; nvidia-smi free memory is untrusted under WSL2 and never gates a run
- Model weights are archived on the NAS share `/mnt/nas-shared/models/` and served from host RAM or local NVMe, never from the share

## Headline results

One row per model, grouped by type. The job, the setup and every measured number are copied exactly from the model's recipe Pick table, the SOTA chooser or the experiment evidence, which the Recipe or Source column names.

### Benchmarks and model choice

- [docs/quantized-inference-sota.md](docs/quantized-inference-sota.md) - the living cross-model chooser: SOTA by model, the job chooser, the rules by regime, the mechanism and the performance tables
- [reports/research/model-choices/01-benchmarks-by-model-type-2026-12-11.md](reports/research/model-choices/01-benchmarks-by-model-type-2026-12-11.md) - dated 2026-12-11 snapshot of the benchmark table by model type, superseded by the Headline results tables below and the SOTA chooser
- [reports/research/model-choices/02-best-model-now-2026-12-11.md](reports/research/model-choices/02-best-model-now-2026-12-11.md) - dated 2026-12-11 snapshot of the best model per job, superseded by the Headline results tables below and the SOTA chooser

### Language models and coders

**Promoted** - SOTA is per model: no global winner is declared, and the job decides which model's SOTA fits. DeepSeek V4.1 Flash-1214, the newer release, is measured at the maximum 1,048,576-token context: Setup 13 (NInfer-all 2026-12-15.1, the WaveCut 1214 IQ2_XXS build cut to the 1017 Coder expert list, every expert on one RTX PRO 6000, 1214 DSpark drafter at 5 drafts) reads 110.33 tok/s mean wall at 512 tokens (rounds 88.20 / 121.61 / 121.18) and 120.00 at 128, 57/60 on the fixed 60-item set, and answers a 1,034,996-token prompt with `7391` in 892.788 s at 1,153.21 tok/s prefill and 109.41 tok/s decode; it is a level-1 reading with no 512-token saturation ladder on its serve line. Setup 14 (the same cut build, no drafter, 32 lanes, host experts) peaks at 269.61 tok/s mean aggregate at 32 lanes with half-rate point 2 lanes and 0/189 failed. Maya-XS Setup 12 on the RTX PRO 6000 + PRO 5000 pair is second at the same context: 70.67 at 512, 76.42 at 128, 59/60, a 1,034,996-token prompt in 392.906 s at 2,624.8 tok/s prefill, and ladders of 74.13 (default) and 144.78 (`--parallel 8`) tok/s mean aggregate; the engine survey blocked vLLM, Strata and llama.cpp for 1214. Mistral 5 Nano at the same 1,048,576 context on one RTX PRO 6000 gives one agent 330.4 tok/s mean at 512 tokens with Basalt 0.11.0, and 16 agents 1,211.7 tok/s total with NVIDIA Flare 0.7.11 at temperature 1.0, 78.1 tok/s for each agent; Basalt with 16 slots is second with 971.6, 918.5 and 876.1 at 12 agents, and vLLM nightly third with 841.8 and 856.6; these picks are final since 2026-12-25. Qwen 4 35B-A3B has its fastest single stream with Setup 5 Project Maya v1.2.19 FITQ-4.0bpw at 1,048,576 context: 282.74 tok/s mean at 512 and 268.68 at 128, 60/60, a 1,034,992-token prompt answered in 222.30 s, and a ladder peak of 287.71 tok/s mean aggregate at 32 lanes; Setup 1 FP8 at the same context reads 263.82 and 257.25, 60/60, a prompt in 59.672 s, and the many-user peak of 3004.65 tok/s mean aggregate at 32 lanes with half-rate point 8 lanes and 0/189 failed. DeepSeek V4.1 Flash-1017's 114.05 at 512 and 291.9 mean aggregate at 32 are legacy lower-context diagnostics at 32,768 context, as are the earlier Qwen 4 Setup 1 readings of 269.92 at 512 and 3047.4 at 32 lanes and the Q4_K_M carrier's 187.6 at 512 and 5 of 8 agentic runs. GLM-5.3-Flash measures 81.40 at 512, 80.12 at 128 and 60/60 at a 32,768-token window (legacy lower-context diagnostic), 1.40x below DeepSeek V4.1 Flash-1017's 114.05 at the same legacy context. Qwen3.8-Flash-Next decodes at 187.1 tok/s; the remaining decoder and encoder rows each keep their own SOTA in the table.

| Model | Job it wins | Winning setup | Measured here | Recipe |
|---|---|---|---|---|
| DeepSeek V4.1 Flash-1214 | Single user and multi-user at the maximum 1,048,576-token context; near-1M prompt | Single stream: Setup 13 NInfer-all 2026-12-15.1, WaveCut 1214 IQ2_XXS cut to the 1017 Coder expert list (192 of 384 routed experts a layer), every expert on one RTX PRO 6000, 1214 DSpark drafter at 5 drafts; many users: Setup 14, the same cut build, no drafter, 32 lanes, host experts; second at the same context: Setup 12 Project Maya v1.2.19 Maya-XS, RTX PRO 6000 + PRO 5000 pair | Setup 13: 110.33 tok/s mean wall at 512 tokens (rounds 88.20 / 121.61 / 121.18), 120.00 mean at 128, 57/60, 1,034,996-token prompt answered `7391` in 892.788 s at 1,153.21 tok/s prefill and 109.41 tok/s decode (level-1 reading, no 512-token saturation ladder on this serve line). Setup 14: 269.61 tok/s mean aggregate at 32 lanes, half-rate point 2 lanes, 0/189 failed. Maya-XS Setup 12: 70.67 at 512, 76.42 at 128, 59/60, 1,034,996-token prompt in 392.906 s at 2,624.8 tok/s prefill, default ladder 74.13 and `--parallel 8` ladder 144.78 tok/s mean aggregate; engine survey vLLM, Strata and llama.cpp blocked | [recipe](docs/recipes/models/deepseek-v41-flash-1214.md) |
| DeepSeek V4.1 Flash-1017 | Single user and multi-agent (legacy lower-context diagnostic) | NInfer 2026-12-03.2, WaveCut Coder IQ2_XXS, DSpark 5 drafts, one PRO 6000; many users: the same build, no drafter, 32 lanes | 114.05 tok/s mean at 512 tokens (legacy lower-context diagnostic at 32,768 context, measured 2026-12-06 before the maximum-context rule); 45.3 / 28.80 tok/s per request at 4 / 8, 291.9 tok/s mean aggregate at 32 (legacy lower-context diagnostics at 32,768 context) | [recipe](docs/recipes/models/deepseek-v41-flash-1017.md) |
| Qwen 4 35B-A3B | Single-stream 512-token speed, 1,048,576-token context and many-user aggregate | Single stream: Setup 5 Project Maya v1.2.19, FITQ-4.0bpw, one PRO 6000; many users and near-1M prompt: Setup 1 vLLM pip nightly (0.35.0rc1.dev648+gd27e3d87f), FP8, MTP 3, booking-shim forwarder, one PRO 6000, 1,048,576 context; agentic: Setup 2 llama.cpp b12977 Q4_K_M, MTP draft 3 | Setup 5: 282.74 tok/s mean at 512 (rounds 250.53 / 298.82 / 298.86), 268.68 at 128, 60/60, 1,034,992-token prompt answered in 222.30 s, ladder peak 287.71 tok/s mean aggregate at 32 lanes (half-rate point 4 lanes). Setup 1: 263.82 at 512 (rounds 241.16 / 275.31 / 275.00), 257.25 at 128, 60/60, 1,034,992-token prompt in 59.672 s at 17,375.5 tok/s prefill and 246.04 tok/s decode; many-user ladder peak 3004.65 tok/s mean aggregate at 32 lanes (96.04 per request), half-rate point 8 lanes, 0/189 failed. Legacy lower-context diagnostics at 32,768 context: 269.92 at 512 and 3047.4 at 32 lanes with half-rate 16 lanes on vLLM 0.35.0rc1.dev528+gfce098680; the Q4_K_M carrier, measured 2026-12-08 before the maximum-context rule, keeps 187.6 at 512 and 5 of 8 agentic runs | [recipe](docs/recipes/models/qwen4-35b-a3b.md) |
| Mistral 5 Nano | One agent, and up to 16 agents at the same time, at the maximum 1,048,576-token context | One agent: Setup 1 Basalt 0.11.0, MXFP4 pack, 1 slot, one PRO 6000; several agents: Setup 5 NVIDIA Flare 0.7.11, 32 requests, temperature 1.0, one PRO 6000 | Setup 1: 330.4 tok/s mean at 512 (308.6 to 363.5, 10 rounds, host load 38), 343.1 at 128, 60/60, 1,034,999-token prompt answered `7391` with the first token after 148.1 s, agent task `jupyterlab-hello-anim` 8 of 8 runs, median 162.6 s. Setup 5: 1,211.7 tok/s total at 16 agents (78.1 each, 19 of 19 rounds at 70 or more, host load 27 to 68), 1,218.1 at 18 agents (70.1 each, 11 of 18 rounds), 60/60; fixed temperature 1.0, a helper library for the start on WSL2, an approved publisher key; its KV pool holds 4.67 full contexts. Second: Setup 1 with 16 slots, at temperature 0 971.6 tok/s total at 12 agents (81.1 each, 10 of 10 rounds at 70 or more, host load 29 to 43), second measurement 918.5 (76.9 each, 15 of 20 rounds, host load 28 to 97), third 876.1 (73.2 each, 14 of 20 rounds, host load 48 to 109); 13 agents miss by 0.14 tok/s, which proves no order; 60/60; below 70 each while the host load rose from 44 to 97 and in two passes at 64 to 109; the KV pool holds one full context for all agents together; at temperature 1.0 57.5 each at 12 agents. Third: Setup 4 vLLM nightly 0.36.0rc1.dev801, 12 slots, 841.8 at 12 agents (74.0 each) and 856.6 (75.0 each), the better choice for another temperature than 1.0 and more than one full context together; at the same host load Basalt has more total than vLLM, proven at 10 agents and not at 12. Final since 2026-12-25, no measurement is open | [recipe](docs/recipes/models/mistral-5-nano.md) |
| GLM-5.3-Flash | Bar challenger from the pair (no job won) | Setup 1: ExLlamaV3 1.6.2 + TabbyAPI main 63860e6, EXL3 3.05 bpw, gpu_split [80, 50] and draft_gpu_split [0, 8], MTP 3 drafts, PRO 6000 + PRO 5000 pair, 32,768-token window | 81.40 tok/s mean wall at 512 (rounds 81.17 / 81.73 / 81.29), 80.12 mean at 128, 60/60; 1.40x below DeepSeek V4.1 Flash-1017's 114.05 at the same legacy 32,768 context; legacy lower-context diagnostic at 32,768 context | [recipe](docs/recipes/models/glm-53-flash.md) |
| Qwen3.8-Flash-Next | Single user, chat and Claude Code; multi-agent coding harness | Strata v0.1.44.1, IQ3_S GGUF, one PRO 6000; agentic: FreeToken nightly e0886ccfb, NVFP4 checkpoint, one PRO 6000 | 187.1 tok/s decode over 100-token outputs, first token 0.20 s; agent trial reward 1: 94 steps, 1,283 s, context peak 118,727 tokens, 98.4% of prompt tokens cached | [recipe](docs/recipes/models/qwen38-flash-next.md) |
| gpt-oss-120b | Single user, 96 GB card; multi-agent 8 slots | llama.cpp MXFP4, PRO 6000 | 242.19 tok/s bs=1; 387.12 tok/s aggregate at 8 slots | [recipe](docs/recipes/models/gpt-oss-120b.md) |
| Qwen2.5-0.5B-Instruct | Single user, raw single stream; high-concurrency many users | llama.cpp Q4_K_M, PRO 4000; many users: vLLM 0.24.0 fp8, PRO 4000 | 584.27 tok/s; 20,124.63 tok/s at batch 64 | [recipe](docs/recipes/models/qwen25-05b-instruct.md) |
| Qwen2.5-7B-Instruct | Single user and multi-agent | vLLM 0.24.0 GPTQ-Int4, PRO 6000 | 224.36 tok/s bs=1; 9,355.40 tok/s at batch 128 | [recipe](docs/recipes/models/qwen25-7b-instruct.md) |
| Qwen2.5-72B-Instruct | Single user; small team 8 slots; multi-agent at batch 32+ | Single user and 8 slots: llama.cpp Q4_K_M, one PRO 6000; multi-agent: vLLM 0.24.0 FP8-dynamic PP-2, PRO 6000 + PRO 4000 | 28.5 tok/s bs=1; 56.01 tok/s aggregate at 8 slots; 831.8 tok/s at batch 64 | [recipe](docs/recipes/models/qwen25-72b-instruct.md) |
| Qwen3-8B | Multi-agent, high concurrency; single user with trained head | vLLM 0.24.0 NVFP4, PRO 6000; EAGLE-3: vLLM 0.24.0 bf16 + EAGLE-3 k=6, PRO 6000 | 183.3 tok/s NVFP4 bs=1; 184.0 tok/s mean (196.5 median) with EAGLE-3 k=6, 2.11x the 87.1 unspeculated baseline; 12,528 tok/s at batch 128 | [recipe](docs/recipes/models/qwen3-8b.md) |
| Qwen3-30B-A3B | Single user and multi-agent | llama.cpp Q4_K_M, one PRO 6000; vLLM 0.24.0 FP8 for batching | 282.98 tok/s tg128; 9,433 tok/s at batch 128 | [recipe](docs/recipes/models/qwen3-30b-a3b.md) |
| Mistral-Large-Instruct-2407 | Single user, beyond 96 GB | llama.cpp Q6_K, layer split `-ts 82/18`, PRO 6000 + PRO 4000 | 11.2 tok/s bs=1 | [recipe](docs/recipes/models/mistral-large-instruct-2407.md) |
| mmBERT-base | Encoder throughput | torchao 0.17.0 int8-dynamic + sdpa + compile, PRO 6000 | 748,662 tok/s, 2.86x eager bf16, cosine 0.9980; MXFP8 record 771,349 tok/s (task gate before production) | [recipe](docs/recipes/models/mmbert-base.md) |
| bge-m3 | Embedding throughput | torchao 0.17.0 fp8-dynamic + sdpa + compile, PRO 6000 | 386,240 tok/s, 1.33x compiled bf16; retrieval R@1 0.738 / MRR 0.783 | [recipe](docs/recipes/models/bge-m3.md) |
| XLM-R base | fp8/int8 crossover probe | torchao 0.17.0 fp8-dynamic + sdpa + compile, PRO 6000 | 1,234,927 tok/s, 1.18x int8-dynamic | [recipe](docs/recipes/models/xlm-roberta-base.md) |
| mDeBERTa-v3-base-mnli-xnli | NLI and entailment | torch 2.12.0 bf16 + compile, PRO 6000 | 549,606 tok/s | [recipe](docs/recipes/models/mdeberta-v3-base-mnli-xnli.md) |

### Decision models

**Promoted** - Jev-Style 2B v4 is the primary decision model for typed `noul`, `choice` and `score` questions: one forward pass returns calibrated probabilities, and on the 231 JevBench public items it measures accuracy 0.7489, ECE 0.0799, Brier 0.2989, NLL 0.4989, p50 12.45 ms, 38.27 decisions/s at batch 64 and 8,069 MiB on the RTX PRO 5000 72 GB, with the full 231-item set also served on the 24 GB display card at p50 16.5 ms and 2,197 MiB peak delta. jevstyle-sharp is the binary claim-support specialist with the best transfer: held-out test accuracy 0.8561, ECE 0.0443 (0.0060 fitted at T 1.5169), Brier 0.2115, +15.30 points over its base with no unseen-source drop, and JevBench 0.5281. decider-sharp is the best-calibrated specialist: accuracy 0.8540, ECE 0.0036 (0.0052 fitted), Brier 0.2068, JevBench 0.6277, with a 12.27-point unseen-source drop. basal-3.0-mini full-data combine is the highest-accuracy basal claim-support arm: accuracy 0.851244, raw Brier 0.229727, fitted Brier 0.212413 at T 1.682456, fitted ECE 0.028703 and JevBench 0.757576, +1.46 points over the mini sharp arm; accepted 2026-12-14, and claim support only because E03-H30 is Refuted on the JevBench floor 0.7692. For general typed decisions, basal-3.0-max-FP8 is the accuracy-first arm (JevBench 0.8268, ECE 0.0521, p50 34.6 ms, 10.34 decisions/s at batch 64, 23,039 MiB on the 72 GB card, with the 24 GB fit projected and not measured) and basal-3.0-mini-FP8 is the second 24 GB runner-up (0.8009, ECE 0.0740, p50 16.9 ms, 20.83 decisions/s at batch 64, 11,923 MiB). On the 96 GB card only, AutoTrust Decider Pro Vision 27B v1.1 reaches 0.8615 at ECE 0.0405, p50 154.38 ms, 13.86 decisions/s at batch 64 and 93,511 MiB, and decider-35b-a3b NVFP4 reaches 0.8182 at ECE 0.0661, p50 29.04 ms, 86.62 decisions/s at batch 64 and 87,671 MiB. Quantized picks: decider-sharp FP8 native 0.852802 at p50 18.90 ms; jevstyle-sharp NF4 0.853526 at p50 22.27 ms in 4,186 MiB; decider-sharp NVFP4 0.848851 at p50 76.82 ms. CPU paths: native torch float32 p50 519.96 ms (Jev-Style 2B v4), 1,277.36 ms (jevstyle-sharp) and 1,407.08 ms (decider-sharp); the 0.95 GB GGUF jevstyle-sharp build scores 0.851188 at p50 453.56 ms and p90 902.63 ms on ik_llama.cpp.

| Model | Job it wins | Winning setup | Measured here | Recipe or source |
|---|---|---|---|---|
| Jev-Style 2B v4 | Typed decisions (noul, choice, score), general primary | jev-style 0.6.3, bundled torch runtime, bf16, one PRO 5000 72 GB; 24 GB display card: RTX PRO 4000; CPU: float32, 32 threads | JevBench 231: accuracy 0.7489, ECE 0.0799, Brier 0.2989, NLL 0.4989, p50 12.45 ms, 38.27 decisions/s at batch 64, 8,069 MiB; 24 GB display card: 231/231 at p50 16.5 ms, 2,197 MiB peak delta; CPU float32 p50 519.96 ms, p90 8,423.67 ms, 231 of 231 top-1 agree with bf16 | [recipe](docs/recipes/models/jev-style-2b-decision-v4.md) |
| jevstyle-sharp | Binary claim support (hallucination detection), best transfer | Jev-Style 2B v4 fine-tune, sharp labels, jev-style 0.6.3, bf16, one PRO 5000 72 GB | Held-out test 17,969 rows: accuracy 0.8561, ECE 0.0443 (0.0060 fitted at T 1.5169), Brier 0.2115, +15.30 points over its base, no unseen-source drop; JevBench 0.5281 | [recipe](docs/recipes/models/jev-style-2b-hallucination-finetune.md) |
| decider-sharp | Binary claim support, best calibration | decider-2b fine-tune, sharp labels, decider-ai 1.10.0, bf16, one PRO 5000 72 GB | Held-out test 17,969 rows: accuracy 0.8540, ECE 0.0036 (0.0052 fitted), Brier 0.2068, JevBench 0.6277; unseen-source drop 12.27 points | [recipe](docs/recipes/models/jev-style-2b-hallucination-finetune.md) |
| basal-3.0-mini full-data combine | Binary claim support, highest-accuracy basal arm | Setup 4: basal-3.0-mini full-data combine build, merged bf16, `basal-serve --no-calibration`, one PRO 6000 | Held-out test 17,969 rows: accuracy 0.851244, raw Brier 0.229727, fitted Brier 0.212413 at T 1.682456, fitted ECE 0.028703, JevBench 0.757576; +1.46 points over the mini sharp arm; accepted 2026-12-14; E03-H30 Refuted on the JevBench floor 0.7692, so claim support only | [recipe](docs/recipes/models/jev-style-2b-hallucination-finetune.md) |
| basal-3.0-max-FP8 | Typed decisions (noul, choice, score), accuracy first | basal-engine 3.0.3, llamagraph.fp8, `--llama-graph on --orders 1`, one PRO 5000 72 GB | JevBench 231: accuracy 0.8268, ECE 0.0521, Brier 0.2287, NLL 0.4063, p50 34.6 ms, 10.34 decisions/s at batch 64, 23,039 MiB; real NVFP4 accuracy 0.8182 at p50 29.06 ms, 15,237 MiB; max-bf16 accuracy 0.8312 at p50 61.72 ms, 26,427 MiB; 24 GB fit projected, not measured | [SOTA](docs/quantized-inference-sota.md#basal-30-max-fp8-typed-decisions-accuracy-first-arm-no-recipe-file) |
| basal-3.0-mini-FP8 | Typed decisions (noul, choice, score), second 24 GB runner-up | basal-engine 3.0.3 FP8, one PRO 5000 72 GB | JevBench 231: accuracy 0.8009, ECE 0.0740, Brier 0.2595, NLL 0.4510, p50 16.9 ms, 20.83 decisions/s at batch 64, 11,923 MiB | [SOTA](docs/quantized-inference-sota.md#basal-30-mini-fp8-typed-decisions-small-basal-arm-no-recipe-file) |
| AutoTrust Decider Pro Vision 27B v1.1 | Typed decisions (noul, choice, score), highest accuracy, 96 GB card only | vLLM 0.35.0rc1.dev648+gd27e3d87f, LoRA adapter r=32 alpha=64, one PRO 6000 96 GB | JevBench 231: accuracy 0.8615, ECE 0.0405, Brier 0.1670, NLL 0.2817, p50 154.38 ms, 13.86 decisions/s at batch 64, 93,511 MiB | [SOTA](docs/quantized-inference-sota.md#autotrust-decider-pro-vision-27b-v11-typed-decision-model-no-recipe-file) |
| decider-35b-a3b NVFP4 | Typed decisions (noul, choice, score), large-card alternative, 96 GB card only | NVFP4 build, one PRO 6000 96 GB | JevBench 231: accuracy 0.8182, ECE 0.0661, Brier 0.2578, NLL 0.4620, p50 29.04 ms, 86.62 decisions/s at batch 64, 87,671 MiB | [SOTA](docs/quantized-inference-sota.md#decider-35b-a3b-nvfp4-typed-decision-model-on-the-96-gb-card-no-recipe-file) |
| Quantized picks | Binary claim support, smallest drop and fastest in-bounds | Setup 3: decider-sharp FP8 native; jevstyle-sharp NF4 (bitsandbytes 0.50.2); decider-sharp NVFP4 weight-only | decider-sharp FP8 native: accuracy 0.852802, ECE 0.004274, p50 18.90 ms; jevstyle-sharp NF4: accuracy 0.853526, ECE 0.044706, p50 22.27 ms, 4,186 MiB; decider-sharp NVFP4 weight-only: accuracy 0.848851, ECE 0.015502, p50 76.82 ms | [recipe](docs/recipes/models/jev-style-2b-hallucination-finetune.md#setup-3---quantized-serving-e02-decider-and-jev-style-runtimes-pro-6000-and-pro-5000) |
| CPU paths | Binary claim support and typed decisions without a GPU | Setup 5: native torch float32, 32 threads (Jev-Style 2B v4, jevstyle-sharp, decider-sharp); Setup 7: jevstyle-sharp 0.95 GB text-only GGUF on ik_llama.cpp 84f7631a, 32 threads, `--rtr` | Native torch float32 p50 519.96 ms (Jev-Style 2B v4), 1,277.36 ms (jevstyle-sharp), 1,407.08 ms (decider-sharp); 0.95 GB GGUF jevstyle-sharp: accuracy 0.851188, ECE 0.046452, p50 453.56 ms, p90 902.63 ms over the 2,000-row latency sample, 0 failures | [recipe](docs/recipes/models/jev-style-2b-hallucination-finetune.md#setup-5---cpu-only-serving-e04-native-torch-float32), [Setup 7](docs/recipes/models/jev-style-2b-hallucination-finetune.md#setup-7---cpu-only-serving-e06-ik_llamacpp-84f7631a-095-gb-gguf-block-scorer) |

### Media models

**Promoted** - FLUX 3 Klein is the selected production extender and now has measured runs on the RTX PRO 6000 (nine 4:3 1280x960 frames at 10.6-13.0 s each, mean 11.5 s, peak 20.74-21.32 GB; eleven 16:9 1280x720 frames at 8.8-71.8 s each, peak 20.21-21.21 GB). SeedVR2 remains a decision record only with no local run, and upscaling is deferred. LivePortrait is measured and is the pixel-preserving alternative, not the production model. MiniMax H3 is the production model for short image-to-video clips, measured at 1,248.8-1,391.0 s per 10 s 1024x768 clip and 64.43-69.53 GB peak on the RTX PRO 5000 72 GB, with LTX-2.5 as the alternative arm.

| Model | Job | Setup | Evidence on this rig | Source |
|---|---|---|---|---|
| FLUX 3 Klein 5.6B bf16 plus the ausboss Outpaint LoRA | Extend a portrait photo to 4:3 or 16:9 | Outpaint the added side panels and composite the original photo back bit-identically; 20.47 GB download; FLUX Kommunity License v1.0, gated; RTX PRO 6000 | Measured on the RTX PRO 6000: nine 4:3 1280x960 frames 10.6-13.0 s each (mean 11.5 s), peak 20.74-21.32 GB; eleven 16:9 1280x720 frames 8.8-71.8 s each (one 71.8 s outlier, the rest 8.8-9.7 s), peak 20.21-21.21 GB; gate passed with 0 strangers; selected production extender | [experiments](docs/experiments/vision-video-experiments.md) |
| SeedVR2 3B fp16 | Restore detail at 2048x1536 | One sampling step with colour correction lab and the original photo composited back; 7.29 GB download; Apache-2.0 | No local run; decision record only, chosen by the 2026-10-25 decision record over HYPIR, VOSR 2.0, CCSR, HAT and SwinIR; upscaling deferred, the production pipeline names no upscaler | [experiments](docs/experiments/vision-video-experiments.md) |
| LivePortrait | Animate subtle idle motion from one portrait photo | Official LivePortrait (PyTorch networks plus InsightFace onnxruntime) on the RTX PRO 6000; ComfyUI-AdvancedLivePortrait with implicit-keypoint warping and 512x512 paste-back on the RTX PRO 5000; 0.53 GB; MIT weights | Official LivePortrait: 6 clips of 3 s, 8.4-12.1 s per clip warm, 1.34 GiB PyTorch peak allocation (4.78 GiB first render), excludes onnxruntime; AdvancedLivePortrait: 9 clips of 5 s, 14.7-25.7 s per clip, 2.20-2.54 GB nvidia-smi peak delta; pixel-preserving alternative, not the production model | [experiments](docs/experiments/vision-video-experiments.md) |
| MiniMax H3 | Make a short image-to-video clip, production model | LENGTH 243 single pass at 24 fps (242 native frames, 10.08 s), 20 steps, FILM fp16 to 300 frames at 30 fps (10.00 s), positive-only BasicGuider, three-field prompt, seed 42; RTX PRO 5000 72 GB for 10 s and 6 s clips, RTX PRO 6000 for the 5 s studio clip | Measured: ten 10 s 1024x768 clips 1,248.8-1,391.0 s per clip (mean 1,298.8 s), peak 64.43-69.53 GB on the RTX PRO 5000 72 GB; six 6 s clips 664.9-739.2 s, peak 63.21-67.12 GB; one 5 s 1280x720 clip on the RTX PRO 6000 450.4 s, 82.99 GB; earlier 768x1024 124-frame bench 435.8 / 473.7 / 469.4 s, peak 63.2-66.1 GB; production model, accepted 2026-10-28 | [experiments](docs/experiments/vision-video-experiments.md) |
| LTX-2.5 | Make a short image-to-video clip, alternative arm | 22B dev checkpoint, bf16, 30 steps, euler, seed 42, negative branch present; production chain of two 121-frame natives joined into 242 native frames and interpolated to 300 at 30 fps; RTX PRO 6000 96 GB | 75.7 GB on the 96 GB card; single-pass 10 s peak 79.0 GB; single pass settles (9.14 motion/s at 30 steps, 9.60 at 60); chain of two 121-frame natives at 1024x768 about 20 min per clip; chain motion 38.62 against 9.14 motion/s, near-duplicate frames 15.4% against 86.3%, join ratio 1.10; failed the hand-action rule that H3 followed | [experiments](docs/experiments/vision-video-experiments.md) |

### Voice models

**Promoted** - Underdog Bark 3.0 Clean for streaming dictation (design decision with measured latency), NVIDIA Nemotron 3.5 Transcribe 30B-A4B for batch transcription (measured real-time factor), and Fish Audio S2 Pro for text to speech (single-listener by-ear decision with measured acoustic figures), with Ming-3.0-TTS 0.5B as the MIT control.

| Model | Job | Setup | Measured here | Source |
|---|---|---|---|---|
| Underdog Bark 3.0 Clean | Streaming dictation | int8 ONNX on the CPU at 4 threads; CC BY 4.0 on the pinned revision | 0.620-0.893 s per 5.86 s fixture against 11.795-13.119 s for Whisper large-v3-turbo int8; 0.1% wrong draft words in 99 real-time runs | [experiments](docs/experiments/speech-experiments.md) |
| NVIDIA Nemotron 3.5 Transcribe 30B-A4B | Batch transcription | bf16 through Transformers 5.23.0.dev0 on the RTX PRO 5000; OpenMDW 1.1, the Hub tag says other | 4.19x real time (3,747 s of audio in 895 s), 62.4 GiB peak, second-pass mean WER 0.020 | [recipe](docs/recipes/models/nemotron-35-transcribe-30b-a4b.md), [experiments](docs/experiments/speech-experiments.md) |
| Fish Audio S2 Pro | Text to speech | One fixed voice request per sentence; 11 GB and gated; Fish Audio Research License for research and non-commercial use | Chosen by ear from an 18-render trial; WER 0.0-0.4%, own-voice ECAPA similarity 0.782, real-time factor 2.55, peak 18.4 GiB | [experiments](docs/experiments/speech-experiments.md) |
| Ming-3.0-TTS 0.5B | Text to speech, MIT control | MIT, 0.5B parameters | WER 0.019 and 0.009, ECAPA similarity 0.773 and 0.757, 3.0 GiB peak, real-time factor 1.81-1.97 uncontended | [experiments](docs/experiments/speech-experiments.md) |

### Music models

**Promoted** - ACE-Step 1.5 for text-prompted music accompaniment (measured generation time, key match and stem isolation), and NVIDIA A2SB short-gap inpainting for music artefact repair (measured thump-band removal on the 56.5 s solo flute recording), with the DSP 160 Hz high-pass control as the deterministic reference.

| Model | Job | Setup | Measured here | Source |
|---|---|---|---|---|
| ACE-Step 1.5 | Text-prompted music accompaniment | `acestep-v15-base` (2B DiT), tasks `lego` and `complete`, one RTX PRO 5000 72 GB (nvidia-smi index 2); MIT | `lego` 19.7 s and `complete` 23.9 s generation for a 56.5 s flute backing; isolated 48 kHz stereo stems with no flute; C major Krumhansl r 0.9264, pitch-class cosine 0.945; no beat lock | [recipe](docs/recipes/models/ace-step-15.md) |
| NVIDIA A2SB short-gap inpainting | Music artefact repair, local gap | Single-channel 44.1 kHz, mask 53.092-53.301 s, one RTX PRO 5000 72 GB; NVIDIA OneWay NonCommercial licence | 110-125 Hz thump peak -19.3 dB; output equal to the source outside the mask; synthetic hand-off inside the mask | [experiments](docs/experiments/music-experiments.md) |

## Project structure

This section is the one reference for folders: what belongs in each one, how its files are named, whether git keeps it, what creates it and what removes it. When a campaign creates, updates and removes its products is in the [benchmarking plan](.claude/skills/research-model/references/benchmarking-plan.md#where-the-files-are).

```text
gpu-benchmark/
├── README.md  Makefile  pyproject.toml  uv.lock  LICENSE
├── .agents/         journal
├── .claude/         agent instructions, commands and skills
├── .images_model_inference_my_gpu_rig/
├── configs/         benchmark configurations
├── data/            external/  interim/  processed/  raw/
├── docs/            experiments/  recipes/  usage/  superpowers/
├── notebooks/       one folder for each category
├── references/      articles and papers
├── reports/         research/  results/  figures/
├── requirements/    recorded package versions
├── src/             gpu_inference/  scripts/
├── tests/
│
│   not kept in git:
├── .venv/  .venv-<name>/
├── build/  vendor/  compiled output and engines
├── logs/            job logs
├── models/          model weights
└── tmp/             agent-bench/  workflows/<campaign>/
```

"Stays" means that no command and no clean-up removes the folder.

| Folder | What belongs there, and the file names | In git | Created by | Removed by |
|---|---|---|---|---|
| `.agents/` | `JOURNAL.md`, the project journal; `.claude/JOURNAL.md` is a link to it | yes | journal plugin | stays |
| `.claude/` | `CLAUDE.md`, the rules for every agent session; `RECOVERY-STATE.md`, the state for a restart | yes | by hand; skill `brace` for the state | stays |
| `.claude/commands/` | project commands, `<command>.md` | yes | by hand | stays |
| `.claude/skills/my-gpu/` | the exported skill, see [Skill export](#skill-export) | yes | `/export-as-skill` | stays |
| `.claude/skills/research-model/` | the skill `/research-model` with its plan, scripts and explainer page | yes | by hand | stays |
| `.images_model_inference_my_gpu_rig/` | the picture at the top of this page and its draft | yes | by hand | stays |
| `configs/` | configurations; the lists for `run_matrix.py` are named by card or round, such as `P6.json` ([index](configs/README.md)) | yes | by hand, or `src/scripts/generate_configs.py` | stays |
| `data/external/` | downloaded datasets, `<dataset>/` | only `.gitkeep` | the commands in the recipe or hypothesis document | `trash-put` |
| `data/raw/` | original data that is not a download | only `.gitkeep` | by hand | `trash-put` |
| `data/interim/`, `data/processed/` | data made here: intermediate steps, final datasets | only `.gitkeep` | the program that makes the data | `trash-put` |
| `docs/` | [the cross-model document](docs/quantized-inference-sota.md), acceptance criteria `acc-crit.md`, defects `defects.md` and the list of their hand edits `pm-hand-edits.md` | yes | by hand; `pm-tools` for criteria and defects | stays |
| `docs/experiments/` | hypothesis documents, `<model>-experiments.md`, one for each model family; also topic logs, the older cross-model log, specifications and proposals ([index](docs/experiments/README.md)) | yes | skill `datascience:hypothesis` | stays |
| `docs/recipes/models/` | recipes, `<model>.md`, one for each model, in the format of [TEMPLATE.md](docs/recipes/TEMPLATE.md) ([index](docs/recipes/README.md)) | yes | stage 11 of a campaign | stays |
| `docs/recipes/shared/` | parts that serve several models, `<topic>.md`, such as the [engine register](docs/recipes/shared/inference-engines.md) | yes | by hand | stays |
| `docs/usage/` | operation guides, `<topic>.md` | yes | by hand | stays |
| `docs/superpowers/specs/` | design documents, `<date>-<topic>-design.md` | yes | skill `superpowers:brainstorming` | stays |
| `notebooks/<category>/` | analysis and experiments that run in cells, `NN-kj-<topic>.ipynb`; never directly in `notebooks/` ([index](notebooks/README.md)) | yes | skill `datascience:notebook-standards` | stays |
| `references/` | collected articles and papers, `[article] <title>`, `[paper] <title>` and `[research] <title>` ([index](references/README.md)) | yes | by hand | stays |
| `references/papers/` | cited papers and articles, `[paper] <topic>, <year>.pdf` and `[article] <topic>, <year>.pdf`, and their summaries, `[paper digest] <topic>.md` and `[article digest] <topic>.md` | yes | skill `datascience:papers` | stays |
| `reports/research/<model>/` | numbered campaign reports, `NN-<topic>-<date>.md`; also folders for topics that cover several models | yes | stage 11 of a campaign | stays |
| `reports/results/` | measured JSON of campaigns before `/research-model`, one file for each configuration ([index](reports/results/README.md)); results of the two benchmark targets in `codegen/` | yes | older campaigns; `make bench_codegen`, `make bench_agent` | stays |
| `reports/figures/` | figures of kept documents | yes | the notebook or program that draws them | stays |
| `requirements/` | recorded package versions of an environment, `<name>.txt`; `cpu.in` is an input file | yes | by hand from the environment | stays |
| `src/gpu_inference/` | the Python package of the project | yes | by hand | stays |
| `src/scripts/` | measurement programs and start scripts that are used again ([index](src/scripts/README.md)); `codegen_task/` is the fixed coding task | yes | by hand | stays |
| `tests/` | tests, `test_<subject>.py`, run by `make test` | yes | by hand | stays |
| `.venv/` | the one environment for all tools: the package `gpu_inference`, development and tests, the agent benchmark with Harbor 0.3.0, its screenshot with JupyterLab 4.6.7 | no | `make create_environment`, then `make requirements` | `make remove_environment` |
| `.venv-train/` | training: torch 2.11.0+cu128, basal-engine 3.0.3 | no | `make train_environment` | `make remove_extra_environment ENV=train` |
| `.venv-serve/` | serving: vLLM 0.35.0rc1.dev648+gd27e3d87f, jev-style 0.6.3, decider-ai 1.10.0 | no | `make serve_environment` | `make remove_extra_environment ENV=serve` |
| `.venv-mistral/` | serving of Mistral 5 Nano: vLLM nightly 0.36.0rc1.dev801 | no | `make mistral_environment` | `make remove_extra_environment ENV=mistral` |
| `.venv-audio/` | audio trials: torch 2.11.0+cu128, msst, librosa, soundfile, overtone | no | `make audio_environment` | `make remove_extra_environment ENV=audio` |
| `.venv-cpu/` | ONNX Runtime on the CPU, the ONNX export tools, torch CPU, jev-style 0.6.3 | no | `make cpu_environment` | `make remove_extra_environment ENV=cpu` |
| `.venv-vllm-cpu/` | vLLM built from source with `VLLM_TARGET_DEVICE=cpu` | no | `make vllm_cpu_environment` | `make remove_extra_environment ENV=vllm-cpu` |
| `build/<name>/` | compiled output outside `vendor/`; `vllm-cpu-src/` and `vllm-cpu-numa-link/` belong to `.venv-vllm-cpu` | no | the commands in the recipe, `make vllm_cpu_environment`, `make build` | `trash-put`; `make clean` deletes all of `build/` |
| `vendor/<engine>-<version>/` | engines that are no Python package, and engine sources; folders without a version are older than this name rule | no | the commands in the recipe | `trash-put` |
| `models/` | model weights for the current work, `<org>--<name>/` or the name in the recipe | only `.gitkeep` | copy from the NAS, or the download command in the recipe | `trash-put` after the approval of the Star Colonel |
| `/mnt/nas-shared/models/<org>--<name>/` | the long-term store of model weights, outside the project | no | copy from `models/` | stays |
| container images, outside the project | images of a campaign, named `hb__<task>` or by the campaign | no | the build command in the recipe | `docker rmi` after the approval of the Star Colonel |
| `logs/` | logs of long jobs, `<job>.log` ([index](logs/README.md)) | no; some older logs are | every long job | stays |
| `tmp/workflows/<campaign>/` | stage files, workflow scripts, checkpoints, downloads and scratch copies of one campaign; raw CSV and JSON in `results/`; `<campaign>` is `<model>-<MMDD>` | no | every stage of a campaign | `trash-put` as the last removal of the close |
| `tmp/agent-bench/` | agent benchmark kit: harness, task copies, test packages of the screenshot | no | the commands in the [E30 specification](docs/experiments/e30-agentic-codegen-benchmark-spec.md) | `trash-put` when no campaign uses it |
| `tmp/<topic>/` | every other temporary file; never in `/tmp`, the home directory or beside the sources | no | the program or agent that needs it | `trash-put` |
| `dist/`, `src/gpu_inference.egg-info/`, `__pycache__/`, `.pytest_cache/` | output of the package build and of Python tools | no | `make build`, `make install`, `make test` | `make clean` |
| `.ruff_cache/` | cache of the code checker | no | `make lint`, `make format` | `trash-put` |
| `~/.cache/conda/envs/cudabuild/`, `~/.cache/pyinc/` | compiler and headers for vLLM and Triton, outside the project | no | the commands in the [toolchain recipe](docs/recipes/shared/toolchain-env.md) | stays |

- **`.venv`** - it comes from the extras `dev`, `agent` and `galata` in `pyproject.toml`, with the versions of `uv.lock`. `make requirements` adds missing packages. `qbench_screenshot.py` installs the extension under test into a temporary folder in `tmp/agent-bench/galata/`, never into `.venv`
- **Other environments** - `.venv-train`, `.venv-serve`, `.venv-mistral` and `.venv-audio` each come from the extra with the same name in `pyproject.toml`. `uv sync` installs it with the versions of `uv.lock`. `make serve_environment` then adds packages with `uv pip`, with the versions in the `Makefile`; `make audio_environment` adds `overtone` with `uv pip`.
- **CPU environments** - `.venv-cpu` and `.venv-vllm-cpu` are older than this rule. Their inputs are `requirements/cpu.in` and `src/scripts/build_vllm_cpu.sh`
- **New environment** - only when a version conflict prevents the use of an existing one. It needs an extra, a target `<name>_environment`, a line in `.gitignore` and a line in `tmp/workflows/<campaign>/created.md`
- **Recorded versions** - the `.txt` files in `requirements/` are records. No Make target installs from them
- **vLLM in `.venv-serve`** - the extra `serve` installs the wheel of the recorded campaign from its commit address. The nightly index no longer lists this commit
- **`make clean`** - `make install` and `make build` run it too. Each of the three deletes `build/` without the trash, also the vLLM sources in it
- **`make remove_environment`** - it deletes `.venv` without the trash
- **Older recipes** - some still name places that new work must not use: environments in `~/venvs/`; engines in `~/src/`, `~/strata-dsv41/`, `~/images/`, `tmp/` and `logs/<job>/src/`; model files in `~/.cache/strata-data/` and `~/.cache/huggingface/hub/`. Examples are the [llama.cpp build](docs/recipes/shared/llamacpp-build.md) and [Qwen3.8-Flash-Next](docs/recipes/models/qwen38-flash-next.md)

## Choosing and running a model

- Read the job column in the Headline results tables above and compare the measured numbers in the rows for that job.
- Open the model's recipe under `docs/recipes/models/` and read its Pick table first: it names the winning setup per workload and the number measured here. Every other setup measured for that model is in the same file with its numbers and a status: winner, recorded, or not recommended.
- Follow the Pick table's Section link to the setup, then run its Serve command; the recipe holds the serve command, flags and traps.
- The SOTA chooser at [docs/quantized-inference-sota.md](docs/quantized-inference-sota.md) lists every candidate for a job with its own SOTA setup, measured numbers and recipe link; SOTA is per model with no global winner.
- Decision models route through [docs/usage/decision-models.md](docs/usage/decision-models.md): choose by need, then follow the section links for serve, API contract, thresholds and calibration.
- The `my-gpu` Claude Code skill at [.claude/skills/my-gpu/SKILL.md](.claude/skills/my-gpu/SKILL.md) selects the recipe from the required model and job, and carries exact copies of every recipe under `references/recipes/`, so it works outside this repository; `bin/my-gpu-skill find <words>` in the skill folder ranks the recipe, ledger and benchmark pages for a task.
- [docs/recipes/README.md](docs/recipes/README.md) is the recipe index and old-id map r0-r15.
- Every number in the Headline results tables is traceable: it is copied exactly from the model's recipe Pick table, the SOTA chooser or the experiment evidence named in its Source column, and each source records the measured run, CSV, checkpoint or report behind it.

## How a model is researched

`/research-model <detailed instructions>` runs one campaign for one model, from the brief to the clean-up. The [skill](.claude/skills/research-model/SKILL.md) follows the [benchmarking plan](.claude/skills/research-model/references/benchmarking-plan.md). The campaign creates or updates these documents:

- **Hypothesis document** in [docs/experiments/](docs/experiments/README.md) - one for each model family. Each hypothesis is registered with its prediction and acceptance bar before its first run. Its verdict is recorded before the recipe changes
- **Recipe** in [docs/recipes/models/](docs/recipes/README.md) - one for each model, with the winners, every other measured setup and the start commands
- **[Cross-model document](docs/quantized-inference-sota.md)** - the numbers of all recipes side by side
- **[Engine register](docs/recipes/shared/inference-engines.md)** - the known engines, their flags and failures
- **Report** in [reports/research/](reports/README.md) - scope, protocol, results and limitations of the campaign

Every number is traced to a CSV, a checkpoint, a numbered report or the measured run in the hypothesis document. The [older cross-model log](docs/experiments/quantized-inference-experiments.md) holds 150 hypotheses across E01-E32.

## Skill export

- `/export-as-skill` scans the canonical docs and regenerates the `my-gpu` skill from their current content
- The skill is written to `.claude/skills/my-gpu/` and synced to `~/.claude/skills/my-gpu/`
- `references/recipes/` in the skill is an exact copy of `docs/recipes/`
- The benchmark tables are in `references/benchmarks.md`; `bin/my-gpu-skill find <words>` in the skill folder ranks the recipe, ledger and benchmark pages for a task, and the export regenerates its `references/index.json` with `bin/my-gpu-skill index`

Licensed under the MIT licence - see [LICENSE](LICENSE).
