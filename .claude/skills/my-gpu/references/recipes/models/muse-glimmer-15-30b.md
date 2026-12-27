---
name: muse-glimmer-15-30b
description: "Use when serving Muse Glimmer 1.5 30B (meta-models/Muse-Glimmer-1.5-30B, Muse Glimmer, 29.6B dense, DFlash-2 drafter) at 1,048,576 context for one agent at the highest speed (NInfer-all 2026-12-26.16+f52abfe with the WaveCut NVFP4 build, one RTX PRO 6000, 644.8 tok/s), for several agents at once (vLLM 0.36.0rc1.dev801+g3f73d2829 with the Meta NVFP4 checkpoint and NVFP4 assistant, 2,928.2 tok/s total at level 8, one RTX PRO 6000), for coding work with DeepSeek Harness (NInfer-all NVFP4 at 7 drafts, 38.83 s mean), or for the RTX PRO 5000 (NInfer-all 594.2 tok/s, vLLM 2,668.4 tok/s total at level 8) and the 24 GB RTX PRO 4000 (Basalt 0.11.0 STQ-2.50bpw-Attn3.00 build, 340.5 tok/s); also holds the vLLM BF16 reference, the Basalt MXFP8 pack, Flare 0.7.11 at fallback context 262,144, llama.cpp b13721 BF16 GGUF and the NInfer-all IQ3_XXS build."
---

# Muse Glimmer 1.5 30B on this rig

Muse Glimmer 1.5 30B (`meta-models/Muse-Glimmer-1.5-30B`) is a dense model of 29.6B parameters including a 1.8B image encoder, with 52 layers (39 sliding-window of 2,048 tokens and 13 full-context), 2 KV heads and a DFlash-2 drafter of up to 15 tokens, under Apache 2.0 with an attached usage policy. On one RTX PRO 6000 at the maximum 1,048,576 context, NInfer-all 2026-12-26.16 with the WaveCut NVFP4 build and 15 drafts gives one agent 644.8 tok/s mean at 512 tokens, and with 7 drafts the coding task takes 38.83 s mean and the agent task passes 8 of 8 runs; vLLM 0.36.0rc1.dev801 with the Meta NVFP4 checkpoint and NVFP4 DFlash-2 assistant, `--kv-cache-dtype nvfp4_swa_fp8` and 32 slots gives several agents 2,928.2 tok/s total at level 8 (391.3 per agent); on the RTX PRO 5000 the same setups give 594.2 tok/s and 2,668.4 tok/s total (350.1 per agent); on the RTX PRO 4000 the Basalt 0.11.0 STQ-2.50bpw-Attn3.00 build of 13.306 GB gives 340.5 tok/s. Every build scores 60/60 on the fixed set and every winner answers a 1,034,992-token prompt with `7391`. Last changed: 2026-12-27.

- **Status** - final since 2026-12-27: the campaign is closed and the picks are final. Only a new hypothesis that beats the setup of a pick changes that pick
- **Rule for several agents** - the rule of the brief for this model: the highest total tok/s at an agent count where each agent keeps at least half its level-1 per-request speed and at least 50 tok/s per agent. The winner is vLLM NVFP4 at level 8, 2,928.2 tok/s total and 391.3 tok/s per agent. Levels 16 and 32 have higher totals and are excluded only by the half-speed rule: 3,937.2 total at 261.9 per agent and 4,547.0 total at 151.4 per agent; both stay above the 50 tok/s floor and are reported for the Star Colonel's choice
- **One card holds every build** - the plan's several-card rows are not measured: no build needs a second card. The PRO 5000 and PRO 4000 results are separate card results, not a comparison of engines
- **Cards** - RTX PRO 6000 Blackwell Max-Q 96 GB at 300 W (nvidia-smi index 1), RTX PRO 5000 72 GB (index 2), RTX PRO 4000 24 GB at 145 W (index 0), all sm_120. The PRO 4000 is outside the plan's placements for language models; the brief asked for a smaller build there and the Star Colonel decided it
- **Rule for the PRO 4000** - the brief's smaller build of about 13 GB with the drafter and 4-bit KV cache; it had to load at 1,048,576 context and stay within 2 of 60 questions of the BF16 reference
- **Host load** - other projects used the processor during all runs; the 1-minute load average on 64 threads ranged 2.96 to 16.39 across the trials. Speeds measured at different host load are not a proven ranking
- **Temperature** - the speed, quality and near-1M ladders ran at temperature 0 and effort `high`, except Flare, which clamps every request to fixed temperature 1.0, top_p 0.95, top_k 64. Coding runs used the publisher sampling temperature 1.0, top_p 0.95, top_k 64
- **Cooling** - GPU temperature is a measured confound on the 300 W card, about 6 % between a cool and a hot batch. Every accepted server start was cooled: to 56 C or below for NInfer-all and to 50 C for Basalt coding, vLLM batches after batch 1 and long-prompt starts (vLLM batch 1 started at 56 C)

## Pick

| Workload | Setup | Measured here | Target or bar | Section |
|---|---|---|---|---|
| One agent, PRO 6000 | NInfer-all 2026-12-26.16+f52abfe, WaveCut NVFP4 `.ninfer` build, 15 drafts, 1 slot, 1,048,576 context | 644.8 tok/s mean at 512 tokens (602.1 to 669.3, 3 rounds); new text 371.32 on its own fresh prompt and 736.33 on the cooled common fresh prompt | 100 tok/s, reached | [Setup 1](#setup-1---ninfer-all-2026-12-2616f52abfe-nvfp4-ninfer-build-rtx-pro-6000-and-rtx-pro-5000) |
| Several agents, PRO 6000 | vLLM 0.36.0rc1.dev801+g3f73d2829, Meta NVFP4 checkpoint + NVFP4 DFlash-2 assistant, `--kv-cache-dtype nvfp4_swa_fp8`, `VLLM_KV_CACHE_LAYOUT=BLNHC`, `--max-num-seqs 32`, 15 drafts, prefix caching | Level 8: 2,928.2 tok/s total, 391.3 per agent (59.2 % of level 1, 0 of 189 failed). Levels 16 and 32 have higher totals and are excluded only by the half-speed rule: 3,937.2 total (3,882.2 to 3,987.5) / 261.9 per agent, and 4,547.0 total (4,501.0 to 4,592.3) / 151.4 per agent; peak total 4,547.0 at level 32; half-rate point level 8 | highest total at a passing level; brief-rule winner level 8 | [Setup 2](#setup-2---vllm-0360rc1dev801g3f73d2829-nvfp4-checkpoint-and-nvfp4-dflash2-assistant-rtx-pro-6000-and-rtx-pro-5000) |
| Coding work, one agent, PRO 6000 | NInfer-all 2026-12-26.16+f52abfe, WaveCut NVFP4 build, 7 drafts, 1 slot, 1,048,576 context | coding task `qbench_codegen.py`: mean e2e 38.83 s (38.61, 38.63, 39.24), 5 of 5 checks and `stop` in 3 of 3 runs, 7,707 completion tokens, median decode 199.71 tok/s; agent task `jupyterlab-hello-anim` with DeepSeek Harness 0.1.5-rc.1: 8 of 8 runs passed (reward 1, 6 of 6 checks, 162.7 to 222.8 s per run); vLLM BF16 reference 8 of 8, difference 0.00; 4 of 4 tool-call tests | at least 7 of 8 agent-task runs, reached; coding runner-up Basalt MXFP8 `--kv fp16` 54.28 s | [Coding work](#coding-work) |
| One agent, PRO 5000 | NInfer-all 2026-12-26.16+f52abfe, WaveCut NVFP4 build, 15 drafts, 1 slot, 1,048,576 context | 594.2 tok/s mean at 512 tokens (550.5 to 618.0, 3 rounds); new text 257.9 on a fresh prompt; highest total 617.6 at level 2; half-rate point level 4 | 100 tok/s (the brief's target; reached) | [Setup 1](#setup-1---ninfer-all-2026-12-2616f52abfe-nvfp4-ninfer-build-rtx-pro-6000-and-rtx-pro-5000) |
| Several agents, PRO 5000 | vLLM 0.36.0rc1.dev801+g3f73d2829, Meta NVFP4 checkpoint + NVFP4 DFlash-2 assistant, tuned flags, 32 slots, 1,048,576 context | Level 8: 2,668.4 tok/s total, 350.1 per agent (56.4 % of level 1, 0 of 189 failed). Levels 16 and 32 excluded only by the half-speed rule: 3,735.6 total / 239.6 per agent and 4,029.8 total / 131.5 per agent; peak total 4,029.8 at level 32; half-rate point level 8 | highest total at a passing level; brief-rule winner level 8 | [Setup 2](#setup-2---vllm-0360rc1dev801g3f73d2829-nvfp4-checkpoint-and-nvfp4-dflash2-assistant-rtx-pro-6000-and-rtx-pro-5000) |
| Small build, PRO 4000 | Basalt 0.11.0, STQ-2.50bpw-Attn3.00 `.basalt` build of 13.306 GB, `--kv nvfp4`, 1 slot, 1,048,576 context | 340.5 tok/s mean at 512 tokens (295.9 to 387.1, 3 rounds); highest total 389.2 at level 4; half-rate point level 4; 60/60; near-1M prompt answered `7391`; 9,727 MiB VRAM free at ready | loads at 1,048,576 on the 24 GB card and within 2 of 60 questions, met (E01-H14) | [Setup 3](#setup-3---basalt-0110-stq-250bpw-attn300-build-rtx-pro-4000) |
| Smallest build within the allowed quality difference | Basalt 0.11.0, STQ-2.50bpw-Attn3.00 build, 13.306 GB (avg 2.59 bpw) | 13.306 GB (12.39 GiB), 60/60 against the BF16 reference 60/60 (difference 0, bar within 2 of 60); 340.5 tok/s level-1 mean on the PRO 4000; 1,048,576 context; not kept as a replacement for the Basalt MXFP8 build on the PRO 6000 | smallest recorded build within 2 of 60 questions | [Setup 3](#setup-3---basalt-0110-stq-250bpw-attn300-build-rtx-pro-4000) |
| Answer length, single-thread winner | NInfer-all NVFP4, 15 drafts, level 1 | **no proven difference**: fastest mean 256 tokens at 778.7 tok/s, next 192 at 740.5, lead 38.2 tok/s against a round spread of 166.9 tok/s. Means: 128 = 667.7, 192 = 740.5, 256 = 778.7, 512 = 606.6, 768 = 383.2; 0 stopped early | fastest length or no proven difference | [Setup 1](#setup-1---ninfer-all-2026-12-2616f52abfe-nvfp4-ninfer-build-rtx-pro-6000-and-rtx-pro-5000) |
| Answer length, multiagent winner | vLLM NVFP4, tuned flags, level 8, `--max-num-seqs 32` | **384 tokens**: 3,521.9 tok/s total, next 256 at 3,077.0, lead 444.9 tok/s larger than the spread of its rounds (103.8 tok/s). Means: 128 = 2,440.2, 256 = 3,077.0, 384 = 3,521.9, 512 = 2,954.4, 768 = 2,117.7; 0 stopped early | fastest length, lead proven | [Setup 2](#setup-2---vllm-0360rc1dev801g3f73d2829-nvfp4-checkpoint-and-nvfp4-dflash2-assistant-rtx-pro-6000-and-rtx-pro-5000) |
| Highest total without the half-speed limit | vLLM NVFP4, tuned flags, level 32 | PRO 6000: 4,547.0 tok/s total at 32 agents, 151.4 per agent (22.9 % of level 1, above the 50 tok/s floor); PRO 5000: 4,029.8 total, 131.5 per agent | outside the half-speed rule | [Setup 2](#setup-2---vllm-0360rc1dev801g3f73d2829-nvfp4-checkpoint-and-nvfp4-dflash2-assistant-rtx-pro-6000-and-rtx-pro-5000) |
| Quality and longest context | all measured builds | 60/60 on the fixed 60-item set against the BF16 reference 60/60 (difference 0; bar within 2 of 60); 1,048,576 context loaded by vLLM, Basalt, NInfer-all and llama.cpp; a 1,034,992-token prompt answered `7391` by every winner and by the three stage 8 builds tested | within 2 of 60; maximum context loads and answers the near-1M prompt | [Model](#model) |

## Start

Start one server at a time on the PRO 6000; the three winners use ports 8113 and 8110. The full Serve blocks, install steps and flags are in Setups 1 and 2.

```bash
# One agent, PRO 6000: NInfer-all NVFP4, 15 drafts. Setup 1. Port 8113, model name muse-glimmer-1.5-30b
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
exec vendor/ninfer-all-2026-12-26.16/unpacked/ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-f52abfe5bf7b/ninfer-serve \
  models/WaveCut--Muse-Glimmer-1.5-30B-NVFP4-NInfer-all/Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer \
  --model-id muse-glimmer-1.5-30b --host 127.0.0.1 --port 8113 \
  --max-context 1048576 --max-concurrency 1 --kv-dtype fp16 --spec dflash2 --draft-tokens 15 \
  --max-pending-requests 64 --pending-timeout-ms 3600000 --thinking-answer-reserve 0 \
  --request-log-jsonl logs/muse-glimmer-ninfer-single-requests.jsonl
curl -s http://127.0.0.1:8113/v1/models           # ready when it lists context_length 1048576

# Coding work, PRO 6000: the same build, 7 drafts, with the agent-task effort and thinking strip. Setup 1 and Coding work
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
exec vendor/ninfer-all-2026-12-26.16/unpacked/ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-f52abfe5bf7b/ninfer-serve \
  models/WaveCut--Muse-Glimmer-1.5-30B-NVFP4-NInfer-all/Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer \
  --model-id muse-glimmer-1.5-30b --host 127.0.0.1 --port 8113 \
  --max-context 1048576 --max-concurrency 1 --kv-dtype fp16 --spec dflash2 --draft-tokens 7 \
  --max-pending-requests 64 --pending-timeout-ms 3600000 --thinking-answer-reserve 0 \
  --default-reasoning-effort high \
  --chat-template /home/lab/workspace/learning/projects/gpu-benchmark/configs/muse-glimmer-chat-template.jinja \
  --no-preserve-thinking \
  --request-log-jsonl logs/muse-glimmer-coding-ninfer-requests.jsonl

# Several agents, PRO 6000: vLLM NVFP4, 32 slots, nvfp4_swa_fp8 KV. Setup 2. Port 8110, model name muse-glimmer-1.5-30b
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export CUDA_HOME=/usr/local/cuda CC=gcc CXX=g++
export CPATH=$HOME/.cache/pyinc:$CUDA_HOME/include
export LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/lib64/stubs
export PATH=$PWD/.venv-mistral/bin:$CUDA_HOME/bin:$PATH
export VLLM_WSL2_ENABLE_PIN_MEMORY=1 VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_KV_CACHE_LAYOUT=BLNHC
exec .venv-mistral/bin/vllm serve models/meta-models--Muse-Glimmer-1.5-30B-NVFP4 \
  --served-model-name muse-glimmer-1.5-30b --max-model-len 1048576 --max-num-seqs 32 \
  --generation-config auto --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
  --speculative-config '{"method":"dflash","model":"/home/lab/workspace/learning/projects/gpu-benchmark/models/meta-models--Muse-Glimmer-1.5-30B-NVFP4-assistant","num_speculative_tokens":15}' \
  --host 127.0.0.1 --port 8110 --enable-prefix-caching --kv-cache-dtype nvfp4_swa_fp8
curl -s http://127.0.0.1:8110/v1/models           # ready when it answers
```

- **Stop** - press Ctrl+C; NInfer-all exits in about 4 s and vLLM in about 6 s. Check with `nvidia-smi -i 1` that the card is empty
- **Start time** - NInfer-all is ready in about 6 s. vLLM NVFP4 is ready in about 107 to 156 s on the PRO 5000 and 327 s on the PRO 6000 (first-use FlashInfer JIT); the first vLLM BF16 start paid a 643 s FlashInfer `topk` compile and took 766 s
- **One slot for one agent** - NInfer-all, Basalt, Flare and llama.cpp ran one slot in the one-agent profile; levels above 1 in those ladders queue requests and cannot name a multiagent winner. The 32-slot launches are the multiagent evidence
- **Context for several agents** - each request can use up to 1,048,576 tokens and the agents share one KV pool. The vLLM NVFP4 pool holds 16,712,696 tokens, 15.94 full contexts, on the PRO 6000 (10,615,079 tokens, 10.12x, on the PRO 5000); the NInfer-all 32-slot pool holds 1,048,832 tokens, one full context in total

## Results of a campaign

| Result | Record |
|---|---|
| One agent, one card | PRO 6000: NInfer-all NVFP4 15 drafts, 644.8 tok/s mean at 512 tokens (Setup 1). PRO 5000: the same setup 594.2 tok/s (Setup 1). PRO 4000: Basalt STQ-2.50bpw-Attn3.00 340.5 tok/s (Setup 3) |
| One agent, several cards | not measured: one card holds every build, so no build was split over cards (brief: the rows for several cards were not wanted). The PRO 5000 and PRO 4000 numbers are separate card results |
| Several agents, one card | PRO 6000: vLLM NVFP4 tuned, level 8, 2,928.2 tok/s total, 391.3 per agent; levels 16 and 32 higher totals, excluded only by the half-speed rule (Setup 2). PRO 5000: the same setup 2,668.4 total, 350.1 per agent (Setup 2) |
| Several agents, several cards | not measured: one card holds every build (brief: the rows for several cards were not wanted) |
| Answer length | single-thread winner NInfer-all NVFP4: no proven difference (fastest mean 256 tokens at 778.7, lead 38.2 against a spread of 166.9); multiagent winner vLLM NVFP4: fastest 384 tokens at 3,521.9 tok/s total, lead 444.9 larger than the spread 103.8 (Setups 1 and 2) |
| Longest context | 1,048,576 tokens, the trained maximum, loaded by vLLM, Basalt, NInfer-all and llama.cpp at the first valid attempt; a 1,034,992-token prompt answered `7391` on the three tuned winners (NInfer-all draft-15, NInfer-all draft-7, vLLM BF16 tuned) and on the three stage 8 builds tested (vLLM NVFP4, NInfer-all IQ3_XXS, Basalt STQ on the PRO 4000). Flare loaded only 262,144 (fallback) |
| Quality | 60/60 on the fixed 60-item set on the BF16 reference (written first, 2026-12-26T19:04:36Z) and on every measured build: Basalt MXFP8, Flare EXL3 6.0 bpw, NInfer-all NVFP4, llama.cpp BF16, vLLM NVFP4, NInfer-all IQ3_XXS and Basalt STQ-2.50bpw-Attn3.00; difference 0 against the allowed 2 of 60. The set cannot separate them |
| Coding work | `qbench_codegen.py` mean e2e 38.83 s on NInfer-all NVFP4 at 7 drafts (5 of 5 checks in 3 of 3 runs), runner-up Basalt MXFP8 `--kv fp16` 54.28 s. Agent task `jupyterlab-hello-anim` with DeepSeek Harness 0.1.5-rc.1: 8 of 8 runs on NInfer-all NVFP4 draft-7 and 8 of 8 on the vLLM BF16 reference, bar 7 of 8, difference 0.00; tool calls 4 of 4 on both engines (Coding work) |
| Smallest build within the allowed quality difference | Basalt 0.11.0, STQ-2.50bpw-Attn3.00 `.basalt`, 13.306 GB (12.39 GiB), avg 2.59 bpw, 60/60 against the BF16 reference 60/60; loads on the RTX PRO 4000 at 1,048,576 context with `--kv nvfp4`; 340.5 tok/s level-1 mean on the PRO 4000; near-1M prompt answered `7391` (Setup 3) |
| Setups for other purposes | PRO 4000 small build: Basalt STQ-2.50 (Setup 3). Coding runner-up and single-thread runner-up: Basalt MXFP8 420.1 tok/s and 54.28 s (Setup 5). Full-precision reference, also tuning base: vLLM BF16 (Setup 4). Fallback context and fixed temperature 1.0: Flare EXL3 6.0 bpw, 438.3 tok/s at 262,144 only (Setup 6). Screened BF16 GGUF: llama.cpp b13721 202.6 tok/s (Setup 7). Smallest NInfer-all build, not recommended: IQ3_XXS 16.247 GB, 463.9 tok/s (Setup 8) |

## Model

- **Release** - `meta-models/Muse-Glimmer-1.5-30B` at revision `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`, published 2026-12-18; dense 29.6B parameters including a 1.8B ViT-G/14 image encoder; 52 layers (39 sliding-window of 2,048 tokens and 13 full-context layers at indices 3, 7, ..., 51), 32 query heads, 2 KV heads, head_dim 128, hidden 6656, vocabulary 202,048; trained context 1,048,576 tokens; input text, image and video, output text
- **Drafter** - DFlash-2 speculative companion, `DFlash2DraftModel` (Qwen3 base), 5 layers, block size 16, up to 15 drafted tokens. Published variants: BF16 (`meta-models/Muse-Glimmer-1.5-30B-assistant`, 5.544 GB), NVFP4 (`...-NVFP4-assistant`, 1.870 GB), INT4 (`...-INT4-assistant`, 1.750 GB, not used here)
- **Sampling and effort** - publisher temperature 1.0, top_p 0.95, top_k 64; reasoning effort low, medium, high, xhigh, default `xhigh`; every measurement here uses `high`
- **License** - Apache 2.0 with the attached Muse Glimmer 1.5 Usage Policy (`USAGE_POLICY.md`), a usage policy attached to the licence and not a separate licence name
- **Published quality** - Meta card at effort `xhigh`: Artificial Analysis Intelligence Index v5.0.2 34, AA-Briefcase v1.1 1,547, GDP.pdf 26.8, AutomationBench 65.0, Terminal-Bench 4.1 34.9, DeepSWE v1.1 74.1, HLE Diamond 24.7, MMMU Pro 80, OSWorld v2.1 32.1, VideoMME v2 66.0, and quantisation loss against BF16 NVFP4 1.3 % and INT4 2.0 % over 16 benchmarks. Independent Artificial Analysis page (v5.1.1, not mixed with v5.0.2): Intelligence Index 31, output tokens per task 74.5k, output speed 110 tok/s (hardware not named). Context, not measured here. Artificial Analysis page read 2026-12-27 (Intelligence Index v5.1.1, effort xhigh): 31, with AA-Briefcase v1.1 1543, AutomationBench-AA v1.5 54.7%, Terminal-Bench 4.1 34.8%, Terminal-Bench-Science 0.1 18.1%, FrontierCode-AA 2.0 26.2%, FrontierPhysics 1.5%, GDP.pdf v1.1 44.4%, HLE-Diamond 24.7%, MMMU-Pro 80%, MLCR-AA 23.3%, CritPt v2 Hard Subset 38.5%, AA-Omniscience v1.1 accuracy 20.90% and non-hallucination rate 66.08%.
- **NAS archive** - `/mnt/nas-shared/models/WaveCut--Muse-Glimmer-1.5-30B-NVFP4-NInfer-all/` (flat 5 files, 19,305,494,646 B, sidecar `WaveCut--Muse-Glimmer-1.5-30B-NVFP4-NInfer-all.md` beside it; copied and verified by size and first and last 64 MiB sha256 on 2026-12-27)
- **Storage** - the campaign-created model builds (all 15 rows of the Model table below), `vendor/ninfer-all-2026-12-26.16`, `vendor/basalt-src-0.11.0`, `vendor/basalt-0.11.0/basalt-v0.11.0-linux-x64/.venv`, `vendor/hyperflare-recipes-e9ca40c4`, `build/cuda13-toolkit`, `build/llama-cpp-b13721`, `models/Muse-Glimmer-1.5-30B-MXFP8.basalt` and `models/Muse-Glimmer-1.5-30B-EXL3-6.0bpw-flare-core` were removed at the close; the shared engines `.venv-mistral`, `.venv-serve`, `vendor/basalt-0.11.0`, `vendor/flare-0.7.11` and `vendor/llama.cpp` remain

Local model directories and builds of this campaign (`models/`), with the status of each:

| Local path | Build, repo and revision | Size | Status |
|---|---|---:|---|
| `models/WaveCut--Muse-Glimmer-1.5-30B-NVFP4-NInfer-all/` | NVFP4 `.ninfer` v4, text + vision + DFlash2, `WaveCut/Muse-Glimmer-1.5-30B-NVFP4-NInfer-all` revision `a777cced6ecaf8f33b2eed3ed2811c94d564b5f0`; file sha256 `8233f24ad7c3e6c3572f78cb4946a2f8f8c2b12426ab5721e39ef08fc0de86da` | 19,305,494,646 B tree; file 19,305,465,860 B (17.98 GiB) | winner for one agent and coding on the PRO 6000, one agent on the PRO 5000; Setup 1 |
| `models/meta-models--Muse-Glimmer-1.5-30B/` | BF16 weights, `meta-models/Muse-Glimmer-1.5-30B` revision `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` | 59,581,842,047 B (59.582 GB) | BF16 reference and vLLM BF16 base; Setup 4; source of the Basalt MXFP8 pack |
| `models/meta-models--Muse-Glimmer-1.5-30B-assistant/` | BF16 DFlash-2 drafter, revision `f8417c127ef82fd30337acd210ea2a89c9f9f65c` | 5,544,365,263 B (5.544 GB) | vLLM BF16 drafter; Setup 4 |
| `models/meta-models--Muse-Glimmer-1.5-30B-NVFP4/` | ModelOpt NVFP4, revision `10be8b0abc62ea899ac715f7d9ad29517b203604` | 17,430,148,363 B (17.430 GB); 19.300 GB with the assistant | vLLM NVFP4 checkpoint; Setup 2 (multiagent winner); vision source for the MXFP8 pack |
| `models/meta-models--Muse-Glimmer-1.5-30B-NVFP4-assistant/` | QAT `W4A16_NVFP4` DFlash-2 drafter, revision `29586efd3008f8df8f0c6fd573ec283e3cd85e43` | 1,870,271,176 B (1.870 GB) | vLLM NVFP4 drafter (Setup 2); copied to the EXL3 6.0 bpw folder as the Flare QAT assistant (Setup 6); drafter source for the MXFP8 pack |
| `models/Muse-Glimmer-1.5-30B-MXFP8.basalt` | Basalt MXFP8 8-bit pack made here from Meta BF16 + NVFP4 assistant + NVFP4 vision by the Basalt v0.11.0 converter; pack sha256 `e28fd4b89b136c7eb07b4c4d2e32a92398963013287226df6a4729bd1e395c8a` | 32,362,396,252 B (30.14 GiB), one file | Setup 5; single-thread and coding runner-up; built here and verified byte for byte against the three inputs |
| `models/florian862-art--Muse-Glimmer-1.5-30B-STQ-Basalt/` | STQ-2.50bpw-Attn3.00 `.basalt` (avg 2.59 bpw), `florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt` revision `096ff30a3aaa20442b585d613026d3c4b778af8f`, with `.sha256` sidecar; sha256 `fcd33cf49ad1472da038bfe1ac203a44bf8358accbc50c67899dd73b681071ea` | 13,305,826,627 B (12.39 GiB) + 115 B sidecar (13.306 GB) | Setup 3; PRO 4000 result and smallest build within the allowed difference; not kept as the Basalt setup on the PRO 6000 |
| `models/aktor-lab--Muse-Glimmer-1.5-30B-EXL3-6.0bpw/` | EXL3 6.0 bpw checkpoint, `aktor-lab/Muse-Glimmer-1.5-30B-EXL3-6.0bpw` revision `0ff3b11e75735b280928558c74921d5700ae1c86`; with `assistant/` copied from the NVFP4 assistant | 24,154,213,064 B (24.154 GB) | Setup 6 export source; the core is exported from it |
| `models/aktor-lab--Muse-Glimmer-1.5-30B-assistant-EXL3-6.0bpw/` | assistant EXL3 6.0 bpw, `aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-6.0bpw` revision `69084cda25ea3de1cf8649f407389d990fd518ea` | 2,350,786,917 B | downloaded; no Flare export exists for it; not used |
| `models/Muse-Glimmer-1.5-30B-EXL3-6.0bpw-flare-core/` | exported `gb202-tp1` Flare core from the EXL3 6.0 bpw checkpoint + QAT NVFP4 assistant (32-concurrency core) | 23G | Setup 6 serve core; fallback context 262,144 only |
| `models/ggml-org--Muse-Glimmer-1.5-30B-GGUF/` | BF16 GGUF + BF16 dflash + BF16 mmproj, `ggml-org/Muse-Glimmer-1.5-30B-GGUF` revision `4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa` | 65,136,407,456 B (65.136 GB) | Setup 7 |
| `models/WaveCut--Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS-NInfer-all/` | GSQ-RCO IQ3_XXS `.ninfer` v4, `WaveCut/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS-NInfer-all` revision `70a30cd0a4e0eedb0fee648f10e711406ca8325f`; sha256 `1c2cea0eead6504132977a87a3b590169eb43bc32b1cbdb8afe90854c75494f5` | 16,248,055,746 B tree; file 16,247,476,992 B (15.13 GiB) | Setup 8; measured, not recommended |
| `models/aktor-lab--Muse-Glimmer-1.5-30B-EXL3-4.0bpw/` | EXL3 4.0 bpw, `aktor-lab/Muse-Glimmer-1.5-30B-EXL3-4.0bpw` revision `6c8e10a5c7f57d1195f5384464db80d64c343005` | 17,863,281,349 B | stage 8 candidate; not exported or tested |
| `models/jesdga--Muse-Glimmer-1.5-Basalt/` | Basalt NVFP4 pack (Meta NVFP4 bits), `jesdga/Muse-Glimmer-1.5-Basalt` revision `cc9927ff66a17699b784c3840ca2537e61a841d3` | 19,310,777,195 B | stage 8 candidate; not tested |
| `models/meta-models--Muse-Glimmer-1.5-30B-GGUF/` | INT4-Q4_K GGUF + INT4 dflash + INT4 mmproj, `meta-models/Muse-Glimmer-1.5-30B-GGUF` revision `916bf4e6737f6e99751310a7d4c569f21da516aa` | 19,234,583,264 B | stage 8 candidate; not tested |

Copy the WaveCut NVFP4 build from the NAS, download the other builds at their pinned revisions and recreate the Basalt engine environment:

```bash
cp -r /mnt/nas-shared/models/WaveCut--Muse-Glimmer-1.5-30B-NVFP4-NInfer-all models/
hf download meta-models/Muse-Glimmer-1.5-30B --revision 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa --local-dir models/meta-models--Muse-Glimmer-1.5-30B
hf download meta-models/Muse-Glimmer-1.5-30B-assistant --revision f8417c127ef82fd30337acd210ea2a89c9f9f65c --local-dir models/meta-models--Muse-Glimmer-1.5-30B-assistant
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --revision 10be8b0abc62ea899ac715f7d9ad29517b203604 --local-dir models/meta-models--Muse-Glimmer-1.5-30B-NVFP4
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --revision 29586efd3008f8df8f0c6fd573ec283e3cd85e43 --local-dir models/meta-models--Muse-Glimmer-1.5-30B-NVFP4-assistant
hf download florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt.sha256 --revision 096ff30a3aaa20442b585d613026d3c4b778af8f --local-dir models/florian862-art--Muse-Glimmer-1.5-30B-STQ-Basalt
hf download aktor-lab/Muse-Glimmer-1.5-30B-EXL3-6.0bpw --revision 0ff3b11e75735b280928558c74921d5700ae1c86 --local-dir models/aktor-lab--Muse-Glimmer-1.5-30B-EXL3-6.0bpw
hf download ggml-org/Muse-Glimmer-1.5-30B-GGUF Muse-Glimmer-1.5-30B-BF16.gguf dflash-Muse-Glimmer-1.5-30B-BF16.gguf mmproj-Muse-Glimmer-1.5-30B-BF16.gguf --revision 4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa --local-dir models/ggml-org--Muse-Glimmer-1.5-30B-GGUF
hf download WaveCut/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS-NInfer-all --revision 70a30cd0a4e0eedb0fee648f10e711406ca8325f --local-dir models/WaveCut--Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS-NInfer-all
# WaveCut NVFP4 build without the NAS
hf download WaveCut/Muse-Glimmer-1.5-30B-NVFP4-NInfer-all --revision a777cced6ecaf8f33b2eed3ed2811c94d564b5f0 --local-dir models/WaveCut--Muse-Glimmer-1.5-30B-NVFP4-NInfer-all
(cd /home/lab/workspace/learning/projects/gpu-benchmark/vendor/basalt-0.11.0/basalt-v0.11.0-linux-x64 && env -u VIRTUAL_ENV uv sync)
```

The MXFP8 pack and the Flare core are rebuilt by Setups 5 and 6; the three untested stage 8 candidates (`models/aktor-lab--Muse-Glimmer-1.5-30B-EXL3-4.0bpw`, `models/jesdga--Muse-Glimmer-1.5-Basalt` and `models/meta-models--Muse-Glimmer-1.5-30B-GGUF`) are not needed by any Serve block.

Engines, environments and build products used by the Serve sections:

| Local path | Product and version | Role |
|---|---|---|
| `vendor/ninfer-all-2026-12-26.16/` | NInfer-all release `2026-12-26.16`, commit `f52abfe5bf7bf7d0b64abf6acf6941daceb8c399`, asset `ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-f52abfe5bf7b.tar.zst.001`, sha256 `4367e13ac6556837f867d9e6d38f1aaf49c88e7d3ee806007bdfca9f4894b502`, CUDA 13.4 (nvcc 13.4.92), architectures 75 80 86 89 120a; binary prints `ninfer-serve 2026-12-26.16+f52abfe` | Setups 1 and 8 |
| `.venv-mistral/` | vLLM `0.36.0rc1.dev801+g3f73d2829` with CPython 3.12.13, torch 2.14.0+cu130, flashinfer-python 0.7.7; made by `make mistral_environment` (extra `mistral`); shared with the Mistral 5 Nano recipe | Setups 2 and 4, and the agent task |
| `vendor/basalt-0.11.0/` | Basalt 0.11.0 (commit `14a54d7236`), archive `basalt-v0.11.0-linux-x64.tar.gz` sha256 `393250d0c20e77e64867fb1edc11b9703d5d31d4ea129343b500070515854fdc`; binary at `vendor/basalt-0.11.0/basalt-v0.11.0-linux-x64/bin/basalt`; shared with the Mistral 5 Nano recipe | Setups 3 and 5 |
| `vendor/basalt-src-0.11.0/` | Basalt v0.11.0 source at tag `v0.11.0` (commit `14a54d72362ff3c92d15acc19fd3054cf20bc3b6`); the release archive omits `tools/convert/` | MXFP8 pack conversion for Setup 5 |
| `vendor/flare-0.7.11/` | Flare (Hyperflare) 0.7.11, archive `flare-linux-amd64.tgz` sha256 `42e323ca5b16674594d5176591e958c3f06c912770968f8cae5d0484741f4a03`, WSL2 helper `vendor/flare-0.7.11/flare-va-guard.so` (LD_PRELOAD), local development publisher key `68631a6d7b7d06e7380c461b48107d5df6290055ee0ecfb0bf9577fb787aaf37`, namespace `local-development`; shared with the Mistral 5 Nano recipe | Setup 6 |
| `vendor/hyperflare-recipes-e9ca40c4/` | `aktor-lab/hyperflare-recipes` at commit `e9ca40c454a276d729d84a7e2e9efbc5c46a74b1` with `ignition` and `flare-heliopause` from `NVIDIA/hyperflare-inference` main `4264e26a`, torch 2.14.1+cu132, triton 3.8.0, flashinfer-python pinned to `local-inference-lab/flashinfer@98971d932b0a`; 7.5G | Setup 6 export environment |
| `vendor/llama.cpp/` | llama.cpp source checkout at tag `b13721` (commit `9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe`); pre-existing checkout, source of the build; shared with other recipes | Setup 7 |
| `build/cuda13-toolkit/` | copy of the `.venv-serve` CUDA 13.0.88 wheel tree with unversioned `.so` links, `lib64`, `stubs/libcuda.so` and `nvml.h` for the llama.cpp build; `.venv-serve` unchanged; 2.0G | Setup 7 build toolchain |
| `build/llama-cpp-b13721/` | llama.cpp b13721 CUDA build (`bin/llama-server`); `GGML_CUDA=ON`, `GGML_CUDA_FA_ALL_QUANTS=ON`, `CMAKE_CUDA_ARCHITECTURES='89-real;120'`, `LLAMA_CURL=OFF`; 513M | Setup 7 |

### Quality

Questions of `src/scripts/quality_items.jsonl` at effort `high` with an output limit of 8,192 tokens. Every build has 60 of 60. The BF16 reference is the vLLM BF16 run, quality CSV written first at 2026-12-26T19:04:36Z before the other builds were scored. A score of 100 % cannot show a small difference between builds.

| Setup | Build | Card | Questions at the same time | Correct | Longest answer |
|---|---|---|---:|---:|---:|
| vLLM 0.36.0rc1.dev801, BF16 reference | Meta BF16 + BF16 assistant | PRO 6000 | 1 | 60 of 60 | 1,010 completion tokens (280 to 1,010) |
| Basalt 0.11.0 | MXFP8 8-bit pack | PRO 6000 | 1 | 60 of 60 | 1,442 completion tokens (258 to 1,442) |
| NInfer-all 2026-12-26.16 | WaveCut NVFP4 | PRO 6000 | 1 | 60 of 60 | 1,160 completion tokens (254 to 1,160; 28,560 in total) |
| llama.cpp b13721 | Meta BF16 GGUF | PRO 6000 | 1 | 60 of 60 | 939 completion tokens (254 to 939) |
| Flare 0.7.11 | EXL3 6.0 bpw + QAT NVFP4 assistant, fixed temperature 1.0 | PRO 6000 | 1 | 60 of 60 | 1,604 completion tokens (242 to 1,604) |
| vLLM 0.36.0rc1.dev801 | Meta NVFP4 + NVFP4 assistant, `nvfp4_swa_fp8` KV, 32 slots | PRO 6000 | 1 | 60 of 60 | 1,011 completion tokens (292 to 1,011) |
| NInfer-all 2026-12-26.16 | GSQ-RCO IQ3_XXS | PRO 6000 | 1 | 60 of 60 | 1,000 completion tokens (279 to 1,000) |
| Basalt 0.11.0 | STQ-2.50bpw-Attn3.00, `--kv nvfp4` | PRO 4000 | 1 | 60 of 60 | 892 completion tokens (231 to 892) |

- **No separate run with tuned flags** - quality is the build's screen run; no quality run under the tuned flags exists. The set cannot separate the builds; the agent task of stage 10 was the tie-breaker for the coding setup, and both builds passed 8 of 8
- **Flare** - quality ran at fixed temperature 1.0, the BF16 reference at temperature 0

### Prompt near 1M tokens

Every winner and every stage 8 build tested answered `7391` correctly to a prompt of 1,034,992 tokens (57,490 filler repetitions, 5,001,715 characters, needle at the start, question at the end). The three tuned winners ran in stage 9; the three stage 8 builds with their stage 8 checks.

| Setup | Card | Prompt tokens | Answer | First token | Completion tokens | Wall | Decode | Prefill | Quality |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| NInfer-all NVFP4, draft 15 (single-thread winner) | PRO 6000 | 1,034,992 | `7391` | 1,059.439 s | 643 | 1,091.315 s | 20.14 tok/s | 971.41 tok/s (server timings) | 60/60 |
| NInfer-all NVFP4, draft 7 (coding winner) | PRO 6000 | 1,034,992 | `7391` | 1,064.032 s | 687 | 1,091.282 s | 25.17 tok/s | 967.1 tok/s (server timings) | 60/60 |
| vLLM BF16 tuned (multiagent control) | PRO 6000 | 1,034,992 | `7391` | 757.982 s | 327 | 763.731 s | 56.71 tok/s | 1,365.46 tok/s (prompt tokens / TTFT) | 60/60 |
| vLLM NVFP4 tuned (multiagent winner) | PRO 6000 | 1,034,992 | `7391` | 622.265 s | 338 (326 reasoning) | 625.874 s | 93.37 tok/s | 1,663.27 tok/s | 60/60 |
| NInfer-all IQ3_XXS, draft 15 | PRO 6000 | 1,034,992 | `7391` | 1,234.327 s | 580 (569 reasoning) | 1,263.868 s | 19.6 tok/s | 833.7 tok/s (server timings) | 60/60 |
| Basalt STQ-2.50bpw-Attn3.00, `--kv nvfp4` | PRO 4000 | 1,034,992 | `7391` | 1,681.596 s | 474 (463 reasoning) | 1,708.335 s | 17.69 tok/s | 615.8 tok/s (server timings) | 60/60 |

- **Method** - `src/scripts/run_context_1m.py --context 1048576`, one streamed request at temperature 0, `max_tokens` 8,192, one server start per profile, cooled first. All `finish_reason` stop and `answer_has_needle` true
- **vLLM** - reports no `timings`; prefill is `prompt_tokens / TTFT` and decode `(completion_tokens - 1) / (wall - TTFT)`
- **NInfer-all two winners** - share one build and differ only in the draft window; their first-token times differ by 4.6 s and prefill by 0.4 %
- **Not measured** - near-1M prompt on the PRO 5000, on Basalt MXFP8 and llama.cpp; Flare cannot load above 262,144

## Coding work

This section gives the coding task and the agent task for the coding winner (NInfer-all NVFP4 at 7 drafts, one slot) and the BF16 reference (vLLM BF16). Both use one RTX PRO 6000 and 1,048,576 server context; the agent task runs at 262,144 context.

- **Coding winner** - NInfer-all 2026-12-26.16+f52abfe with the WaveCut NVFP4 build and the screen one-agent launch unchanged (`--kv-dtype fp16 --spec dflash2 --draft-tokens 7`). Confirmed mean e2e 38.83 s, 5 of 5 checks and `stop` in 3 of 3 runs, 7,707 completion tokens, median decode 199.71 tok/s
- **Runner-up** - Basalt 0.11.0 MXFP8 with `--kv fp16 --spec 16`: 54.28 s mean e2e (53.92, 54.13, 54.77), 8,310 completion tokens, 5 of 5 checks and `stop`
- **Output limit** - `qbench_codegen.py` sends 32,768 tokens; the largest answer in the coding task was 15,775 tokens. The agent task caps each request at 65,536 tokens
- **Sampling and effort** - temperature 1.0, top_p 0.95, top_k 64, effort `high`, 1,048,576 context for the coding task; the agent task at 262,144 context
- **Date condition** - the chat template renders `current_date = strftime_now('%Y-%m-%d')`, so the same prompt, sampling and seed 1 gave different answer lengths on 2026-12-26 (screen) and 2026-12-27 (tuning): Basalt 10,408 against 15,775 completion tokens, NInfer-all 14,599 against 7,707. All tuning comparisons are same-day and control-bracketed; the screen times (74.8 s and 83.9 s) set the engine scope only and are not compared with the tuning runs
- **Not measured** - the agent task on any setup except NInfer-all NVFP4 draft-7 and vLLM BF16; Claude Code through a start script; effort `low` and `max`; vision and video

Coding task `src/scripts/qbench_codegen.py`, effort `high`, temperature 1.0, top_p 0.95, top_k 64, seed 1, output limit 32,768, 1,048,576 context. Screen runs are 2026-12-26, one server per engine; tuning runs are 2026-12-27. All runs have 5 of 5 checks and finish `stop`;

| Setup | Card | Runs | Completion tokens | Decode tok/s | e2e per run | Mean e2e |
|---|---|---|---:|---|---|---:|
| NInfer-all NVFP4, 7 drafts (winner), confirmed 2026-12-27 | PRO 6000 | 3 runs, seed 1 each, one after another | 7,707 each | 206.0 / 199.7 / 196.6 | 38.61 / 38.63 / 39.24 s | **38.83 s** |
| Basalt 0.11.0 MXFP8, `--kv fp16` (runner-up), 2026-12-27 | PRO 6000 | one after another | 8,310 each | 160.0 / 154.0 / 152.0 | 53.92 / 54.13 / 54.77 s | **54.28 s** |
| NInfer-all NVFP4, 7 drafts, screen | PRO 6000 | one after another | 14,599 each | 175.5 / 174.5 / 175.0 | 84.6 / 83.7 / 83.4 s | 83.9 s |
| Basalt 0.11.0 MXFP8, `--kv int8`, screen | PRO 6000 | one after another | 10,408 each | 141.2 / 140.1 / 141.0 | 76.0 / 74.4 / 73.9 s | 74.8 s |
| Flare 0.7.11, EXL3 6.0 bpw, screen (fallback 262,144) | PRO 6000 | one after another | 8,786 each | 180.4 / 179.1 / 178.6 | 51.68 / 49.09 / 49.22 s | 50.0 s |
| vLLM BF16 reference, screen | PRO 6000 | one after another | 9,309 / 9,041 / 9,041 | 86.8 / 73.7 / 73.8 | 109.4 / 122.9 / 122.7 s | 118.3 s |
| vLLM NVFP4, tuned, no coding run | PRO 6000 | not measured | - | - | - | - |
| llama.cpp b13721, BF16 GGUF, screen | PRO 6000 | one after another | 13,035 / 10,053 / 10,053 | 71.7 / 69.9 / 70.0 | 185.0 / 144.7 / 144.1 s | 157.9 s |
| NInfer-all IQ3_XXS, 7 drafts, 2026-12-27 | PRO 6000 | one after another | 9,680 each | 155.6 / 150.9 / 150.8 | 64.85 / 64.21 / 64.24 s | 64.43 s |

- **Not a proven ranking across dates** - screen runs were 2026-12-26 and tuning runs 2026-12-27; the date condition changed every answer. The tuning winner and runner-up were measured within the same day against controls
- **NInfer-all control and final** - selected mean 38.87 s and neighbour batch 38.82 s, confirmed 38.83 s; probe and warm-up passed; 0 failed; prompt 8,739 tokens; runs 2 and 3 prefix cache warm (cached 8,736)
- **Basalt final** - the `--kv fp16` run is recorded; Basalt is not the profile winner, so no separate confirmed run was made
- **NInfer-all IQ3_XXS** - 64.43 s against the NVFP4 control 38.83 s, +25.61 s (+65.9 % slower); decode median 150.86 against 199.71 tok/s (-24.5 %); completion 9,680 against 7,707 (+25.6 %); 5 of 5 checks and `stop` in both
- **What the checks cover** - five checks read the content of the files; they do not build the extension. The agent task builds it

### Long-prompt wait

Final setup of each engine, one server start each, cooled to 50 C or below; a 64,144-token prompt sent twice (63,993 offline tokens plus 151 template tokens) at temperature 0, effort `high`, `max_tokens` 16:

| Engine (final setup) | Run | Prompt tokens | Cached prompt tokens | Stream TTFT | Total | Prefill |
|---|---|---:|---:|---:|---:|---:|
| NInfer-all NVFP4, 7 drafts | cold | 64,144 | 0 | 10.42 s | 10.45 s | 6.19k tok/s |
| NInfer-all NVFP4, 7 drafts | warm | 64,144 | 64,141 | 0.07 s | 0.10 s | cached |
| Basalt MXFP8, `--kv fp16 --spec 16` | cold | 64,144 | 0 | 15.90 s | 15.95 s | 4,067 tok/s |
| Basalt MXFP8, `--kv fp16 --spec 16` | warm | 64,144 | 64,142 | 0.15 s | 0.30 s | cached |

- **Result** - NInfer-all cold first-token wait is 5.5 s shorter than Basalt; warm, both are cached and the wait is 0.07 s against 0.15 s

### Agent task

The agent is DeepSeek Harness 0.1.5-rc.1 (headless profile with the goal-round patch, offline tarball), task `jupyterlab-hello-anim`: a JupyterLab extension, a run passes with reward 1 when 6 of 6 checks pass, one check is the build. 2026-12-27, context 262,144, effort `high`, temperature 1.0, max output 65,536 tokens per request, agent timeout 3,600 s, 8 runs per engine, bar 7 of 8 (E01-H13):

| Run | NInfer-all NVFP4 draft-7 reward / checks / wall | vLLM BF16 reward / checks / wall | vLLM requests / generated tokens / decode |
|---:|---|---|---|
| 1 | 1 / 6 of 6 / 188.3 s | 1 / 6 of 6 / 204.3 s | 41 / 11,663 / 114.29 tok/s |
| 2 | 1 / 6 of 6 / 222.8 s | 1 / 6 of 6 / 225.2 s | 48 / 13,048 / 103.38 tok/s |
| 3 | 1 / 6 of 6 / 167.4 s | 1 / 6 of 6 / 259.0 s | 66 / 16,432 / 114.26 tok/s |
| 4 | 1 / 6 of 6 / 197.3 s | 1 / 6 of 6 / 254.1 s | 54 / 14,710 / 102.13 tok/s |
| 5 | 1 / 6 of 6 / 208.6 s | 1 / 6 of 6 / 218.6 s | 42 / 12,465 / 103.09 tok/s |
| 6 | 1 / 6 of 6 / 205.8 s | 1 / 6 of 6 / 239.4 s | 56 / 14,159 / 111.03 tok/s |
| 7 | 1 / 6 of 6 / 162.7 s | 1 / 6 of 6 / 222.4 s | 52 / 13,489 / 111.64 tok/s |
| 8 | 1 / 6 of 6 / 177.7 s | 1 / 6 of 6 / 243.8 s | 54 / 14,263 / 105.32 tok/s |

- **Result** - NInfer-all NVFP4 draft-7: 8 of 8 runs, pass rate 1.00, bar 7 of 8 met. vLLM BF16 reference: 8 of 8 runs, pass rate 1.00. Difference against the reference: 0.00 (0 of 8 runs). Every trial on both engines scored reward 1 with all 6 checks true (`build_ok`, `package_json_valid`, `pyproject_toml`, `index_ts_plugin`, `css_keyframes`, `reduced_motion`)
- **NInfer-all engine-side counts** - 450 requests, all HTTP 200; 22,875,357 prompt tokens, 22,467,654 cached; 133,881 generated tokens; 177.67 decode tok/s overall; 532 tool calls parsed; largest prompt 87,583 tokens. The result JSON reports 0 requests and 0 tokens and null decode because `qbench_agent.py` reads `vllm:*` counters while NInfer `/metrics` exposes `llamacpp:*`
- **vLLM BF16 counts** - 413 requests, all HTTP 200; 20,605,905 prompt tokens, 20,086,720 cached; 110,229 generated tokens; decode median 108.18 tok/s
- **Harness settings** (all `verified-local`, read in the installed code or measured on the live server). Effort high: NInfer `--default-reasoning-effort high`; vLLM `--default-chat-template-kwargs '{"reasoning_effort":"high","preserve_thinking":false}'`. History: pi-ai `openai-completions` replays earlier thinking in the field the engine streamed (`reasoning_content` on NInfer, `reasoning` on vLLM); the route declares no `reasoningEfforts`, so no `reasoning_effort` field is sent. Strip: the campaign chat template removes earlier thinking before the last user message and keeps the active tool loop (earlier request 184 tokens with and without thinking; active loop keeps 30 more tokens on both engines). NInfer native `--preserve-thinking` alone does not strip Muse Glimmer reasoning; the template plus `--no-preserve-thinking` is required. Parser: NInfer built-in; vLLM `--reasoning-parser muse_glimmer --tool-call-parser muse_glimmer --enable-auto-tool-choice`. Sampling: temperature 1.0 written by `src/scripts/openai_relay.py`, top_p 0.95 and top_k 64 from the server defaults; no thinking budget flag; only output limit 65,536
- **Chat template** - the model's `chat_template.jinja` (sha256 `ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3`) with four changes (copy sha256 `cf102f6fe9809416ee74122bb592ac3372c2a1c431aba21b1650a68084dea118`): add `{%- set preserve_thinking = preserve_thinking | default(true) -%}` after line 3; after the leading-instructions block scan `ns.rest` for the last `user` index into `lnu.idx` (default -1); in the assistant branch use `raw_reasoning = message.get('reasoning_content') or message.get('reasoning')`, `keep_reasoning = preserve_thinking or loop.index0 > lnu.idx`, `reasoning = raw_reasoning if keep_reasoning else none`; keep the empty-assistant guard on `not raw_reasoning`. The copy is kept at `configs/muse-glimmer-chat-template.jinja`
- **Screenshots off** - `UV_OFFLINE=1`; screenshots are not part of the reward and failed offline in every trial
- **Scope** - one task, 8 runs per engine; both builds scored 8 of 8, so the task does not separate them at the bar

Install once (harness and task image):

```bash
mkdir -p tmp/agent-bench/dsh && cd tmp/agent-bench/dsh && echo '{"private":true}' > package.json
npm install --ignore-scripts --save-exact @deepseek-ai/dsh@0.1.5-rc.1
python3 ../../../src/scripts/dsh_headless_goal_patch.py .   # the goal-round patch used for headless runs
tar czf dsh-0.1.5-rc.1-offline.tgz package.json package-lock.json node_modules && cd -
DOCKER_BUILDKIT=0 docker build -t hb__gpu-benchmark-jupyterlab-hello-anim src/scripts/codegen_task/harbor/jupyterlab-hello-anim/environment
```

One trial runs through `src/scripts/qbench_agent.py` with the task container on a network without internet and a forwarder that reaches `src/scripts/openai_relay.py` on this computer. Start the server with the coding command in Setup 1, then from the project root:

```bash
# URL = model server (NInfer-all 8113, vLLM BF16 8110). Run from the project root, one trial at a time
TOKEN=tmp/muse-glimmer-agent/relay.token
mkdir -p tmp/muse-glimmer-agent/jobs tmp/muse-glimmer-agent/results
[ -s $TOKEN ] || (umask 077; openssl rand -hex 32 > $TOKEN)
export RELAY_TOKEN=$(cat "$TOKEN")
HOST=$(ip -4 -o addr show eth1 | awk '{split($4,a,"/"); print a[1]}')
trap 'kill $(jobs -p); docker rm -f hb-muse-forwarder; docker network rm hb-muse-offline' EXIT
docker network create --internal hb-muse-offline
docker run -d --name hb-muse-forwarder --entrypoint node hb__gpu-benchmark-jupyterlab-hello-anim -e \
  "const n=require('net');n.createServer(c=>{const u=n.connect(8093,'$HOST');c.on('error',()=>u.destroy());u.on('error',()=>c.destroy());c.pipe(u).pipe(c)}).listen(8093)"
docker network connect hb-muse-offline hb-muse-forwarder
FWD=$(docker inspect hb-muse-forwarder --format '{{(index .NetworkSettings.Networks "hb-muse-offline").IPAddress}}')
python3 -u src/scripts/openai_relay.py --listen "$HOST:8093" --upstream http://127.0.0.1:8113 --token-env RELAY_TOKEN --temperature 1.0 \
  --log logs/muse-glimmer-coding-relay-ninfer.jsonl >> logs/muse-glimmer-coding-relay-ninfer.log 2>&1 &
sleep 1
UV_OFFLINE=1 HARBOR_DOCKER_NETWORK=hb-muse-offline .venv/bin/python src/scripts/qbench_agent.py --agent dsh \
  --url http://127.0.0.1:8113 --agent-url "http://$FWD:8093" --model muse-glimmer-1.5-30b \
  --task src/scripts/codegen_task/harbor/jupyterlab-hello-anim \
  --agent-timeout 3600 --max-output 65536 --context 262144 --temperature 1.0 --repeats 8 \
  --jobs-dir tmp/muse-glimmer-agent/jobs --out tmp/muse-glimmer-agent/results/agent-ninfer-nvfp4.json \
  --label muse-glimmer-ninfer-nvfp4-hello-anim
```

- **State of these commands** - the measured runs used the campaign copy of the task and a Python environment made by hand; the script pattern above matches `src/scripts/qbench_agent.py` and `coding-settings.md` but the exact command was not rerun in this simplified form. The full install, gate and relay records are in `logs/muse-glimmer-coding-*.log` and the campaign report
- **Token counts** - the relay log `logs/muse-glimmer-coding-relay-ninfer.jsonl` has 450 lines and `logs/muse-glimmer-coding-relay-bf16.jsonl` has 413 lines; every line HTTP 200

### Tool calls

Tests of the coding winner on the OpenAI route: NInfer-all NVFP4 draft-7 and vLLM BF16 both return valid tool calls in each form. Servers' default sampling (1.0, 0.95, 64), effort high, `max_tokens` 65,536, E01-H13 block (2026-12-27):

| Test | NInfer-all NVFP4 draft-7 | vLLM BF16 |
|---|---|---|
| One tool | passed, `get_weather {"city":"Warsaw"}`, `finish_reason tool_calls` | passed, `get_weather {"city": "Warsaw"}`, `finish_reason tool_calls` |
| Two tools in one reply | passed, `get_weather {"city":"Warsaw"}` and `get_time {"city":"Tokyo"}`, distinct ids | passed, the same two calls with distinct ids |
| Round with the tool result | passed, answer uses the result (`The weather in Warsaw is 12 C, light rain.`), `finish_reason stop` | passed, answer uses the result (`**12°C with light rain**`), `finish_reason stop` |
| Streamed call | passed, one `tool_calls` delta with the full arguments, `finish_reason tool_calls`, usage chunk | passed, one `tool_calls` delta with the full arguments, `finish_reason tool_calls`, usage chunk |

- **One call per message** - the template says the model emits one tool call per message; both parsers returned both calls of the two-tool test in one `message.tool_calls` array with distinct ids, and no call arrived as text in any test
- **Not tested** - the Anthropic Messages route on either engine

## Measurement method

This section states how the speed tables were made, so that a repeat gives comparable numbers.

- **Request** - `src/scripts/bench_saturation.py`, 512 output tokens, temperature 0, effort `high`, one discarded 512-token warm-up on a different prompt, two arithmetic probes (`4` and `2468`) before each server start; the exception is IQ3_XXS session A (Setup 8), where the warm-up command failed and the two probes served as the warm-up substitute. 0 failed requests and full 512-token replies in every ladder
- **Levels** - 1, 2, 4, 8, 16, 32, three rounds each (189 requests), timeout 3,600. The one-slot launches of NInfer-all, Basalt, Flare and llama.cpp queue requests above level 1; their 32-slot launch is the multiagent evidence
- **Total and per agent** - means of the rounds; ranges are the lowest and highest round; the one-agent score is the level-1 mean at 512 tokens; the half-rate point is the largest tested level whose per-request mean is at least half the level-1 mean. The brief's multiagent rule is stricter: a level passes when each agent keeps at least half its level-1 per-request speed and at least 50 tok/s
- **New-text check** - after every confirmed ladder a fresh prompt never sent before was measured; the own-prompt after-ladder readings were more than 10 % below the ladder mean (NInfer-all -42.4 %, Basalt -29.3 %), so ranking uses the fresh-prompt readings; the cooled common-prompt cross-check readings were +14.2 % and -9.3 %. The built-in prompt caches its prefix in rounds 2-3 and the drafter accepts it more often
- **Answer length** - `--levels 1` (single-thread winner) or `--levels 8` (multiagent winner), `--max-tokens` 128, 192, 256, 384, 512 and 768 as reached, three rounds per length, cooled to 56 C or 50 C with a discarded warm-up before each length; the fastest mean wins when its lead is larger than the spread of its rounds
- **Host load** - other projects used the processor during all runs; each log records the 1-minute load average on 64 threads
- **Control** - in tuning, the control is the screen setup run before and after each batch; accept when the gain exceeds the spread of both control runs, discard a batch whose control means differ by more than 5 %. Discarded batches: NInfer-all single-thread batches 1 to 3 (5.87 %, 6.22 % and 6.42 %, GPU temperature rise), the first idle-clock answer-length sweep, and vLLM many-agents batch 2 first run (6.64 %, likely thermal state after a hot run). Their files are not used in any verdict
- **Context** - every speed measurement is at 1,048,576 context, the model's trained maximum. No fallback context or memory tuning was needed for vLLM, Basalt, NInfer-all or llama.cpp: each loaded at 1,048,576 at the first valid attempt on the one-agent and many-agents launches. Flare is the exception (262,144, Setup 6)
- **Paths** - run the scripts from the project root. They stay in the foreground and write to `logs/`

```bash
U=http://127.0.0.1:8113; M=muse-glimmer-1.5-30b; R=reports/results/muse-glimmer-15-30b; T=ninfer-all-nvfp4-single
.venv/bin/python src/scripts/bench_saturation.py --base-url $U --model $M --reasoning-effort high --levels 1,2,4,8,16,32 --max-tokens 512 --repeats 3 --timeout 3600 --csv-out $R/$T-ladder-512.csv --md-out $R/$T-ladder-512.md
KEY=none .venv/bin/python src/scripts/run_quality.py --base-url $U/v1 --model $M --api-key-env KEY --reasoning-effort high --out $R/$T-quality.csv
.venv/bin/python src/scripts/run_context_1m.py --base-url $U --model $M --context 1048576 --out $R/$T-context1m.json
.venv/bin/python src/scripts/qbench_codegen.py --url $U --model $M --label $T --reasoning-effort high --repeats 3 --seed 1 --max-tokens 32768 --temperature 1.0 --top-p 0.95 --top-k 64 --work-dir tmp/muse-glimmer-codegen --out $R/$T-codegen.json
```

- **vLLM** - change `U` to port 8110 and add `--base-url` with `/v1` for `run_quality.py`; `--model` stays `muse-glimmer-1.5-30b`
- **Flare** - every request is clamped to fixed temperature 1.0, top_p 0.95, top_k 64; a comparison with another engine needs both at those values. No such control run was made

## Setup 1 - NInfer-all 2026-12-26.16+f52abfe, NVFP4 .ninfer build, RTX PRO 6000 and RTX PRO 5000

Status: winner for one agent on both cards and for coding work on the PRO 6000. With 15 drafts it gives 644.8 tok/s level-1 mean on the PRO 6000 and 594.2 on the PRO 5000; with 7 drafts it is the coding winner, 38.83 s mean e2e and 8 of 8 agent-task runs. Recorded for several agents on the PRO 6000: the 32-slot launch runs drafting off (engine limit above 8 slots) and its highest passing level is 16 at 1,007.0 tok/s total and 63.1 per agent, below vLLM NVFP4's 2,928.2 at level 8; the drafted one-slot ladder's highest passing level is 4 at 665.3 total and 346.3 per agent; its brief-rule result (highest passing total) is level 2 at 669.1 total and 501.5 per agent. E01-H4 and E01-H13 Confirmed; E01-H9 Refuted.

### Serve

Install, from the project root:

```bash
V=$PWD/vendor/ninfer-all-2026-12-26.16; mkdir -p "$V/dl" "$V/unpacked" && cd "$V/dl"
B=ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-f52abfe5bf7b
curl -fL -O "https://github.com/iamwavecut/ninfer-all/releases/download/2026-12-26.16/$B.tar.zst.001"
echo "4367e13ac6556837f867d9e6d38f1aaf49c88e7d3ee806007bdfca9f4894b502  $B.tar.zst.001" | sha256sum -c && zstd -dc "$B.tar.zst.001" | tar -x -C "$V/unpacked"
```

One agent, single-thread winner (`--draft-tokens 15`), PRO 6000 index 1, port 8113:

```bash
cd /home/lab/workspace/learning/projects/gpu-benchmark
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
exec vendor/ninfer-all-2026-12-26.16/unpacked/ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-f52abfe5bf7b/ninfer-serve \
  models/WaveCut--Muse-Glimmer-1.5-30B-NVFP4-NInfer-all/Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer \
  --model-id muse-glimmer-1.5-30b --host 127.0.0.1 --port 8113 \
  --max-context 1048576 --max-concurrency 1 --kv-dtype fp16 --spec dflash2 --draft-tokens 15 \
  --max-pending-requests 64 --pending-timeout-ms 3600000 --thinking-answer-reserve 0 \
  --request-log-jsonl logs/muse-glimmer-ninfer-single-requests.jsonl
```

Coding winner and agent task (`--draft-tokens 7`, plus the effort and thinking-strip controls), PRO 6000, port 8113:

```bash
cd /home/lab/workspace/learning/projects/gpu-benchmark
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
exec vendor/ninfer-all-2026-12-26.16/unpacked/ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-f52abfe5bf7b/ninfer-serve \
  models/WaveCut--Muse-Glimmer-1.5-30B-NVFP4-NInfer-all/Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer \
  --model-id muse-glimmer-1.5-30b --host 127.0.0.1 --port 8113 \
  --max-context 1048576 --max-concurrency 1 --kv-dtype fp16 --spec dflash2 --draft-tokens 7 \
  --max-pending-requests 64 --pending-timeout-ms 3600000 --thinking-answer-reserve 0 \
  --default-reasoning-effort high \
  --chat-template /home/lab/workspace/learning/projects/gpu-benchmark/configs/muse-glimmer-chat-template.jinja \
  --no-preserve-thinking \
  --request-log-jsonl logs/muse-glimmer-coding-ninfer-requests.jsonl
```

Many agents, 32 slots with drafting off and one shared KV pool, PRO 6000:

```bash
cd /home/lab/workspace/learning/projects/gpu-benchmark
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
exec vendor/ninfer-all-2026-12-26.16/unpacked/ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-f52abfe5bf7b/ninfer-serve \
  models/WaveCut--Muse-Glimmer-1.5-30B-NVFP4-NInfer-all/Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer \
  --model-id muse-glimmer-1.5-30b --host 127.0.0.1 --port 8113 \
  --max-context 1048576 --max-concurrency 32 --spec none --kv-page-budget 53924 --kv-dtype fp16 \
  --max-pending-requests 64 --pending-timeout-ms 3600000 --thinking-answer-reserve 0 \
  --request-log-jsonl logs/muse-glimmer-ninfer-many-requests.jsonl
```

PRO 5000 (card index 2), single-thread winner setup; the same command serves the multiagent profile there:

```bash
cd /home/lab/workspace/learning/projects/gpu-benchmark
env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
  vendor/ninfer-all-2026-12-26.16/unpacked/ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-f52abfe5bf7b/ninfer-serve \
  models/WaveCut--Muse-Glimmer-1.5-30B-NVFP4-NInfer-all/Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer \
  --model-id muse-glimmer-1.5-30b --host 127.0.0.1 --port 8113 \
  --max-context 1048576 --max-concurrency 1 --kv-dtype fp16 --spec dflash2 --draft-tokens 15 \
  --max-pending-requests 64 --pending-timeout-ms 3600000 --thinking-answer-reserve 0 \
  --request-log-jsonl logs/muse-glimmer-pro5000-ninfer-requests.jsonl
```

- **Proof in the log** - `ctx=1048576`, `F16 KV 13481 MiB`, `DFlash2 drafter, up to 15 drafts a round` (7 in the coding launch), `CUDA graphs ready | 129 ms`, `/slots` `n_ctx 1048576` and `speculative true`, request-log engine values `kv_cache fp16`, `speculative_backend dflash2`, `speculative_draft_window 15`, `lookup_ngram 0`, `cuda_graph true`, `embedding_residency device`. The 32-slot launch: `capacity | KV 1,048,832 tokens, fp16, explicit | pages 26,962/26,962`, `/stats` `peak_admitted 32`, `speculative_backend none`
- **Stop** - SIGTERM, exits in about 4 s; port 8113 closes and GPU 0 MiB used

### Measured on the PRO 6000

2026-12-26 screen and 2026-12-27 tuning, PRO 6000, 1,048,576 context. E01-H4, E01-H9, E01-H13. Sources: the ladder, quality, codegen, new-text, answer-length, context and proof files in `reports/results/muse-glimmer-15-30b/`; logs `logs/muse-glimmer-ninfer-one.log`, `logs/muse-glimmer-ninfer-all-tune-final-ladder-512.log`, `logs/muse-glimmer-ninfer-all-tune-coding-final-confirm.log`, `logs/muse-glimmer-context-winner-single-thread-quants-context1m.log`, `logs/muse-glimmer-context-winner-coding-quants-context1m.log`. 0 of 189 failed in every ladder.

Screen one-agent ladder, draft 7, one slot (levels above 1 queue):

| Level | Mean tok/s | Min round | Max round | Per-request mean | % of level 1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 418.7 | 390.4 | 433.3 | 418.7 | 100.0 |
| 2 | 429.7 | 428.5 | 430.9 | 322.1 | 76.9 |
| 4 | 424.6 | 421.9 | 426.9 | 221.5 | 52.9 |
| 8 | 415.5 | 412.0 | 419.6 | 141.4 | 33.8 |
| 16 | 403.4 | 399.9 | 407.1 | 85.5 | 20.4 |
| 32 | 399.3 | 398.9 | 399.6 | 50.6 | 12.1 |

- **Screen peak** - 429.7 tok/s at level 2; half-rate point level 4

Tuned single-thread winner, 15 drafts, confirmed ladder:

| Level | Mean tok/s | Min round | Max round | Per-request mean | % of level 1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 644.8 | 602.1 | 669.3 | 644.8 | 100.0 |
| 2 | 669.1 | 668.8 | 669.5 | 501.5 | 77.8 |
| 4 | 665.3 | 663.5 | 667.4 | 346.3 | 53.7 |
| 8 | 656.8 | 652.4 | 660.8 | 223.5 | 34.7 |
| 16 | 642.0 | 636.6 | 648.1 | 135.8 | 21.1 |
| 32 | 629.4 | 627.8 | 632.2 | 79.9 | 12.4 |

- **Winner** - level-1 mean 644.8 tok/s (rounds 602.1, 663.1, 669.3; spread 67.2), +226.3 tok/s (+54.1 %) over the confirmed control 418.48; peak 669.1 at level 2; half-rate point level 4 (346.3 >= 322.4); 128-token reading 667.7 (516.2, 725.7, 761.0; spread 244.8)
- **New text** - 371.32 tok/s on its own fresh prompt (-42.4 %) and 736.33 on the cooled common fresh prompt (+14.2 %); both own-prompt after-ladder readings were more than 10 % below the ladder mean, so ranking uses fresh-prompt readings; NInfer-all wins on the ladder and on both fresh prompts
- **Answer length** - single-thread winner, NInfer-all NVFP4 15 drafts, built-in prompt, temperature 0, cooled to 56 C with a discarded 512-token warm-up before each length:

| Length (output tokens) | Mean tok/s | Lowest round | Highest round | Spread | Stopped early | Fastest |
|---:|---:|---:|---:|---:|---:|---|
| 128 | 667.7 | 516.2 | 761.0 | 244.8 | 0 | |
| 192 | 740.5 | 607.4 | 808.2 | 200.8 | 0 | |
| 256 | 778.7 | 668.9 | 835.7 | 166.9 | 0 | fastest mean, lead not proven |
| 512 | 606.6 | 573.9 | 627.4 | 53.6 | 0 | |
| 768 | 383.2 | 375.4 | 387.6 | 12.2 | 0 | |

- **Answer length verdict** - no proven difference. Fastest mean is 256 at 778.7, next 192 at 740.5, lead 38.2 tok/s, which is smaller than the 166.9 tok/s spread of 256's rounds. The 512-token mean 606.6 is below the ladder 644.8; the answer-length session accepted 69.3 % of drafts against 75.7 % in the ladder session and the difference is not resolved

Coding winner ladder (draft 7, repair batch) and new-text readings:

| Level | Mean tok/s | Min round | Max round | Per-request mean | % of level 1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 406.9 | 391.2 | 416.4 | 406.9 | 100.0 |
| 2 | 413.1 | 411.4 | 414.5 | 310.0 | 76.2 |
| 4 | 407.7 | 405.9 | 409.8 | 212.5 | 52.2 |
| 8 | 399.2 | 395.5 | 402.8 | 135.9 | 33.4 |
| 16 | 389.5 | 386.9 | 392.3 | 82.5 | 20.3 |
| 32 | 387.3 | 386.8 | 387.6 | 49.1 | 12.1 |

- **Coding setup readings** - ladder level-1 406.9, peak 413.1 at level 2, half-rate point level 4; new text 211.23 (-48.1 %); level 1 at 128 tokens 387.37 (-4.80 %, rounds 334.05, 409.04, 419.03). The coding profile is ranked by `qbench_codegen.py` e2e, not by saturation tok/s, so the winner does not change

Many-agents launch, 32 slots, drafting off, one shared KV pool:

| Level | Mean total tok/s | Min round | Max round | Per-request mean | % of level 1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 74.4 | 74.2 | 74.8 | 74.4 | 100.0 |
| 2 | 140.4 | 139.9 | 141.1 | 70.2 | 94.3 |
| 4 | 276.3 | 272.0 | 279.1 | 69.1 | 92.8 |
| 8 | 498.0 | 482.9 | 506.5 | 62.3 | 83.7 |
| 16 | 1007.0 | 939.3 | 1043.5 | 63.1 | 84.7 |
| 32 | 1495.8 | 1353.5 | 1568.8 | 46.9 | 63.0 |

- **Multiagent result** - highest passing level under the brief's rule: 16, 1,007.0 tok/s total and 63.1 per agent; level 32 reaches 1,495.8 total but 46.9 per agent is below the 50 tok/s floor. Level 1 is 74.4 because this launch runs drafting off; against the one-agent level-1 speed (half 209.4) no level of this ladder passes, and queued levels of a one-slot setup cannot name a multiagent winner. Not the highest: vLLM NVFP4 level 8 2,928.2 (Setup 2)
- **Quality** - 60 of 60 on the fixed 60-item set, 28,560 completion tokens in total (254 to 1,160); difference 0 against the BF16 reference 60/60
- **Context** - 1,048,576 loaded; near-1M prompt of 1,034,992 tokens answered `7391` (single-thread winner: 643 completion tokens, first token 1,059.439 s, wall 1,091.315 s, decode 20.14 tok/s, prefill 971.41 tok/s; coding winner: 687 completion tokens, first token 1,064.032 s, wall 1,091.282 s, decode 25.17 tok/s, prefill 967.1 tok/s)
- **Memory** - 35,736 MiB at ready with 1 slot (97,887 MiB card), 26,420 MiB ready and 29,338 MiB after the ladder with 32 slots; `--kv-page-budget 53924` gives 26,962 pages and capacity 1,048,832 tokens; F16 KV 13,481 MiB for one full 1,048,576-token sequence
- **Start and finish** - ready in 12 s (1 slot) and 20 s (32 slots); SIGTERM exits in 4 to 7 s

### Measured on the PRO 5000

2026-12-27, PRO 5000 (nvidia-smi index 2, 73,415 MiB), 1,048,576 context, single-thread winner setup (15 drafts, one slot). Sources: `reports/results/muse-glimmer-15-30b/` and logs `logs/muse-glimmer-pro5000-ninfer-nvfp4-ladder.log` and `logs/muse-glimmer-pro5000-ninfer-nvfp4-repair.log`. 0 failed of 189.

| Level | Mean tok/s | Min round | Max round | Per-request mean | % of level 1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 594.2 | 550.5 | 618.0 | 594.2 | 100.0 |
| 2 | 617.6 | 617.2 | 617.9 | 462.9 | 77.9 |
| 4 | 614.8 | 613.8 | 615.7 | 320.3 | 53.9 |
| 8 | 613.8 | 612.9 | 614.8 | 208.4 | 35.1 |
| 16 | 611.9 | 611.3 | 612.4 | 129.3 | 21.8 |
| 32 | 611.9 | 611.8 | 612.1 | 77.4 | 13.0 |

- **Result** - level-1 mean 594.2 tok/s (rounds 550.5, 614.0, 618.0; spread 67.5); highest total 617.6 at level 2; half-rate point level 4 (320.3 >= 297.1). Rounds are the results of the fixed winner setup on this card, not a comparison of engines
- **New text and 128 tokens** - fresh prompt at level 1: 257.9 tok/s (-56.60 %); level 1 at 128 tokens: 571.9 (435.02, 624.46, 656.2; spread 221.18), -3.75 %
- **Memory and start** - 35,811 MiB at ready of 73,415; first start ready after 213,994 ms (3 m 34 s; the PRO 5000 route profile was calibrated on that start, so the card was 80.2 C at ready), second start 5,637 ms
- **Not measured on this card** - quality, near-1M prompt, coding and agent task

### Traps

- **Block drafter limit** - `ninfer-serve: a block drafter runs at most 8 requests at once. Use --max-concurrency 8 or less, --spec mtp or --spec none`. The 32-slot launch must omit the drafter (`--spec none`), so its level-1 reading is 74.4 tok/s, not the one-agent 644.8
- **One shared pool** - `--kv-page-budget 53924` makes one shared pool that holds 1,048,832 tokens, one full context in total. 32 slots each report `n_ctx 1048576`, but 32 simultaneous full-context requests do not fit. Without the page budget, 32 separate caches would need 431,392 MiB
- **Cooling** - GPU temperature is a measured confound: cool to 56 C or below before every start. Three single-thread NInfer-all batches were discarded (controls differed 5.87 %, 6.22 % and 6.42 %); the cooled controls differed 0.09 % to 0.92 %
- **Thinking-only 512-token replies** - at effort `high` a 512-token request ends at the token cap with thinking only (`output_limit`); probes, quality and coding end with `stop`
- **`--ngram-draft-tokens` unavailable** - start log: `Muse Glimmer drafts with its drafter and context lookup (--lookup-ngram); n-gram copy proposals (--ngram-draft-tokens) are not available for it`. Use `--lookup-ngram`
- **`--kv-dtype fp16`** - the F16 value listed for Muse Glimmer in `--help`; generic default is `bf16`. `int8` loses: 404.51 against 419.41 single thread, 46.72 s against 38.87 s coding. `sk4v4` and `rk2v4-e8` were not tested
- **`/stats`, not `/monitor/info`** - `/monitor/info` returns the Web UI HTML in this build; use `GET /stats` and `GET /v1/load`. `/stats` has no `requests_deferred` field; `requests_deferred 0` was in the stage 6 proof of the same build
- **Agent task flags** - NInfer native `--preserve-thinking` alone does not strip earlier thinking for Muse Glimmer; the campaign chat template with `--no-preserve-thinking` is required. The model template is in `models/meta-models--Muse-Glimmer-1.5-30B/`; the edited copy is `configs/muse-glimmer-chat-template.jinja` (diff in Coding work)
- **Token counters** - NInfer `/metrics` exposes `llamacpp:*` names, so `qbench_agent.py` records 0 requests and 0 tokens; read `logs/muse-glimmer-coding-relay-ninfer.jsonl` or the request log for counts
- **WSL2 token table** - `--embedding-residency` default `auto` keeps the BF16 token table on the GPU on WSL2 (`device` in the request log); `host` was not measured

## Setup 2 - vLLM 0.36.0rc1.dev801+g3f73d2829, NVFP4 checkpoint and NVFP4 DFlash2 assistant, RTX PRO 6000 and RTX PRO 5000

Status: winner for several agents on both cards, 32 slots, level 8. It is the only engine tuned for several agents. Its 32-slot ladder level 1 reads 661.5 tok/s on the PRO 6000, above the NInfer-all one-agent winner's 644.8; the build was tested as the multiagent profile's smaller build, its one-agent launch was not measured, and the one-agent pick stays NInfer-all. Coding task and agent task were not run for this build. E01-H8 Confirmed.

### Serve

The environment is the shared `.venv-mistral` from `make mistral_environment` (extra `mistral`); the `toolchain-env.md` block is stale on this host (`~/.cache/conda/envs/cudabuild` has no `bin/nvcc` or `bin/gcc`). The `CUDA_HOME=/usr/local/cuda` block below is the one that ran (nvcc 13.5.79, gcc 13.3.0).

PRO 6000, multiagent winner setup (port 8110):

```bash
cd /home/lab/workspace/learning/projects/gpu-benchmark
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export CUDA_HOME=/usr/local/cuda CC=gcc CXX=g++
export CPATH=$HOME/.cache/pyinc:$CUDA_HOME/include
export LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/lib64/stubs
export PATH=$PWD/.venv-mistral/bin:$CUDA_HOME/bin:$PATH
export VLLM_WSL2_ENABLE_PIN_MEMORY=1 VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_KV_CACHE_LAYOUT=BLNHC
exec .venv-mistral/bin/vllm serve models/meta-models--Muse-Glimmer-1.5-30B-NVFP4 \
  --served-model-name muse-glimmer-1.5-30b --max-model-len 1048576 --max-num-seqs 32 \
  --generation-config auto --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
  --speculative-config '{"method":"dflash","model":"/home/lab/workspace/learning/projects/gpu-benchmark/models/meta-models--Muse-Glimmer-1.5-30B-NVFP4-assistant","num_speculative_tokens":15}' \
  --host 127.0.0.1 --port 8110 --enable-prefix-caching --kv-cache-dtype nvfp4_swa_fp8
```

PRO 5000 (card index 2), the same winner setup:

```bash
env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 CUDA_HOME=/usr/local/cuda CC=gcc CXX=g++ \
  CPATH=$HOME/.cache/pyinc:/usr/local/cuda/include \
  LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs \
  PATH=/home/lab/workspace/learning/projects/gpu-benchmark/.venv-mistral/bin:/usr/local/cuda/bin:$PATH \
  VLLM_WSL2_ENABLE_PIN_MEMORY=1 VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_KV_CACHE_LAYOUT=BLNHC \
  /home/lab/workspace/learning/projects/gpu-benchmark/.venv-mistral/bin/vllm serve /home/lab/workspace/learning/projects/gpu-benchmark/models/meta-models--Muse-Glimmer-1.5-30B-NVFP4 \
  --served-model-name muse-glimmer-1.5-30b --max-model-len 1048576 --generation-config auto \
  --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
  --host 127.0.0.1 --port 8110 \
  --speculative-config '{"method":"dflash","model":"/home/lab/workspace/learning/projects/gpu-benchmark/models/meta-models--Muse-Glimmer-1.5-30B-NVFP4-assistant","num_speculative_tokens":15}' \
  --max-num-seqs 32 --enable-prefix-caching --kv-cache-dtype nvfp4_swa_fp8
```

- **Proof in the log** - `Resolved architecture: MuseGlimmerForConditionalGeneration`, `Resolved architecture: DFlash2DraftModel`, `Using max model len 1048576`, `Using BLNHC KV cache layout.`, `Expanded kv-cache recipe to cache_dtype=nvfp4, sliding_window_cache_dtype=fp8`, `GPU KV cache size: 16,712,696 tokens, Maximum concurrency for 1,048,576 tokens per request: 15.94x`, `non-default args` with `'kv_cache_dtype': 'nvfp4_swa_fp8'`, `'enable_prefix_caching': True`, `'max_num_seqs': 32` and dflash `num_speculative_tokens` 15; `vllm:num_preemptions_total` 0.0 before and after
- **Stop** - SIGTERM, exits in about 6 s; port 8110 closes and GPU 0 MiB used

### Measured on the PRO 6000

2026-12-27, PRO 6000, 1,048,576 context. E01-H8. Sources: the ladder, quality, context, new-text, answer-length and proof files in `reports/results/muse-glimmer-15-30b/`; logs `logs/muse-glimmer-vllm-nvfp4-quants-full.log`, `logs/muse-glimmer-vllm-nvfp4-quants-answerlen.log`. 189 requests in the ladder, 0 failed, 0 early stops.

| Level | Mean total tok/s | Min round | Max round | Per-request mean | % of level 1 | Passes brief rule |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 661.5 | 640.6 | 700.7 | 661.5 | 100.0 | yes |
| 2 | 1289.3 | 1278.9 | 1305.4 | 655.0 | 99.0 | yes |
| 4 | 2031.1 | 2007.2 | 2043.3 | 542.3 | 82.0 | yes |
| 8 | 2928.2 | 2787.3 | 3018.2 | 391.3 | 59.2 | yes, winner |
| 16 | 3937.2 | 3882.2 | 3987.5 | 261.9 | 39.6 | no, only half-speed; >= 50 floor |
| 32 | 4547.0 | 4501.0 | 4592.3 | 151.4 | 22.9 | no, only half-speed; >= 50 floor |

- **Winner** - level 8, 2,928.2 tok/s total and 391.3 tok/s per agent (59.2 % of level 1); half-rate point level 8 (391.3 >= 330.8); peak total 4,547.0 at level 32. Against the tuned BF16 control at the same context: level 8 +1,293.0 tok/s (+79.1 %) total and +186.0 (+90.6 %) per agent; level 1 +390.4 (+144.0 %); highest total +111.6 %
- **New text** - level 1: 238.6 (-63.9 %); level 8: 1,067.8 total and 145.53 per request (-63.5 % total, -62.8 % per request). Level 8 still passes the brief rule on the fresh readings (145.53 is 61.0 % of 238.6, threshold 119.3, above 50); it exceeds the tuned BF16 fresh readings (72.69 at level 1; 718.0 total / 89.83 per request at level 8) by +228.2 % and +48.7 % / +62.0 %
- **Level 1 at 128 tokens** - 605.36 (546.28, 638.42, 631.38; spread 92.14), -8.49 % against 661.5
- **Slot repeat** - `--max-num-seqs 64` at level 8: 2,822.7 total, 379.70 per request; gain -105.5 tok/s (-3.60 %), below the ladder round spread 230.9 and negative, so 64 is not kept; 128 was not run
- **Answer length** - multiagent winner, level 8, `--max-num-seqs 32`, built-in prompt, temperature 0, cooled to 50 C with a discarded 512-token warm-up before each length:

| Length (output tokens) | Mean total tok/s | Lowest round | Highest round | Spread | Stopped early | Fastest |
|---:|---:|---:|---:|---:|---:|---|
| 128 | 2440.2 | 2288.6 | 2524.6 | 236.0 | 0 | |
| 256 | 3077.0 | 2931.8 | 3173.5 | 241.7 | 0 | |
| 384 | 3521.9 | 3466.2 | 3570.0 | 103.8 | 0 | fastest, lead proven |
| 512 | 2954.4 | 2759.9 | 3057.2 | 297.3 | 0 | |
| 768 | 2117.7 | 2015.0 | 2284.6 | 269.6 | 0 | |

- **Answer length verdict** - 384 tokens, 3,521.9 tok/s; next 256 at 3,077.0, lead 444.9 tok/s, larger than the 103.8 spread of 384's rounds. The 512-token mean 2,954.4 is +0.9 % above the ladder level-8 mean 2,928.2; the ranking is the comparison within this table
- **Quality** - 60 of 60 (completion tokens 292 to 1,011; latency 0.7 to 3.78 s, mean 1.38 s); difference 0 against the BF16 reference 60/60
- **Context** - 1,048,576 loaded on the first attempt; KV 16,712,696 tokens, 15.94x concurrency, `Available KV cache memory: 73.34 GiB`; near-1M prompt of 1,034,992 tokens answered `7391` (338 completion tokens, 326 reasoning; first token 622.265 s, wall 625.874 s, decode 93.37 tok/s, prefill 1,663.27 tok/s)
- **Memory and start** - `Model loading took 18.46 GiB memory and 17.975743 seconds`; 18.94 GiB consumed, 3.29 GiB peak activation, 1.00 GiB CUDAGraph; 90,772 MiB used at ready of 97,887; ready after 327.169 s (load model 15.9 s, FlashInfer autotune 28.6 s, CUDA graphs 15.7 s plus first-use JIT)
- **Coding and agent task** - not measured for this build

### Measured on the PRO 5000

2026-12-27, PRO 5000 (nvidia-smi index 2, 73,415 MiB), 1,048,576 context, the same tuned setup. Sources: `reports/results/muse-glimmer-15-30b/` and logs `logs/muse-glimmer-pro5000-vllm-nvfp4-ladder.log`, `logs/muse-glimmer-pro5000-vllm-nvfp4-repair.log`. 0 failed of 189.

| Level | Mean total tok/s | Min round | Max round | Per-request mean | % of level 1 | Passes brief rule |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 620.4 | 598.9 | 661.5 | 620.4 | 100.0 | yes |
| 2 | 1122.4 | 1116.5 | 1130.9 | 579.0 | 93.3 | yes |
| 4 | 1942.5 | 1846.7 | 2029.2 | 511.1 | 82.4 | yes |
| 8 | 2668.4 | 2564.6 | 2855.4 | 350.1 | 56.4 | yes, winner |
| 16 | 3735.6 | 3695.5 | 3757.0 | 239.6 | 38.6 | no, only half-speed |
| 32 | 4029.8 | 4018.6 | 4045.4 | 131.5 | 21.2 | no, only half-speed |

- **Result** - brief-rule winner level 8: 2,668.4 tok/s total, 350.1 per agent; half-rate point level 8 (350.1 >= 310.2); peak total 4,029.8 at level 32; levels 16 and 32 excluded only by the half-speed rule and both above 50 tok/s
- **New text and 128 tokens** - level 1 fresh: 276.1 (-55.50 %); level 8 fresh: 1,022.5 total / 142.7 per request (-61.68 % total, -59.25 % per request), 51.7 % of the fresh level-1 reading (threshold 138.0, above 50); level 1 at 128 tokens: 529.1 (471.54, 553.0, 562.65; spread 91.11), -14.72 %
- **Memory and start** - `GPU KV cache size: 10,615,079 tokens, Maximum concurrency for 1,048,576 tokens per request: 10.12x`, `Available KV cache memory: 49.44 GiB`; 65,749 MiB used at ready of 73,415; ready after 156,830 ms and 107,246 ms
- **Not measured on this card** - quality, near-1M prompt, coding and agent task

### Traps

- **`VLLM_KV_CACHE_LAYOUT=BLNHC` with `nvfp4_swa_fp8`** - on SM120 the 64 KiB drafter page pads the 9 KiB NVFP4 page: without BLNHC the KV capacity falls from 14.9M to 2.04M tokens at 1M (issue 75894). With BLNHC: 16,712,696 tokens, 15.94x
- **`nvfp4_4over6_swa_fp8` refused** - `ValueError: No valid attention backend found for cuda ... Reasons: {FLASH_ATTN: [kv_cache_dtype not supported, FP8 KV requires FA3 (SM90), ...], FLASHINFER: [kv_cache_dtype not supported], ...}` and `RuntimeError: Engine core initialization failed`. `--kv-cache-dtype fp8` loads (LBNHC, 3,502,058 tokens) but is 172 tok/s slower than BF16 at level 8
- **KV format and slots** - of the two `_swa_fp8` recipes in this build, `nvfp4_swa_fp8` is the kept lever; `fp8` loses. `--max-num-seqs` 16 gave +3.92 (below spread), 64 gave -9.52 and -105.5 on the NVFP4 build; 32 stands. `num_speculative_tokens` 7 and 8 and the per-batch schedule lose; `--max-num-batched-tokens 16384` loses; prefix caching off loses 373 tok/s; drafting off gives 174.80 tok/s total at level 8
- **JSON quoting** - `--speculative-config` must be a quoted JSON string; unquoted `{method:dflash,...}` fails with `ValueError: ... cannot be converted to <function loads>`
- **Environment** - `toolchain-env.md` is stale on this host; use `CUDA_HOME=/usr/local/cuda`, `PATH=$PWD/.venv-mistral/bin:$CUDA_HOME/bin:$PATH`, `VLLM_WSL2_ENABLE_PIN_MEMORY=1`, `VLLM_ENGINE_READY_TIMEOUT_S=3600`
- **Startup** - FlashInfer precompiled kernels are missing: first start JIT-compiles (`Worker startup took 303.7s`, `FlashInfer autotune 28.6s`, plus first-use JIT); ready after 327 s on the PRO 6000 and 107 to 157 s on the PRO 5000
- **Sampling defaults** - `--generation-config auto` loads `generation_config.json` (temperature 1.0, top_p 0.95, top_k 64); ladder and quality requests send temperature 0, which vLLM treats as greedy
- **Version** - the 0.36.0 release fails to load the NVFP4 checkpoint (`The size of tensor a (6656) must match the size of tensor b (3328)`, issue 77942); this setup runs nightly `0.36.0rc1.dev801+g3f73d2829`. DFlash2 warmup illegal memory access (issue 75912) did not occur at 1 or 32 slots
- **Harmless warnings** - `Auto-initialization of reasoning token IDs failed` (the parser separated reasoning in every request), `Draft model DFlash2Qwen3ForCausalLM does not support external multimodal embeddings`, `Raising encoder_cache_size from 8192 to 76800 tokens`
- **Prompt dependence** - the ladder repeats one prompt (draft acceptance 70.0 % to 83.6 % in ladder windows against 29.2 % to 44.9 % on fresh prompts); use the new-text readings for ranking
- **`/tokenize` route** - drops `reasoning_content` on an assistant message with `tool_calls` while `/v1/chat/completions` keeps it; streamed reasoning arrives in `reasoning`. NInfer emits `reasoning_content`

## Setup 3 - Basalt 0.11.0, STQ-2.50bpw-Attn3.00 build, RTX PRO 4000

Status: winner for the PRO 4000 small-build row and the smallest build within the allowed quality difference (E01-H14 met). Not kept as a replacement for the tuned Basalt MXFP8 build on the PRO 6000: it was measured only on the PRO 4000 (different cards are no comparison of engines), ran one slot and gains no speed, agents or context over MXFP8. It is the only build that fits the 24 GB card at 1,048,576 context with 4-bit KV.

### Serve

The engine is Basalt 0.11.0, shared with the Mistral 5 Nano recipe (`vendor/basalt-0.11.0`, install in Mistral Setup 1). PRO 4000 (nvidia-smi index 0), port 8115, `--kv nvfp4`:

```bash
cd /home/lab/workspace/learning/projects/gpu-benchmark
unset CUDA_VISIBLE_DEVICES
exec vendor/basalt-0.11.0/basalt-v0.11.0-linux-x64/bin/basalt serve models/florian862-art--Muse-Glimmer-1.5-30B-STQ-Basalt/Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt \
  --alias muse-glimmer-1.5-30b --gpu 0 --host 127.0.0.1 --port 8115 \
  --max-context 1048576 --kv nvfp4 --max-running 1 --spec 16 \
  --answer-room 0 --thinking-loop-tokens 0 --vision dynamic
```

- **Proof in the log** - `[server] muse-glimmer-1.5-30b ctx=1048576 kv=nvfp4 max-running=1 verify-window=16 temp=1.0 top_p=0.95 top_k=64 vision=gpu0`; `weights: 10.74 GiB of STQ_PAIR1 + NVFP4 on the card ...; context 1048576 x 1 sessions, nvfp4 KV`; `KV pool: 8.98 GiB ... 2575228 positions in all (3.7 KiB each)`; `slots 1 x up to 1048576 ctx`; `/metrics` `gpu_weight_bytes 11534557184`, `host_weight_bytes 0`, `expert_total 0`, `batch_slots 1`, `preemptions 0`
- **Stop** - SIGTERM; port 8115 closes and GPU 0 MiB used

### Measured

2026-12-27, RTX PRO 4000 Blackwell (24,467 MiB total, 145 W limit), 1,048,576 context. E01-H14. Sources: the ladder, quality, context, new-text and proof files in `reports/results/muse-glimmer-15-30b/`; log `logs/muse-glimmer-pro4000-basalt-stq-quants-full.log`. 189 requests, 0 failed, 0 early stops.

| Level | Mean total tok/s | Min round | Max round | Per-request mean | % of level 1 | Passes brief rule |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 340.5 | 295.9 | 387.1 | 340.5 | 100.0 | yes |
| 2 | 388.1 | 385.2 | 392.1 | 291.6 | 85.6 | yes |
| 4 | 389.2 | 386.9 | 391.2 | 202.3 | 59.4 | yes, highest passing level |
| 8 | 381.7 | 379.9 | 384.8 | 129.6 | 38.1 | no, only half-speed |
| 16 | 374.9 | 374.2 | 375.8 | 78.9 | 23.2 | no, only half-speed |
| 32 | 369.5 | 368.5 | 370.3 | 46.2 | 13.6 | no, also below 50 floor |

- **Result** - level-1 mean 340.5 tok/s (rounds 295.9, 338.6, 387.1; spread 91.2); highest total 389.2 at level 4 (one slot, so levels above 1 queue); half-rate point level 4 (202.3 >= 170.3). Under the brief's rule the highest passing level is 4, 389.2 total and 202.3 per agent; one slot cannot name a multiagent winner
- **New text and 128 tokens** - fresh level 1: 139.89 (-58.9 %); fresh level 4: 145.7 total / 74.56 per request (-62.6 % / -63.1 %); level 1 at 128 tokens: 265.90 (171.55, 255.49, 370.67; spread 199.12), -21.9 %
- **Repairs not accepted** - `--max-running 2` at level 2: 362.8 total (75.9 spread) against 388.1 (6.9), gain -25.3, not accepted; `--kv int8` at level 1: 360.7 (103.6 spread) against 340.5 (91.2), gain +20.2 below the spread, not accepted; quality with `--kv int8` not measured; `--kv nvfp4` stands
- **Quality** - 60 of 60 (completion tokens 231 to 892, mean 437.68; latency 1.26 to 5.44 s, mean 2.55 s); difference 0 against the BF16 reference 60/60
- **Context** - 1,048,576 loaded at attempt 2 after dropping `--draft-vocab none`; near-1M prompt of 1,034,992 tokens answered `7391` (474 completion tokens, 463 reasoning; first token 1,681.596 s, wall 1,708.335 s, decode 17.69 tok/s, prefill 615.8 tok/s; draft 373 of 1,479 accepted)
- **Memory** - 14,366 MiB used at ready of 24,467 MiB, 9,727 MiB free with everything loaded; 10.74 GiB weights on card, 1.74 GiB drafter, 1.62 GiB vision tower staged in page-locked host RAM; KV pool 8.98 GiB, 2,575,228 positions (2.46x the context); card at its 145 W cap (`throttle "power cap"`)
- **Start** - ready after 7,741 ms

### Traps

- **`--draft-vocab none` refused** - `unknown argument: --draft-vocab (requested --kv nvfp4)`; `draft-vocab` in Basalt 0.11.0 `data/flags.toml` is limited to models `inkling2`, `mistral5`, `qwen4exp`
- **4-bit KV is required** - BF16 KV does not fit the 24 GB card (used 31.102 GB against 24 GB); `--kv nvfp4` loads at 1,048,576 with 9,727 MiB free. The Basalt guide recommends `--kv int8` for STQ fidelity; its level-1 gain here (+20.2) was below the ladder spread and quality with int8 was not measured
- **Prompt dependence** - ladder acceptance 80.0 % (79 to 84 %) against 18 to 28 % on probes and warm-up, 41.3 % on quality and 25.0 % at context; fresh-prompt readings are 58.9 % to 63.1 % lower
- **Startup and power cap** - `--kv nvfp4` run on the PRO 4000 ran at the card's 145 W power cap; startup `placed cuda0 10.7GiB 1.8s`, `loaded 10.7GiB 2.4s`
- **STQ and release-archive caveats** - STQ concurrent prefill starves decode to 5 to 11 % (open issue 4268); the 0.11.0 release archive decodes 3 to 8 % slower than a CUDA 13.2 source build of the same tag (open issue 4440). Neither was investigated here

## Setup 4 - vLLM 0.36.0rc1.dev801+g3f73d2829, BF16 weights and BF16 DFlash2 assistant, RTX PRO 6000

Status: recorded - the full-precision reference (quality 60/60, written first) and the tuning base for several agents. It is the BF16 reference in the engine race, the first build scored. Its tuned multiagent setup, 1,635.2 tok/s total at level 8 and 205.3 per agent, was beaten by the vLLM NVFP4 checkpoint at stage 8 (2,928.2 and 391.3). Not tuned for one agent: 255.5 tok/s is 61.0 % of NInfer-all's 418.7, outside the 30 % tuning scope. Not run on the PRO 5000. E01-H3 and E01-H8 Confirmed; E01-H12 reference.

### Serve

Same environment and `CUDA_HOME` block as Setup 2 (`.venv-mistral`). Screen one-agent launch, port 8110:

```bash
cd /home/lab/workspace/learning/projects/gpu-benchmark
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export CUDA_HOME=/usr/local/cuda CC=gcc CXX=g++
export CPATH=$HOME/.cache/pyinc:$CUDA_HOME/include
export LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/lib64/stubs
export PATH=$PWD/.venv-mistral/bin:$CUDA_HOME/bin:$PATH
export VLLM_WSL2_ENABLE_PIN_MEMORY=1 VLLM_ENGINE_READY_TIMEOUT_S=3600
exec .venv-mistral/bin/vllm serve models/meta-models--Muse-Glimmer-1.5-30B \
  --served-model-name muse-glimmer-1.5-30b --max-model-len 1048576 --max-num-seqs 1 \
  --generation-config auto --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
  --speculative-config '{"method":"dflash","model":"/home/lab/workspace/learning/projects/gpu-benchmark/models/meta-models--Muse-Glimmer-1.5-30B-assistant","num_speculative_tokens":15}' \
  --host 127.0.0.1 --port 8110 --enable-prefix-caching
```

Many agents and the tuned BF16 control: `--max-num-seqs 32` in place of `--max-num-seqs 1`, with `VLLM_KV_CACHE_LAYOUT=BLNHC` and `--kv-cache-dtype nvfp4_swa_fp8` added for the tuned setup:

```bash
export VLLM_WSL2_ENABLE_PIN_MEMORY=1 VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_KV_CACHE_LAYOUT=BLNHC
exec .venv-mistral/bin/vllm serve models/meta-models--Muse-Glimmer-1.5-30B \
  --served-model-name muse-glimmer-1.5-30b --max-model-len 1048576 --max-num-seqs 32 \
  --generation-config auto --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
  --speculative-config '{"method":"dflash","model":"/home/lab/workspace/learning/projects/gpu-benchmark/models/meta-models--Muse-Glimmer-1.5-30B-assistant","num_speculative_tokens":15}' \
  --host 127.0.0.1 --port 8110 --enable-prefix-caching --kv-cache-dtype nvfp4_swa_fp8
```

BF16 reference for the agent task (port 8110, with the effort and strip controls):

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export CUDA_HOME=/usr/local/cuda CC=gcc CXX=g++
export CPATH=$HOME/.cache/pyinc:/usr/local/cuda/include
export LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs
export PATH=/home/lab/workspace/learning/projects/gpu-benchmark/.venv-mistral/bin:/usr/local/cuda/bin:$PATH
export VLLM_WSL2_ENABLE_PIN_MEMORY=1 VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_KV_CACHE_LAYOUT=BLNHC
/home/lab/workspace/learning/projects/gpu-benchmark/.venv-mistral/bin/vllm serve \
  /home/lab/workspace/learning/projects/gpu-benchmark/models/meta-models--Muse-Glimmer-1.5-30B \
  --served-model-name muse-glimmer-1.5-30b --max-model-len 1048576 \
  --generation-config auto --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
  --speculative-config '{"method":"dflash","model":"/home/lab/workspace/learning/projects/gpu-benchmark/models/meta-models--Muse-Glimmer-1.5-30B-assistant","num_speculative_tokens":15}' \
  --max-num-seqs 32 --enable-prefix-caching --kv-cache-dtype nvfp4_swa_fp8 \
  --chat-template /home/lab/workspace/learning/projects/gpu-benchmark/configs/muse-glimmer-chat-template.jinja \
  --default-chat-template-kwargs '{"reasoning_effort":"high","preserve_thinking":false}' \
  --host 127.0.0.1 --port 8110
```

- **Proof in the log** - `Resolved architecture: MuseGlimmerForConditionalGeneration`, `Resolved architecture: DFlash2DraftModel`, `Using max model len 1048576`, `Model loading took 61.36 GiB memory`, `kv_cache_dtype=auto` with `dtype=torch.bfloat16`, `GPU KV cache size: 1,935,248 tokens, Maximum concurrency for 1,048,576 tokens per request: 1.85x` (one slot) and `1,874,475 tokens, 1.79x` (32 slots); tuned setup: `Using BLNHC KV cache layout.`, `GPU KV cache size: 5,890,660 tokens, Maximum concurrency ... 5.62x`, `non-default args` with `'kv_cache_dtype': 'nvfp4_swa_fp8'`
- **Stop** - SIGTERM, exits in about 6 s; port 8110 closes and GPU 0 MiB used

### Measured

2026-12-26 screen and 2026-12-27 tuning, PRO 6000, 1,048,576 context. E01-H3, E01-H8, E01-H12, E01-H13. Sources: the ladder, quality, codegen, new-text, answer-length, context and proof files in `reports/results/muse-glimmer-15-30b/`; logs `logs/muse-glimmer-vllm-one.log`, `logs/muse-glimmer-vllm-many.log`, `logs/muse-glimmer-vllm-tune-final-ladder-512.log`, `logs/muse-glimmer-context-winner-multiagent-quants-context1m.log`. 0 of 189 failed in every ladder.

Screen one-agent ladder, one slot (levels above 1 queue):

| Level | Mean total tok/s | Min round | Max round | Per-request mean | % of level 1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 255.5 | 225.4 | 270.8 | 255.5 | 100.0 |
| 2 | 268.8 | 268.0 | 269.7 | 201.7 | 78.9 |
| 4 | 263.3 | 261.1 | 265.6 | 137.5 | 53.8 |
| 8 | 254.9 | 251.8 | 258.1 | 87.0 | 34.0 |
| 16 | 247.4 | 246.2 | 249.3 | 52.4 | 20.5 |
| 32 | 247.0 | 246.6 | 247.2 | 31.3 | 12.3 |

- **Screen one agent** - level-1 mean 255.5 tok/s (rounds 225.4 cold, 270.8 and 270.4 warm); peak 268.8 at level 2; half-rate point level 4. 255.5 is 61.0 % of NInfer-all's 418.7, outside the 30 % tuning scope

Screen many-agents ladder, 32 slots:

| Level | Mean total tok/s | Min round | Max round | Per-request mean | % of level 1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 251.5 | 241.2 | 257.1 | 251.5 | 100.0 |
| 2 | 462.2 | 460.8 | 463.9 | 231.2 | 91.9 |
| 4 | 987.6 | 987.3 | 988.2 | 250.3 | 99.5 |
| 8 | 1536.5 | 1532.3 | 1542.7 | 193.7 | 77.0 |
| 16 | 1769.5 | 1756.2 | 1787.4 | 111.1 | 44.2 |
| 32 | 2088.2 | 2004.6 | 2254.9 | 66.0 | 26.3 |

- **Screen several agents** - highest passing level 8: 1,536.5 tok/s total and 193.7 per agent; peak 2,088.2 at level 32; half-rate point level 8

Tuned multiagent control (`--kv-cache-dtype nvfp4_swa_fp8` + BLNHC), confirmed ladder:

| Level | Mean total tok/s | Min round | Max round | Per-request mean | % of level 1 | Passes brief rule |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 271.1 | 268.2 | 273.5 | 271.1 | 100.0 | yes |
| 2 | 498.7 | 447.8 | 524.3 | 251.7 | 92.8 | yes |
| 4 | 927.7 | 791.8 | 1023.1 | 243.8 | 90.0 | yes |
| 8 | 1635.2 | 1624.3 | 1642.5 | 205.3 | 75.7 | yes, BF16 winner |
| 16 | 2148.6 | 2137.7 | 2163.1 | 134.7 | 49.7 | no, only half-speed; misses 135.5 threshold by 0.8 |
| 32 | 2104.3 | 1846.8 | 2425.6 | 66.4 | 24.5 | no, only half-speed |

- **Tuned BF16 control** - level 8: 1,635.2 tok/s total and 205.3 per agent (75.7 % of level 1), +102.66 tok/s (+6.70 %) over the combined control 1,532.57 (spread 88.90); half-rate point level 8; peak total 2,148.6 at level 16. Beaten by the NVFP4 build in Setup 2: level 8 2,928.2 total and 391.3 per agent
- **New text** - level 1: 72.69 (-73.2 %); level 8: 718.0 total and 89.83 per request (-56.1 % / -56.25 %); still passes the brief rule on the fresh readings (89.83 against half of 72.69 = 36.35 and the 50 tok/s floor)
- **Level 1 at 128 tokens** - 198.29 (190.86, 201.71, 202.29; spread 11.43), -26.9 % against 271.1
- **Answer length** - tuned BF16 control at level 8, built-in prompt, temperature 0, three rounds per length: 128 = 1,195.9, 256 = 1,579.8, 384 = 1,683.1, 512 = 1,731.7 (fastest; next 384 at 1,683.1, lead 48.6 larger than the 9.9 spread of 512's rounds), 768 = 1,550.0; 0 stopped early
- **Quality** - 60 of 60, the campaign's BF16 reference, written first at 2026-12-26T19:04:36Z (completion tokens 280 to 1,010; latency 2.15 to 8.62 s, mean 4.08 s); difference 0 against itself
- **Context** - tuned setup at 1,048,576: near-1M prompt of 1,034,992 tokens answered `7391` (327 completion tokens; first token 757.982 s, wall 763.731 s, decode 56.71 tok/s, prefill 1,365.46 tok/s)
- **Coding and agent task** - coding task screen: mean 118.3 s (109.4, 122.9, 122.7), 5 of 5 checks and `stop`, completion 9,309 / 9,041 / 9,041, decode median 73.8 tok/s; 118.3 s is outside the 30 % coding tuning scope and not tuned. Agent task: 8 of 8 runs (reference), walls and decode rates in Coding work; 4 of 4 tool-call tests
- **Memory and start** - one-agent start: 90,566 MiB used of 97,887, 6,873 MiB free; many-agents 90,698 MiB; tuned setup 90,700 MiB at ready; `Available KV cache memory: 30.42 GiB` at 32 slots; `Model loading took 61.36 GiB memory`; first start ready in 766 s (643 s first-use FlashInfer `topk` JIT), later start 117 s, stage 9 tuned start 120,687 ms

### Traps

- **First-use FlashInfer JIT** - `FlashInfer's precompiled kernels are missing or do not match flashinfer-python 0.7.7 ... downloads and compiles kernels at startup`; the first start took 766 s, later starts 117 to 121 s
- **`--max-num-seqs`** - 1 was enough for the one-agent launch and 32 for many agents; no illegal memory access (issue 75912) occurred at 1 or 32 slots; `--max-num-seqs 256` was not needed. `--max-num-batched-tokens 16384` was not needed (8,738-token codegen prompt not cut, TTFT 2.25 s)
- **`--speculative-config`** - must be quoted JSON; unquoted `{method:dflash,...}` fails at argument parsing
- **KV format** - default (`auto`) is BF16 KV (`kv_cache_dtype=auto`, `dtype=torch.bfloat16`); `--kv-cache-dtype fp8` with default LBNHC was 172 tok/s slower; `nvfp4_4over6_swa_fp8` is refused; `nvfp4_swa_fp8` needs `VLLM_KV_CACHE_LAYOUT=BLNHC` (Setup 2)
- **Draft acceptance depends on the prompt** - ladder window 12.31 mean acceptance length / 75.4 %; probe window 4.80 / 25.3 %; codegen windows 3.19 to 7.97
- **Harmless startup lines** - `Auto-initialization of reasoning token IDs failed`, `Draft model DFlash2Qwen3ForCausalLM does not support external multimodal embeddings`, `Add 8 padding layers, may waste at most 160.00% KV cache memory`, `Raising encoder_cache_size from 8192 to 76800 tokens`, `[Flashinfer]: Error querying CC state: Not Supported`
- **`--generation-config auto`** - loads temperature 1.0, top_p 0.95, top_k 64 from `generation_config.json`; ladder requests send temperature 0 (greedy)
- **Toolchain** - `toolchain-env.md` is stale; use the `.venv-mistral` block with `CUDA_HOME=/usr/local/cuda`

## Setup 5 - Basalt 0.11.0, MXFP8 8-bit pack, RTX PRO 6000

Status: recorded - single-thread runner-up (420.1 tok/s level-1 mean), coding runner-up (54.28 s with `--kv fp16`), and the only 8-bit engine screened. Its many-agents screen best passing level is 2 at 480.3 tok/s total and 240.2 per agent, behind vLLM. No tuning lever passed Accept, so the screen setup stands. E01-H2 Confirmed; E01-H7 Refuted on the winner bar.

### Serve

The engine is Basalt 0.11.0 (`vendor/basalt-0.11.0`, shared with the Mistral 5 Nano recipe). The MXFP8 pack is made here from the Meta BF16 weights, the NVFP4 drafter and the NVFP4 vision tower by the v0.11.0 converter source (`vendor/basalt-src-0.11.0`; the release archive has no `convert` subcommand):

```bash
git clone --branch v0.11.0 https://github.com/jesdga95/basalt /home/lab/workspace/learning/projects/gpu-benchmark/vendor/basalt-src-0.11.0
(cd /home/lab/workspace/learning/projects/gpu-benchmark/vendor/basalt-src-0.11.0 && env -u VIRTUAL_ENV uv sync)
cd /home/lab/workspace/learning/projects/gpu-benchmark/vendor/basalt-src-0.11.0
env -u VIRTUAL_ENV uv run python tools/convert/convert.py \
  --checkpoint /home/lab/workspace/learning/projects/gpu-benchmark/models/meta-models--Muse-Glimmer-1.5-30B \
  --drafter /home/lab/workspace/learning/projects/gpu-benchmark/models/meta-models--Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --vision-from /home/lab/workspace/learning/projects/gpu-benchmark/models/meta-models--Muse-Glimmer-1.5-30B-NVFP4 \
  --out /home/lab/workspace/learning/projects/gpu-benchmark/models/Muse-Glimmer-1.5-30B-MXFP8.basalt \
  --workers 16 2>&1 | tee /home/lab/workspace/learning/projects/gpu-benchmark/logs/muse-glimmer-build-basalt-mxfp8.log
```

One agent and many agents, PRO 6000 (port 8111):

```bash
cd /home/lab/workspace/learning/projects/gpu-benchmark
unset CUDA_VISIBLE_DEVICES
exec vendor/basalt-0.11.0/basalt-v0.11.0-linux-x64/bin/basalt serve models/Muse-Glimmer-1.5-30B-MXFP8.basalt \
  --alias muse-glimmer-1.5-30b --gpu 1 --host 127.0.0.1 --port 8111 \
  --max-context 1048576 --kv int8 --max-running 1 --spec 16 \
  --answer-room 0 --thinking-loop-tokens 0 --vision dynamic
```

Many agents: the same command with `--max-running 32` in place of `--max-running 1`, one shared KV pool. Coding final setup: the one-agent command with `--kv fp16` in place of `--kv int8`.

- **Proof in the log** - `[server] muse-glimmer-1.5-30b ctx=1048576 kv=int8 max-running=1 verify-window=16 temp=1.0 top_p=0.95 top_k=64 vision=gpu1`; `weights: 28.49 GiB of MXFP8 on the card (projections, embedding and head); context 1048576 x 1 sessions, int8 KV`; `drafter: DFlash 2, 5 layers, blocks of 16, 1.74 GiB on the card`; `KV pool: 62.49 GiB ... 9487892 positions in all (6.9 KiB each)`; `slots 1 x up to 1048576 ctx`; `/metrics` `host_weight_bytes 0`, `host_embedding_bytes 0`, `batch_slots_asked 1 = batch_slots_granted 1`. The model is dense, so the register's expert-load lines do not print
- **Stop** - SIGTERM, exits under 5 s; port 8111 closes and GPU 0 MiB used

### Measured

2026-12-26 screen and 2026-12-27 tuning, PRO 6000, 1,048,576 context. E01-H2, E01-H7. Sources: the ladder, quality, codegen, new-text and proof files in `reports/results/muse-glimmer-15-30b/`; logs `logs/muse-glimmer-basalt-one.log`, `logs/muse-glimmer-basalt-many.log`, `logs/muse-glimmer-basalt-tune-final-ladder-512.log`, `logs/muse-glimmer-basalt-tune-kv-fp16.log`, `logs/muse-glimmer-basalt-tune-longprompt.log`. 0 of 189 failed in every ladder.

Screen one-agent ladder, one slot:

| Level | Mean tok/s | Min round | Max round | Per-request mean | % of level 1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 402.0 | 387.3 | 410.3 | 402.0 | 100.0 |
| 2 | 436.4 | 434.5 | 439.0 | 325.7 | 81.0 |
| 4 | 432.1 | 431.1 | 433.5 | 224.3 | 55.8 |
| 8 | 421.3 | 416.9 | 425.5 | 142.7 | 35.5 |
| 16 | 409.4 | 406.9 | 412.7 | 86.6 | 21.5 |
| 32 | 402.1 | 400.7 | 402.8 | 49.3 | 12.3 |

- **Screen one agent** - level-1 mean 402.0 tok/s (rounds 410.3, 387.3, 408.4), 96.0 % of NInfer-all's 418.7, inside the 30 % tuning scope; peak 436.4 at level 2; half-rate point level 4

Screen many-agents ladder, 32 slots, one shared KV pool:

| Level | Mean total tok/s | Min round | Max round | Per-request mean | % of level 1 | Passes brief rule |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 401.2 | 392.8 | 406.9 | 401.2 | 100.0 | yes |
| 2 | 480.3 | 477.5 | 482.4 | 240.2 | 59.9 | yes, highest passing level |
| 4 | 387.1 | 385.2 | 388.9 | 97.3 | 24.3 | no, only half-speed |
| 8 | 420.0 | 389.2 | 456.5 | 54.4 | 13.6 | no, only half-speed |
| 16 | 513.2 | 500.3 | 522.0 | 32.1 | 8.0 | no |
| 32 | 649.5 | 648.3 | 650.5 | 20.3 | 5.1 | no |

- **Screen several agents** - highest passing level 2: 480.3 total and 240.2 per agent; peak 649.5 at level 32; half-rate point level 2. Drafting drops from 16 running slots by engine design (`drafts accepted 0 of 0` at levels 16 and 32); total is not monotonic (level 4 387.1 below level 2 480.3)

Tuned confirmed ladder, the screen setup unchanged (`--kv int8 --spec 16`):

| Level | Mean tok/s | Min round | Max round | Per-request mean | % of level 1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 420.1 | 400.6 | 439.2 | 420.1 | 100.0 |
| 2 | 435.5 | 433.9 | 437.8 | 326.1 | 77.6 |
| 4 | 429.0 | 426.3 | 432.6 | 222.7 | 53.0 |
| 8 | 419.3 | 417.1 | 421.9 | 142.0 | 33.8 |
| 16 | 408.7 | 405.3 | 412.5 | 86.2 | 20.5 |
| 32 | 403.0 | 401.6 | 403.7 | 50.0 | 11.9 |

- **Runner-up** - level-1 mean 420.1 tok/s (rounds 400.61, 420.42, 439.16; spread 38.55), 2.05 below its control 422.15 (within the spread); peak 435.5 at level 2; half-rate point level 4 (222.7 >= 210.0); 128-token reading 336.26 (291.74, 349.49, 367.54)
- **New text** - 296.97 on its own fresh prompt (-29.3 %) and 380.86 on the common fresh prompt (-9.3 %); NInfer-all wins on the ladder and both fresh prompts
- **Coding** - `--kv fp16 --spec 16` final setup: mean 54.28 s (53.92, 54.13, 54.77), 8,310 completion tokens, 5 of 5 checks and `stop`, decode 160.0 / 154.0 / 152.0; `--kv fp8` 78.57 s (10,737 tokens); `--kv nvfp4` 71.13 s (10,520 tokens); `--kv int8` control 112.91 s (15,775 tokens). Coding runner-up behind NInfer-all 38.83 s
- **Quality** - 60 of 60 (completion tokens 258 to 1,442); difference 0 against the BF16 reference 60/60
- **Context** - 1,048,576 loaded on both launches; no near-1M prompt was measured for this build. Long-prompt wait: cold 15.90 s, warm 0.15 s on 64,144 prompt tokens (Coding work)
- **Memory and start** - 31,854 MiB used at ready of 97,887 with 1 slot, 64,906 MiB VRAM free with everything loaded; 32,636 MiB with 32 slots; 28.49 GiB weights; drafter 1.74 GiB on card; vision 1.62 GiB staged in page-locked RAM; ready in 8 s (1 slot) and 27 s (32 slots)

### Traps

- **Dense model proof lines** - `512 of 512 a layer`, `0 GiB in RAM` and the expert `hit=` field do not print for Muse Glimmer; the placement proof is `weights: 28.49 GiB of MXFP8 on the card` and `host_weight_bytes 0` in `/metrics`
- **`--draft-vocab none` refused** - `unknown argument: --draft-vocab (requested --kv int8)`; in Basalt 0.11.0 `data/flags.toml` `draft-vocab` is limited to `inkling2`, `mistral5`, `qwen4exp`
- **KV formats** - `--kv int8` is the screen choice; `--kv fp8` (+16.61 mean, below the 45.21 spread; repeat +19.74, below 46.05) and `--kv fp16` (+3.17) did not pass Accept; `--kv nvfp4` was unstable at 512 tokens (306.32, 173.75, 187.53) and is a clear loss. `--kv fp16` is the coding improvement (54.28 s against 112.91 s) because of the sampled answer length and decode speed
- **Draft depth** - `--spec 16` is the documented Muse Glimmer value; 8 (292.42) and 12 (341.57) are losses; `--spec 0` (drafting off) gives 45.95 tok/s single thread
- **No graph or suffix flags for museglimmer** - `--suffix-draft`, `--prefill` and `--no-capture` in `data/flags.toml` are limited to `qwen4exp` or other models; `--no-capture` is not available for Muse Glimmer
- **512-token replies** - `warning: max tokens reached while thinking, no answer (set reasoning_budget_tokens, or start with --reasoning-budget-tokens)`; all ladder replies are thinking text
- **Video off** - `video off, no FFmpeg libraries found`; `--vision dynamic` resolves to the main card, images on, no image request was sent
- **Release archive** - 0.11.0 archive decodes 3 to 8 % slower than a CUDA 13.2 source build of the same tag (open issue 4440); not checked here

## Setup 6 - Flare 0.7.11, EXL3 6.0 bpw export, RTX PRO 6000

Status: recorded as a fallback result - loaded only at 262,144 context, names no winner, fixed temperature 1.0. One-agent level-1 mean 438.3 tok/s at 262,144; many-agents highest passing level 4 at 1,195.4 total and 299.9 per agent; coding 50.0 s. Not tuned. E01-H1 and E01-H6 Refuted on the context condition.

### Serve

The engine is Flare (Hyperflare) 0.7.11 (`vendor/flare-0.7.11`, shared with the Mistral 5 Nano recipe). The core is exported from `vendor/hyperflare-recipes-e9ca40c4` with the EXL3 6.0 bpw checkpoint and the QAT NVFP4 assistant copied beside it:

```bash
cp -a models/meta-models--Muse-Glimmer-1.5-30B-NVFP4-assistant models/aktor-lab--Muse-Glimmer-1.5-30B-EXL3-6.0bpw/assistant
git clone --branch feat/muse-glimmer-1p5-exl3-unified https://github.com/aktor-lab/hyperflare-recipes.git vendor/hyperflare-recipes-e9ca40c4
git -C vendor/hyperflare-recipes-e9ca40c4 checkout --detach e9ca40c454a276d729d84a7e2e9efbc5c46a74b1
(cd vendor/hyperflare-recipes-e9ca40c4 && env -u VIRTUAL_ENV OPENSSL_DIR=/opt/conda \
  PROTOC=/home/lab/workspace/learning/projects/gpu-benchmark/.venv-serve/lib/python3.12/site-packages/torch/bin/protoc \
  PATH="/home/lab/workspace/learning/projects/gpu-benchmark/.venv-serve/bin:$PATH" uv sync)
(cd vendor/hyperflare-recipes-e9ca40c4 && env -u VIRTUAL_ENV uv pip install --python .venv/bin/python --no-deps --reinstall \
  "ignition @ git+https://github.com/NVIDIA/hyperflare-inference.git@4264e26a59b5caa3ae2aa060593dd0df33880ec1" \
  "flare-heliopause @ git+https://github.com/NVIDIA/hyperflare-inference.git@4264e26a59b5caa3ae2aa060593dd0df33880ec1#subdirectory=heliopause" \
  "flashinfer-python @ git+https://github.com/local-inference-lab/flashinfer.git@98971d932b0a7ef866b14dd0277a17af4f9cac2b")
cd /home/lab/workspace/learning/projects/gpu-benchmark/vendor/hyperflare-recipes-e9ca40c4
ulimit -l 8192
env -u VIRTUAL_ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  CUDA_HOME=/usr/local/cuda LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs CPATH=/usr/local/cuda/include \
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  uv run --no-sync ignition export /home/lab/workspace/learning/projects/gpu-benchmark/models/aktor-lab--Muse-Glimmer-1.5-30B-EXL3-6.0bpw \
  --gpus 0 --mtp-draft-tokens 15 --no-mtp-adaptive-verification \
  --speculative-graph-budget 16 --kv-cache-dtype fp8 --max-concurrency 32
```

The `ignition` package is from `NVIDIA/hyperflare-inference` main `4264e26a` with `flashinfer-python` pinned to `local-inference-lab/flashinfer@98971d932b0a`; `--context 1048576` is not an option. The export environment also put `.venv-serve/bin` first on `PATH` (real cmake 4.5.1), `OPENSSL_DIR=/opt/conda` and `PROTOC` from the torch wheel; attempt 6 used `--max-concurrency 16` and attempt 7 `--max-concurrency 32`. The exported core directory (`gb202-tp1-...` under `~/.cache/flare/cores`, 23G) is placed at `models/Muse-Glimmer-1.5-30B-EXL3-6.0bpw-flare-core` with `cp -a`. `ignition convert <cache_entry> --output ...` refuses with `error: core is already in directory form`. The exact export invocations are in `logs/muse-glimmer-build-flare-exl3-6.0bpw.log`.

Publisher: local development key, fingerprint `68631a6d7b7d06e7380c461b48107d5df6290055ee0ecfb0bf9577fb787aaf37`, namespace `local-development`, profile `/home/lab/.config/flare/development-publisher.json` (our own export key, no external publisher).

One agent, PRO 6000 (port 8112):

```bash
cd /home/lab/workspace/learning/projects/gpu-benchmark
env -i HOME=$PWD/vendor/flare-0.7.11/home PATH=/usr/bin:/bin LANG=C.UTF-8 \
  LD_PRELOAD=$PWD/vendor/flare-0.7.11/flare-va-guard.so \
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_MAX_CONNECTIONS=32 \
  vendor/flare-0.7.11/flare/flare run models/Muse-Glimmer-1.5-30B-EXL3-6.0bpw-flare-core \
  --publisher-keys /home/lab/.config/flare/development-publisher.json \
  --dangerously-approve-key 68631a6d7b7d06e7380c461b48107d5df6290055ee0ecfb0bf9577fb787aaf37 \
  --dangerously-accept-publisher local-development \
  --verify-weights --deployment gb202-tp1 --gpus 0 \
  --max-concurrency 1 --scheduler-policy interactive \
  --kv-cache-limit memory --kv-cache-extend off \
  --no-advertise --host 127.0.0.1 --port 8112
```

Many agents: the same command with `--max-concurrency 32 --scheduler-policy throughput` in place of `--max-concurrency 1 --scheduler-policy interactive`, on a core exported with `--max-concurrency 32`.

- **Proof in the log** - `flare inspect`: context 262,144 tokens, prefill chunk 4,096, concurrency 32 requests, 57 graphs, speculation widths 1 and 16; `/v1/models` `max_model_len 262144`, `flare.max_concurrency 1` (or 32); `Allocate model memory. 23.7 GiB GPU · 0.0 GiB host`; `Load weights. 22.8 GiB`; `Plan cache. per GPU: 23.72 GiB loaded · 70.11 GiB cache budget · 88256 KV pages`; `Allocate cache. 70.1 GiB · 11296768 KV tokens`; `flare_host_kv_pages 0`, `flare_preemptions_total 0`
- **Stop** - SIGTERM, exits after about 18 to 24 s (`Shut down server`); port 8112 closes and GPU 0 MiB used

### Measured

2026-12-26, PRO 6000, fallback context 262,144, fixed temperature 1.0, effort `high`. E01-H1, E01-H6. Sources: the ladder, quality, codegen, load and proof files in `reports/results/muse-glimmer-15-30b/`; logs `logs/muse-glimmer-flare-one.log`, `logs/muse-glimmer-flare-many.log`, `logs/muse-glimmer-build-flare-exl3-6.0bpw.log`. 0 of 189 failed in every ladder.

| Level | One-agent mean tok/s | One-agent per-request | Many-agents total tok/s | Many-agents per-request | % of level 1 (many) |
|---:|---:|---:|---:|---:|---:|
| 1 | 438.3 | 438.3 | 424.1 | 424.1 | 100.0 |
| 2 | 471.9 | 353.9 | 800.5 | 400.4 | 94.4 |
| 4 | 465.7 | 242.8 | 1195.4 | 299.9 | 70.7 |
| 8 | 456.8 | 155.5 | 1498.7 | 193.6 | 45.7 |
| 16 | 445.0 | 94.4 | 1492.7 | 97.8 | 23.1 |
| 32 | 439.1 | 55.7 | 1500.8 | 49.0 | 11.6 |

- **One agent** - level-1 mean 438.3 tok/s (rounds 368.7 cold, 473.5 and 472.7 warm); peak 471.9 at level 2; half-rate point level 4. Rounds were clamped from temperature 0 to fixed 1.0
- **Several agents** - highest passing level 4: 1,195.4 tok/s total and 299.9 per agent (70.7 % of level 1); peak total 1,500.8 at level 32 with 49.0 per agent (below the 50 tok/s floor); half-rate point level 4. Both ladders are at fallback context 262,144
- **Two cores** - attempt 6 (a `gb202-tp1` core built 2026-12-26 20:13, max concurrency 16) ran the one-agent sequence; attempt 7 (a second `gb202-tp1` core built 2026-12-26 20:38, 57 graphs, 36 compiled forwards) re-exported with `--max-concurrency 32` for the many-agents sequence; weights, context, KV format, sampling and flags identical. Many-agents level 1 rounds 472.5 and 471.6 match the 16-core ones (473.5, 472.7) within 0.4 %
- **Quality** - 60 of 60 at fixed temperature 1.0 (completion tokens 242 to 1,604; the BF16 reference ran at temperature 0)
- **Coding** - screen mean 50.0 s (51.68, 49.09, 49.22), 8,786 completion tokens, 5 of 5 checks and `stop`, decode 178.6 to 180.4 tok/s; fallback context so cannot win the coding profile
- **Memory and start** - 23.7 GiB GPU and 0.0 GiB host with 1 request; 96,590 MiB used of 97,887 (Flare takes the free memory for its 70.1 GiB KV pool); many-agents 24.2 GiB GPU, 69.5 GiB cache, 96,588 MiB; ready in 30 s and 31 s
- **Not measured** - near-1M prompt (context refused above 262,144), quality at temperature 0, new-text and 128-token readings (fallback engine not tuned)

### Traps

- **1,048,576 refused at export** - `ignition export: error: unrecognized arguments: --context 1048576`. The recipe at `e9ca40c4` declares `context=262144` statically and `flare run 0.7.11` has no context flag; 786,432, 655,360 and 524,288 are not selectable. This is a fallback result and names no winner while four engines load 1,048,576
- **Fixed temperature 1.0** - `/v1/models` reports every sampling range "fixed"; every temperature-0 request was clamped (`flare_sampling_parameter_clamped_total` rose 1 per request). Ranking against another engine needs both at temperature 1.0, top_p 0.95, top_k 64, min_p 0.0; no such control run exists
- **Export fixes** - attempts 0 to 5 failed before a server ran: `ld: cannot find -lcuda` (set `CUDA_HOME`, `LIBRARY_PATH`, `CPATH`), `io_uring bounce support is unavailable` (`ulimit -l 8192`), `failed to prepare compiled forward prefill2048/4096` and `mutable buffers k_cache and v_cache must not overlap` (pin `flashinfer-python` to `local-inference-lab/flashinfer@98971d932b0a` and run `uv run --no-sync`)
- **Concurrency ceiling is captured** - a 16-concurrency core refuses `flare run --max-concurrency 32` with `Error: runtime concurrency must be 1 through the captured maximum 16`; re-export with `--max-concurrency 32`
- **WSL2 helper** - run through `env -i` with `LD_PRELOAD=flare-va-guard.so`; without it the start stops with `host CUDA address collision` (open issue 1501)
- **Flags** - `--deployment gb202-tp1` (no `-pool` suffix); `--kv-cache-extend off` prevents KV spill to host; `flare run` has no `--kv-cache-dtype` option (fp8 KV is baked into the core at export); `--language-model-only` is not served through `flare run`
- **Text only** - the core reports image input unavailable; video not measured

## Setup 7 - llama.cpp b13721, BF16 GGUF, RTX PRO 6000

Status: recorded - screened at 1,048,576 context only. One-agent level-1 mean 202.6 tok/s (48.4 % of NInfer-all 418.7, outside the 30 % tuning scope, not tuned); many-agents highest passing level 4 at 521.5 total and 133.0 per agent; coding screen 157.9 s. E01-H5 Confirmed on the speed target; E01-H10 Refuted on the winner bar; not a winner.

### Serve

Build from the pre-existing `vendor/llama.cpp` checkout at tag `b13721` with the `build/cuda13-toolkit` copy (CUDA 13.0.88, unversioned `.so` links, `lib64`, `stubs/libcuda.so`, and `nvml.h` copied from `~/.cache/conda/envs/cudabuild/targets/x86_64-linux/include/nvml.h` because neither toolchain ships it):

```bash
mkdir -p build/cuda13-toolkit && cp -a .venv-serve/lib/python3.12/site-packages/nvidia/cu13/. build/cuda13-toolkit/
ln -sfn lib build/cuda13-toolkit/lib64
ln -sfn libcublasLt.so.13 build/cuda13-toolkit/lib/libcublasLt.so
ln -sfn libcublas.so.13 build/cuda13-toolkit/lib/libcublas.so
ln -sfn libcudart.so.13 build/cuda13-toolkit/lib/libcudart.so
mkdir -p build/cuda13-toolkit/lib/stubs
ln -sfn /usr/local/cuda/lib64/stubs/libcuda.so build/cuda13-toolkit/lib/stubs/libcuda.so
cp -a ~/.cache/conda/envs/cudabuild/targets/x86_64-linux/include/nvml.h build/cuda13-toolkit/include/
.venv-serve/bin/cmake -S vendor/llama.cpp -B build/llama-cpp-b13721 \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES='89-real;120' \
  -DCMAKE_CUDA_COMPILER="$PWD/build/cuda13-toolkit/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
  -DCMAKE_C_COMPILER=/usr/bin/gcc -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
  -DCMAKE_AR=/usr/bin/ar -DCMAKE_RANLIB=/usr/bin/ranlib -DCMAKE_NM=/usr/bin/nm -DCMAKE_OBJDUMP=/usr/bin/objdump -DCMAKE_STRIP=/usr/bin/strip \
  -DCMAKE_BUILD_RPATH="$PWD/build/cuda13-toolkit/lib" \
  -DCMAKE_EXE_LINKER_FLAGS="-L$PWD/build/cuda13-toolkit/lib -Wl,-rpath-link,$PWD/build/cuda13-toolkit/lib -Wl,-rpath,$PWD/build/cuda13-toolkit/lib" \
  -DCMAKE_SHARED_LINKER_FLAGS="-L$PWD/build/cuda13-toolkit/lib -Wl,-rpath-link,$PWD/build/cuda13-toolkit/lib -Wl,-rpath,$PWD/build/cuda13-toolkit/lib" \
  -DGGML_CUDA_FA_ALL_QUANTS=ON -DLLAMA_CURL=OFF
.venv-serve/bin/cmake --build build/llama-cpp-b13721 --config Release -j 64
```

One agent, PRO 6000 (port 8114):

```bash
cd /home/lab/workspace/learning/projects/gpu-benchmark
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
exec build/llama-cpp-b13721/bin/llama-server \
  -m models/ggml-org--Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-BF16.gguf \
  --mmproj models/ggml-org--Muse-Glimmer-1.5-30B-GGUF/mmproj-Muse-Glimmer-1.5-30B-BF16.gguf \
  --image-max-tokens 4096 \
  --model-draft models/ggml-org--Muse-Glimmer-1.5-30B-GGUF/dflash-Muse-Glimmer-1.5-30B-BF16.gguf \
  --spec-type draft-dflash --spec-draft-n-max 15 \
  -ngld 999 -ngl 999 -fa on -c 1048576 -np 1 --fit off --metrics \
  --top-k 0 --top-p 1 --min-p 0 \
  --host 127.0.0.1 --port 8114 --alias muse-glimmer-1.5-30b -lv 4
```

Many agents, PRO 6000 (port 8114):

```bash
cd /home/lab/workspace/learning/projects/gpu-benchmark
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
exec build/llama-cpp-b13721/bin/llama-server \
  -m models/ggml-org--Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-BF16.gguf \
  --mmproj models/ggml-org--Muse-Glimmer-1.5-30B-GGUF/mmproj-Muse-Glimmer-1.5-30B-BF16.gguf \
  --image-max-tokens 4096 \
  --model-draft models/ggml-org--Muse-Glimmer-1.5-30B-GGUF/dflash-Muse-Glimmer-1.5-30B-BF16.gguf \
  --spec-type draft-dflash --spec-draft-n-max 15 \
  -ngld 999 -ngl 999 -fa on \
  -np 32 -kvu --kv-unified-per-slot 1048576 -c 1048576 \
  --fit off --metrics --top-k 0 --top-p 1 --min-p 0 \
  --host 127.0.0.1 --port 8114 --alias muse-glimmer-1.5-30b -lv 4
```

- **Proof in the log** - `offloaded 53/53 layers to GPU` and draft `6/6`; `n_ctx = 1048576`; `flash_attn = enabled`; one-agent `kv_unified = false`, `n_slots = 1`; many-agents `kv_unified = true`, `n_slots = 32`; `CUDA0 KV buffer size = 13312.00 MiB` (1,048,576 cells, 13 layers) and SWA `2515.50 MiB` with draft SWA `1290.00 MiB` at 32 slots; `draft-dflash2`, `n_max=15`, `block_size=16`; `USE_GRAPHS = 1`
- **Stop** - SIGTERM, exits in 2 s; port 8114 closes and GPU 0 MiB used

### Measured

2026-12-26, PRO 6000, 1,048,576 context. E01-H5, E01-H10. Sources: the ladder, quality, codegen and proof files in `reports/results/muse-glimmer-15-30b/`; logs `logs/muse-glimmer-llama-cpp-one.log`, `logs/muse-glimmer-llama-cpp-many.log`, `logs/muse-glimmer-llamacpp-build.log`. 0 of 189 failed in every ladder.

| Level | One-agent mean tok/s | One-agent per-request | Many-agents total tok/s | Many-agents per-request | % of level 1 (many) |
|---:|---:|---:|---:|---:|---:|
| 1 | 202.6 | 202.6 | 208.1 | 208.1 | 100.0 |
| 2 | 216.6 | 161.8 | 386.2 | 193.9 | 93.2 |
| 4 | 213.8 | 111.2 | 521.5 | 133.0 | 63.9 |
| 8 | 208.9 | 70.8 | 697.6 | 89.0 | 42.8 |
| 16 | 207.7 | 43.5 | 760.5 | 48.6 | 23.4 |
| 32 | 208.6 | 26.3 | 714.4 | 23.1 | 11.1 |

- **One agent** - level-1 mean 202.6 tok/s (rounds 175.7, 213.9, 218.1); peak 216.6 at level 2; half-rate point level 4
- **Several agents** - highest passing level 4: 521.5 total and 133.0 per agent; highest total 760.5 at level 16 with 48.6 per agent (below the 50 tok/s floor); peak total 760.5 at level 16; half-rate point level 4; level 32 714.4 total and 23.1 per agent
- **Quality** - 60 of 60 (completion tokens 254 to 939); difference 0 against the BF16 reference 60/60
- **Coding** - screen mean 157.9 s (185.0, 144.7, 144.1), completion 13,035 / 10,053 / 10,053, 5 of 5 checks and `stop`, decode median 70.0 tok/s; outside the 30 % scope, not tuned
- **Not measured** - near-1M prompt, new-text and 128-token readings, agent task, tool calls
- **Memory and start** - 76,544 MiB used at ready of 97,887 with 1 slot (21,343 MiB free); 80,400 MiB with 32 slots (17,487 MiB free); prompt cache 8,192 MiB; ready in 20 s (1 slot) and 17 s (32 slots)
- **Draft acceptance** - 78.8 % ladder (mean length 12.78), 36.0 % quality, 20.3 % codegen, 15 to 24 % on prose and probes

### Traps

- **`-lv 4` for proof lines** - at the default verbosity the GGML INFO lines (`offloaded N/N layers to GPU`, `flash_attn = enabled`, KV buffer sizes) are filtered; `-lv 4` changes only logging
- **Wrong default sampling** - llama.cpp defaults are top_k 40, top_p 0.95, min_p 0.05; `qbench_codegen.py` sends temperature 1.0, top_p 0.95, top_k 64 and has no min_p flag, so start with `--top-k 0 --top-p 1 --min-p 0`. `/props` confirmed the setting on both launches
- **Drafter flags** - `--spec-type draft-dflash` resolves to implementation `draft-dflash2`; `draft-dflash2` as the spelling was not needed; do not use `draft-mtp` for Muse Glimmer
- **Hybrid SWA KV** - `-ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16` needs PR 35154, open on 2026-12-26 and not in b13721; BF16 KV fits at 1,048,576 (13,312 MiB non-SWA)
- **Prompt sharing between slots** - disabled for a sliding-window model (`it needs --swa-full`); the unified pool holds 1,048,576 cells in total, one full-context request, so 32 simultaneous full-context requests would preempt
- **Build** - `nvml.h` is missing from both toolchains (copied into `build/cuda13-toolkit/include`); `GGML_CUDA_FA_ALL_QUANTS` is deprecated in b13721 (still works; `-DGGML_CUDA_FA_QUANTS=all` is the new spelling); `LLAMA_CURL=OFF` has no effect in b13721
- **Codegen JSON** - `reasoning_tokens` is null because llama.cpp `usage` has no `completion_tokens_details`; completion tokens include reasoning
- **Vision loaded, not exercised** - `modalities vision true, video true`; no image or video request was sent

## Setup 8 - NInfer-all 2026-12-26.16+f52abfe, GSQ-RCO IQ3_XXS build, RTX PRO 6000

Status: not recommended - measured at 1,048,576 context as the 3-bit candidate. Quality 60/60 and near-1M prompt `7391`, but level-1 mean 463.9 tok/s against the tuned NVFP4 control 644.8 (-28.1 %) and coding 64.43 s against 38.83 s (+65.9 % slower); it gains no speed, agents or context. Stage 8 exit check: kept = no.

### Serve

Same engine binary as Setup 1; Session A (single-thread setup, `--draft-tokens 15`), PRO 6000 port 8113:

```bash
cd /home/lab/workspace/learning/projects/gpu-benchmark
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
exec vendor/ninfer-all-2026-12-26.16/unpacked/ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-f52abfe5bf7b/ninfer-serve \
  models/WaveCut--Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS-NInfer-all/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS-ninferall-v4.ninfer \
  --model-id muse-glimmer-1.5-30b --host 127.0.0.1 --port 8113 \
  --max-context 1048576 --max-concurrency 1 --kv-dtype fp16 --spec dflash2 --draft-tokens 15 \
  --max-pending-requests 64 --pending-timeout-ms 3600000 --thinking-answer-reserve 0 \
  --request-log-jsonl logs/muse-glimmer-ninfer-iq3-requests.jsonl
```

Session B (coding setup): the same command with `--draft-tokens 7`.

- **Proof in the log** - `build 2026-12-26.16+f52abfe`; `weights ready | 13.5 GiB`; `engine | Muse Glimmer: 1 sequence(s), prompt chunks of 2048 tokens, F16 KV 13481 MiB`; `DFlash2 drafter, up to 15 drafts a round` (`up to 7` in Session B); `CUDA graphs ready | 746 ms`; `capacity | KV 1,048,576 tokens, fp16, explicit`; `embedding_residency device`; the pack asks NInfer-all 2026-12-22.1 or later and printed no warning
- **Stop** - SIGTERM, exits in about 1 s; port 8113 closes and GPU 0 MiB used

### Measured

2026-12-27, PRO 6000, 1,048,576 context. Sources: the ladder, quality, context, codegen, new-text and proof files in `reports/results/muse-glimmer-15-30b/`; logs `logs/muse-glimmer-ninfer-all-iq3-quants-full.log`, `logs/muse-glimmer-ninfer-all-iq3-quants-coding.log`. 189 requests, 0 failed, 0 early stops.

| Level | Mean total tok/s | Min round | Max round | Per-request mean | % of level 1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 463.9 | 416.7 | 498.7 | 463.9 | 100.0 |
| 2 | 491.3 | 489.9 | 492.8 | 368.5 | 79.4 |
| 4 | 485.2 | 482.8 | 487.0 | 253.0 | 54.5 |
| 8 | 476.7 | 472.8 | 480.2 | 162.3 | 35.0 |
| 16 | 465.6 | 461.8 | 469.7 | 98.7 | 21.3 |
| 32 | 460.0 | 459.5 | 460.5 | 58.3 | 12.6 |

- **Result** - level-1 mean 463.9 tok/s (rounds 416.7, 476.3, 498.7); peak 491.3 at level 2; half-rate point level 4. Against the tuned NVFP4 control: -28.1 % at level 1 and -26.6 % to -27.5 % at every level
- **New text and 128 tokens** - fresh level 1: 172.61 (-62.8 %); fresh level 2: 245.3 total / 183.31 per request; level 1 at 128 tokens: 479.37 (299.72, 581.88, 556.51; spread 282.16), +3.3 %
- **Quality** - 60 of 60 (completion tokens 279 to 1,000; mean 493.65; latency 1.02 to 4.58 s, mean 2.01 s); difference 0 against the BF16 reference 60/60
- **Context** - 1,048,576 loaded; near-1M prompt of 1,034,992 tokens answered `7391` (580 completion tokens, 569 reasoning; first token 1,234.327 s, wall 1,263.868 s, decode 19.6 tok/s, prefill 833.7 tok/s)
- **Coding** - 64.43 s mean e2e (64.85, 64.21, 64.24), 9,680 completion tokens, 5 of 5 checks and `stop`, decode median 150.86 tok/s; +25.61 s (+65.9 %) against the 38.83 s control; not kept
- **Memory and start** - 13.5 GiB weights, F16 KV 13,481 MiB, capacity 1,048,576 tokens; VRAM at ready 33,110 MiB (2,626 MiB less than the NVFP4 build); host pinned weight bytes 197.3 MiB; ready in 5.638 s (Session A) and 6.145 s (Session B)

### Traps

- **Warm-up rule deviation** - Session A sent no discarded 512-token warm-up: the driver flag typo `--ignore_eos` failed (`tune-single-http.py: error: unrecognized arguments: --ignore_eos`); the two probes (519 and 402 completion tokens, finish stop) were the warm-up substitute. The repair session sent a 512-token warm-up; Session A's ladder was not rerun
- **Pack version** - asks NInfer-all 2026-12-22.1 or later; this engine is 2026-12-26.16
- **One slot** - levels above 1 queue; queued levels cannot name a multiagent winner

## Tested, no gain

A setting counts as a gain when its mean is above the control mean by more than the distance between the lowest and highest control round. All runs at 1,048,576 context. The stage 7 tuning levers belong to the profile hypotheses E01-H2 (Basalt one agent), E01-H4 (NInfer-all one agent), E01-H8 (vLLM several agents) and E01-H13 (coding work); the stage 8 builds have no separate hypothesis and sit under E01-H12 (quality) and E01-H14 (PRO 4000).

| Lever | Result | Hypothesis | Verdict |
|---|---|---|---|
| NInfer-all, single thread: drafting off `--spec none` | 74.56 tok/s against control 419.41, -344.85 | E01-H4 | Refuted |
| NInfer-all, single thread: `--draft-tokens 3` | 242.93 against 419.41, -176.47 | E01-H4 | Refuted |
| NInfer-all, single thread: `--draft-tokens 15 --lookup-ngram 8` combined | 498.17 against draft-15 alone 644.29; lookup-8 alone 469.86 (+50.46) did not survive the combine | E01-H4 | Refuted |
| NInfer-all, single thread: `--kv-dtype int8` | 404.51 against 419.41, -14.89 | E01-H4 | Refuted |
| NInfer-all, single thread: `--prefill-chunk 4096` | 404.62 against 419.41, -14.79 | E01-H4 | Refuted |
| Basalt, single thread: `--spec 0` (drafting off) | 45.95 against 424.32, -378.37 | E01-H2 | Refuted |
| Basalt, single thread: `--spec 8` and `--spec 12` | 292.42 and 341.57 against 424.32 | E01-H2 | Refuted |
| Basalt, single thread: `--kv fp8` (and repeat), `--kv fp16` | 440.93 (+16.61) and repeat 442.06 (+19.74) against 424.32 and 422.32, both below the spreads 45.21 and 46.05; `--kv fp16` +3.17; `--kv nvfp4` 222.53 and unstable (306.32, 173.75, 187.53) | E01-H2 | Refuted (null) / Refuted |
| vLLM BF16, several agents: `--max-num-seqs 64` and 16 | 1,520.23 (-9.52) and 1,535.53 (+3.92, below spread 95.30) against 1,529.75 and 1,531.62 | E01-H8 | Refuted (null) |
| vLLM BF16, several agents: `--max-num-batched-tokens 16384` | 1,518.30 against 1,529.75, -11.45 | E01-H8 | Refuted |
| vLLM BF16, several agents: draft depth 7 and 8 | 1,088.07 (-443.23) and 993.80 (-537.50) against 1,531.30 | E01-H8 | Refuted |
| vLLM BF16, several agents: per-batch schedule `[[1,7,15],[8,31,7],[32,128,3]]` | 1,061.33 against 1,531.30, -469.97; at level 8 the schedule drafts 7 | E01-H8 | Refuted |
| vLLM BF16, several agents: prefix caching off | 1,158.27 against 1,531.30, -373.03 | E01-H8 | Refuted |
| vLLM BF16, several agents: drafting off | 174.80 tok/s total (21.86 per agent) against 1,531.30, -1,356.50 | E01-H8 | Refuted |
| vLLM BF16, several agents: `--kv-cache-dtype fp8` | 1,359.57 against 1,531.62, -172.05; `nvfp4_4over6_swa_fp8` refused before loading (`No valid attention backend found for cuda`) | E01-H8 | Refuted |
| vLLM NVFP4, several agents: `--max-num-seqs 64` | 2,822.7 against 2,928.2, -105.5 (-3.60 %), below the round spread 230.9 | E01-H8 | Refuted |
| Basalt, coding: `--spec 0` (drafting off) | 359.90 s against 112.91 s, -246.99 s | E01-H13 | Refuted |
| Basalt, coding: `--spec 8`, `--spec 12`, `--prompt-cache 0` | 114.18, 115.46 and 114.16 s against 112.91 s; `--kv nvfp4` 71.13 s against `--kv fp16` 54.28 s | E01-H13 | Refuted (null) / Refuted |
| NInfer-all, coding: drafting off `--spec none` | 147.33 s against 38.87 s, -108.46 s | E01-H13 | Refuted |
| NInfer-all, coding: `--draft-tokens 15` and 3 | 60.30 s (-21.43) and 46.94 s (-8.07) against 38.87 s; 15 drafts decodes 168 to 174 tok/s against the control 196 to 206 | E01-H13 | Refuted |
| NInfer-all, coding: prefix cache off, lookup 4, lookup 8, lookup 16 | 39.76 s, 45.87 s, 39.09 s, 38.70 s against controls 38.87, 38.82 and 38.82 s; lookup 16 +0.12 s below spread 0.81, lookup 8 -0.22 s (a loss, its magnitude below the spread 0.66 s) | E01-H13 | Refuted (null) / Refuted |
| NInfer-all, coding: `--prefill-chunk 4096`, `--kv-dtype int8`, `--no-cuda-graph` | 55.28 s, 46.72 s and 40.76 s against 38.87 s | E01-H13 | Refuted |
| NInfer-all IQ3_XXS build, stage 8 | 463.9 against 644.8 tok/s (-28.1 %) single thread; coding 64.43 against 38.83 s (+65.9 %); 60/60 and `7391` | E01-H12 | Refuted, not kept |
| Basalt STQ-2.50bpw-Attn3.00 as the Basalt setup on the PRO 6000 | measured only on the PRO 4000 (different card, no same-card control); gains no speed, agents or context over MXFP8; kept as the PRO 4000 small build | E01-H14 | Confirmed as PRO 4000 result, not kept on the PRO 6000 |

## Under test

None

## Not measured or blocked

| Setup | Reason | Hypothesis |
|---|---|---|
| One agent, several cards; several agents, several cards | one card holds every build; the brief excluded the several-card rows. PRO 5000 and PRO 4000 are separate card results, not a several-card comparison | none |
| PRO 5000 for vLLM BF16, Basalt MXFP8, Flare and llama.cpp | not run: stage 6 action 6 ran the PRO 5000 for the single-thread winner (NInfer-all NVFP4 draft-15) and the multiagent winner (vLLM NVFP4) only. Quality, near-1M prompt, coding and agent task were not run on the PRO 5000 for any setup | none |
| PRO 4000 beyond Setup 3 | multiagent, coding, agent task and quality under `--kv int8` not run; BF16 KV does not fit the 24 GB card (31.102 GB used) | none |
| Coding task on vLLM NVFP4, vLLM BF16 tuning, llama.cpp tuning and Flare tuning | vLLM NVFP4: not run in stage 8. vLLM BF16 (118.3 s) and llama.cpp (157.9 s) were outside the 30 % coding scope; Flare (50.0 s) is fallback context. Only NInfer-all and Basalt MXFP8 were tuned | none |
| Agent task on any setup except NInfer-all NVFP4 draft-7 and vLLM BF16 | only the coding winner and the BF16 reference ran the task; tool-call tests also ran only on those two. Anthropic Messages route not tested on either | E01-H13 |
| Claude Code through a start script | not measured | none |
| Quality under tuned flags | not run; quality is each build's screen run. The fixed set scores 60/60 on every build | E01-H12 |
| Near-1M prompt on Basalt MXFP8, llama.cpp and the PRO 5000 | not run; Flare cannot load above 262,144 (fallback) | none |
| Stage 8 candidates not tested: Hyperflare EXL3 4.0 bpw + QAT NVFP4 assistant; Basalt NVFP4 pack `jesdga/Muse-Glimmer-1.5-Basalt`; llama.cpp INT4-Q4_K GGUF | Flare won no profile and its core was not exported; Basalt won no profile and this pack is larger than STQ with Meta NVFP4 bits unchanged; llama.cpp won no profile, its format is read only by llama.cpp and it is lower precision | none |
| Other published builds not downloaded or tested | lower precision or engine outside the brief: NInfer GSQ-RCO IQ2_S 15.425 GB and IQ2_XS 14.609 GB; other Basalt STQ sizes 11.735 to 16.449 GB; the mixed EXL3 4.0 drafter `8412b274`; tqLLM TQ/TQX packs; unsloth and bartowski GGUF sets; llama.cpp Q4_K_M, Q4_K, Q8_0; Meta INT4 checkpoint 16.049 GB (not loaded directly by standard engines) | none |
| 21 engines with a build left out in the approved brief: SGLang, ik_llama.cpp, ExLlamaV3 + TabbyAPI, Barbatos, Strata, NInferno, Seppia, Eke Hive, siphon-engine, tqLLM, RAD, lunatic-local, FreeToken, kaiLLM, FLYX, imp, chonk.cpp, Perence, Zako, Phylotic, Lumenfold | the approved brief screens at most five engines (NInfer-all, Basalt, vLLM, Flare, llama.cpp); none was replaced | none |
| 9 engines without support for the model: TensorRT-LLM, KTransformers, Project Maya, NInfer, Ignis, extensa, qwengine, Rhyolite, Gravel | model not supported (survey section 4) | none |
| Untouched levers | `--draft-tokens 14` (15 is the documented maximum); `--lookup-ngram` 4 and 16 single thread; NInfer `sk4v4` and `rk2v4-e8` KV; `--embedding-residency host`; NInfer 8-slot dflash2 launch (passed `--memory-plan`, not served); Basalt `--suffix-draft`, `--prefill`, `--no-capture` not offered for museglimmer; vLLM draft depth 14 and 16, slots above 64, `--max-num-seqs 128`; `_swa_fp8` KV formats other than `nvfp4_swa_fp8`, `fp8` and the refused `nvfp4_4over6_swa_fp8`; llama.cpp `--swa-full`, `--cache-type-k/v q8_0`, draft depth other than 15, 64 slots; IQ3_XXS multiagent and slot repeat | none |
| Vision (image) and video inputs | out of the brief; Flare is text only; Basalt video is off (no FFmpeg); llama.cpp loaded vision but no image request was sent | none |

## Sources

- [`docs/experiments/muse-glimmer-15-30b-experiments.md`](../../experiments/muse-glimmer-15-30b-experiments.md) - E01-H1 to E01-H14
- `reports/research/muse-glimmer-15-30b/` - the campaign report
- `reports/results/muse-glimmer-15-30b/` - the proof files and key evidence: ladders, quality, codegen, context, new-text, answer-length and load-ladder records for every setup
- [Inference engines (shared)](../shared/inference-engines.md) - published speeds, flags, wrong defaults and proof lines of each engine
- `logs/muse-glimmer-*.log` - server, build, tuning and coding logs, as far as they persist; the coding relay request logs are `logs/muse-glimmer-coding-relay-ninfer.jsonl` and `logs/muse-glimmer-coding-relay-bf16.jsonl`
- `configs/muse-glimmer-chat-template.jinja` - the chat template with `preserve_thinking` used by the agent task


