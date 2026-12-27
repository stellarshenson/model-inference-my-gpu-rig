# Muse Glimmer 1.5 30B - engine screen on one card

**Canonical Experiments Document**

Experiments log for Muse Glimmer 1.5 30B (`meta-models/Muse-Glimmer-1.5-30B`) on one card at 1,048,576 context: which engine gives one agent at least 100 tok/s, which gives several agents the highest total speed where each agent keeps at least half of its level-1 speed and at least 50 tok/s per agent, and whether a build loads at the full context, stays within 2 of 60 questions of the BF16 reference, passes the E30 agent task and fits the RTX PRO 4000 as a smaller build. Engines: Hyperflare, Basalt, vLLM, NInfer-all and llama.cpp on the RTX PRO 6000; the RTX PRO 5000 carries the second result for builds of about 20 GB. The protocol is the [benchmarking plan](../../.claude/skills/research-model/references/benchmarking-plan.md).

> [!IMPORTANT]
> All entries in E01 were pre-registered on 2026-12-26 before any run. Results and verdicts were recorded on 2026-12-27; the targets and acceptance bars are the brief's stated targets and the plan's rules. Predictions name the brief's estimate or published speed with its source, and say "not estimated" where the brief has none.

## Authors

- `@cc` Claude Code

## Problem overview

- **Model** - `meta-models/Muse-Glimmer-1.5-30B`, revision `4bc2b405`, dated 2026-12-18, Apache 2.0 with a usage policy; dense 29.6B parameters with a 1.8B image encoder, 52 layers (39 with a window of 2,048 tokens, 13 with the full context), 2 KV heads, trained context 1,048,576 tokens; drafter DFlash-2 up to 15 tokens
- **KV cache** - one full context, calculated: 14.0 GB in BF16, about 7 GB in FP8, about 4 GB in NVFP4
- **Question** - does Muse Glimmer 1.5 beat Qwen 4 35B-A3B on coding quality and keep enough speed to replace it for coding work (brief, default question)
- **Control** - on this rig Qwen 4 35B-A3B serves 282.74 tok/s for one agent and 3,004.65 tok/s total at 32 agents (brief, Speed estimate); Muse Glimmer has no recipe here, so each hypothesis names the best setup measured so far in the campaign as its control (plan, stage 1)
- **One agent** - target 100 tok/s, mean at level 1, 512 tokens, at 1,048,576 context (brief, default)
- **Several agents** - highest total tok/s at an agent count where each agent keeps at least half of its level-1 speed and at least 50 tok/s per agent (brief, floor: proposal)
- **Coding work** - E30 task `jupyterlab-hello-anim`, DeepSeek Harness, context 262,144, 8 runs, bar 7 of 8, effort high (brief, proposal)
- **Quality bar** - within 2 of 60 questions of the BF16 reference (brief, proposal)
- **Cards** - RTX PRO 6000 main card; RTX PRO 5000 second result for builds of about 20 GB; the RTX PRO 4000 24 GB is not in the plan for language models, and a build of about 13 GB with drafter and 4-bit KV cache is calculated at about 19 GB for the full context, a decision of the Star Colonel (brief, Cards)
- **Engines to screen** - at most five (brief, proposal): Hyperflare (no row in the engine register yet; EXL3 4.0 bpw or NVFP4, exact size in the survey), Basalt (`jesdga/Muse-Glimmer-1.5-Basalt`, Meta NVFP4 bits, 19.3 GB), vLLM with Glimmer support (nightly or the Glimmer branch; Meta BF16 59.6 + 5.5 GB and NVFP4 17.4 + 1.9 GB), NInfer-all (`WaveCut/Muse-Glimmer-1.5-30B-NVFP4-NInfer-all`, 19.3 GB) and llama.cpp (`meta-models/Muse-Glimmer-1.5-30B-GGUF`, 19.2 GB). The stage 3 survey may replace an engine by a faster one and names the reason; all other TEST engines are left out by the brief
- **Out of scope** - images and video are not measured (brief, proposal); the Flare package and Seppia are left out (brief, Approvals and limits)

## Setup

- **Rig** - WSL2; RTX PRO 6000 Blackwell Max-Q 96 GB at 300 W (nvidia-smi index 1), RTX PRO 5000 72 GB (index 2), RTX PRO 4000 24 GB (index 0), all sm_120; no Docker GPU access, engines installed natively; each server uses one card, and results of different cards are not a comparison of engines
- **Request** - `src/scripts/bench_saturation.py` with `--base-url`, `--csv-out`, `--md-out` and `--timeout 3600`: 512 output tokens, temperature 0, fixed prompt, levels 1, 2, 4, 8, 16, 32, three rounds, one discarded warm-up, 0 failed requests (plan, Rules for every measurement)
- **Context** - 1,048,576 tokens; the load ladder tries 1,048,576 first, then the engine's memory tunings at the same context, then 786,432, 655,360, 524,288, 262,144 and 131,072 in order, recording every attempt (plan, Rules for every measurement); a reading below the maximum is a fallback result and cannot win a profile unless no engine loads the maximum (plan, stage 1)
- **Probes** - before any measurement `What is 2+2?` must give `4` and `What is 1234*2?` must give `2468` (plan, Rules for every measurement)
- **Numbers** - total and per agent are means of the rounds; ranges are the lowest and highest round; the one-agent score is the level-1 mean at 512 tokens; the half-rate point is the largest tested level where the mean per request is at least half of the level-1 mean (plan, Rules for every measurement)
- **Quality set** - `src/scripts/run_quality.py`, 60 fixed questions, exact match; the BF16 reference is measured once, in the first engine that holds the original weights, before the other builds are scored (plan, stages 6 and 9)
- **Coding task** - `src/scripts/qbench_agent.py`, E30 task `jupyterlab-hello-anim`, DeepSeek Harness, context 262,144, 8 runs, effort high (brief, Coding work)
- **Sampling** - publisher: temperature 1.0, top_p 0.95, top_k 64; effort xhigh by default and high for the agent task (brief, Model and Coding work); the saturation ladder runs at temperature 0
- **Engines and builds** - the five engines and builds of the brief, listed in Problem overview; engine versions and the Hyperflare size come from the stage 3 survey (plan, stage 3)
- **Registration** - all hypotheses of E01 were registered on 2026-12-26 before any run; the protocol is `.claude/skills/research-model/references/benchmarking-plan.md` and the targets are the campaign brief of 2026-12-25

## E01 - engine-screen

Tests the engine screen of the brief: one agent at 100 tok/s, several agents under the half-rate and 50 tok/s rule, loading at 1,048,576 context, quality within 2 of 60 questions of the BF16 reference, the E30 agent task and a smaller build on the RTX PRO 4000. Standing guardrails: every speed reading at 1,048,576 context with `bench_saturation.py`, 512 tokens, three rounds, temperature 0 and 0 failed requests; both probes pass (plan, Rules for every measurement).

### E01-H1 hyperflare-one-agent

- **Hypothesis** - Because a Hyperflare build (EXL3 4.0 bpw or NVFP4) fits one card at 1,048,576 context and the model's DFlash-2 drafter adds accepted tokens per step, Hyperflare with one slot gives one agent at least 100 tok/s, mean at level 1, 512 tokens, at 1,048,576 context
- **Lever** - engine - Hyperflare (no row in the engine register yet) with its EXL3 4.0 bpw or NVFP4 build, DFlash-2 drafter up to 15 tokens, one slot, context 1,048,576; no control setup (the best setup measured so far in the campaign, plan stage 1)
- **Mechanism** - a dense 29.6B model at about 4 bits moves about 14.8 GB per token step, and drafting adds accepted tokens per step; the weights and an NVFP4 KV cache of about 4 GB stay on the 96 GB card
- **Prediction** - 274.60 and 284.65 tok/s with drafter published for one agent on an RTX PRO 6000 (Hyperflare 4.0 bpw, its own prompts, KV cache limited to 32K in the second run, power limit not stated; brief, Speed estimate); 60 to 78 tok/s calculated without drafter for NVFP4 (brief, Speed estimate)
- **Acceptance bar** - at least 100 tok/s, mean at level 1, 512 tokens, at 1,048,576 context (brief, One agent target)
- **Result** - Hyperflare (Flare) 0.7.11, EXL3 6.0 bpw + QAT NVFP4 assistant, one slot, DFlash-2: one-agent level-1 mean 438.3 tok/s at 512 tokens (rounds 368.7, 473.5, 472.7), 0 of 189 failed, at fallback context 262,144 only; requests were clamped to fixed temperature 1.0 (screen.md, Flare section). 1,048,576 did not load: `ignition export: error: unrecognized arguments: --context 1048576`, recipe fixes context 262,144. Against the bar (at least 100 tok/s at 1,048,576 context): speed exceeds 100 tok/s but the context condition is missed.
- **Verdict** - Refuted; 438.3 tok/s level-1 mean at 512 tokens exceeds 100 tok/s, but only at fallback context 262,144 because 1,048,576 was refused at export, so the bar at 1,048,576 is missed
- **Log**
  - log: 2026-12-26 @cc - registered
  - log: 2026-12-26 @cc - field Prediction updated
  - log: 2026-12-26 @cc - register row is Flare (Hyperflare); stage 4 build is EXL3 6.0 bpw + assistant EXL3 6.0 bpw (aktor-lab repos, 26.505 GB; estimate.md section 4)
  - log: 2026-12-27 @cc - result recorded
  - log: 2026-12-27 @cc - verdict recorded: Refuted

### E01-H2 basalt-one-agent

- **Hypothesis** - Because the Basalt NVFP4 build of 19.3 GB fits one card at 1,048,576 context and the model's DFlash-2 drafter adds accepted tokens per step, Basalt with one slot gives one agent at least 100 tok/s, mean at level 1, 512 tokens, at 1,048,576 context
- **Lever** - engine - Basalt with jesdga/Muse-Glimmer-1.5-Basalt (Meta NVFP4 bits, 19.3 GB), DFlash-2 drafter, one slot, context 1,048,576; no control setup (the best setup measured so far in the campaign, plan stage 1)
- **Mechanism** - the 19.3 GB build fits the 96 GB card with the full-context KV cache; with the DFlash-2 drafter, drafting adds accepted tokens per step
- **Prediction** - 60 to 78 tok/s calculated without drafter for NVFP4 (brief, Speed estimate); the brief gives no published speed for Basalt
- **Acceptance bar** - at least 100 tok/s, mean at level 1, 512 tokens, at 1,048,576 context (brief, One agent target)
- **Result** - Basalt 0.11.0, MXFP8 30.14 GiB pack, 1,048,576 context, one slot, DFlash-2: one-agent level-1 mean 402.0 tok/s at 512 tokens (rounds 410.3, 387.3, 408.4), 0 of 189 failed (screen.md, Basalt section). Tuned confirmed setup `--kv int8 --spec 16`: 420.1 tok/s at level 1 (rounds 400.6, 420.4, 439.2) (tuning.md 1.5, 1.8). Against the bar (at least 100 tok/s at 1,048,576 context): met.
- **Verdict** - Confirmed; 402.0 tok/s in the screen and 420.1 tok/s tuned, level-1 mean at 1,048,576 context, both at least 100 tok/s
- **Log**
  - log: 2026-12-26 @cc - registered
  - log: 2026-12-27 @cc - result recorded
  - log: 2026-12-27 @cc - verdict recorded: Confirmed

### E01-H3 vllm-one-agent

- **Hypothesis** - Because vLLM with Glimmer support runs the Meta BF16 or NVFP4 build on one card at 1,048,576 context with the model's DFlash-2 drafter, vLLM with one slot gives one agent at least 100 tok/s, mean at level 1, 512 tokens, at 1,048,576 context
- **Lever** - engine - vLLM with Glimmer support (nightly or the Glimmer branch), Meta BF16 build (59.6 + 5.5 GB) or NVFP4 build (17.4 + 1.9 GB), DFlash-2 drafter, one slot, context 1,048,576; no control setup (the best setup measured so far in the campaign, plan stage 1)
- **Mechanism** - the engine loads the published build and its drafter; the BF16 build fits the 96 GB card with the 14.0 GB BF16 KV cache and the NVFP4 build with the about 4 GB NVFP4 KV cache
- **Prediction** - 413.5 tok/s with drafter published on an RTX 5090 at 400 W for vLLM (brief, Speed estimate), not on an RTX PRO 6000; 60 to 78 tok/s calculated without drafter for NVFP4 and 17 to 22 tok/s for BF16 (brief, Speed estimate)
- **Acceptance bar** - at least 100 tok/s, mean at level 1, 512 tokens, at 1,048,576 context (brief, One agent target)
- **Result** - vLLM 0.36.0rc1.dev801, Meta BF16 59.582 GB + BF16 DFlash-2 drafter 5.544 GB, 1,048,576 context, one slot, BF16 KV: one-agent level-1 mean 255.5 tok/s at 512 tokens (rounds 225.4, 270.8, 270.4), 0 of 189 failed (screen.md, vLLM section). Not tuned: 61.0% of the 418.7 tok/s of NInfer-all, outside the stage 7 30% scope (tuning.md section 1). Against the bar (at least 100 tok/s at 1,048,576 context): met.
- **Verdict** - Confirmed; 255.5 tok/s level-1 mean at 1,048,576 context, at least 100 tok/s
- **Log**
  - log: 2026-12-26 @cc - registered
  - log: 2026-12-26 @cc - field Prediction updated
  - log: 2026-12-27 @cc - result recorded
  - log: 2026-12-27 @cc - verdict recorded: Confirmed

### E01-H4 ninfer-one-agent

- **Hypothesis** - Because NInfer-all serves the WaveCut NVFP4 build of 19.3 GB on one card at 1,048,576 context with the model's DFlash-2 drafter, NInfer-all with one slot gives one agent at least 100 tok/s, mean at level 1, 512 tokens, at 1,048,576 context
- **Lever** - engine - NInfer-all with WaveCut/Muse-Glimmer-1.5-30B-NVFP4-NInfer-all (19.3 GB), DFlash-2 drafter, one slot, context 1,048,576; no control setup (the best setup measured so far in the campaign, plan stage 1)
- **Mechanism** - the NVFP4 build stays on the 96 GB card with the full-context KV cache, and with the DFlash-2 drafter, drafting adds accepted tokens per step
- **Prediction** - 60 to 78 tok/s calculated without drafter for NVFP4 (brief, Speed estimate); the brief gives no published speed for NInfer-all
- **Acceptance bar** - at least 100 tok/s, mean at level 1, 512 tokens, at 1,048,576 context (brief, One agent target)
- **Result** - NInfer-all 2026-12-26.16, WaveCut NVFP4 19.3 GB build, 1,048,576 context, one slot, DFlash-2: one-agent level-1 mean 418.7 tok/s at 512 tokens (rounds 390.4, 433.3, 432.6), 0 of 189 failed (screen.md, NInfer-all section). Tuned winner `--draft-tokens 15`: 644.8 tok/s (rounds 602.1, 663.1, 669.3), +226.3 tok/s (+54.1%) over its 418.48 control; new-text readings 371.32 own prompt and 736.33 cooled common prompt (tuning.md 1.5, 1.6, 1.8). Against the bar (at least 100 tok/s at 1,048,576 context): met.
- **Verdict** - Confirmed; 418.7 tok/s in the screen and 644.8 tok/s tuned, level-1 mean at 1,048,576 context, both at least 100 tok/s
- **Log**
  - log: 2026-12-26 @cc - registered
  - log: 2026-12-27 @cc - result recorded
  - log: 2026-12-27 @cc - verdict recorded: Confirmed

### E01-H5 llamacpp-one-agent

- **Hypothesis** - Because the Meta GGUF build of 19.2 GB fits one card at 1,048,576 context, llama.cpp with one slot gives one agent at least 100 tok/s, mean at level 1, 512 tokens, at 1,048,576 context
- **Lever** - engine - llama.cpp with meta-models/Muse-Glimmer-1.5-30B-GGUF (19.2 GB), one slot, context 1,048,576; no control setup (the best setup measured so far in the campaign, plan stage 1)
- **Mechanism** - the 19.2 GB build fits the 96 GB card with the full-context KV cache; with the model's DFlash-2 drafter, drafting adds accepted tokens per step
- **Prediction** - not estimated for the GGUF build; the brief gives no published speed or calculation for it (its calculated bands without drafter are 60 to 78 tok/s for NVFP4 and 17 to 22 tok/s for BF16)
- **Acceptance bar** - at least 100 tok/s, mean at level 1, 512 tokens, at 1,048,576 context (brief, One agent target)
- **Result** - llama.cpp b13721, Meta BF16 GGUF 65.136 GB (model, drafter, mmproj), 1,048,576 context, one slot, DFlash-2: one-agent level-1 mean 202.6 tok/s at 512 tokens (rounds 175.7, 213.9, 218.1), 0 of 189 failed (screen.md, llama.cpp section). Not tuned: 48.4% of the 418.7 tok/s of NInfer-all, outside the stage 7 30% scope (tuning.md section 1). Against the bar (at least 100 tok/s at 1,048,576 context): met.
- **Verdict** - Confirmed; 202.6 tok/s level-1 mean at 1,048,576 context, at least 100 tok/s
- **Log**
  - log: 2026-12-26 @cc - registered
  - log: 2026-12-27 @cc - result recorded
  - log: 2026-12-27 @cc - verdict recorded: Confirmed

### E01-H6 hyperflare-several-agents

- **Hypothesis** - Because Hyperflare serves active agents over one server at 1,048,576 context, Hyperflare gives several agents the highest total tok/s at a level where each agent keeps at least half of its level-1 speed and at least 50 tok/s per agent
- **Lever** - agent count on the many-agents launch, up to 32 slots (one slot and the engine's maximum where fewer than 32 are allowed), build of E01-H1, context 1,048,576; control: 1 agent on the same server
- **Mechanism** - active agents share steps on one server; the NVFP4 KV cache of about 4 GB per full context (brief, Model) leaves memory for several agents
- **Prediction** - 961.52 tok/s total at 16 agents with drafter published on an RTX PRO 6000 (Hyperflare 4.0 bpw, its own prompts, KV cache limited to 32K in the second run, power limit not stated; brief, Speed estimate)
- **Acceptance bar** - highest total tok/s at a level where each agent keeps at least half of its level-1 speed and at least 50 tok/s per agent (brief, Several agents target)
- **Result** - Hyperflare (Flare) 0.7.11, EXL3 6.0 bpw + QAT NVFP4 assistant, 32-slot many-agents launch at fallback context 262,144, fixed temperature 1.0: level-1 per-request 424.1 tok/s; passing levels 2 and 4; highest passing level 4 with 1195.4 tok/s total and 299.9 per agent (70.7% of level-1); level 32 total 1500.8 at 49.0 per agent (below the 50 tok/s floor); 0 of 189 failed (screen.md, Flare section). 1,048,576 did not load, so the reading names no winner; it is also below vLLM NVFP4 2928.2 tok/s total at level 8 (391.3 per agent) and vLLM BF16 1635.2 at level 8 (quants.md 1; tuning.md 2.5). Bar: highest total passing the half-speed and 50 tok/s rule; not met.
- **Verdict** - Refuted; highest passing level 4 gives 1195.4 tok/s total and 299.9 per agent at fallback context 262,144, below vLLM 2928.2 tok/s total at level 8, and 1,048,576 did not load
- **Log**
  - log: 2026-12-26 @cc - registered
  - log: 2026-12-26 @cc - field Prediction updated
  - log: 2026-12-26 @cc - register row is Flare (Hyperflare); stage 4 build is EXL3 6.0 bpw + assistant EXL3 6.0 bpw (aktor-lab repos, 26.505 GB; estimate.md section 4)
  - log: 2026-12-27 @cc - result recorded
  - log: 2026-12-27 @cc - verdict recorded: Refuted

### E01-H7 basalt-several-agents

- **Hypothesis** - Because Basalt serves active agents over one server at 1,048,576 context, Basalt gives several agents the highest total tok/s at a level where each agent keeps at least half of its level-1 speed and at least 50 tok/s per agent
- **Lever** - agent count on the many-agents launch, up to 32 slots (one slot and the engine's maximum where fewer than 32 are allowed), build of E01-H2 (19.3 GB NVFP4), context 1,048,576; control: 1 agent on the same server
- **Mechanism** - active agents share steps on one server; the KV cache of about 4 GB in NVFP4 per full context (brief, Model) sets how many sequences fit
- **Prediction** - not estimated; the brief gives no published speed or calculation for Basalt with several agents
- **Acceptance bar** - highest total tok/s at a level where each agent keeps at least half of its level-1 speed and at least 50 tok/s per agent (brief, Several agents target)
- **Result** - Basalt 0.11.0, MXFP8 30.14 GiB pack, 32-slot many-agents launch at 1,048,576 context: level-1 per-request 401.2 tok/s; passing levels 1 and 2; highest passing level 2 with 480.3 tok/s total and 240.2 per agent (59.9% of level-1); levels 4 and 8 below half speed; level 32 total 649.5 at 20.3 per agent; 0 of 189 failed (screen.md, Basalt section). Tuned one-slot ladder, queued: level 2 435.5 total and 326.1 per agent (tuning.md 1.5). Not the highest: vLLM NVFP4 2928.2 tok/s total at level 8 (391.3 per agent, quants.md 1) and vLLM BF16 1635.2 at level 8 (tuning.md 2.5) are higher. Bar: highest total passing the half-speed and 50 tok/s rule; not met.
- **Verdict** - Refuted; highest passing level 2 gives 480.3 tok/s total and 240.2 per agent, below vLLM 2928.2 tok/s total at level 8
- **Log**
  - log: 2026-12-26 @cc - registered
  - log: 2026-12-27 @cc - result recorded
  - log: 2026-12-27 @cc - verdict recorded: Refuted

### E01-H8 vllm-several-agents

- **Hypothesis** - Because vLLM serves active agents over one server at 1,048,576 context, vLLM gives several agents the highest total tok/s at a level where each agent keeps at least half of its level-1 speed and at least 50 tok/s per agent
- **Lever** - agent count on the many-agents launch, up to 32 slots (one slot and the engine's maximum where fewer than 32 are allowed), build of E01-H3 (BF16 or NVFP4), context 1,048,576; control: 1 agent on the same server
- **Mechanism** - continuous batching shares steps across active agents; the about 4 GB NVFP4 KV cache per full context (brief, Model) fits several sequences in the 96 GB card
- **Prediction** - not estimated; the brief gives 413.5 tok/s with drafter published on an RTX 5090 at 400 W for vLLM with no agent count
- **Acceptance bar** - highest total tok/s at a level where each agent keeps at least half of its level-1 speed and at least 50 tok/s per agent (brief, Several agents target)
- **Result** - vLLM 0.36.0rc1.dev801, 32-slot many-agents launch at 1,048,576 context. Tuned BF16 + BF16 DFlash-2, `--kv-cache-dtype nvfp4_swa_fp8` + `VLLM_KV_CACHE_LAYOUT=BLNHC`: level-1 per-request 271.1 tok/s; passing levels 1, 2, 4, 8; level 8 1635.2 tok/s total and 205.3 per agent (75.7% of level-1); levels 16 and 32 have higher totals (2148.6 at 134.7 per agent; 2104.3 at 66.4) and fail the half-speed rule; +102.66 tok/s over the 1532.57 control (tuning.md 2.5, 2.7). Stage 8 kept NVFP4 build + NVFP4 assistant with the same flags: level-1 661.5 per request; level 8 2928.2 tok/s total and 391.3 per agent (59.2% of level-1); level 32 4547.0 total at 151.4 per agent; 0 of 189 failed (quants.md 1; quants-vllm-nvfp4.md). The highest passing total of the campaign: vLLM NVFP4 level 8 2928.2 tok/s; next NInfer-all 1007.0 at level 16, llama.cpp 521.5 at level 4, Basalt 480.3 at level 2 (screen.md). Bar: highest total passing the half-speed and 50 tok/s rule; met.
- **Verdict** - Confirmed; vLLM NVFP4 level 8 gives 2928.2 tok/s total and 391.3 per agent (59.2% of level-1, above the 50 tok/s floor), the highest passing total; tuned BF16 level 8 1635.2 total and 205.3 per agent
- **Log**
  - log: 2026-12-26 @cc - registered
  - log: 2026-12-26 @cc - field Prediction updated
  - log: 2026-12-27 @cc - result recorded
  - log: 2026-12-27 @cc - verdict recorded: Confirmed

### E01-H9 ninfer-several-agents

- **Hypothesis** - Because NInfer-all serves active agents over one server at 1,048,576 context, NInfer-all gives several agents the highest total tok/s at a level where each agent keeps at least half of its level-1 speed and at least 50 tok/s per agent
- **Lever** - agent count on the many-agents launch, up to 32 slots (one slot and the engine's maximum where fewer than 32 are allowed), build of E01-H4 (19.3 GB NVFP4), context 1,048,576; control: 1 agent on the same server
- **Mechanism** - active agents share steps on one server; the about 4 GB NVFP4 KV cache per full context (brief, Model) leaves room for several sequences
- **Prediction** - not estimated; the brief gives no published speed or calculation for NInfer-all with several agents
- **Acceptance bar** - highest total tok/s at a level where each agent keeps at least half of its level-1 speed and at least 50 tok/s per agent (brief, Several agents target)
- **Result** - NInfer-all 2026-12-26.16, WaveCut NVFP4 19.3 GB build, 32-slot many-agents launch at 1,048,576 context with `--spec none` (drafting off, engine limit above 8 slots), shared KV pool: level-1 per-request 74.4 tok/s; passing levels 1 to 16; highest passing level 16 with 1007.0 tok/s total and 63.1 per agent (84.7% of level-1); level 32 reaches 1495.8 total but 46.9 per agent is below the 50 tok/s floor; 0 of 189 failed (screen.md, NInfer-all section). Tuned single-thread NVFP4 draft-15 ladder, one slot and queued: level-1 644.8; highest passing level 2 with 669.1 total and 501.5 per agent (tuning.md 1.5). Not the highest: vLLM NVFP4 2928.2 tok/s total at level 8 (391.3 per agent, quants.md 1). Bar: highest total passing the half-speed and 50 tok/s rule; not met.
- **Result (correction)** - Tuned single-thread NVFP4 draft-15 ladder, one slot and queued: level-1 644.8; passing levels 1, 2, 4; brief-rule result level 2 with 669.1 total and 501.5 per agent; the original sentence claiming the highest passing level is 2 is wrong because level 4 at 665.3 / 346.3 (53.7% of level-1, above 322.4) passes
- **Verdict** - Refuted; best passing total 1007.0 tok/s at level 16 (63.1 per agent) on the 32-slot ladder and 669.1 at level 2 (501.5 per agent) on the tuned one-slot ladder, both below vLLM 2928.2 tok/s total at level 8
- **Log**
  - log: 2026-12-26 @cc - registered
  - log: 2026-12-27 @cc - result recorded
  - log: 2026-12-27 @cc - verdict recorded: Refuted
  - log: 2026-12-27 @cc - result recorded (correction)

### E01-H10 llamacpp-several-agents

- **Hypothesis** - Because llama.cpp serves active agents over one server at 1,048,576 context, llama.cpp gives several agents the highest total tok/s at a level where each agent keeps at least half of its level-1 speed and at least 50 tok/s per agent
- **Lever** - agent count on the many-agents launch, up to 32 slots (one slot and the engine's maximum where fewer than 32 are allowed), build of E01-H5 (19.2 GB GGUF), context 1,048,576; control: 1 agent on the same server
- **Mechanism** - active agents share each step on one server; the KV cache format sets how many sequences fit at 1,048,576 context (brief, Model)
- **Prediction** - not estimated; the brief gives no published speed or calculation for the GGUF build with several agents
- **Acceptance bar** - highest total tok/s at a level where each agent keeps at least half of its level-1 speed and at least 50 tok/s per agent (brief, Several agents target)
- **Result** - llama.cpp b13721, Meta BF16 GGUF 65.136 GB, 32-slot many-agents launch at 1,048,576 context, unified KV pool, DFlash-2: level-1 per-request 208.1 tok/s; passing levels 2 and 4; highest passing level 4 with 521.5 tok/s total and 133.0 per agent (63.9% of level-1); level 8 697.6 total at 89.0 per agent (below half speed); level 16 highest total 760.5 at 48.6 per agent (below the 50 tok/s floor); level 32 714.4 total at 23.1 per agent; 0 of 189 failed (screen.md, llama.cpp section). Not the highest: vLLM NVFP4 2928.2 tok/s total at level 8 (391.3 per agent, quants.md 1). Bar: highest total passing the half-speed and 50 tok/s rule; not met.
- **Verdict** - Refuted; highest passing level 4 gives 521.5 tok/s total and 133.0 per agent, below vLLM 2928.2 tok/s total at level 8
- **Log**
  - log: 2026-12-26 @cc - registered
  - log: 2026-12-27 @cc - result recorded
  - log: 2026-12-27 @cc - verdict recorded: Refuted

### E01-H11 max-context-load

- **Hypothesis** - Because the BF16 build (59.6 + 5.5 GB) and the NVFP4 builds (17.4 + 1.9 GB, 19.2 GB and 19.3 GB) fit the 96 GB PRO 6000 with a full-context KV cache of 4 to 14 GB, at least one engine loads Muse Glimmer at 1,048,576 context and answers both arithmetic probes
- **Lever** - context - the maximum trained context 1,048,576 on the RTX PRO 6000 for each eligible engine, with the load ladder at that context first; no control setup
- **Mechanism** - weights plus the full-context KV cache must fit the 96 GB card; the KV cache is 14.0 GB in BF16, about 7 GB in FP8 and about 4 GB in NVFP4 (brief, Model)
- **Prediction** - not estimated; the brief gives the fit: the BF16 build (59.6 + 5.5 GB) and the NVFP4 builds fit the 96 GB card with 14.0 GB BF16 or about 4 GB NVFP4 KV cache (brief, Model and Engines to screen)
- **Acceptance bar** - at least one engine loads at 1,048,576 context and answers the two probes correctly (brief, speed runs at 1,048,576 context; plan, Rules for every measurement)
- **Result** - Four of five screen engines loaded the trained maximum 1,048,576 context on both one-agent and many-agents launches and answered the two probes 4 and 2468: vLLM 0.36.0rc1.dev801 (BF16 and NVFP4), Basalt 0.11.0 (MXFP8; STQ-2.50 also loaded 1,048,576 on the RTX PRO 4000), NInfer-all 2026-12-26.16 (NVFP4 and IQ3_XXS) and llama.cpp b13721 (BF16 GGUF); 0 failed requests in every ladder (screen.md; quants.md 1 to 3). Flare 0.7.11 did not load 1,048,576: `ignition export: error: unrecognized arguments: --context 1048576`, and loaded 262,144 only (screen.md, Flare section). Bar: at least one engine loads at 1,048,576 and answers both probes; met by four engines.
- **Result (correction)** - The four screen setups (vLLM BF16, Basalt MXFP8, NInfer-all NVFP4, llama.cpp BF16) loaded 1,048,576 on both one-agent and many-agents launches and answered the probes 4 and 2468; the stage 8 builds (vLLM NVFP4, Basalt STQ-2.50, NInfer-all IQ3_XXS) loaded 1,048,576 on one launch each; Flare loaded only 262,144
- **Verdict** - Confirmed; vLLM, Basalt, NInfer-all and llama.cpp loaded 1,048,576 context and answered both probes 4 and 2468; Flare loaded only 262,144
- **Log**
  - log: 2026-12-26 @cc - registered
  - log: 2026-12-26 @cc - field Prediction updated
  - log: 2026-12-27 @cc - result recorded
  - log: 2026-12-27 @cc - verdict recorded: Confirmed
  - log: 2026-12-27 @cc - result recorded (correction)

### E01-H12 quality-bf16-reference

- **Hypothesis** - Because the quantised builds keep the model's answers on exact-answer questions, each screened build scores within 2 of 60 questions of the BF16 reference
- **Lever** - build precision - the BF16 reference against each screened build on `src/scripts/run_quality.py`, 60 fixed questions, exact match; control: the BF16 reference
- **Mechanism** - the allowed difference is 2 of 60 questions; the BF16 reference is measured first in the first engine that holds the original weights, and a build that loses more than 2 answers is outside it (plan, stages 6 and 9)
- **Prediction** - not estimated; the brief gives no quality prediction or published score
- **Acceptance bar** - within 2 of 60 questions of the BF16 reference (brief, allowed quality difference)
- **Result** - BF16 reference (vLLM BF16, Meta BF16 weights 59.582 GB + 5.544 GB drafter): 60 of 60 correct (100.0%) on the 60 fixed questions, written first at 2026-12-26T19:04:36Z before the other builds were scored (screen.md, vLLM section). Every screened build scored 60 of 60: Basalt MXFP8, Flare EXL3 6.0 bpw, NInfer-all NVFP4 and llama.cpp BF16 (screen.md); stage 8 builds vLLM NVFP4, NInfer-all IQ3_XXS and Basalt STQ-2.50bpw also 60 of 60 (quants.md 1 to 3). Difference from the reference 0 on every build. Bar: within 2 of 60 questions (at least 58); met everywhere.
- **Verdict** - Confirmed; BF16 reference 60 of 60 and every screened and stage 8 build 60 of 60, difference 0 against the allowed 2 of 60
- **Log**
  - log: 2026-12-26 @cc - registered
  - log: 2026-12-27 @cc - result recorded
  - log: 2026-12-27 @cc - verdict recorded: Confirmed

### E01-H13 agent-hello-anim

- **Hypothesis** - Because the coding winner of the screen keeps its tool calls and code generation at 262,144 context, it passes at least 7 of 8 runs of the E30 task `jupyterlab-hello-anim` with DeepSeek Harness at effort high
- **Lever** - setup - the coding winner of stage 7 as the model of a coding agent, DeepSeek Harness, task `jupyterlab-hello-anim`, context 262,144, 8 runs, effort high; control: the BF16 reference on the same task and harness (plan, stage 10)
- **Mechanism** - the task needs many tool calls in sequence and code that builds; the pass rate is measured with the harness and the reasoning effort fixed (plan, stage 10)
- **Prediction** - not estimated; the brief gives no published pass rate for this task
- **Acceptance bar** - at least 7 of 8 runs with reward 1 (brief, Coding work target; proposal)
- **Result** - E30 jupyterlab-hello-anim, DeepSeek Harness 0.1.5-rc.1, context 262,144, effort high: NInfer-all NVFP4 draft-7 (coding winner) 8 of 8 runs reward 1, pass rate 1.00; vLLM BF16 reference 8 of 8 runs reward 1, pass rate 1.00; difference 0.00; bar 7 of 8 met
- **Verdict** - Confirmed; NInfer-all NVFP4 draft-7 (coding winner) 8 of 8 runs reward 1, pass rate 1.00 against the bar 7 of 8; vLLM BF16 reference 8 of 8, pass rate 1.00; difference 0.00
- **Log**
  - log: 2026-12-26 @cc - registered
  - log: 2026-12-27 @cc - result recorded
  - log: 2026-12-27 @cc - verdict recorded: Confirmed

### E01-H14 pro4000-small-build

- **Hypothesis** - Because a build of about 13 GB with drafter and a 4-bit KV cache is calculated at about 19 GB for the full context, a smaller build loads on the 24 GB RTX PRO 4000 and scores within 2 of 60 questions of the BF16 reference
- **Lever** - card and build size - a smaller build of about 13 GB with drafter and 4-bit KV cache on the RTX PRO 4000 24 GB at 1,048,576 context, which needs a decision of the Star Colonel (brief, Cards); control: the BF16 reference on the quality set
- **Mechanism** - the brief calculates about 19 GB for the full context inside the 24 GB card; a build outside the allowed 2 of 60 questions is not a candidate (brief, Cards)
- **Prediction** - not estimated; the brief calculates about 19 GB for the full context of a build of about 13 GB with drafter and 4-bit KV cache (brief, Cards)
- **Acceptance bar** - the smaller build loads on the RTX PRO 4000 at 1,048,576 context and scores within 2 of 60 questions of the BF16 reference (brief, Cards and allowed quality difference)
- **Result** - Basalt 0.11.0 with the smaller build STQ-2.50bpw-Attn3.00 (13.306 GB, avg 2.59 bpw, DFlash-2 drafter) on the RTX PRO 4000 24 GB with `--kv nvfp4`: loaded at 1,048,576 context (attempt 2 without `--draft-vocab none`, ready 7,741 ms, 9,727 MiB VRAM free with everything loaded), probes answered 4 and 2468, 0 failed requests; near-1M prompt of 1,034,992 tokens answered `7391` (quants.md 3; quants-pro4000.md). Quality 60 of 60 (100.0%) against the BF16 reference 60 of 60, difference 0. Bar: loads at 1,048,576 on the RTX PRO 4000 and scores within 2 of 60 questions; met.
- **Verdict** - Confirmed; STQ-2.50bpw-Attn3.00 loads at 1,048,576 context on the RTX PRO 4000 and scores 60 of 60 against the BF16 reference 60 of 60 (difference 0, bar within 2 of 60)
- **Log**
  - log: 2026-12-26 @cc - registered
  - log: 2026-12-27 @cc - result recorded
  - log: 2026-12-27 @cc - verdict recorded: Confirmed
