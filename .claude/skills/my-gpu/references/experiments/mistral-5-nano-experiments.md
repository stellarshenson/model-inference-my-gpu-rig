# Mistral 5 Nano - engine screen on one card

**Canonical Experiments Document**

Experiments log for Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) on one card at 1,048,576 context: which engine gives one agent the highest speed, and which gives several agents the highest total speed with at least 70 tok/s per agent. Basalt ran on the RTX PRO 5000 and the RTX PRO 6000; Eke Hive, NInfer-all, vLLM and Flare ran on the RTX PRO 6000. The setups, full ladders and start scripts are in the [recipe](../recipes/models/mistral-5-nano.md).

> [!IMPORTANT]
> All entries were written after the runs: E01 to E08 on 2026-12-24, E09 to E11 on 2026-12-25. No hypothesis was registered before its run. The targets and the accept rule are older than the runs: they are in the design and the benchmarking plan. A prediction that no document held before the run is marked "not recorded before the run".

## Authors

- `@cc` Claude Code

## Problem overview

- **Model** - 95.2B parameters, 6.7B active per token, mixture-of-experts, experts in MXFP4, built-in drafter (MTP), 1,048,576 context
- **One agent** - target 140 tok/s
- **Several agents** - highest total speed at an agent count with a mean of at least 70 tok/s per agent. The Star Colonel decided this on 2026-12-25. The entries E01 to E08 were judged under the rule of 2026-12-24, which also asked for at least half of the one-agent speed of the same setup; "the rule in force" in these entries means that earlier rule. Their logs state the effect of the change
- **Accept rule for a lever** - its gain over the control mean must be larger than the control spread, the highest minus the lowest control round (`.claude/skills/research-model/references/benchmarking-plan.md`, stage 7, accepted by the Star Colonel on 2026-12-25)
- **Quality bar** - at least 57 of 60 questions correct
- **Flare** - it always uses temperature 1.0. Its speeds are compared with Basalt at 1.0 (E10-H42); the ladders and repeats of all other entries are at temperature 0

## Setup

- **Cards** - RTX PRO 6000 Max-Q 96 GB at 300 W (nvidia-smi index 1) and RTX PRO 5000 72 GB (index 2). Each server used one card. Results of different cards are not a comparison of engines
- **Host load** - other projects used the processor in all runs. Each result names the 1-minute load average on 64 threads. Speeds measured at different host load are not a proven ranking
- **Request** - `src/scripts/bench_saturation.py`, 512 output tokens, temperature 0, in E10 temperature 1.0, effort `high`, one discarded warm-up; no request of a reported ladder failed
- **Prompts** - the built-in prompt of the script, and the three other prompts below, sent with `--prompt`
- **Numbers** - total and per agent are means of the rounds; ranges are the lowest and highest round
- **Files** - the per-run files named in this log were removed from `reports/results/mistral-5-nano/` on 2026-12-25 and are in git at commit `b4b7389`; read one with `git show b4b7389:reports/results/mistral-5-nano/<file>`. The folder keeps the proof files and the tool-call requests. Engine logs `logs/mistral-5-nano-*.log`, not in git

### Other prompts

1. Write a long practical guide for a small town library that wants to lend musical instruments. Explain how to choose the first forty instruments, how to insure and repair them, how to write the loan agreement, how to teach staff to check a returned violin or trumpet, and how to handle damage without discouraging families. Include a yearly budget with invented but plausible figures, a calendar for the first year and three short stories of typical borrowers. Use numbered sections and plain English.
2. Explain to an experienced sailor how to plan a solo crossing from Galway to the Azores in a nine metre boat. Discuss the season, currents, sail plan, watch keeping, sleep, water, food, spare parts, communication, and what to do when the self-steering gear fails in heavy weather. Give a day by day outline of the passage with distances and decisions, and close with a list of mistakes that other sailors reported. Write complete paragraphs.
3. Describe the history and the working of the mechanical tower clock for a museum catalogue. Cover the foliot, the pendulum, the anchor escapement, gravity escapements, striking trains, the winding work, and the people who maintained the clocks. Compare three fictional clocks in detail, with tooth counts, pendulum lengths and errors per day, and show each calculation. Finish with advice for visitors who want to hear the difference between a dead-beat and a recoil escapement.

## E01 - engine-screen

### E01-H1 basalt-one-agent

- **Hypothesis** - Basalt 0.11.0 with one slot gives one agent at least 140 tok/s on the PRO 5000
- **Lever** - engine - Basalt 0.11.0 with its MXFP4 pack, int8 KV, `--spec 4`, 1 slot; no control setup
- **Mechanism** - the engine is written for this model and keeps all 14,848 experts on the card
- **Prediction** - 320.9 tok/s published on another card with 60K context; value for this card not recorded before the run
- **Acceptance bar** - at least 140 tok/s, mean at 512 tokens (design)
- **Result** - PRO 5000, host load 58 to 71: 282.1 tok/s mean over three rounds (279.7 to 283.5); three other prompts 259.5 / 297.2 / 276.4, mean 277.7; 128 tokens 290.2. Quality 60 of 60. The prompt of 1,034,999 tokens was answered correctly, first token after 176.3 s. Another job held 2,034 MiB of the card. Files: `reports/results/mistral-5-nano/basalt-0.11.0-pro5000-ctx1048576-slots1-*`
- **Verdict** - Confirmed; 282.1 tok/s against 140, PRO 5000
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Confirmed

### E01-H2 basalt-several-agents

- **Hypothesis** - Basalt 0.11.0 with 32 slots keeps the per-agent limits at more than one agent on the PRO 5000
- **Lever** - agent count 1 to 32 on one 32-slot server; control: 1 agent on the same server
- **Mechanism** - shared steps for all active agents over one KV pool
- **Prediction** - not recorded before the run
- **Acceptance bar** - highest total at an agent count where each agent keeps at least half of the one-agent speed and at least 70 tok/s (design)
- **Result** - PRO 5000, host load 56 to 84, total / per agent at 1, 2, 4, 8, 16, 32 agents: 238.0; 259.5 / 130.1; 322.5 / 80.7; 463.1 / 58.1; 824.6 / 51.7; 972.6 / 30.5 tok/s. Half of 238.0 is 119.0, so 2 agents pass and 4 do not. Half of the 282.1 tok/s of the 1-slot server is 141.1, which 2 agents miss. Later rounds at 32 agents gave 702.1 to 891.0 tok/s at host load 77 to 105. Files: `reports/results/mistral-5-nano/basalt-0.11.0-pro5000-ctx1048576-slots32-*`
- **Verdict** - Confirmed; 2 agents pass with 259.5 tok/s total, no higher count does
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Confirmed
  - log: 2026-12-25 @cc - rule changed on 2026-12-25: at least 70 tok/s per agent decides alone, the half rate no longer; the verdict above used the earlier rule and is kept. Under the new rule 4 agents pass on this server, 322.5 tok/s total and 80.7 per agent; 8 agents miss with 58.1

### E01-H3 hive-one-agent

- **Hypothesis** - Eke Hive 42696b1 with one slot gives one agent at least 140 tok/s on the PRO 6000
- **Lever** - engine - Eke Hive with the official checkpoint, dense layers in MXFP8, output layer in INT8, 1 slot; no control setup
- **Mechanism** - built-in drafter, all experts on the card
- **Prediction** - 295.3 tok/s published at 350 W; value for this host not recorded before the run
- **Acceptance bar** - at least 140 tok/s, mean at 512 tokens (design)
- **Result** - PRO 6000: 14 rounds in alternation with E03-H16, host load 147 to 181, mean 216.8 tok/s (124.9 to 272.9); built-in prompt 206.4, other prompts 230.7. First server, host load 156 to 196: 202.8 (195.5 to 207.6). Quality 60 of 60 (8 slots, `batch_rows` 8). The prompt of 1,034,999 tokens was answered correctly, first token after 159.4 s. Files: `reports/results/mistral-5-nano/hive-42696b1-pro6000-ctx1048576-slots1-*`
- **Verdict** - Confirmed; 216.8 tok/s mean against 140, lowest round 124.9
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Confirmed

### E01-H4 hive-several-agents

- **Hypothesis** - Eke Hive with 8 slots keeps the per-agent limits at more than one agent on the PRO 6000
- **Lever** - agent count 1, 2, 4, 6, 8 on one 8-slot server, default `batch_rows` 8; control: 1 agent on the same server
- **Mechanism** - shared steps; the engine takes at most 8 agents
- **Prediction** - 820.9 tok/s total at 8 agents published at 350 W; value for this host not recorded before the run
- **Acceptance bar** - highest total at an agent count where each agent keeps at least half of the one-agent speed and at least 70 tok/s (design)
- **Result** - PRO 6000, host load 169 to 186, total / per agent at 1, 2, 4, 6, 8 agents: 202.1; 307.3 / 159.8; 428.8 / 109.8; 540.4 / 91.6; 677.2 / 85.5 tok/s. Repeat: 5 agents 529.5 / 107.9 against 204.4 for one. 2, 4 and 5 agents pass, 6 and 8 miss the half rate. At 8 agents almost no drafts were made. File: `reports/results/mistral-5-nano/hive-42696b1-pro6000-ctx1048576-slots8-ladder-512.csv`
- **Verdict** - Confirmed; 5 agents pass with 529.5 tok/s total in this server run
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Confirmed
  - log: 2026-12-25 @cc - rule changed on 2026-12-25: at least 70 tok/s per agent decides alone, the half rate no longer; the verdict above used the earlier rule and is kept. Under the new rule 8 agents pass in this ladder, 677.2 tok/s total and 85.5 per agent

### E01-H5 ninfer-one-agent

- **Hypothesis** - NInfer-all 2026-12-24.5 with one slot gives one agent at least 140 tok/s on the PRO 6000
- **Lever** - engine - NInfer-all with its own MXFP4 build, KV in FP8, 1 slot, drafting by engine default (MTP 2, lookup 8); no control setup
- **Mechanism** - CUDA graphs for decoding and drafting, all experts on the card
- **Prediction** - 167.9 tok/s published, power not stated; 300.0 published on a 600 W card
- **Acceptance bar** - at least 140 tok/s, mean at 512 tokens (design)
- **Result** - PRO 6000: 18 rounds, host load 24 to 37, mean 211.7 tok/s (196.2 to 249.1); built-in prompt 202.9, other prompts 216.1. First server, host load 108 to 123: 207.3 (203.5 to 209.6). The prompt of 1,034,999 tokens was answered correctly, first token after 143.3 s. Files: `reports/results/mistral-5-nano/ninfer-20261224.5-pro6000-ctx1048576-slots1-*`
- **Verdict** - Confirmed; 211.7 tok/s against 140, every round above it
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Confirmed

### E01-H6 ninfer-shared-pool

- **Hypothesis** - NInfer-all with 32 slots over one shared KV pool of five full contexts keeps the per-agent limits at more than one agent
- **Lever** - `--max-concurrency 32 --kv-page-budget 26240`; control: the 1-slot server of E01-H5
- **Mechanism** - a shared pool is the only way to hold 32 slots at 1,048,576 context; separate caches would need 167,936 MiB
- **Prediction** - 564.6 tok/s total at 8 agents published; value for this server not recorded before the run
- **Acceptance bar** - highest total at an agent count where each agent keeps at least half of the one-agent speed and at least 70 tok/s (design)
- **Result** - PRO 6000, host load 59 to 142, total / per agent at 1, 2, 4, 8, 16, 32 agents: 75.3; 128.7 / 64.4; 171.5 / 42.9; 215.5 / 27.0; 233.0 / 14.6; 294.8 / 9.2 tok/s. The engine does not draft with more than one slot unless told to. File: `reports/results/mistral-5-nano/ninfer-20261224.5-pro6000-ctx1048576-slots32-ladder-512.csv`
- **Verdict** - Refuted; 75.3 tok/s for one agent, and no higher count reaches 70 per agent
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Refuted
  - log: 2026-12-25 @cc - rule changed on 2026-12-25: at least 70 tok/s per agent decides alone, the half rate no longer; the verdict above used the earlier rule and is kept. The outcome does not change: 2 agents have 64.4 tok/s each

### E01-H7 vllm-cpp-quantize

- **Hypothesis** - vLLM loads this model without CuTe-DSL when its MXFP8 quantize call goes to the C++ kernel of FlashInfer
- **Lever** - a `sitecustomize.py` that hides `cutlass` and replaces `backend="cute-dsl"` by `backend="cuda"`; control: the same start with `cutlass` hidden only
- **Mechanism** - CuTe-DSL kernels fail with error 999 under the GPU booking library; the C++ kernel does not use that path
- **Prediction** - not recorded before the run
- **Acceptance bar** - the server loads at 1,048,576 context and answers two arithmetic probes correctly
- **Result** - PRO 6000. Control: failed after loading 59.84 GiB with `CuTe-DSL backend requested but CuTe-DSL is not available`. With the file: loaded in about 8 min at the first start, both probes correct. The kernel output equals the PyTorch reference for 1, 2, 16 and 300 rows of 1,024 values. Complete file in the recipe, Setup 4
- **Verdict** - Confirmed; the server loads and both probes are correct
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Confirmed
  - log: 2026-12-25 @cc - correction of the mechanism: error 999 was recorded with other models and an older GPU booking library; with this model it was expected, not seen. One start on 2026-12-24 at 23:56 with the CuTe-DSL kernel `b12x`, without the helper file, answered 3 requests without the error; the vLLM reading of E09-H38 comes from that start. The result and the verdict are kept

### E01-H8 vllm-one-agent

- **Hypothesis** - vLLM with one slot and MTP 3 gives one agent at least 140 tok/s on the PRO 6000
- **Lever** - engine - vLLM 0.36.0rc1.dev801 with the official checkpoint, KV fp8_ds_mla, 1 slot; no control setup
- **Mechanism** - built-in drafter with three drafts
- **Prediction** - 97.7 tok/s published at 300 W and 1M context, below the target
- **Acceptance bar** - at least 140 tok/s, mean at 512 tokens (design)
- **Result** - PRO 6000, host load 44 to 52: 85.4 tok/s mean (76.9 to 90.5); other prompts 63.8 / 87.6 / 81.7. On servers with 8 and 32 slots, 30 rounds, host load 30 to 82: 93.3 (79.0 to 105.3). The prompt of 1,034,999 tokens was answered correctly, first token after 272.5 s. Files: `reports/results/mistral-5-nano/vllm-0.36.0rc1.dev801-pro6000-ctx1048576-slots1-*`
- **Verdict** - Refuted; 93.3 tok/s at best mean against 140
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Refuted
  - log: 2026-12-24 @cc - correction: 93.3 tok/s is the mean of 30 rounds, not the best mean; one agent had 94.4 in E05-H23 and 105.9 in E07-H31, also below 140; the verdict stays

### E01-H9 vllm-several-agents

- **Hypothesis** - vLLM with 32 slots and MTP 3 keeps the per-agent limits at more than one agent on the PRO 6000
- **Lever** - agent count 1 to 32 on one 32-slot server; control: 1 agent on the same server
- **Mechanism** - one shared KV pool of 4.10 full contexts and shared steps
- **Prediction** - 413.1 / 581.1 tok/s total published at 8 / 16 agents
- **Acceptance bar** - highest total at an agent count where each agent keeps at least half of the one-agent speed and at least 70 tok/s (design)
- **Result** - PRO 6000, host load 36 to 40, total / per agent at 1, 2, 4, 8, 16, 32 agents: 93.0; 165.1 / 84.5; 323.7 / 82.2; 575.0 / 74.3; 908.8 / 59.2; 1,323.9 / 43.0 tok/s. Repeats: 9 agents 586.5 / 68.0, 10 agents 618.9 / 64.9. The limit of 70 tok/s ends the passing counts at 8. Files: `reports/results/mistral-5-nano/vllm-0.36.0rc1.dev801-pro6000-ctx1048576-slots32-*`
- **Verdict** - Confirmed; 8 agents pass with 575.0 tok/s total
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Confirmed
  - log: 2026-12-25 @cc - rule changed on 2026-12-25: at least 70 tok/s per agent decides alone, the half rate no longer; the verdict above used the earlier rule and is kept. The outcome does not change: 8 agents pass, 16 miss with 59.2 tok/s each

## E02 - basalt-tuning

### E02-H10 basalt-slot-count

- **Hypothesis** - A slot count of 4, 8 or 16 gives Basalt a higher total than 32 slots at a passing agent count
- **Lever** - `--max-running` 4, 8, 16; control: 32 slots, two server runs
- **Mechanism** - fewer slots give smaller shared batches
- **Prediction** - not recorded before the run
- **Acceptance bar** - gain over the control mean larger than the control spread (plan, stage 7)
- **Result** - PRO 5000, host load 91 to 181. 2 agents, total: 4 slots 276.3, 8 slots 240.4 (misses the half rate), 16 slots 272.6; control 216.6 and 257.2, mean 236.9, spread 85.2. No setting passes at 4 agents. At 8 agents, which miss the half rate in every run, 8 slots gave 581.3 against 491.7 tok/s over four runs each. Files: `reports/results/mistral-5-nano/basalt-0.11.0-pro5000-ctx1048576-tune-slots*`, `-tune-ab*`
- **Verdict** - Refuted (null); largest gain at 2 agents 39.4 tok/s, control spread 85.2
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Refuted (null)
  - log: 2026-12-25 @cc - rule changed on 2026-12-25: at least 70 tok/s per agent decides alone, the half rate no longer; the verdict above used the earlier rule and is kept. Under the new rule 4 agents pass with every tested slot count, and 8 agents pass with 8 slots (581.3 tok/s total, 72.9 per agent over four runs) and with 16 slots (641.9 and 80.4, one run of 3 rounds). 16 slots with 8 agents is the choice for several agents on the PRO 5000
  - log: 2026-12-25 @cc - 16 slots on the PRO 5000 answered 60 of 60 questions and the near-1M prompt correctly (E11-H47)

### E02-H11 basalt-draft-depth

- **Hypothesis** - Another draft depth than 4 gives Basalt a higher total at 2 agents
- **Lever** - `--spec` 0, 2, 3, 8; control: `--spec 4`, two server runs
- **Mechanism** - fewer drafts cost less per step, more drafts give more tokens per step
- **Prediction** - not recorded before the run
- **Acceptance bar** - gain over the control mean larger than the control spread (plan, stage 7)
- **Result** - PRO 5000, host load 87 to 127, 2 agents, total / per agent: `--spec 0` 134.7 / 67.4, 2: 227.2 / 114.0, 3: 239.1 / 119.8, 8: 258.8 / 129.5; control mean 236.9, spread 85.2. Without drafting one agent has 154.8 tok/s against 204.3 and 239.9. Files: `reports/results/mistral-5-nano/basalt-0.11.0-pro5000-ctx1048576-tune-spec*`
- **Verdict** - Refuted; no depth exceeds the control spread, and drafting off is slower
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Refuted

### E02-H12 basalt-host-options

- **Hypothesis** - An option that changes the host work or the draft choice gives Basalt a higher total at 2 agents
- **Lever** - `--pool-workers 4`, `--reproducible`, `BASALT_EXP_DRAFT_COST=1`, `--draft-vocab none`, and 8 slots with `--draft-vocab none`; control: 32 slots, two server runs
- **Mechanism** - most of a step is host time: 11.2 ms per step with 3.1 ms of waiting for the card
- **Prediction** - not recorded before the run
- **Acceptance bar** - gain over the control mean larger than the control spread (plan, stage 7)
- **Result** - PRO 5000, host load 52 to 140, 2 agents, total: 267.6 / 246.2 / 230.5 / 260.8 / 262.5 tok/s in the order of the lever; control mean 236.9, spread 85.2. Files: `reports/results/mistral-5-nano/basalt-0.11.0-pro5000-ctx1048576-tune-{pool4,reproducible,draftcost,vocabnone,combo-slots8-vocabnone}*`
- **Verdict** - Refuted (null); largest gain 30.7 tok/s, control spread 85.2
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Refuted (null)

### E02-H13 basalt-kv-pool

- **Hypothesis** - A KV pool with a fixed size starts for this model
- **Lever** - `--kv-pool 1M` and `--kv-pool 256k`; control: the default pool
- **Mechanism** - a smaller pool would leave memory for more state
- **Prediction** - not recorded before the run
- **Acceptance bar** - the server starts
- **Result** - PRO 5000: both starts refused with `mistral5: --kv-pool N|full: the pool holds one conversation of the context and the slots' state; no floor`. No speed was measured
- **Verdict** - Blocked; the engine refuses a pool size for this model
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Blocked

## E03 - hive-tuning

### E03-H14 hive-batch-rows

- **Hypothesis** - `HIVE_ML5_MTP_BATCH_ROWS=32` gives Eke Hive a higher total at 5 agents than the default 8
- **Lever** - `HIVE_ML5_MTP_BATCH_ROWS=32`, 6 slots; control: 6 slots with 8 rows
- **Mechanism** - with 8 rows there is no room for drafts when many agents are active
- **Prediction** - not recorded before the run
- **Acceptance bar** - gain over the control mean larger than the control spread (plan, stage 7)
- **Result** - PRO 6000, 12 rounds each in alternation, host load 134 to 183. 5 agents: 540.8 / 110.6 against 523.0 / 106.8 tok/s; control rounds 471.6 to 574.1, spread 102.5. 6 agents: 591.0 / 100.7 against 569.3 / 96.7. Half of 216.8 is 108.4: 5 agents pass with 32 rows over all prompts and miss with 8 rows. Files: `reports/results/mistral-5-nano/hive-42696b1-pro6000-ctx1048576-slots6-*`
- **Verdict** - Refuted (null); +17.8 tok/s, control spread 102.5
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Refuted (null)
  - log: 2026-12-24 @cc - repeat: 5 agents miss the half rate in both prompt groups, 4 agents pass with 560.5 tok/s total; E07-H29

### E03-H15 hive-forced-drafting

- **Hypothesis** - Checking every draft with two drafts per agent gives Eke Hive a higher total at 5 agents than 32 rows alone
- **Lever** - `HIVE_MTP_BATCH_FULL=1 HIVE_MTP_FIXED_K=3 HIVE_ML5_MTP_BATCH_K=2` with 32 rows; control: E03-H14 with 32 rows
- **Mechanism** - the engine otherwise leaves out drafts by its own cost estimate
- **Prediction** - not recorded before the run
- **Acceptance bar** - gain over the control mean larger than the control spread (plan, stage 7)
- **Result** - PRO 6000, 12 rounds each in alternation, host load 134 to 183. 5 agents: 552.3 / 113.4 against 540.8 / 110.6 tok/s; control rounds 490.2 to 581.7, spread 91.5. 6 agents: 583.0 / 100.2 against 591.0 / 100.7. By prompt group 5 agents pass with the built-in prompt (112.8 against 103.2) and miss with the three other prompts (113.9 against 115.3). Files: `reports/results/mistral-5-nano/hive-42696b1-pro6000-ctx1048576-slots6-*`
- **Result (quality check 2026-12-24)** - 50 of 60 and 45 of 60 questions correct with 6 at the same time, against 60 of 60 twice with 32 rows alone. The speeds above belong to a setting that gives wrong answers and are not a usable result
- **Verdict** - Refuted (null); +11.5 tok/s, control spread 91.5
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Refuted (null)
  - log: 2026-12-24 @cc - result recorded (quality check 2026-12-24)
  - log: 2026-12-24 @cc - correction: the setting fails the quality bar of 57 of 60 (50 and 45), so 552.3 tok/s at 5 agents is not a usable result; status not recommended; superseded by E07-H30

### E03-H16 hive-fixed-drafts

- **Hypothesis** - A fixed draft length gives one agent more speed than the choice of the engine
- **Lever** - `HIVE_MTP_FIXED_K=3`, and 4 in one run, 1 slot; control: E01-H3
- **Mechanism** - every step makes the full number of drafts
- **Prediction** - not recorded before the run
- **Acceptance bar** - gain over the control mean larger than the control spread (plan, stage 7)
- **Result** - PRO 6000, 14 rounds each in alternation, host load 147 to 181: 217.2 tok/s (143.2 to 261.9) against 216.8 (124.9 to 272.9). With 4: 205.4 tok/s in one run of the built-in prompt. Files: `reports/results/mistral-5-nano/hive-42696b1-pro6000-ctx1048576-slots1-*`
- **Verdict** - Refuted (null); 217.2 against 216.8 tok/s
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Refuted (null)

## E04 - ninfer-tuning

### E04-H17 ninfer-separate-caches

- **Hypothesis** - Separate caches in place of the shared pool make more than one agent pass with NInfer-all
- **Lever** - `KV_MIB=0`, 7 slots, no drafting; control: E01-H6 with the shared pool, and the one-agent speed of E01-H5
- **Mechanism** - the pool changes the memory path of every step
- **Prediction** - not recorded before the run
- **Acceptance bar** - highest total at an agent count where each agent keeps at least half of the one-agent speed and at least 70 tok/s (design)
- **Result** - PRO 6000, host load 60 to 112, total at 1 to 7 agents: 154.5 / 137.6 / 174.7 / 177.4 / 194.1 / 236.4 / 261.9 tok/s. Repeat at host load 24 to 31: 159.4 / 185.9 / 235.1 / 262.5 / 276.9 / 293.6 / 297.0. One agent has twice the speed of the pool server (75.3). Against half of 211.7, 105.9 tok/s, 2 agents miss with 93.0 per agent; against the own 159.4 of this server they pass. Files: `reports/results/mistral-5-nano/ninfer-20261224.5-pro6000-ctx1048576-slots7-nopool-*`
- **Verdict** - Refuted; no count above 1 passes against 105.9 tok/s
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Refuted
  - log: 2026-12-25 @cc - rule changed on 2026-12-25: at least 70 tok/s per agent decides alone, the half rate no longer; the verdict above used the earlier rule and is kept. Under the new rule 3 agents pass with 235.1 tok/s total and 78.5 per agent, below the 310.1 of E04-H18

### E04-H18 ninfer-two-slots-mtp

- **Hypothesis** - Two slots with drafting keep the per-agent limits at 2 agents
- **Lever** - `KV_MIB=0`, 2 slots, `--spec mtp --draft-tokens 2`; control: the 1-slot server of E01-H5
- **Mechanism** - only slots 0 and 1 have CUDA graphs for decoding and drafting
- **Prediction** - 275.1 tok/s total at 2 agents published
- **Acceptance bar** - highest total at an agent count where each agent keeps at least half of the one-agent speed and at least 70 tok/s (design)
- **Result** - PRO 6000, 18 rounds, host load 24 to 37: 2 agents 310.1 tok/s total (278.6 to 345.1), 155.4 per agent (140.4 to 172.6); limit 105.9. One agent on this server 209.5. Quality 60 of 60. Two identical prompts of 1,034,999 tokens at the same time were both answered correctly. Files: `reports/results/mistral-5-nano/ninfer-20261224.5-pro6000-ctx1048576-slots2-mtp2-*`
- **Verdict** - Confirmed; 310.1 tok/s total at 2 agents, every round above the limit
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Confirmed
  - log: 2026-12-25 @cc - rule changed on 2026-12-25: at least 70 tok/s per agent decides alone, the half rate no longer; the verdict above used the earlier rule and is kept. The outcome does not change: 2 agents pass with 310.1 tok/s total

### E04-H19 ninfer-more-slots-mtp

- **Hypothesis** - Three or four slots with drafting give a passing count above 2 agents
- **Lever** - 3 slots with MTP 2, and 4 slots with MTP 2 and `NINFER_CUDA_SYNC=spin`; control: E04-H18
- **Mechanism** - more active agents share a step
- **Prediction** - not recorded before the run
- **Acceptance bar** - highest total at an agent count where each agent keeps at least half of the one-agent speed and at least 70 tok/s (design)
- **Result** - PRO 6000. 3 slots, host load 24 to 31: 204.7; 229.1 / 115.2; 250.2 / 83.5 tok/s at 1, 2, 3 agents. 4 slots: 200.3; 225.1 / 112.6; 235.4 / 78.6; 241.2 / 60.4. 3 agents miss the half rate. The slot count and the spin waiting changed together in the second server, so the effect of the waiting is not isolated. Files: `reports/results/mistral-5-nano/ninfer-20261224.5-pro6000-ctx1048576-slots3-*`, `-slots4-*`
- **Verdict** - Refuted; 83.5 tok/s per agent at 3 agents against 105.9
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Refuted
  - log: 2026-12-25 @cc - rule changed on 2026-12-25: at least 70 tok/s per agent decides alone, the half rate no longer; the verdict above used the earlier rule and is kept. Under the new rule 3 agents pass with 250.2 tok/s total and 83.5 per agent, below the 310.1 of E04-H18

### E04-H20 ninfer-lookup

- **Hypothesis** - Lookup drafting in addition to MTP gives a higher total at 2 agents
- **Lever** - `--lookup-ngram 8` on the 2-slot server; control: E04-H18
- **Mechanism** - repeated text can be drafted from the context without the drafter
- **Prediction** - not recorded before the run
- **Acceptance bar** - gain over the control mean larger than the control spread (plan, stage 7)
- **Result** - PRO 6000, 18 rounds each in alternation, host load 24 to 37: 308.7 tok/s (284.8 to 349.8) against 310.1 (278.6 to 345.1). Files: `reports/results/mistral-5-nano/ninfer-20261224.5-pro6000-ctx1048576-slots2-*`
- **Verdict** - Refuted (null); 308.7 against 310.1 tok/s
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Refuted (null)

## E05 - vllm-tuning

### E05-H21 vllm-slot-count

- **Hypothesis** - 8 slots give vLLM a higher total at 8 agents than 32 slots
- **Lever** - `--max-num-seqs 8`; control: E01-H9 with 32 slots
- **Mechanism** - smaller graphs and buffers leave more memory
- **Prediction** - not recorded before the run
- **Acceptance bar** - gain over the control mean larger than the control spread (plan, stage 7)
- **Result** - PRO 6000, 8 agents, total / per agent: 8 slots 550.8 / 72.1 (host load 30 to 42) and 533.1 / 69.9 (host load 51 to 82) against 569.3 / 74.6 with 32 slots (host load 39 to 43). Over all 30 rounds of the three servers 545.0 / 71.4, range 422.6 to 638.0. 7 agents 477.2 / 71.5. Files: `reports/results/mistral-5-nano/vllm-0.36.0rc1.dev801-pro6000-ctx1048576-slots8-*`
- **Verdict** - Refuted (null); 550.8 and 533.1 against 569.3 tok/s
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Refuted (null)

### E05-H22 vllm-two-drafts

- **Hypothesis** - Two drafts in place of three make more than 8 agents pass with vLLM
- **Lever** - `num_speculative_tokens` 2 with 12 slots; control: MTP 3 with 32 slots
- **Mechanism** - less work for drafts that are not accepted
- **Prediction** - not recorded before the run
- **Acceptance bar** - highest total at an agent count where each agent keeps at least half of the one-agent speed and at least 70 tok/s (design)
- **Result** - PRO 6000, host load 47 to 61: 1 agent 83.7; 8 agents 545.1 / 71.4; 9: 577.5 / 66.3; 10: 608.9 / 63.4; 12: 703.2 / 60.9 tok/s. Control: 9 agents 586.5 / 68.0. The slot count changed together with the draft count, so the effect of the draft count is not isolated. Files: `reports/results/mistral-5-nano/vllm-0.36.0rc1.dev801-pro6000-ctx1048576-ab-slots12mtp2-*`
- **Verdict** - Refuted (null); 9 agents 66.3 tok/s each, below 70
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Refuted (null)
  - log: 2026-12-25 @cc - rule changed on 2026-12-25: at least 70 tok/s per agent decides alone, the half rate no longer; the verdict above used the earlier rule and is kept. The outcome does not change: 9 agents miss 70 tok/s

### E05-H23 vllm-drafter-fp8

- **Hypothesis** - The drafter output layer in FP8 gives vLLM a higher total at 8 agents
- **Lever** - `draft_lm_head_quantization: fp8`, 8 slots, MTP 3; control: 30 rounds of the three servers without it
- **Mechanism** - the drafter output layer is a large matrix product in every draft step
- **Prediction** - not recorded before the run
- **Acceptance bar** - gain over the control mean larger than the control spread (plan, stage 7)
- **Result** - PRO 6000, 20 rounds, host load 61 to 94: 577.1 tok/s total (515.8 to 636.8), 75.5 per agent (69.0 to 82.1), 19 of 20 rounds at 70 or more; one agent 94.4. Control, host load 30 to 82: 545.0 (422.6 to 638.0), 71.4 per agent. The runs were not in alternation. Quality and the coding task were not run with this setting. Files: `reports/results/mistral-5-nano/vllm-0.36.0rc1.dev801-pro6000-ctx1048576-slots8-*`
- **Verdict** - Refuted (null); +32.1 tok/s, control spread 215.4. The setting stays the provisional pick because of its highest passing total
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Refuted (null)
  - log: 2026-12-24 @cc - the setting ran with 12 slots and the 60 questions, 60 of 60; 10 and 12 agents pass; E07-H31

## E06 - basalt-pro6000

### E06-H24 basalt-one-agent-pro6000

- **Hypothesis** - Basalt 0.11.0 with one slot gives one agent at least 140 tok/s on the PRO 6000
- **Lever** - card - the one-slot setup of E01-H1 on the PRO 6000; no control setup
- **Mechanism** - the engine is written for this model and keeps all 14,848 experts on the card
- **Prediction** - 320.9 tok/s published at 300 W with 60K context
- **Acceptance bar** - at least 140 tok/s, mean at 512 tokens (design)
- **Result** - PRO 6000. Ten rounds, host load 38: 330.4 tok/s mean (308.6 to 363.5); built-in prompt 324.6, other prompts 334.2. First server, host load 56 to 60: 333.9 (3 rounds); 128 tokens 343.1. The prompt of 1,034,999 tokens was answered correctly, first token after 148.1 s. Quality 60 of 60 on the 32-slot server, 8 questions at the same time. Coding task 5/5 in 3 of 3 runs at 361.1 to 365.7 tok/s. Tool call and its result round passed. Files: `reports/results/mistral-5-nano/basalt-0.11.0-pro6000-ctx1048576-slots1-*`, `-ab-one2-*`
- **Verdict** - Confirmed; 330.4 tok/s against 140, every round above it
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Confirmed

### E06-H25 basalt-several-agents-pro6000

- **Hypothesis** - Basalt 0.11.0 keeps the per-agent limits at more than one agent on the PRO 6000
- **Lever** - agent count 1 to 32, on servers with 2, 3, 4, 8 and 32 slots; control: 1 agent on the same server
- **Mechanism** - shared steps for all active agents over one KV pool
- **Prediction** - not recorded before the run
- **Acceptance bar** - highest total at an agent count where each agent keeps at least half of the one-agent speed and at least 70 tok/s (design)
- **Result** - PRO 6000. Ladder, 32 slots, host load 26 to 37, total / per agent at 1, 2, 4, 8, 16, 32 agents: 302.7; 289.7 / 145.4; 492.4 / 123.2; 736.1 / 92.2; 1,169.5 / 73.2; 1,289.8 / 40.4 tok/s. Repeats at 2 agents, total / per agent against half of one agent on the same server: 4 slots 329.6 / 164.9 against 157.7 (25 rounds, host load 24 to 60), 32 slots 323.0 / 161.7 against 152.0 (30 rounds), 8 slots 318.9 / 159.6 against 155.0 (25 rounds), 2 slots 310.8 / 155.65 against 155.66 (10 rounds), 3 slots 259.6 / 129.9 against 151.7 (10 rounds). 3 agents miss on every server. Half of the 330.4 tok/s of the one-slot server is 165.2, which 2 agents miss by 0.2 tok/s with 4 slots. In the coding task 2 agents had 154.0 and 157.7 tok/s each, 43 % of the one-agent speed. Files: `reports/results/mistral-5-nano/basalt-0.11.0-pro6000-ctx1048576-slots*-ladder-512.csv`, `-ab-*`
- **Verdict** - Confirmed; 2 agents pass with 329.6 tok/s total against one agent on the same server, no higher count does
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Confirmed
  - log: 2026-12-25 @cc - rule changed on 2026-12-25: at least 70 tok/s per agent decides alone, the half rate no longer; the verdict above used the earlier rule and is kept. Under the new rule more counts pass; the highest passing total on these servers is 811.2 tok/s at 8 agents with 8 slots, 101.5 per agent (E06-H26). 16 agents with 32 slots had 73.2 per agent in the ladder and 58.0 over all 8 rounds, so they miss

### E06-H26 basalt-eight-slots-pro6000

- **Hypothesis** - 8 slots give Basalt a higher total at 8 agents than 32 slots on the PRO 6000
- **Lever** - `--max-running 8`; control: 32 slots
- **Mechanism** - fewer slots give smaller shared batches
- **Prediction** - not recorded before the run; E02-H10 measured 18 % more on the PRO 5000
- **Acceptance bar** - gain over the control mean larger than the control spread (plan, stage 7)
- **Result** - PRO 6000, 15 rounds each, a new server for each of three rotations: 811.2 tok/s total (724.3 to 868.9), 101.5 per agent, host load 28 to 51, against 639.3 (334.6 to 792.4), 80.2 per agent, host load 44 to 69. 8 agents miss the half rate with both. Files: `reports/results/mistral-5-nano/basalt-0.11.0-pro6000-ctx1048576-ab-rot*_slots8-*`, `-ab-rot*_slots32-*`
- **Verdict** - Refuted (null); +171.9 tok/s, control spread 457.8
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Refuted (null)
  - log: 2026-12-25 @cc - rule changed on 2026-12-25: at least 70 tok/s per agent decides alone, the half rate no longer; the verdict above used the earlier rule and is kept. Under the new rule 8 agents pass with both slot counts, 101.5 and 80.2 tok/s per agent; the total of 811.2 tok/s is below the 971.6 of 12 agents with 16 slots (E06-H28)

### E06-H27 basalt-draft-vocab-pro6000

- **Hypothesis** - `--draft-vocab none` gives Basalt a higher total at 2 or 3 agents on the PRO 6000
- **Lever** - `--draft-vocab none` with 4 slots; control: 4 slots without it
- **Mechanism** - the output layer of the drafter scores the whole vocabulary in place of a shorter token list, which costs more and can accept more drafts
- **Prediction** - not recorded before the run
- **Acceptance bar** - gain over the control mean larger than the control spread (plan, stage 7)
- **Result** - PRO 6000, 15 rounds each, a new server for each of three rotations, host load 38 to 63 against 33 to 60. Total / per agent: 1 agent 283.7 against 315.4; 2 agents 264.8 / 132.5 against 318.9 / 159.6; 3 agents 365.3 / 121.9 against 429.1 / 143.3 tok/s. Files: `reports/results/mistral-5-nano/basalt-0.11.0-pro6000-ctx1048576-ab-rot*_slots4vn-*`, `-ab-rot*_slots4-*`
- **Verdict** - Refuted; slower at every measured agent count, 264.8 against 318.9 tok/s at 2 agents
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Refuted

### E06-H28 basalt-sixteen-slots-pro6000

- **Hypothesis** - Basalt with 16 slots keeps 70 tok/s per agent at 12 agents on the PRO 6000
- **Lever** - `--max-running 16`, 12 and 16 agents; no control setup
- **Mechanism** - shared steps for all active agents, all experts on the card
- **Prediction** - not recorded before the run
- **Acceptance bar** - at least 70 tok/s per agent. This is one of the two limits of the rule in force; the other one, half of the one-agent speed, is not part of this bar
- **Result** - PRO 6000, 10 rounds each, host load 29 to 43. 12 agents: 971.6 tok/s total (894.8 to 1,079.6), 81.1 per agent (74.7 to 90.1), 10 of 10 rounds at 70 or more. 16 agents: 1,050.4 (975.0 to 1,116.5), 65.8 per agent, below 70. Half of the one-agent speed is 165.2 tok/s, so 12 agents do not pass the rule in force. 13 to 15 agents, one agent, quality and the coding task were not measured on this server. Files: `reports/results/mistral-5-nano/basalt-0.11.0-pro6000-ctx1048576-ab-slots16-*`
- **Result (second measurement 2026-12-24)** - 20 rounds on two servers, host load 28 to 97. 12 agents: 918.5 tok/s total (570.4 to 1,075.4), 76.9 per agent, 15 of 20 rounds at 70 or more; the five misses were in one pass while the host load rose from 44 to 97 (E08-H35). 10 agents: 880.7 total, 88.2 per agent, 18 of 20 rounds. One agent on this server: 297.1 tok/s. Quality 60 of 60 with 12 questions at the same time, host load 102 to 108
- **Verdict** - Confirmed; 81.1 tok/s per agent at 12 agents against 70. The setting does not pass the rule in force, because it misses the half rate
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Confirmed
  - log: 2026-12-24 @cc - result recorded (second measurement 2026-12-24)
  - log: 2026-12-24 @cc - second measurement: 76.9 tok/s per agent at 12 agents in the mean of 20 rounds; the verdict stays
  - log: 2026-12-25 @cc - rule changed on 2026-12-25: at least 70 tok/s per agent decides alone, the half rate no longer; the verdict above used the earlier rule and is kept. Under the new rule this setting passes and is the winner for several agents on the PRO 6000, with 12 agents
  - log: 2026-12-25 @cc - Flare has a higher total at a passing agent count (E10-H41); this setting is now second for several agents. At temperature 1.0 it missed 70 tok/s per agent at 12, 14 and 16 agents (E10-H42). The verdict is kept
  - log: 2026-12-25 @cc - third measurement of 12 agents: 876.1 tok/s total, 73.2 per agent, 14 of 20 rounds at 70 or more, host load 48 to 109 (E11-H44); the setting stays second for several agents and the verdict is kept

## E07 - hive-vllm-repeat

### E07-H29 hive-rows32-repeat

- **Hypothesis** - Eke Hive with 6 slots and 32 rows keeps the per-agent limits at 5 agents over both prompt groups
- **Lever** - agent count 4, 5, 6 on the setting of E03-H14; control: 1 agent on the 1-slot server
- **Mechanism** - shared steps with drafts for every agent
- **Prediction** - not recorded before the run; 5 agents passed with the built-in prompt and missed with the three other prompts in E03-H14
- **Acceptance bar** - highest total at an agent count where each agent keeps at least half of the one-agent speed and at least 70 tok/s (design)
- **Result** - PRO 6000, 35 rounds each in four blocks, host load 16 to 95 over the blocks. One agent: 261.5 tok/s (229.2 to 316.0), half 130.8. 4 agents: 560.5 total (521.8 to 641.2), 143.9 per agent, 35 of 35 rounds pass. 5 agents: 618.0 / 126.3. 6 agents: 673.7 / 116.1. By prompt group the limits are 129.6 and 131.6: 4 agents pass (139.9 and 146.5), 5 agents miss (125.0 and 127.1). Quality 60 of 60 on two servers, 6 questions at the same time. Files: `reports/results/mistral-5-nano/decide-hive-42696b1-pro6000-ctx1048576-slots1-*`, `-slots6-C*`
- **Verdict** - Refuted; 126.3 tok/s per agent at 5 agents against 130.8. 4 agents pass with 560.5 tok/s total
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Refuted
  - log: 2026-12-25 @cc - rule changed on 2026-12-25: at least 70 tok/s per agent decides alone, the half rate no longer; the verdict above used the earlier rule and is kept. Under the new rule 5 and 6 agents pass; 6 agents have 673.7 tok/s total and 116.1 per agent

### E07-H30 hive-forced-drafting-quality

- **Hypothesis** - Eke Hive with forced drafting answers correctly when several agents are active
- **Lever** - `HIVE_MTP_BATCH_FULL=1 HIVE_MTP_FIXED_K=3 HIVE_ML5_MTP_BATCH_K=2` with 32 rows and 6 slots; control: E07-H29 with 32 rows alone
- **Mechanism** - the model checks every draft, so the answers should not change
- **Prediction** - not recorded before the run
- **Acceptance bar** - at least 57 of 60 questions correct
- **Supersedes** - E03-H15 (its speeds were measured without a quality check of the setting)
- **Result** - PRO 6000, 60 questions, 6 at the same time, output limit 8,192 tokens: 50 of 60 on the first server and 45 of 60 on a new one; control 60 of 60 twice. 5 and 6 replies ran to the limit, others had no answer line or a wrong value. Four of the questions, sent one at a time to the same server, were answered correctly. The setting changes several variables; which one is the cause was not isolated. Speeds of the setting: 532.1 / 587.0 / 650.6 tok/s total at 4 / 5 / 6 agents, below the control. Files: `reports/results/mistral-5-nano/decide-hive-42696b1-pro6000-ctx1048576-slots6-F*`
- **Verdict** - Refuted; 50 and 45 of 60 against 57. The setting is not usable with several agents
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Refuted

### E07-H31 vllm-twelve-slots

- **Hypothesis** - vLLM with 12 slots, MTP 3 and the drafter output layer in FP8 keeps the per-agent limits at more than 8 agents
- **Lever** - `--max-num-seqs 12` with the setting of E05-H23, 8 to 12 agents; control: 1 agent on the same server
- **Mechanism** - the drafter output layer costs less per step, which leaves speed for more agents
- **Prediction** - not recorded before the run
- **Acceptance bar** - highest total at an agent count where each agent keeps at least half of the one-agent speed and at least 70 tok/s (design)
- **Result** - PRO 6000. One agent 105.9 tok/s, so the limit is 70. Total / per agent: 8 agents 616.6 / 80.8, 9: 663.2 / 77.0, 10: 729.8 (674.2 to 825.9) / 76.6, 30 rounds each in three blocks, host load 21 to 70 over the blocks, every round at 70 or more. 11 agents 802.7 / 75.9 and 12 agents 841.8 (781.3 to 968.5) / 74.0, 10 rounds each on one server start, host load 25 to 70 over the block; 12 agents had 70 or more in 9 of 10 rounds. Both prompt groups pass at every count; the lowest is 71.1 at 12 agents with the built-in prompt. Quality 60 of 60, 8 questions at the same time. The KV pool holds 4.16 full contexts. Files: `reports/results/mistral-5-nano/decide-vllm-0.36.0rc1.dev801-pro6000-ctx1048576-slots12-*`
- **Result (second measurement 2026-12-24)** - 20 rounds on two servers, host load 15 to 63. 12 agents: 856.6 tok/s total (782.6 to 983.0), 75.0 per agent, 19 of 20 rounds at 70 or more. 10 agents: 740.8 total (684.8 to 821.7), 77.4 per agent, 20 of 20 rounds. One agent: 106.6 tok/s. Coding task 5/5 checks with seeds 1, 2 and 3 at the same time, output limit 32,768, host load 14 to 33: 20,434 / 20,680 / 19,773 tokens at 113.3 / 109.3 / 108.5 tok/s, finish reason stop. Files: `reports/results/mistral-5-nano/final-vllm-0.36.0rc1.dev801-pro6000-ctx1048576-slots12-*`
- **Verdict** - Confirmed; 12 agents pass with 841.8 tok/s total on one server start, 10 agents with 729.8 in 30 of 30 rounds
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Confirmed
  - log: 2026-12-24 @cc - result recorded (second measurement 2026-12-24)
  - log: 2026-12-24 @cc - second measurement: 12 agents pass on two more server starts, coding task 5/5 in 3 of 3 runs; the verdict stays
  - log: 2026-12-25 @cc - rule changed on 2026-12-25: at least 70 tok/s per agent decides alone, the half rate no longer; the verdict above used the earlier rule and is kept. The counts still pass; the setting is now second behind E06-H28
  - log: 2026-12-25 @cc - the setting is now third for several agents, behind E10-H41 and E06-H28
  - log: 2026-12-25 @cc - 12 agents missed 70 tok/s per agent at host load 95 to 113 on a 16-slot server, 62.0 each (E11-H45); the setting stays third for several agents and the verdict is kept

### E07-H32 vllm-sixteen-slots

- **Hypothesis** - vLLM with 16 slots keeps the per-agent limits at 13 or 14 agents
- **Lever** - `--max-num-seqs 16`, 11 to 14 agents; control: E07-H31, whose one-agent speed gives the limit
- **Mechanism** - shared steps for more agents
- **Prediction** - not recorded before the run
- **Acceptance bar** - highest total at an agent count where each agent keeps at least half of the one-agent speed and at least 70 tok/s (design), in both prompt groups
- **Result** - PRO 6000, one server start, two passes of 5 rounds each. Pass 1, host load 19 to 24, total / per agent at 11, 12, 13, 14 agents: 791.5 / 75.9; 865.6 / 76.1; 884.2 / 71.6; 950.5 / 71.3 tok/s; the built-in prompt misses 70 at 13 and 14 agents (68.7 and 67.7). Pass 2, host load 32 to 102: 626.8 / 59.0; 739.3 / 65.1; 673.2 / 53.8; 831.4 / 61.8, all below 70. The load is the probable cause of the slow pass, not proven. All 20 rounds of 12 agents on both servers: 822.1 / 72.3, 15 of 20 rounds at 70 or more. Files: `reports/results/mistral-5-nano/decide-vllm-0.36.0rc1.dev801-pro6000-ctx1048576-slots16-*`
- **Verdict** - Refuted; 62.7 and 66.5 tok/s per agent at 13 and 14 agents over both passes against 70
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Refuted
  - log: 2026-12-25 @cc - rule changed on 2026-12-25: at least 70 tok/s per agent decides alone, the half rate no longer; the verdict above used the earlier rule and is kept. The outcome does not change: 13 and 14 agents miss 70 tok/s

### E07-H33 vllm-against-hive

- **Hypothesis** - vLLM has a higher total than Eke Hive when both run at a passing agent count
- **Lever** - engine - vLLM at 10 agents (E07-H31); control: Eke Hive at 4 agents (E07-H29), in alternating blocks
- **Mechanism** - vLLM keeps 70 tok/s for more agents; the high one-agent speed of Eke Hive gives it a higher limit
- **Prediction** - not recorded before the run; the ranges overlapped in E03-H15 and E05-H23
- **Acceptance bar** - gain over the control mean larger than the control spread (plan, stage 7)
- **Result** - PRO 6000, blocks in the order Hive, vLLM, Hive, vLLM, Hive, vLLM, and a last Hive block, host load 16 to 95 over the blocks: vLLM 729.8 tok/s total (674.2 to 825.9) at 10 agents, Eke Hive 560.5 (521.8 to 641.2) at 4 agents. The lowest vLLM round is above the highest Eke Hive round. Eke Hive gives each agent more speed, 143.9 against 76.6 tok/s. Files: those of E07-H29 and E07-H31
- **Verdict** - Confirmed; +169.3 tok/s, control spread 119.4
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Confirmed
  - log: 2026-12-25 @cc - rule changed on 2026-12-25: at least 70 tok/s per agent decides alone, the half rate no longer; the verdict above used the earlier rule and is kept. Under the new rule the passing counts with the highest totals are 12 agents for vLLM, 841.8 tok/s (781.3 to 968.5), and 6 agents for Eke Hive, 673.7 (634.6 to 739.2); the order stays

## E08 - basalt-against-vllm

### E08-H34 basalt-vllm-ten-agents

- **Hypothesis** - Basalt with 16 slots has a higher total than vLLM with 12 slots at 10 agents and the same host load
- **Lever** - engine - Basalt 0.11.0 with 16 slots (E06-H28); control: vLLM with 12 slots, MTP 3 and the drafter output layer in FP8 (E07-H31), in alternating blocks with a new server each
- **Mechanism** - Basalt gives one agent about three times the speed of vLLM, and part of this lead can remain with several agents
- **Prediction** - not recorded before the run
- **Acceptance bar** - gain over the control mean larger than the control spread (plan, stage 7), in the two blocks with the same host load
- **Result** - PRO 6000, block order Basalt, vLLM, Basalt, vLLM, 10 rounds in each block. Same host load, blocks 3 and 4 (28 to 35 and 26 to 33): Basalt 894.0 tok/s total (829.7 to 995.1), 89.6 per agent, against 738.8 (684.8 to 821.7), 77.5 per agent. The ranges do not overlap, for all rounds together and for each of the four prompts. All blocks, 20 rounds each, host load 28 to 97 for Basalt and 15 to 63 for vLLM: 880.7 (614.9 to 1,015.5), 88.2 per agent, 18 of 20 rounds at 70 or more, against 740.8 (684.8 to 821.7), 77.4 per agent, 20 of 20. These ranges overlap, so no order is proven for changing host load. One agent had 297.1 tok/s on the Basalt server and 106.6 on the vLLM server. Half of 297.1 is 148.5, which Basalt misses, so it does not pass the rule in force. Files: `reports/results/mistral-5-nano/final-basalt-0.11.0-pro6000-ctx1048576-slots16-B*`, `final-vllm-0.36.0rc1.dev801-pro6000-ctx1048576-slots12-V*`, `final-telemetry.csv`
- **Verdict** - Confirmed; +155.2 tok/s at the same host load, control spread 136.9. Basalt does not pass the rule in force
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Confirmed
  - log: 2026-12-25 @cc - rule changed on 2026-12-25: at least 70 tok/s per agent decides alone, the half rate no longer; the verdict above used the earlier rule and is kept. Under the new rule Basalt passes at 10 agents, 88.2 tok/s per agent over all rounds

### E08-H35 basalt-vllm-twelve-agents

- **Hypothesis** - Basalt with 16 slots has a higher total than vLLM with 12 slots at 12 agents and the same host load
- **Lever** - engine - the two servers of E08-H34, 12 agents; control: vLLM with 12 slots
- **Mechanism** - as in E08-H34
- **Prediction** - not recorded before the run; 971.6 (E06-H28) against 841.8 tok/s (E07-H31) at different host loads
- **Acceptance bar** - gain over the control mean larger than the control spread (plan, stage 7), in the two blocks with the same host load
- **Result** - PRO 6000, the blocks of E08-H34. Same host load, blocks 3 and 4: Basalt 990.7 tok/s total (918.2 to 1,049.4), 82.9 per agent, against 848.1 (794.2 to 946.2), 74.5 per agent; both had 70 or more in 10 of 10 rounds. The ranges overlap for all rounds together. They do not overlap for any of the four prompts, with 2 to 4 rounds per prompt. All blocks, 20 rounds each: 918.5 (570.4 to 1,075.4), 76.9 per agent, 15 of 20 rounds at 70 or more, against 856.6 (782.6 to 983.0), 75.0 per agent, 19 of 20. In pass 2 of block 1 the host load rose from 44 to 97, and Basalt had 640.8 total and 53.7 per agent, 0 of 5 rounds at 70 or more. The load is the probable cause, not proven. vLLM had no block with rising high load. Files: those of E08-H34
- **Verdict** - Refuted (null); +142.6 tok/s at the same host load, control spread 152.0
- **Log**
  - log: 2026-12-24 @cc - registered
  - log: 2026-12-24 @cc - result recorded
  - log: 2026-12-24 @cc - verdict recorded: Refuted (null)

## E09 - coding-and-near1m

### E09-H36 basalt-tool-calls

- **Hypothesis** - Basalt with one slot returns valid tool calls in every form that a coding agent uses
- **Lever** - request form - one tool, a round with the tool result, two tools in one reply, a streamed call, and one call on the Anthropic route; no control setup
- **Mechanism** - the engine parses the tool-call format of this model on both routes
- **Prediction** - not recorded before the run; one call and its result round passed in E06-H24
- **Acceptance bar** - valid calls for one tool, two tools in one reply, a tool-result round and a streamed call (acceptance criterion ACC-NANO-149, written before the run)
- **Result** - PRO 6000, the one-slot server of E06-H24, effort `high`, temperature 1.0, top_p 1.0, one request for each test: 5 of 5 passed. The two calls in one reply have different ids. The streamed call arrived in 2 parts. The call on `/v1/messages` ended with stop reason `tool_use`. Files: `reports/results/mistral-5-nano/coding-toolcalls-*`, `coding-toolcalls.txt`
- **Verdict** - Confirmed; 5 of 5 tests passed, one sample for each
- **Log**
  - log: 2026-12-25 @cc - registered
  - log: 2026-12-25 @cc - result recorded
  - log: 2026-12-25 @cc - verdict recorded: Confirmed

### E09-H37 basalt-agent-task

- **Hypothesis** - Basalt with one slot passes at least 7 of 8 runs of the agent task `jupyterlab-hello-anim` with DeepSeek Harness 0.1.5-rc.1
- **Lever** - setup - the one-slot server of E06-H24 as the model of a coding agent; no control setup
- **Mechanism** - the task needs many tool calls in sequence and code that builds
- **Prediction** - not recorded before the run
- **Acceptance bar** - at least 7 of 8 runs with reward 1 (design; acceptance criterion ACC-NANO-150, written before the run)
- **Result** - PRO 6000, effort `high`, temperature 1.0, top_p 1.0, min_p 0.005, output limit 65,536 tokens, no internet access for the agent, host load 26 to 60: 8 of 8 runs with reward 1 and 6 of 6 checks, the build included; no run was repeated. Time of the runs 159.4 / 318.2 / 108.1 / 161.8 / 150.0 / 326.7 / 163.3 / 166.0 s, median 162.6 s, mean 194.2 s, with the container start and the build in the check. 245 requests, all with HTTP status 200; 7,090 to 17,071 generated tokens for each run; largest prompt 80,613 tokens. No screenshots were made. Files: `reports/results/mistral-5-nano/coding-runs.jsonl`, `coding-hello-anim-r1.*` to `coding-hello-anim-r8.*`
- **Verdict** - Confirmed; 8 of 8 runs passed against 7
- **Log**
  - log: 2026-12-25 @cc - registered
  - log: 2026-12-25 @cc - result recorded
  - log: 2026-12-25 @cc - verdict recorded: Confirmed

### E09-H38 near1m-several-slots

- **Hypothesis** - the three PRO 6000 setups for several agents answer a prompt near 1M tokens correctly
- **Lever** - setup - vLLM with 12 slots (E07-H31), Eke Hive with 6 slots and 32 rows (E07-H29), Basalt with 16 slots (E06-H28); no control setup. The earlier near-1M prompts ran on servers with 1 slot, and with 2 slots on NInfer-all
- **Mechanism** - one request can use the full context, because its KV fits in the shared pool
- **Prediction** - not recorded before the run
- **Acceptance bar** - each setup answers 7391 to a prompt of at least 1,000,000 tokens (acceptance criterion ACC-NANO-148, written before the run)
- **Result** - PRO 6000, 1,034,999 prompt tokens, temperature 0, one prompt alone on each server, all three answered 7391. First token / prefill / highest card memory: vLLM 265.1 s / 3,904 tok/s / 94,618 MiB, host load 34 to 50; Eke Hive 147.7 s / 7,009 tok/s / 65,344 MiB, host load 34 to 37; Basalt 146.6 s / 7,103.5 tok/s / 62,528 MiB, host load 37 to 42. Basalt reports its prefill; the other two are prompt tokens divided by the time to the first token. Basalt with 32 slots on the PRO 5000 was not measured. Files: `reports/results/mistral-5-nano/coding-*-context1m.json`
- **Verdict** - Confirmed; 3 of 3 setups answered 7391
- **Log**
  - log: 2026-12-25 @cc - registered
  - log: 2026-12-25 @cc - result recorded
  - log: 2026-12-25 @cc - verdict recorded: Confirmed
  - log: 2026-12-25 @cc - Basalt with 32 slots on the PRO 5000, which the result calls not measured, was measured later on 2026-12-25 (12:13 to 12:17), one run: 1,034,999 prompt tokens, answer 7391, first token 171.4 s, prefill 6,063.2 tok/s, highest card memory 62,479 MiB. The verdict is kept. File: `reports/results/mistral-5-nano/coding-basalt-0.11.0-pro5000-ctx1048576-slots32-context1m.json`
  - log: 2026-12-25 @cc - the vLLM reading of this entry comes from a start with the `b12x` kernel. The setting with `flashinfer_cutlass` answered the same prompt correctly on 2026-12-25 (E11-H47)

## Conclusions

- **Status** - the campaign is closed since 2026-12-25 and the picks of the recipe are final. Only a new hypothesis that beats the setup of a pick changes that pick
- **One agent** - Basalt with one slot on the PRO 6000, 330.4 tok/s (E06-H24). Eke Hive had 261.5 (E07-H29), NInfer-all 211.7 (E01-H5), Flare 194.6 at temperature 1.0 (E10-H40) and vLLM 105.9 (E07-H31). On the PRO 5000 Basalt is the only engine measured, 282.1 tok/s (E01-H1)
- **Several agents** - Flare on the PRO 6000 has the highest total with at least 70 tok/s per agent: 1,211.7 tok/s and 78.1 per agent at 16 agents, and 1,218.1 and 70.1 at 18 agents, where only 11 of 18 rounds reached 70 (E10-H41). 16 agents are recommended. At temperature 1.0 it had more total than Basalt at 12 and 16 agents (E10-H42). Limits: fixed temperature 1.0, a helper library for the start on WSL2 (E10-H39), a publisher key that the owner must approve, and a start that does not ask the hub about the card
- **Several agents, second** - Basalt with 16 slots on the PRO 6000, at temperature 0: 971.6 tok/s and 81.1 per agent at 12 agents, 918.5 and 76.9 in the second measurement (E06-H28), and 876.1 and 73.2 in the third at host load 48 to 109 (E11-H44). 13 agents miss the limit by 0.14 tok/s, which proves no order of 12 and 13 agents. At the same host load it had more total than vLLM; this is proven at 10 agents (E08-H34) and not at 12 (E08-H35). Limits: 12 agents missed 70 tok/s per agent while the host load rose from 44 to 97 and in two passes at host load 64 to 109, and the KV pool holds one full context for all agents together. At temperature 1.0 it missed 70 tok/s per agent with 12, 14 and 16 agents (E10-H42)
- **Several agents, PRO 5000** - Basalt with 16 slots has the highest mean total with at least 70 tok/s per agent on this card: 641.9 tok/s and 80.4 per agent at 8 agents (E02-H10). It is one run of 3 rounds and was not repeated; 8 slots had 581.3 tok/s on average over four runs, 671.1 in the best one; more than 8 agents were not measured with 16 slots
- **Several agents, third** - vLLM with 12 slots, MTP 3 and the drafter output layer in FP8 on the PRO 6000: 841.8 tok/s total and 74.0 per agent at 12 agents, 856.6 and 75.0 in the second measurement; 10 agents had 70 or more in 50 of 50 rounds (E07-H31). 12 agents missed 70 tok/s on 16-slot servers in a pass at host load 32 to 102 (E07-H32) and at host load 95 to 113 (E11-H45). A gain of the `b12x` kernel is not proven (E11-H45). It is the better choice when a request needs another temperature than 1.0 and the agents together need more than one full context, because its pool holds 4.16. The setting passes the coding task, 5/5 in 3 of 3 runs
- **Coding, one agent** - Basalt with one slot on the PRO 6000 passed 8 of 8 runs of the agent task (E09-H37) and 5 of 5 tool-call tests (E09-H36). No other setup ran the agent task. The Claude Code start script completed one file edit (E11-H46)
- **Near-1M prompt** - every engine, the four PRO 6000 setups for several agents (E09-H38, E10-H43) and Basalt with 16 slots on the PRO 5000 (E11-H47) answered it correctly
- **Eke Hive** - 6 agents pass with 673.7 tok/s total, 116.1 per agent (E07-H29). Forced drafting gives wrong answers with several agents (E07-H30), so the 552.3 tok/s of E03-H15 are not a usable result
- **Tuning** - no lever exceeded the control spread. The changes that decided a result were the KV layout and the two slots with CUDA graphs of NInfer-all, the C++ quantize kernel of vLLM, and the slot count of 12 in vLLM

## Next steps

None. The campaign is closed. Setups without a measurement are listed in the [recipe](../recipes/models/mistral-5-nano.md#not-measured-or-blocked)

## E10 - flare-pro6000

### E10-H39 flare-start-wsl2

- **Hypothesis** - Flare 0.7.11 loads the Nano package on this WSL2 driver when one guard page is refused
- **Lever** - the helper library `flare-va-guard.so`, which refuses the guard page at 0xc0000200000; control: the same start without it
- **Mechanism** - the guard page lies directly above the host range at 0xc0000000000; with it in place the driver returns another address and Flare stops. Flare continues without a guard page that it cannot place
- **Prediction** - not recorded before the run
- **Acceptance bar** - the server loads at 1,048,576 context and answers a request; bar written after the run
- **Result** - PRO 6000. Without the library 2 of 2 starts stopped with `host CUDA address collision at 0xc0000000000`, before the weights were loaded. A small CUDA test gave the same result: with the guard page the driver answered with 0xc0002000000, without it with the right address. With the library 3 of 3 starts worked, in 32 to 37 s. The first requests were answered correctly, without a stop and without error 999. The GPU booking library stayed loaded; the start passed no hub token, approved by the Star Colonel on 2026-12-25. Log: `logs/mistral-5-nano-flare-1.log`, `-32.log`, not in git
- **Verdict** - Confirmed; 3 of 3 starts with the library against 0 of 2 without it
- **Log**
  - log: 2026-12-25 @cc - registered
  - log: 2026-12-25 @cc - result recorded
  - log: 2026-12-25 @cc - verdict recorded: Confirmed
  - log: 2026-12-25 @cc - a fourth start with the library worked, with the script of the recipe and 32 requests: ready after 69 s, host load 101 to 117. The verdict is kept

### E10-H40 flare-one-agent

- **Hypothesis** - Flare 0.7.11 with one request gives one agent at least 140 tok/s on the PRO 6000
- **Lever** - engine - Flare with the signed package, deployment gb202-tp1, up to 7 drafts, policy `interactive`, `--max-concurrency 1`; no control setup
- **Mechanism** - built-in drafter, all experts on the card
- **Prediction** - 196.4 tok/s published at 300 W
- **Acceptance bar** - at least 140 tok/s, mean at 512 tokens (design)
- **Result** - PRO 6000, temperature 1.0, host load 34 to 41: 194.6 tok/s mean over 20 rounds with four prompts (180.9 to 232.9); 179.3 at 128 tokens (3 rounds). The server with 32 requests gave one agent 182.2 (149.0 to 197.0, 19 rounds). Basalt with one slot stays ahead with 330.4 at temperature 0 (E06-H24). Files: `reports/results/mistral-5-nano/flare-0.7.11-pro6000-ctx1048576-one-F1-*`
- **Verdict** - Confirmed; 194.6 tok/s against 140, below Basalt
- **Log**
  - log: 2026-12-25 @cc - registered
  - log: 2026-12-25 @cc - result recorded
  - log: 2026-12-25 @cc - verdict recorded: Confirmed

### E10-H41 flare-several-agents

- **Hypothesis** - Flare with 32 requests keeps 70 tok/s per agent at 16 agents on the PRO 6000
- **Lever** - agent count 1 to 32 on servers with `--max-concurrency 32`, policy `throughput`; no control setup
- **Mechanism** - shared steps with drafts for all active agents, all experts on the card
- **Prediction** - 1,198.0 tok/s total at 16 agents, published at 300 W
- **Acceptance bar** - highest total at an agent count with a mean of at least 70 tok/s per agent (rule of 2026-12-25)
- **Result** - PRO 6000, temperature 1.0. Ladder at 1, 2, 4, 8, 16, 32 agents, host load 27 to 32, total / per agent: 187.9; 301.5 / 152.4; 540.6 / 136.6; 837.1 / 107.2; 1,210.4 / 77.7; 1,877.9 / 60.3 tok/s; half-rate point 8 agents. All rounds, host load 27 to 68: 12 agents 984.2 / 84.5 (8 rounds); 16 agents 1,211.7 (1,121.0 to 1,283.0) / 78.1, 19 of 19 rounds at 70 or more; 17 agents 1,209.1 / 73.7, 8 of 8; 18 agents 1,218.1 (936.6 to 1,303.9) / 70.1, 11 of 18; 19 agents 1,287.8 / 69.8, 8 of 16; 20 agents 1,344.3 / 69.3, 8 of 18. The ranges of 16, 17 and 18 agents overlap, so their order is not proven. The KV pool holds 4,893,312 tokens, 4.67 full contexts. No request waited or was preempted. Files: `reports/results/mistral-5-nano/flare-0.7.11-pro6000-ctx1048576-n32-ladder.*`, `-n32-scan.*`, `-FA-*` to `-FD-*`, `flare-telemetry.csv`
- **Verdict** - Confirmed; 78.1 tok/s per agent at 16 agents against 70, 1,211.7 total. 18 agents also pass in the mean, with 1,218.1 total and 70.1 per agent
- **Log**
  - log: 2026-12-25 @cc - registered
  - log: 2026-12-25 @cc - result recorded
  - log: 2026-12-25 @cc - verdict recorded: Confirmed

### E10-H42 flare-against-basalt

- **Hypothesis** - Flare has a higher total than Basalt with 16 slots at 12 agents and temperature 1.0
- **Lever** - engine - Flare with 32 requests (E10-H41); control: Basalt 0.11.0 with 16 slots (E06-H28), both at temperature 1.0, top_p 1.0, min_p 0.005
- **Mechanism** - not known; the inner work of the two engines was not compared
- **Prediction** - not recorded before the run
- **Acceptance bar** - gain over the control mean larger than the control spread (plan, stage 7)
- **Result** - PRO 6000, blocks in the order Flare, Basalt, Flare, tests, Flare, Flare, Basalt; mean host load 41, 49, 42, -, 46, 43, 45. Total / per agent, Flare against Basalt, 8 rounds in each cell except 19 for Flare at 1 and 16 agents: 12 agents 984.2 (952.6 to 1,034.0) / 84.5 against 658.8 (586.8 to 713.6) / 57.5; 16 agents 1,211.7 (1,121.0 to 1,283.0) / 78.1 against 756.1 (699.0 to 811.8) / 49.5. Basalt with 14 agents: 717.9 / 53.7. One agent: 182.2 (149.0 to 197.0) against 256.6 (215.8 to 286.4), Basalt ahead. Basalt had no round at 70 or more per agent with 12, 14 or 16 agents. At temperature 0 it had 918.5 and 971.6 total at 12 agents (E06-H28); the temperature and the host load both differ, so the cause of the difference is not proven. The lowest Flare round at 16 agents is above the highest Basalt round at 12 agents and temperature 0, 1,079.6. Files: `reports/results/mistral-5-nano/flare-vs-basalt-0.11.0-pro6000-ctx1048576-t1-*` and those of E10-H41
- **Verdict** - Confirmed; +325.4 tok/s at 12 agents, control spread 126.8
- **Log**
  - log: 2026-12-25 @cc - registered
  - log: 2026-12-25 @cc - result recorded
  - log: 2026-12-25 @cc - verdict recorded: Confirmed

### E10-H43 flare-quality-coding-near1m

- **Hypothesis** - Flare answers correctly with several agents, passes the coding task and answers a prompt near 1M tokens
- **Lever** - setup - the server of E10-H41; no control setup
- **Mechanism** - the package keeps the released 4-bit experts, and the pool holds 4.67 full contexts
- **Prediction** - not recorded before the run
- **Acceptance bar** - at least 57 of 60 questions correct; coding task 5/5 checks; answer 7391 to a prompt of at least 1,000,000 tokens
- **Result** - PRO 6000, temperature 1.0 for every answer; the quality and near-1M scripts sent 0, and Flare used 1.0. Quality 60 of 60, 16 questions at the same time, longest answer 604 tokens, host load 35 to 36. Coding task 5/5 checks with seeds 1, 2 and 3 at the same time, output limit 32,768, host load 35 to 47: 17,986 / 14,939 / 15,268 tokens at 169.3 / 169.3 / 163.9 tok/s, mean 97.5 s per run. Prompt of 1,034,999 tokens answered 7391, first token 98.1 s, prefill 10,589.6 tok/s, 96,594 MiB, host load 44 to 51. One tool call and its result round passed on the server with 1 request. The agent task was not run. Files: `reports/results/mistral-5-nano/flare-0.7.11-pro6000-ctx1048576-n32-quality.csv`, `-n32-codegen-limit32768-seed*.json`, `-n32-context1m.json`, `-toolcall.txt`
- **Verdict** - Confirmed; 60 of 60, 5/5 in 3 of 3 runs, answer 7391
- **Log**
  - log: 2026-12-25 @cc - registered
  - log: 2026-12-25 @cc - result recorded
  - log: 2026-12-25 @cc - verdict recorded: Confirmed

## E11 - final-measurements

### E11-H44 basalt-thirteen-agents

- **Hypothesis** - Basalt with 16 slots keeps 70 tok/s per agent at more than 12 agents on the PRO 6000
- **Lever** - agent count 13 to 16 on one 16-slot server; control: 12 agents on the same server
- **Mechanism** - shared steps for all active agents, all experts on the card
- **Prediction** - not recorded before the run; 16 agents missed with 65.8 tok/s per agent in E06-H28
- **Acceptance bar** - highest total at an agent count with a mean of at least 70 tok/s per agent (rule of 2026-12-25)
- **Result** - PRO 6000, temperature 0, 2026-12-25, one server start, 20 rounds per count in five passes, the order of the counts changed in each pass, host load 48 to 109. Total / per agent: 12 agents 876.1 (763.2 to 1,007.0) / 73.2, 14 of 20 rounds at 70 or more; 13: 906.1 (763.7 to 1,050.3) / 69.86, 10 of 20; 14: 938.8 / 67.2, 7 of 20; 15: 938.4 / 62.7, 1 of 20; 16: 983.4 / 61.6, 2 of 20. One agent 303.5 (100 rounds). Standard error of the mean per agent 1.40 at 12 agents and 1.33 at 13. Passes 1 to 3, host load 48 to 77: 12 agents 920.3 / 76.9, 13 agents 939.5 / 72.4. Passes 4 and 5, host load 64 to 109: no count reached 70 in the mean. Coding task 5/5 checks with seeds 1, 2 and 3 at the same time, 109.9 / 108.0 / 115.2 tok/s, mean 130.9 s per run, host load 89 to 114. 1,500 requests, 0 failed. Files: `reports/results/mistral-5-nano/many-basalt-*`
- **Verdict** - Refuted (null); 69.86 tok/s per agent at 13 agents against 70. The distance of 0.14 is smaller than the standard error of 1.33, so the order of 12 and 13 agents at the limit is not proven; 12 agents stay the setting
- **Log**
  - log: 2026-12-25 @cc - registered
  - log: 2026-12-25 @cc - result recorded
  - log: 2026-12-25 @cc - verdict recorded: Refuted (null)

### E11-H45 vllm-b12x-kernel

- **Hypothesis** - The `b12x` kernel gives vLLM a higher total than `flashinfer_cutlass` at 12 agents
- **Lever** - `--kernel-config.linear_backend_per_quant` `b12x` with the CuTe-DSL kernels on, 16 slots, MTP 3, drafter output layer in FP8; control: `flashinfer_cutlass` with the helper folder of the recipe, one block between two blocks of `b12x`
- **Mechanism** - a faster kernel for the MXFP8 linear layers
- **Prediction** - 22 % more speed, published
- **Acceptance bar** - gain over the control mean larger than the control spread (plan, stage 7)
- **Result** - PRO 6000, temperature 0, 2026-12-25, 20 rounds per count with `b12x` at host load 62 to 102 and 10 with the control at 95 to 113. Total / per agent, `b12x` against control: 1 agent 103.8 against 87.8; 12 agents 791.3 (691.5 to 938.4) / 69.2 against 709.8 (499.9 to 819.4) / 62.0; 14 agents 864.9 / 64.9 against 797.0 / 59.7; 16 agents 942.1 / 61.7 against 888.1 / 58.4. No count from 12 to 16 reaches 70. In the rounds at host load 85 to 105 the difference at 12 agents is 3 %. Ladder of `b12x` at 1, 2, 4, 8, 16, 32 agents, host load 79 to 115: 79.4 / 143.9 / 279.2 / 472.6 / 735.3 / 591.8 tok/s total; 4 agents pass with 71.7 each, 8 miss with 62.0, 9 to 11 were not measured. Quality of `b12x` 60 of 60, 12 questions at the same time. No error 999. 1,479 requests, 0 failed. Files: `reports/results/mistral-5-nano/vllm-b12x-*`
- **Verdict** - Refuted (null); +81.5 tok/s at 12 agents, control spread 319.5, and the control ran at higher host load. The recipe keeps `flashinfer_cutlass`
- **Log**
  - log: 2026-12-25 @cc - registered
  - log: 2026-12-25 @cc - result recorded
  - log: 2026-12-25 @cc - verdict recorded: Refuted (null)

### E11-H46 claude-code-session

- **Hypothesis** - The Claude Code start script completes a file edit against Basalt with one slot
- **Lever** - `src/scripts/claude-mistral-5-nano.sh` on the one-slot server of E06-H24; no control setup
- **Mechanism** - the server has the Anthropic route and returns valid tool calls (E09-H36)
- **Prediction** - not recorded before the run
- **Acceptance bar** - one script starts Claude Code against the local server and completes a file edit (acceptance criterion ACC-NANO-151, written before the run)
- **Result** - PRO 6000, one session on 2026-12-25, approved by the Star Colonel, host load 69 to 77. Claude Code 2.1.358 read and edited one Python file: the program printed 7.5 before and 5.0 after, the correct value. 3 requests, 928 / 281 / 432 generated tokens at 320.2 / 335.6 / 365.9 tok/s, largest prompt 13,462 tokens, 9.7 s for the whole command. The script against vLLM, a long session and the automatic compaction were not tested. Files: `reports/results/mistral-5-nano/claude-session.json`, `claude-session-server-log.txt`
- **Verdict** - Confirmed; one session, one correct file edit
- **Log**
  - log: 2026-12-25 @cc - registered
  - log: 2026-12-25 @cc - result recorded
  - log: 2026-12-25 @cc - verdict recorded: Confirmed

### E11-H47 near1m-remaining-setups

- **Hypothesis** - Basalt with 16 slots on the PRO 5000 and vLLM with 12 slots and `flashinfer_cutlass` on the PRO 6000 answer a prompt near 1M tokens correctly
- **Lever** - setup - the two recommended or recorded setups for several agents without such a run; no control setup
- **Mechanism** - one request can use the full context, because its KV fits in the shared pool
- **Prediction** - not recorded before the run
- **Acceptance bar** - each setup answers 7391 to a prompt of at least 1,000,000 tokens (acceptance criterion ACC-NANO-148, written before the run)
- **Result** - 2026-12-25, 1,034,999 prompt tokens, temperature 0, one prompt alone on each server, both answered 7391. Basalt, PRO 5000, 16 slots, host load 66 to 92: first token 173.6 s, prefill 6,038.8 tok/s, highest card memory 62,315 MiB. vLLM, PRO 6000, 12 slots, MTP 3, drafter output layer in FP8, host load 85 to 121: first token 267.4 s, prefill 3,870 tok/s (prompt tokens divided by the time to the first token), 94,540 MiB. Quality of Basalt with 16 slots on the PRO 5000: 60 of 60, 8 questions at the same time, host load 88 to 92. Files: `reports/results/mistral-5-nano/coding-basalt-0.11.0-pro5000-ctx1048576-slots16-*`, `coding-vllm-cutlass-pro6000-ctx1048576-slots12-context1m.*`
- **Verdict** - Confirmed; 2 of 2 setups answered 7391
- **Log**
  - log: 2026-12-25 @cc - registered
  - log: 2026-12-25 @cc - result recorded
  - log: 2026-12-25 @cc - verdict recorded: Confirmed
