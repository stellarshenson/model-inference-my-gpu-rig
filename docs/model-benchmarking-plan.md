# Benchmarking a new model on this rig - the generic plan

2026-12-06. Derived from the DeepSeek V4.1 Flash, Qwen3.8-Flash-Next and GLM-5.3-Flash campaigns. Use it for any new model candidate considered for local serving on the RTX PRO 6000 and PRO 5000 pair.

## The decision the plan serves

- One question: at the precision that fits this rig, does the new model beat the current served model on quality and on working comfort enough to replace it? `ACC-DSV-27-MODEL-CHOICE` is that criterion.
- Every measured build keeps its recipe. A losing build is recorded, not deleted.
- One user is judged by the 512-token single-stream mean against a 100 tok/s target. Multi-agent work is judged by per-request speed that stays steady as requests are added, with the half-rate point and the aggregate at 32 requests.

## 1. Rig and constraints (about one hour)

- Record the card inventory, CUDA free memory, host RAM, free disk, NAS mount and the booking end before any trial.
- Gate every trial on CUDA free memory, never on nvidia-smi: under WSL2 index 2 shows about 63.5 GiB used when no foreign job runs.
- Run one GPU experiment at a time. Record host load at start and end, and the overlap when other projects run.
- The NAS is the archive, not a serving location: reads measured 1.3 MB/s. Serve from local NVMe only, and archive every download afterwards through `/mnt/nas-shared`, never SSH.

## 2. Checkpoint search and fit (about half a day)

- Name the model family, its active and total parameters, and every published quant level.
- Record exact sizes and bytes per decoded token: expert bytes, attention cache per token, recurrent state per sequence.
- Fit arithmetic: weights + KV cache + activations + headroom, against total card memory and host RAM. A build that fits with under 2 GiB free will refuse a larger cache later.
- Read the publisher's quality claims and mark them as publisher-run. A claim disputed by another quantizer is recorded with both figures.
- Public benchmarks: use one index version throughout. The Artificial Analysis index was rebased to v5.0.2 on 2026-10-27, and v4.3.2 values cannot be mixed with it. Name the harness for every row, because the same Terminal-Bench row reads 33.8, 42.3 and 19.70 under three harnesses.
- Shortlist two or three builds: the smallest that fits with headroom, a 3-bit class, and the best-quality build that fits. Never start a campaign with one build, because a refused load is common.

## 3. The probe ladder - screening a new model in one session

- Before any load, do the bytes and placement arithmetic and prefer the build whose experts fit on the card: the Coder IQ2_XXS pack at 70.9 GiB device-resident measured 114.05 tok/s at 512 tokens on 2026-12-06, against 85.50 for the 1.75 general build with host experts the same day.
- Load gate: record the exact launch line, the ready time and CUDA free memory. A readiness poll must also watch the server process: a refused startup otherwise leaves the port poll blocked (K1-dhi refused `--draft-tokens 6` 12 s after launch; the poll watched only the port, and its timeout is 1800 s).
- Run the two exact-answer probes before any measurement: `What is 2+2?` must answer `4` and `What is 1234*2?` must answer `2468`; a wrong chat template is caught here.
- Take one decisive reading: level 1, 512 tokens, three rounds. Read every result against a control repeated at the start of its batch: the Strata control repeated on 2026-12-05 measured 54.4 against the 2026-12-04 figure 59.2 (-8.1%), and the NInfer control repeated on 2026-12-06 measured 44.67 against the 2026-12-05 figure 50.8 (-12.1%).
- Apply the levers in this order and stop at the first loss: CUDA graphs (+84% measured), draft depth (5 is the DSpark ceiling; 4 lost 0.4%), all draft experts on the GPU (+3.8%), cache size, lanes, card placement.
- Read refusals as the envelope: the engine names its own limits (expert delivery needs 75612 MiB, drafts 1 to 5, mutually exclusive flags, the two-card CUDA-graph delivery hang); record the text instead of retrying blindly.
- Kill rules: a failed startup, an out-of-memory, a failed probe, an HTTP 503 delivery hang on two cards with graphs.
- Recommendation gate: quality first; never recommend a build on speed or bit width alone.

## 4. Engine selection (about one day)

- Order of preference: the engine the project already runs (llama.cpp or ik_llama.cpp), then the model-specific engine (Strata, Maya, NInfer), then datacenter engines (vLLM, SGLang) only when they support sm_120 and run under WSL2.
- Check the upstream support: merged PRs, open sm_120 defects, WSL2 notes. A build that predates the model's architecture refuses by name.
- Prefer an engine with speculative decoding and CUDA graphs. Measured on NInfer: CUDA graphs lifted the 1.75 build from 44.7 to 82.3 tok/s (+84%), and full-expert drafting added another 3.8%.
- Verify with a load and two probe questions before any measurement. Probe answers also catch a wrong chat template.

## 5. Performance protocol (one to two days)

- Runner `src/scripts/bench_saturation.py`, fixed prompt, temperature 0, 512 output tokens, three rounds per level; always pass `--csv-out` and `--md-out`.
- Single stream: level 1 at 128 and at 512 tokens. Report the mean and the maximum.
- Saturation: levels 1, 2, 4, 8, 16 and 32. Report the per-request mean, the aggregate, and the half-rate point - the largest level whose per-request mean stays at or above half the level-1 mean.
- Per-trial record: exact launch command, ready time, VRAM per card, the engine's placement lines, drafter acceptance, host load, every error, and the CSV names.
- Gates: no server on the port, CUDA free memory above the plan's bar, and the host-overlap rule - wait up to 15 minutes, then run and record the overlap.
- Kill rules: a load error, a failed probe, an out-of-memory, or an erroring screen ends the trial. One retry maximum, then record the error text.
- Optimise in this order: CUDA graphs, draft depth, draft experts, cache size, lane count, then card placement. Stop when a lever loses; do not retry deeper settings after the first loss.
- Sweep only the winner. A screen that beats the control by more than noise earns the full sweep; the rest get three rounds at level 1.

## 6. Quality (about one day)

- Public benchmark scores come first. A build with no per-quant public score is unproven, whatever its bit width.
- Local measurement: a fixed exact-answer set of 60 items, scored by exact match, run against the full-precision reference. The DeepSeek campaign's hosted reference scored 60/60, so any local error is a measured drop.
- Compare the quantized build against the base on the same set. Record the ceiling caveat when the reference scores 100%.
- Never recommend a build on bit width or speed alone. A 1-bit build is ruled out only when its measured quality drops too much, not because it is 1-bit.

## 7. Agentic tests (one to two days)

- Fix the task set and the agent scaffold before the first run. A single task is not a benchmark.
- Run the same tasks on the quantized build and on the full-precision reference. The pass-rate gap is the result.
- Name the harness with every number: the scaffold moves a score more than a version bump does.

## 8. Decision and records (about half a day)

- The served default changes only when the new model leads on quality and keeps satisfactory comfort. Otherwise the current model stays and the new one is recorded. A tie on the fixed local quality set is broken by the public full-precision scores: the model that leads them leads on quality (Star Colonel, 2026-12-07).
- Records: one numbered report with Scope, Protocol, Results, Half-rate point, Limitations; an independent verifier that traces every number to a CSV or a checkpoint; a result and a verdict per hypothesis; criteria closed through `pm-tools`; a journal entry through the journal plugin.
- Hypothesis document per model: each model campaign keeps its own `docs/experiments/<model>-experiments.md`, named for the model; the probing ladder and its hypotheses run per model. The shared `docs/experiments/quantized-inference-experiments.md` remains the legacy cross-model log E01-E31.
- Cleanup: stop every server, confirm the ports and both cards are idle, archive the downloads, and record the freed disk.

## 9. Traps collected from the campaigns

- WSL2: nvidia-smi reports phantom memory; gate on CUDA free memory.
- CUDA graphs are off by default in NInfer for host-resident experts; turning them on is the largest single lever measured.
- ik_llama.cpp sizes the DeepSeek cache for the full context in every slot; 32 slots overflow the card, so it is not a contender under the protocol layout.
- vLLM + vllm-exl3 under WSL2: the cudart driverStatus is never written (fixed with an LD_PRELOAD shim), the cudaHostRegister alias differs from the host address (fixed in `_uva_alias`), and a Gloo all-reduce cannot be captured in CUDA graphs (not fixed).
- NInfer on two cards with CUDA graphs hung in expert delivery under WSL2; record the hang, do not retry indefinitely.
- The NFS mount consumes `/home` free space during writes and releases it about three minutes after close; a copy tool must wait for both sides.
- Hugging Face Xet was CPU-bound at 8-9 MB/s; plain HTTP was faster. A token passed in argv leaks into the process list; pass it by environment.
- The prefix cache changes the measured first-token wait (99.6% hit inside a session); report whether the cache was warm.
- Readiness poll: a poll that watches only the port waits out its whole timeout when startup is refused; K1-dhi refused `--draft-tokens 6` 12 s after launch and the poll stayed blocked on a port that never opened; watch the server process too.
- Draft ceiling: the DSpark drafter accepts 1 to 5 drafts a round; `--draft-tokens 6` is refused at startup with `--spec dspark verifies 1 to 5 drafts a round`, so 5 is the maximum and K1's default is also the highest.

## 10. Budget and resumability

- A full model campaign takes two to five days and three to six GPU hours per build, with booking ends bounding every trial.
- Checkpoint every stage to disk under `tmp/workflows/<campaign>/`; write every agent's result to a file before it returns; make each agent idempotent so a rerun rewrites nothing.
- Persist the workflow script and its args; record the run id and the resume command in the journal at launch.
