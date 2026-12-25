# Mistral 5 Nano campaign - design

2026-12-24, third version, changed on 2026-12-25 by the decisions about the rule for several agents and about Flare. Status: the campaign is closed since 2026-12-25 and the picks of the recipe are final. Only a new hypothesis that beats the setup of a pick changes that pick. The full screen was not approved and did not run. Five engines are measured, see the section "Reduced scope of 2026-12-24".

The campaign finds the best way to run Mistral 5 Nano on this workstation: one agent at the highest speed, many agents at once, and coding work. It follows the stages of `.claude/skills/research-model/references/benchmarking-plan.md` and starts every engine as `docs/recipes/shared/inference-engines.md` (the engine register) states. This document states only what is specific to this model.

The second version screened six engines and made others conditional. The Star Colonel ordered a full set of current engines, so this version screens every engine with the verdict TEST that supports the model, except Phylotic.

## Reduced scope of 2026-12-24

This section states what replaced the screen of all engines on 2026-12-24. No measurement is open. The rest of this document describes the full screen.

- **Order** - at about 15:10 the Star Colonel ordered: "the most promising only, I would like to have the results until midnight today"
- **Measured** - Eke Hive, NInfer-all, vLLM and Basalt on 2026-12-24, Flare on 2026-12-25. The results are in the [recipe](../../recipes/models/mistral-5-nano.md)
- **Coding agent task** - `jupyterlab-hello-anim` is measured with Basalt, one slot: 8 of 8 runs passed
- **Smaller builds** - the search for Basalt and vLLM is finished without a candidate. The recipe lists the builds and the reasons
- **Flare** - approved at about 17:12. On 2026-12-25 the Star Colonel decided that Flare may start without the hub token. Without the token the GPU booking library does not ask the hub about the card. Flare is measured since 2026-12-25: 16 agents have 1,211.7 tok/s in total and 78.1 each. It always uses temperature 1.0, so it could not run at the temperature 0 of the section "Measurement"; Basalt was measured again at 1.0 for the comparison
- **Rule for several agents** - the Star Colonel decided on 2026-12-25: at least 70 tok/s per agent decides alone, half of the one-agent speed no longer decides. The winner is Flare, with 16 agents recommended; 18 agents also pass in the mean. Basalt with 16 slots at 12 agents is second and vLLM with 12 slots third
- **Last measurements, 2026-12-25** - Basalt with 13 agents misses the limit by 0.14 tok/s per agent, which proves no order of 12 and 13 agents, and 14 to 16 agents miss it. A gain of the `b12x` kernel of vLLM is not proven. The Claude Code start script completed one file edit
- **Other engines of the screen** - not measured. The Star Colonel decided on 2026-12-25 that for this model only the top engines need a measurement: Basalt, Flare, vLLM, NInfer-all and Eke Hive

## Orders from the Star Colonel

- Target 140 tok/s
- Two profiles: single thread max, and multiagent with at least 70 tok/s per agent and the maximum tok/s within that limit. The first order also had the limit of at most half the speed lost per agent; the decision of 2026-12-25 removed it
- Use every current and effective inference engine, each one correctly, and search the best quantized builds without a quality drop
- A setup for coding work
- Recipe, SOTA entry and acceptance criteria, using the existing methodology and ladder

## Goals

**Profile 1, single thread max** - the highest mean speed for one request, 512 output tokens, three rounds. Target 140 tok/s or more.

**Profile 2, multiagent** - the highest total tok/s of all agents together at an agent count that passes.

- An agent count passes when the mean speed is at least 70 tok/s per agent. The half-rate point is reported for every ladder and decides nothing
- The server must run that many requests at the same time; requests waiting in a queue do not count
- When two totals differ by less than the spread of the three rounds, the higher agent count wins
- The recipe also shows the highest total at any level, marked as outside the limit when agents there are too slow

**Coding** - one start command that serves a coding agent with working tool calls, measured on the project's coding task.

**All three** - 1,048,576 tokens of context, and no quality drop as defined below. The context is the limit for each agent. Agents share one memory pool, so not all of them can fill it at once; the recipe states the measured pool size.

## Not in this campaign

- Image input, fine-tuning, and builds with refusals removed
- Two-card setups; the model fits on one card
- New Qwen 4 or DeepSeek runs. The rebuilt 60-question set has 57 new questions, so their old scores are not comparable
- Replacing the model any project uses today

## The model

- `mistralai/NemoChonk-Nano-95B-A7B-Preview`, revision `001e8a39c5a0559a4da5683056bcc5547f0a2a18`, 63.33 GB; 95.2B parameters, 6.7B active per token; built-in drafter
- The experts are released in 4 bits (MXFP4), the format they were trained in. No larger version of them exists, so a build that keeps these bits is the reference quality, and every smaller build can only lose quality
- The model always reasons. Effort is `low`, `high` or `max`; every request states it, because engine defaults may differ
- License: Mistral 5 Ecosystem Open-Weight License. Organisations above 1 billion USD yearly revenue and model-as-a-service businesses need a separate agreement; internal testing is exempt

## Engines

Nineteen TEST engines of the register support this model. Eighteen of them are screened; Phylotic is left out, see below. Speeds are for one agent and come from the publisher or a community tester; they are context, not results. "300 W" is our card model, "600 W" is the faster Workstation version.

| Order | Engine | Build | Published speed |
|---:|---|---|---|
| 1 | Basalt | B | 320.9 tok/s, 300 W, conversation text |
| 2 | Flare | F | 196.4 tok/s, 300 W; 1,464.1 in total at 32 agents |
| 3 | vLLM nightly | A | 97.7 tok/s, 300 W, 1M context; about 126 at 262K with the b12x kernel |
| 4 | NInfer-all | N | 300 to 318 tok/s up to 64,000 input tokens, 191.6 at 1,000,000, 600 W |
| 5 | Eke Hive | A | 295.3 tok/s, 350 W; 820.9 in total at 8 agents |
| 6 | Strata | S | 264 tok/s, RTX PRO 6000, power not stated |
| 7 | Perence | P | 258.1 tok/s, RTX PRO 6000, power not stated; 793.0 in total at 12 agents |
| 8 | siphon-engine | A | 189.6 to 248.9 tok/s, RTX PRO 6000, power not stated |
| 9 | Seppia | A | 240.2 tok/s, RTX PRO 6000, power not stated |
| 10 | chonk.cpp | G | 218.5 tok/s, RTX 5090 |
| 11 | llama.cpp | G | 172 tok/s, RTX 5090 |
| 12 | ik_llama.cpp | G | none found |
| 13 | Project Maya | M | none found |
| 14 | ExLlamaV3 with TabbyAPI | E | none found |
| 15 | lunatic-local | A | none found for one card |
| 16 | kaiLLM, through Mistral's vLLM fork | A | none found; validated at 262,144 tokens |
| 17 | tqLLM | A | none found for one card |
| 18 | RAD | A | none found; the publisher names the model without a test |

- **SGLang** joins the screen when pull request 60501 is merged before the screen ends. Until then the register's support check fails
- **Left out with a reason** - TensorRT-LLM, FreeToken, Ignis, FLYX, NInfer, Barbatos, extensa, qwengine, imp, Rhyolite, Zako, Lumenfold and Gravel do not support the model. Phylotic supports it, but its published builds have refusals removed. An own pack from build E, whose refusals are not removed, is possible with the engine's packer but unproven, so the exclusion is a decision for the Star Colonel, see below. NInferno supports it only in unreleased code. KTransformers has an open pull request, and it is only for experts in host memory
- **One slot only** - Strata, lunatic-local, siphon-engine and tqLLM serve one Mistral request at a time, so they cannot win multiagent. Their ladder is still recorded
- **Proof** - each result needs the evidence lines of the register's Verify table, stored beside its CSV. A low result is explained first, as stage 6 of the plan states
- **Order** - engines with a 300 W figure first, then by published speed. The order decides only what is known early; it excludes nothing

### Builds for the screen

| Build | Source | Size | Expert bits |
|---|---|---:|---|
| A | official checkpoint | 63.3 GB | original |
| B | `jesdga/Mistral-5-Nano-Basalt` | 59.2 GB | original |
| E | `turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3`, branch `sc_4.12bpw` | 52.8 GB | quantized again; no closer EXL3 build exists |
| F | `eidonix/NemoChonk-Nano-95B-A7B-Preview-FLARE`, branch `gb202` | 64.2 GB | original |
| G | `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`, MXFP4 and drafter | 56.9 GB | MXFP4 |
| M | `peasantsmith/...-Maya-GGUF`, Maya-L | 60.0 GB | original |
| N | `WaveCut/...-MXFP4-NInfer-all` | 61.1 GB | original |
| P | `PCIFIC/NemoChonk-Nano-5-NVFP4` | 61.2 GB | NVFP4, converted from the original; publisher divergence not found |
| S | `strata-engine/...-Strata`, Ultra and drafter | 51.8 GB | 4.02 bits, publisher divergence 0.0097 |

Together 530 GB. On 2026-12-24 925 GB of disk was free.

## Quantized builds

The question is whether a smaller build gives more speed or more agents without a quality drop. The published numbers suggest little gain on a 96 GB card: Strata's smaller pack reaches 266 tok/s against 264 on the RTX PRO 6000. The campaign measures it instead of assuming it.

| Engine | Candidate | Size | Publisher's divergence from the original |
|---|---|---|---|
| Strata | Compact | 38.2 GB | 0.0418 |
| Maya | Maya-M | 45.9 GB | 0.0197 |
| llama.cpp | `ilmmatias` ZNQ3_L | 49.3 GB | 0.0045 |
| vLLM | `Xylolabs` NVFP4 (W4A16) | 65.6 GB | 0.0030 |
| Basalt | `abliter8-ai` EXL3 3.16 bits, needs that author's Basalt fork | 44.3 GB | 0.0275 |
| tqLLM | `YTan2000` TQ_Compact and drafter | 39.9 GB | not found |

- Each publisher used its own texts, so these divergence figures cannot be compared with each other. They only select candidates
- The vLLM candidate is not smaller. It is listed because its format may use faster kernels on this card
- NInfer has no smaller build in the survey; the list is checked again when the search starts
- A candidate is downloaded and tested only when its engine wins a profile in tuning, and only against the screen build in the same engine; this replaces the candidates of stage 5 action 1 of the plan. When a format needs another engine, that engine is screened first
- For ExLlamaV3 the smaller builds are 3.60, 3.12, 2.60 and 2.12 bits per weight
- In each engine the search stops at the first candidate that gives no more speed, no more agents and no more context
- Builds around 2 bits are not in the first list. One is added only when a 3-bit build gains speed without losing quality

## Quality

- Reference: the official checkpoint in vLLM, on the 60-question set. vLLM starts once before the first engine to measure this score. If vLLM does not load, NInfer-all or Maya-L is the reference, because both state that they keep the original bits
- **No quality drop** means: at least 57 of 60, at most 2 below the reference, and no worse than the original-bits build on the coding task
- 60 questions cannot show a very small loss. The recipe gives the score and the publisher's divergence together
- **In the screen** - every engine runs the 60 questions and three runs of `qbench_codegen.py`, so an engine with damaged quality is seen before tuning
- `run_quality.py` gains a column that records why each answer ended. An answer cut off at 8,192 tokens counts as wrong and is reported separately
- If the reference itself scores below 57, the Star Colonel gets the scores and decides

## Coding work

- **Serving** - context 1,048,576, effort `high`, the publisher's sampling (temperature 1.0, top_p 1.0, min_p 0.005), tool calls on, earlier reasoning sent back in its own field
- **Checks before the task** - a tool call, two tool calls in one reply, a tool result round, and a streamed tool call, on both the OpenAI and the Anthropic route where the engine has them. vLLM has an open problem with Claude Code requests to Mistral models (pull request 77438)
- **Task** - `jupyterlab-hello-anim`, the project's existing coding task, eight runs with DeepSeek Harness 0.1.5-rc.1, the harness chosen on 2026-09-14. Bar: at least 7 of 8. Earlier results: DeepSeek V4.1 Flash 8 of 8, Qwen 4 5 of 8, both at smaller contexts
- **Which setups** - the coding winner of stage 7 and the winner of each other profile. If one fails the tool-call checks or the bar, the next setup in that profile is tested
- **Speed on code** - level 1 and the ladder are repeated for the winners with a coding prompt, because drafting works better on code than on prose
- **Launcher** - a Claude Code start script for the winning server, following `docs/recipes/shared/claude-code-launcher.md`. Testing it needs a real Claude Code session, which is asked for first
- The harness kit was in the lost `tmp/` folder and is rebuilt from the recorded versions

## Measurement

1. **Load and proof** - each attempt recorded with context, flags, result and exact error; fallback contexts as in the generic plan. If 1M context and the wanted agent count do not load together, the slot number is halved from 32 until it loads. The evidence lines of the register are saved before any speed is measured
2. **Probes** - `2+2` gives 4, `1234*2` gives 2468
3. **Speed** - `src/scripts/bench_saturation.py`: level 1 at 128 and 512 tokens, then the ladder 1, 2, 4, 8, 16, 32 at 512 tokens, three rounds, temperature 0, no failed request. Every setup and every setting gets the full ladder. Level 64 is added when 32 passes. For the winners, levels between the last passing and the first failing one are added
4. **Near-1M prompt** - `src/scripts/run_context_1m.py`
5. **Quality** - as above

- Every engine gets the same prompts and the reasoning effort `high`, in the speed and the quality runs. `bench_saturation.py`, `qbench_codegen.py` and `run_quality.py` send it with `--reasoning-effort`
- Everything runs on the RTX PRO 6000 (index 1), so engines are compared on one card
- Engines that copy an earlier answer gain on a repeated prompt. The new-text check of the plan repeats level 1 and the winning level with a prompt not sent before

## Order of work

Chained workflows with scripts and checkpoints under `tmp/workflows/mistral-5-nano/`, each resumable. They cover stages 1 to 11 of the plan:

1. **Survey and estimate** (stages 1 to 4) - brief, rig check, register refresh, one line per TEST engine, speed estimate
2. **Acquire** (stage 5) - the nine builds, checksums, copies to the NAS; engines installed natively, each in its own environment or folder
3. **Screen** (stage 6) - eighteen engines, each with a one-agent and a many-agents launch, evidence, two ladders, or one for an engine with one slot, quality set, coding runs and the near-1M prompt
4. **Tune** (stage 7) - per profile, coding included, the best engine and every engine within 30 % of it, one setting at a time against a repeated control, then all kept settings together
5. **Smaller builds** (stages 8 and 9)
6. **Coding** (stage 10) - tool-call checks, task, launcher
7. **Records** (stage 11) - with an independent check of every number against its CSV

- **GPU time** - earlier campaigns needed three to six GPU hours per build. For eighteen engines that is about 50 to 110 hours for the screen alone, divided over several bookings. Results are saved per engine, so a booking can end at any engine
- **Early reading** - after the third engine the Star Colonel gets the first table
- No model file is deleted without asking

## GPU use

- The PRO 6000 is booked through the hub booking service (`galaxahub` skill, GPU scheduler) for each GPU stage and released afterwards
- `knowledge-graph-foundry` held the card until 14:18 on 2026-12-24. Its server is never stopped by this campaign
- `.venv-serve` is not changed, because that server runs from it. vLLM gets its own environment `.venv-mistral` with a Make target, and the vLLM fork for kaiLLM gets another one
- The library that bypasses the booking check is not used. If an engine fails with the known booking library error (`cudaErrorUnknown`, 999), its work stops, the next engine starts and the Star Colonel is asked
- Other load on the workstation is recorded with each run

## Results

- `docs/recipes/models/mistral-5-nano.md` from the template: winners for single thread, multiagent and coding, and every other setup with its status
- `docs/quantized-inference-sota.md`: a Mistral 5 Nano section and chooser rows, filled with measured numbers only
- `docs/experiments/mistral-5-nano-experiments.md`: one hypothesis per engine, setting and build
- `docs/acc-crit.md`: category `NANO`
- README tables, `my-gpu` skill export, journal
- Result CSVs in `reports/results/mistral-5-nano/` (removed on 2026-12-25, in git at commit `b4b7389`) and reusable scripts in `src/scripts/`, because `tmp/` is not tracked by git and was lost once
- Commits and pushes only on the Star Colonel's word

If nothing reaches 140 tok/s, or no setup passes above one agent, the recipe says so with the best number. The target is not lowered.

## Approaches considered

| Approach | Trade-off |
|---|---|
| **Screen all eighteen engines, tune the best per profile, then test smaller builds there - proposed** | About 530 GB of downloads and 50 to 110 GPU hours before the tuning is complete; no engine is left out by assumption, as ordered |
| Screen six engines first (second version) | About 350 GB and about a third of the GPU time; leaves out Flare, which publishes the best many-agents figure on our card model |
| Every engine with every build | More than twice the GPU time; most combinations cannot win |

## Decisions that approval of this design includes

- **Flare** - its package holds executable code signed by a private publisher, `eidonix`. Approval of the design allows this one package
- **Seppia** - its licence is free for personal use and for companies below 1 million USD yearly revenue. Approval of the design confirms that this applies here
- **siphon-engine, tqLLM and RAD** - their release files hold prebuilt executable code. Approval of the design allows these files; without it siphon-engine and RAD are built from source, and tqLLM is left out
- **Phylotic** - left out of the screen, although the engine supports the model and `ACC-NANO-139` asks for a result of every such engine. Approval of the design confirms the exclusion. Without it Phylotic is screened with a pack made from build E, after a `--dry-run` check of the packer, and the campaign has nineteen engines
- **Reasoning effort** - all speed and quality runs use the effort `high`
- **Marked rules of the plan** - the 20 rules that had the sign † were proposed on 2026-12-24. The Star Colonel accepted them on 2026-12-25. This campaign uses them

Each point can be refused alone; a refused engine is then recorded as left out by the Star Colonel.

## Left to the builder

Ports, folder names, retry handling, engine release versions (newest that supports the model, then fixed for the campaign), and the wording of the hypotheses.
