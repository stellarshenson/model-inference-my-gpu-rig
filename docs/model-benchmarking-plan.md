# Optimising a model on this workstation

How to find the best way to run any language model on the RTX PRO 6000 (96 GB) and RTX PRO 5000 (72 GB). Follow the stages in order, with the [engine register](recipes/shared/inference-engines.md). Rewritten 2026-12-24. On 2026-12-25 the Star Colonel accepted the 20 rules that this plan had marked as proposed.

Each stage leaves one file in `tmp/workflows/<campaign>/`. Earlier campaigns took two to five days, and three to six GPU hours per build.

## Rules for every measurement

- **Maximum context** - measure at the largest supported context that loads, never at a smaller default such as 32,768
- **Load ladder** - try 1,048,576 tokens first. When it fails, try the engine's memory settings at the same context (for vLLM `--max-num-seqs`, KV format, CUDA graph limits, `--enforce-eager`, `--cpu-offload-gb`). Then try 786,432, 655,360 (both accepted fallback targets), 524,288, 262,144 and 131,072 in this order. When 1,048,576 loads only without CUDA graphs, it ranks the engine; also report the largest context that loads with graphs
- **Lower trained maximum** - when the model's own maximum is below 1,048,576, start at that maximum
- **Context record** - record every attempt (context, flags, outcome, exact error) and the context of every reading. A reading below the maximum is a fallback result; stage 1 says when it can win a profile
- **Saturation ladder** - every speed measurement, a screen included, uses `src/scripts/bench_saturation.py` with levels 1, 2, 4, 8, 16, 32, 512 tokens, three rounds, temperature 0, a fixed prompt and 0 failed requests. Always pass `--base-url`, `--csv-out`, `--md-out` and `--timeout 3600`
- **Fixed temperature** - an engine that answers at another fixed temperature than 0 is ranked against the best other engine of the profile, with both at the fixed temperature (Star Colonel, 2026-12-25). `bench_saturation.py` has no temperature option: run the other engine with a copy of the script in which only the line `"temperature": 0,` has the fixed sampling values. On 2026-12-25 the copy `tmp/workflows/mistral-5-nano/flare-bench-t1.py` sent temperature 1.0, `top_p` 1.0 and `min_p` 0.005 to Flare and to Basalt, in separate blocks on the same day (E10-H42). The readings at temperature 0 rank the engines without a fixed temperature
- **New-text check** - the ladder repeats one prompt, so an engine can copy its earlier answer. After the ladder run level 1 and the winning level again, each with `--repeats 1` and a `--prompt` file not sent before. Rank by these readings when one is more than 10 % lower
- **Report** - level 1 at 128 and at 512 tokens. Per level the total tok/s (mean, minimum, maximum) and the mean per request. The highest mean total with its level, and the highest single round. The first level below 90 % and below 50 % of the level-1 speed per request
- **Half-rate point** - the largest tested level where the mean per request is at least half of the level-1 mean
- **Level 1 alone** - incomplete, and names no winner
- **Warm-up** - discard one request of 512 tokens after each start
- **Slot limit** - when an engine allows fewer than 32 requests at once, run it at one slot and at its maximum, and record the setting. Levels above the limit measure a queue. They stay in the ladder and the half-rate rule, but cannot name the multiagent winner
- **Slots do not fit** - use a shared pool if the engine has one. Otherwise keep the context and halve the slots from 32 until it loads. Then also run 32 slots at the largest context that loads, as a fallback result
- **Gates before a start** - no server on the port, enough CUDA free memory, no foreign holder, no other GPU experiment. When other projects load the host, wait up to 15 minutes, then run and record the overlap
- **Memory reading** - decide on CUDA free memory, because nvidia-smi shows about 63.5 GiB used on index 2 without a foreign job. CUDA was also wrong once: check `nvidia-smi -i 1 --query-gpu=memory.used` (near zero) and `src/scripts/gpu_holders.sh`
- **Ready check** - watch the port and the server process; a refused start never opens the port
- **Two probes** - before any measurement `What is 2+2?` must give `4` and `What is 1234*2?` must give `2468`
- **Record per trial** - launch command, ready time, VRAM per card, placement lines, draft acceptance, host load at start and end, prefix cache warm or cold, every error, CSV names
- **Failed trial** - a load error, a failed probe, an out-of-memory error or failed requests end the trial. Repeat the same command once at most, then record the error text. Each other step of the load ladder is a new trial
- **Refusals** - an error that names a limit: record the text and stay inside it
- **Files** - a runner that a recipe names lives in `src/scripts/`. Result CSVs live in `reports/results/<model>/`, logs in `logs/`. Git ignores `tmp/`. When a campaign closes, the final numbers are in the recipe, the raw per-run files leave the folder, and only the proof files and the inputs that a recipe command reads stay
- **Restart** - save each result before the next step, make each step safe to repeat, keep the workflow script with its arguments, and write the run id and resume command in the journal at launch

## Stage 1 - Campaign brief (one hour)

- **Input** - the model name and the request of the Star Colonel
- **Actions**
  1. Write the question. Default: at the precision that fits this rig, does the model beat the served model on quality and working comfort enough to replace it (`ACC-DSV-27-MODEL-CHOICE`)
  2. Write the target of each profile; without a campaign value use the default of the table
  3. Write the allowed quality difference, the coding task with its harness, context, pass bar and number of runs, the reasoning effort of the measurements, the end of the GPU booking and the available days
  4. Ask for every approval: Flare package publishers, Seppia licence, and the hosted full-precision reference when the original weights do not fit
  5. Create `docs/experiments/<model>-experiments.md`. Each hypothesis names as control the recipe setup it tries to beat. For a model without a recipe the control is the best setup measured so far in the campaign. `docs/experiments/quantized-inference-experiments.md` is the old log, E01-E31

| Profile | Winner | Default target |
|---|---|---|
| Single thread | highest level-1 mean at 512 tokens | 100 tok/s |
| Multiagent | highest total tok/s at a level where each agent keeps at least half of its level-1 speed, and at least the campaign's floor per agent | steady speed per request; also report the total at 32 |
| Coding work | shortest time for the fixed coding task at the required pass rate | set in the brief |

An engine that loads only a context below the maximum cannot win a profile, unless no engine loads the maximum (Star Colonel, 2026-12-25). The maximum is 1,048,576 tokens, or the model's own maximum when that is lower. The results of such an engine stay recorded as fallback results. The same holds for a single reading below the maximum of an engine that also loads the maximum

- **Exit check** - all fields are filled and the Star Colonel has approved the brief
- **File** - `brief.md`
- **On failure** - ask for the missing value; do not take a target from another campaign

## Stage 2 - Rig check (one hour)

- **Input** - `brief.md`
- **Actions**
  1. Record cards, driver, CUDA free memory, host RAM, free disk, NAS mount and booking end
  2. Run `docker run --rm --gpus all hello-world` and `unshare -rm true`. Both are refused today, so engines are installed natively
  3. Read `/etc/ld.so.preload`. Compare the driver with the last campaign; a new driver starts stage 12
- **Exit check** - the PRO 6000 is free until the booking end, for a model above 96 GB also the PRO 5000, and free disk is recorded
- **File** - `rig.md`
- **On failure** - card in use: wait, or ask for a booking. Disk full: clear rebuildable caches and old scratch files, then ask the Star Colonel which builds to keep. NAS missing: continue and keep every build that must survive

## Stage 3 - Engine and build survey (half a day)

- **Input** - `rig.md`, the register
- **Actions**
  1. Follow "Refresh the register" in the register
  2. Record the model: family, active and total parameters, trained context, publisher's sampling, drafter, licence
  3. For every TEST engine run its support check on the newest version, read merged pull requests, open sm_120 defects and WSL2 notes, and record the version to use. An engine without a launch section in the register is WATCH and is not tested until the section exists. A check that needs an installation or the weights runs at the end of stage 5; a failure there corrects this survey
  4. List every published build, and every build that we can make with an engine's own tool; both count as valid builds (Star Colonel, 2026-12-25). Give format, exact size (calculated for a build that is not made yet), revision, engines that read it. Record expert bytes, KV bytes per token and recurrent state per sequence
  5. Record published speeds of each engine for this model with card, power limit, context and drafting
  6. Record quality claims as publisher-run, and both figures when a claim is disputed. Name the harness and the index version of each public score; Artificial Analysis v5.0.2 and v4.3.2 values cannot be mixed
- **Exit check** - every TEST engine has one line: eligible with a build, or left out with a reason
- **File** - `survey.md`
- **On failure** - no eligible engine: check the WATCH engines for this model, then report to the Star Colonel

An engine is eligible when it supports the model and one of its builds fits a placement of stage 4. Valid reasons to leave it out: model not supported, no published build in its format and no tool of the engine that makes one, no build fits, start refused on this rig, or an engine that the register limits to experts in host memory while a build fits row 1 or 2. Preference, a published speed or a result on another model is not valid. For Mistral 5 Nano the Star Colonel decided on 2026-12-25 that only the top engines need a measurement: Basalt, Flare, vLLM, NInfer-all and Eke Hive; its recipe names the other TEST engines as not measured.

## Stage 4 - Speed estimate

- **Input** - `survey.md`
- **Actions**
  1. **Fit** - add weights, KV cache at the maximum context, working memory and headroom, once with BF16 KV and once with the smallest KV format of the engine. Less than 2 GiB free blocks a larger cache later
  2. **Build and placement** - for each engine take the build of the survey, published or made by us, that is closest to the original weights and fits row 1 or 2 at the maximum context, if necessary with the smallest KV format; use row 1 when it holds that build. When none fits, or all that fit fail stage 9, take the build closest to the original weights that fits row 3 or 4 at the maximum context, because quality comes before speed (Star Colonel, 2026-12-25). When that build fits both rows, take the row with the shorter time per token. Reduce the context only when no row fits. Experts on the card gave 114.05 tok/s against 85.50 in host memory (DeepSeek 1017)
  3. **GB per token** - active parameters in billions × bits per weight ÷ 8
  4. **Time per token without drafting** - shortest = GB ÷ 1,220 GB/s. Longest = GB ÷ 940 GB/s, times 2.15 for a mixture-of-experts model
  5. **Shares** - with two cards add the time of each card for its layers; the PRO 5000 has 0.75 of the bandwidth. For experts in host memory add GB ÷ 112 (shortest) or ÷ 50 GB/s (longest)
  6. **Estimate** - high = 1 ÷ shortest time, low = 1 ÷ longest time

| Row | Placement | Memory |
|---|---|---|
| 1 | PRO 6000 | 96 GB |
| 2 | PRO 6000 and PRO 5000, layers divided between them | 168 GB, less about 2 GB for the display |
| 3 | PRO 6000 with experts partly in host memory | 503 GB host RAM, less other projects |
| 4 | both cards with experts partly in host memory | both |

Measured here: bandwidth on the PRO 6000 (E12-H34, E24-H80), 2.15 on one model (E24-H80), 50 GB/s with gpt-oss-120b on the PRO 4000 (E24-H83). 112 GB/s is calculated: 0.75 × the measured host read of 149.6 GB/s. Drafting changed speed by -20 % to +128 %, so a drafted result can exceed the high estimate.

- **Exit check** - every eligible engine has a build, a placement, a low and a high estimate
- **File** - `estimate.md`
- **On failure** - bytes per token unknown: read tensor sizes from the file index. Two placements with overlapping estimates: screen both. An engine that cannot divide a model between two cards takes the closest build that fits row 1; it uses row 3 only when no build fits row 1, or when all that fit fail stage 9. No build fits any row at the maximum context: take the next context of the load ladder

## Stage 5 - Acquisition

- **Input** - `estimate.md`
- **Actions**
  1. For each engine get the build of stage 4, or make it with the engine's own tool from downloaded weights. Also get the reference: the original weights in any row that holds them. A larger build that needs host memory is only an extra quality candidate. Add two or three candidates for stage 8: the smallest with headroom, one of about 3 bits, the best quality that fits. Never start with one build
  2. Check `/mnt/nas-shared/models/<org>--<name>/` and its sidecar. When the revision is there, copy it to `models/`. Download only what the archive lacks
  3. Pass tokens in the environment, never as an argument. Plain HTTP was faster than Xet (8-9 MB/s)
  4. Archive every download to the NAS, through `/mnt/nas-shared` and never SSH. A NAS write uses space in `/home` until about three minutes after it ends; a copy tool must wait for both sides
  5. Install engines in the project: uv environments through Make targets, sources in `vendor/`. Change `.venv-serve` only when no server runs from it
- **Exit check** - size and checksum of each downloaded file match the publisher, and weights are served from `models/` on the local disk
- **File** - `builds.md` with revision, size, checksum, path
- **On failure** - download stops: resume it. NAS read slow: 1.3 to 13 MB/s were measured. Disk full: as in stage 2

## Stage 6 - Engine screen (one day for a few engines)

- **Input** - `builds.md`, `estimate.md`, the register section of each engine
- **Actions**, for every eligible engine, highest published speed on a 300 W card first, engines without one last
  1. Start it with the one-agent launch of the register and climb the load ladder
  2. Run the two probes, then the proof checks of the register. Save the log lines beside the CSV
  3. Send the warm-up request, then run the full ladder
  4. With the same launch run the quality set of stage 9 and `src/scripts/qbench_codegen.py` with `--repeats 3` and the publisher's `--temperature`, `--top-p` and `--top-k`. Set its other sampling values as server defaults. Measure the reference once, in the first engine that holds the original weights, before the other builds are scored
  5. Repeat steps 1 to 3 with the many-agents launch
- **Low result** - find the cause before you record an engine as slow. The one-agent result is low when level 1 is below 70 % of a published speed (same model, similar format, comparable card), below 70 % of the best engine within 1 bit per weight, or, in one extra run with drafting off, below the low estimate
- **Action on a low result** - work through the "Slow" rows of the fault table, then the engine's wrong defaults, then the publisher's exact command. Change one thing at a time and repeat level 1. Cause found: repeat the screen. No cause after all checks: record "low, cause unknown" with the checks
- **Comparable card** - an RTX PRO 6000 Blackwell at 300 W; a 600 W figure is only an upper limit
- **Exit check** - each eligible engine has two ladders, or one for an engine with one slot, with passed proof checks, a quality score and three coding runs, or an exact error text after the load ladder. A ladder without proof does not count
- **File** - `screen.md`: per engine version, launch, context, evidence, both ladders, state
- **On failure** - start fails: "Failing" rows of the fault table. A proof check fails: correct the launch and repeat. Booking ends: save, and continue in the next booking. Available days end: list the engines without a screen here and in the decision

Compare results of different days only through a control: two setups lost 8.1 % and 12.1 % from one day to the next.

## Stage 7 - Tuning (one to two days)

- **Input** - `screen.md`
- **Actions** - three separate runs, one per profile, because a setting that helps one can hurt another
  1. **Engines** - among the setups within the allowed quality difference that can win by the context rule of stage 1, take the best engine of the profile and each engine within 30 % of it. The others keep their ladder as recorded
  2. **Control** - run the current best setup at the start and at the end of every batch
  3. **One lever at a time** - follow the lever order of the register for that profile. Check first that CUDA graphs are on and that all experts are on the card. Test a lever that frees memory (KV format, smaller graph set) together with the largest slot number it allows
  4. **Accept** - keep a lever only when its gain over the control mean is larger than the control spread. The spread is the highest minus the lowest round of both control runs
  5. **Loss** - a loss ends only that direction of the lever. Go on with the next lever
  6. **Combine** - run all kept levers together with the full ladder. When the combination is slower than the best single lever, remove levers one at a time. Then add every lever with a positive mean gain in one more run, and keep it when it passes "Accept"
  7. **Neighbours** - test the values next to the strongest lever, for example draft depth 3 and 5 around 4
- **Single thread** - rank by the level-1 mean. Draft depth depends on placement: on DeepSeek 5 was best with all experts on the card, 3 with host experts
- **Multiagent** - rank by the rule of stage 1. During tuning compare the total at one fixed level, the winning level of the first control, because a faster level 1 also raises the half-speed limit. When only the half-speed rule excludes a setup with a higher total, report both and the Star Colonel chooses. Always test drafting on and off, and the slot number
- **Coding work** - rank by the mean `e2e_s` of the `qbench_codegen.py` runs with 5 of 5 checks and finish reason `stop`; "Accept" uses the spread of these runs. A setup without such a run has no rank. Then test the first-token wait of a long prompt sent twice. Extra levers: prefix cache, n-gram drafting, prefill batch. Stage 10 confirms the winner
- **Stop a profile** - when all levers of the register are tested, and the neighbours give no accepted gain
- **Return to a rejected engine** - when a cause for its low result is found, a new release or build appears, or the winning lever also exists there and was off in its screen
- **Exit check** - each profile has one confirmed combined run with proof checks, full ladder and a control before and after
- **File** - `tuning.md`: one table per profile with lever, value, control, gain, spread, kept or not
- **On failure** - the two controls differ by more than 5 %: discard the batch, find the cause under "Unstable", repeat. Target missed after the stop rule: report the best value and the distance; the Star Colonel decides (stage 11)

## Stage 8 - Quantised builds

- **Input** - `tuning.md`, the smaller candidates of `builds.md`
- **Actions**
  1. Control: the tuned build closest to the original weights, in the same engine
  2. Test one smaller build at a time in the winning engine of each profile. A format that only another engine reads: screen that engine as in stage 6
  3. Run the proof checks and the full ladder, then repeat the strongest lever and the slot number, because a smaller build leaves more memory
  4. Run stage 9 for each build that gains speed, agents or context
- **Exit check** - each smaller build has speed, ladder, context and quality beside its control. It stays only when it gains speed, agents or context and its quality is within the allowed difference
- **File** - `quants.md`
- **On failure** - quality is outside the allowed difference: go back to the next larger build. No gain: stop with smaller builds of that format

When the original weights fit no placement, the quality reference is the hosted full-precision model, when the Star Colonel allows that service, or else the build closest to the original weights.

## Stage 9 - Quality (one day)

- **Input** - the winners of stage 7 and the candidates of stage 8
- **Actions**
  1. Read public benchmark scores first. A build without its own public score is unproven, whatever its bit width. Recommend it only when it is within the allowed difference on the fixed set and passes the agent task of stage 10 at the rate of the reference, and mark it "local evidence only"
  2. Run `src/scripts/run_quality.py` (60 fixed questions, exact match) on the full-precision reference, on the served model when it has no score on this set, then on each build. Scores from before 2026-12-24 used another set
  3. Run the set at one request and at the winning level when the register names a precision change under load. The script sends one request at a time: for level N start N copies together, each with its own `--out`. Its limits, 8,192 tokens and 600 s, are fixed in the code: below about 14 tok/s per request raise the 600 s. An INCOMPLETE run is no quality loss
  4. Run `src/scripts/run_context_1m.py` at the loaded context
- **Exit check** - each recommended setup scores within the allowed difference and answers the long prompt
- **File** - `quality.md`
- **On failure** - score too low: check chat template, sampling, effort and KV format in the fault table, then reject the setup and take the next one of the stage 6 ranking to stage 7. Reference scores 100 %: state that the set cannot show an advantage; the agent task decides

Quality decides before speed. Never recommend a build on speed or bit width alone. A 1-bit build is rejected only when its measured quality drops too much.

## Stage 10 - Harness and coding (one to two days)

- **Input** - the coding winner of stage 7 with passed quality, and each recommended build without a public score
- **Actions**
  1. **Settings** - apply the controls below; for another model find the same controls in its chat template
  2. **Live check** - send one request with earlier thinking and one without. Equal prompt token counts show that the strip works; decode the rendered prompt and confirm that the earlier think block is empty and the reasoning of the active tool loop is present
  3. **Tool calls** - test one tool, two tools in one reply, a round with a tool result, and a streamed call
  4. **Agent task** - fix the tasks and the harness first. Run `src/scripts/qbench_agent.py` with `--agent`, `--context` and `--repeats` from the brief on the build and on the full-precision reference; the difference in pass rate is the result. Skip the reference only when no result of it can change the verdict, and record that
  5. Name the harness and its history policy with every number: the harness changes a score more than a model version does
- **Exit check** - the pass rate reaches the bar with these settings, never with engine or client defaults
- **File** - `coding.md`, and the bar with its task set in the hypothesis document
- **On failure** - tool calls arrive as text: check the parser. Pass rate low: read the transcripts, repair the settings, repeat all runs. Bar still missed: take the next setup of the coding ranking to stage 7. When `tmp/agent-bench/` (Harbor) is missing, rebuild it first with the commands under "How to run" in the [E30 specification](experiments/e30-agentic-codegen-benchmark-spec.md)

One task is not a benchmark: run a second task before a general statement about coding or token use. Ask before a test that needs a real Claude Code client, name its folder, and delete its session folder afterwards.

| Control | Qwen 4 setting | State |
|---|---|---|
| History | the harness returns earlier thinking in the `reasoning` field (llama.cpp also `reasoning_content`), never in `content`, where no strip can remove it | verified-local; harness behaviour proposed |
| Strip | `preserve_thinking=false` in `chat_template_kwargs`, or `--default-chat-template-kwargs '{"preserve_thinking": false}'`; llama.cpp `--no-reasoning-preserve`. Default true. The strip removes thinking before the last user message and keeps the active tool loop | verified-local, live on vLLM FP8 2026-12-08 |
| Effort | `reasoning_effort` `xhigh`, `high` (default), `low`, `none`; `none` becomes the encoder level `off`. It is an instruction in the prompt, not a token limit | verified-local |
| Effort map | `--reasoning-effort-map '{"xhigh": "low"}'` changes the request field, not a value in `chat_template_kwargs` | verified-local |
| Token limit | `thinking_token_budget`; llama.cpp `--reasoning-budget N` or `reasoning_budget_tokens` | verified-local; forced end tag on llama.cpp proposed |
| Parser | `--reasoning-parser qwen4`; without it thinking stays in `content` | verified-local |

A Claude Code style harness uses the vLLM Anthropic route with the server-wide strip; an OpenAI chat harness (DeepSeek Harness 0.1.5-rc.1, qwen-code, Qwen-Agent) calls the engine directly and sets the request fields. Label every new control verified-local (read in the installed code or measured here), documented-upstream (stated on a public page) or proposed (not measured on a live server). Source: [report 31](../reports/research/qwen4/31-qwen4-reasoning-history-2026-12-08.md).

## Stage 11 - Decision and records (half a day)

- **Input** - all earlier files
- **Actions**
  1. Name one winner per profile by the rules of stage 1. The served default changes only when the new model leads on quality and keeps satisfactory comfort: its winners reach the speed targets of the brief. When a winner misses a target, the Star Colonel decides (2026-12-25). A tie on the local set is decided by the public full-precision scores (Star Colonel, 2026-12-07)
  2. Update `docs/recipes/models/<model>.md` by [TEMPLATE.md](recipes/TEMPLATE.md). A win replaces the winner, a loss goes under "Tested, no gain". Every measured setup stays with its numbers and a status. A publisher's number from other hardware is context
  3. Copy the numbers to [the cross-model document](quantized-inference-sota.md). The state of the art is per model, without one global winner
  4. Write one numbered report in `reports/research/<model>/`: Scope, Protocol, Results, Half-rate point, Limitations. Write a result and a verdict per hypothesis
  5. Update the register: versions, flags that ran here, new failures
  6. Close criteria with `pm-tools`, and write the journal entry with the journal plugin. Edit recipes only in `docs/recipes/`; `/export-as-skill` copies them
  7. Stop every server and confirm that ports and cards are idle. Archive each winner to the NAS, then ask the Star Colonel which local builds to delete, and record the freed disk
- **Exit check** - an independent verifier traces every number to a CSV or a saved result
- **File** - the recipe, the report, the hypothesis document
- **On failure** - a number without a source: measure again or remove it. NAS unavailable: keep the build on the local disk

## Stage 12 - Re-test

- **Input** - the finished recipe and the refreshed register
- **Actions** - find the event, then run the smallest re-test

| Event | Smallest re-test |
|---|---|
| New release of an engine that names the model or a kernel for it | that engine: stage 6, beside the current winner as control |
| New engine with verdict TEST | stages 3 to 6 for that engine |
| New build | stages 4 to 6 in the winning engine, or in the engine of its format, then stage 9 |
| New driver | proof checks, one long answer with the prefix cache on and off, and the ladder of each winner |

- **Exit check** - the new result and the control ran in the same batch
- **File** - `retest.md`, and the recipe
- **On failure** - the winner itself became slower: use the fault table, then compare with the earlier engine version

A new result within 30 % of the control or above it continues with stage 7. Otherwise record it and close.

## Fault table

| Result | Symptom | Likely cause | Check | Action |
|---|---|---|---|---|
| Slow | level 1 far below the estimate | experts in host memory | placement lines, VRAM | smaller build, fewer slots, or the second card |
| Slow | level 1 at about half of a published speed | drafting or CUDA graphs off | acceptance, graph lines | turn them on; use one slot |
| Slow | round 1 below rounds 2 and 3 | cold kernels and caches, or an answer copied from an earlier request | rounds in the CSV | warm-up, repeat, new-text check |
| Slow | total does not rise with the level | one slot, a queue | granted slots, waiting requests | many-agents launch |
| Slow | total falls at high levels | drafting under load, or preemption | preemption count | drafting off, smaller KV format |
| Wrong | probe fails, text is broken | chat template, wrong architecture version, damaged file | rendered prompt, checksum | correct the template or version |
| Wrong | empty answer | `max_tokens` ended inside the thinking | `reasoning` field | higher `max_tokens`, lower effort |
| Wrong | quality below the reference | KV format, approximate setting, sampling | register, "Quality" | exact settings |
| Wrong | first-token wait too short | prefix cache hit | cache metric | new prompt; record warm or cold |
| Failing | `cudaErrorUnknown` (999) | booking library | `/etc/ld.so.preload` | register, Traps: report the error to the hub owner and use kernels without CuTe-DSL (ran with Nano on vLLM), else stop this engine; never bypass the booking check |
| Failing | unknown architecture | old version | support check | newer version |
| Failing | out of memory | context × slots | KV size in the log | load ladder, "Slots do not fit" |
| Failing | port never opens | start refused | server process, log | correct the flag that the text names |
| Unstable | controls differ | other load, cache state | holders, host load, cache metric | wait, repeat the batch |
| Unstable | server hangs under load | expert delivery, two cards with graphs | last log line, HTTP 503 | record it, do not repeat; other placement |
| Unstable | answers change at temperature 0 | batch size changes the arithmetic | same prompt at levels 1 and 8 | quality set at both levels |
