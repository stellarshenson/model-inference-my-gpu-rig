# Recovery state

## BRACE 2026-12-11T18:05Z - usage limit

### HORIZON

- LIMIT. Probe at 2026-12-11T17:57:38Z: `LIMIT 99% seven_day resets 2:00am (9062m)`
- The machine stays up. The same session (3146bc96-2612-45ed-bd9e-c49cb5077bde) returns after the reset, about 2026-12-18 02:00 CET (01:00Z). Workflows resume from cache in that session
- GPU bookings 111 (card 1) and 112 (card 2) end 2026-12-12 08:14:54 UTC, before the reset. Check and re-book cards 1 and 2 (galaxahub skill) before any GPU stage

### Stopped workflow

- basal-smooth (E03-H18, sharp labels against label smoothing 0.05 on basal-3.0-mini)
  - run id: wf_17d7efb6-542
  - script: /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/basal-smooth.js
  - args verbatim: {"gpu": true}
  - transcript dir: /home/lab/.claude/projects/-home-lab-workspace-learning-projects-gpu-benchmark/3146bc96-2612-45ed-bd9e-c49cb5077bde/subagents/workflows/wf_17d7efb6-542
  - phase reached: Train. Done and cached: register-h18, prior-2b, effect-table-now, amend-h18. In flight when stopped: train-mini-smooth (its detached jobs keep running, see below). Not started: compare-mini, verify-smooth
  - a Handover paragraph was added to the train-mini-smooth prompt at the brace, so the resumed agent waits on the detached jobs instead of starting second copies; that agent never finished, so it runs fresh and the earlier agents replay from cache
  - resume (same session): `Workflow({scriptPath: '<script above>', resumeFromRunId: 'wf_17d7efb6-542', args: {gpu: true}})`; if nothing replays from cache, `Workflow({scriptPath: '<script above>', args: {gpu: true}})` (every agent is idempotent against its checkpoint under basal-smooth/), and salvage from `<transcript dir>/journal.jsonl`

### Workflows finished, with a pending chained resume

- basal-ft2, run wf_3a035bd1-0fc, script tmp/workflows/decision-models/basal-ft2.js: returned after the sharp mini arm with basal-3.0-max deferred (owner order 2026-12-11: the smoothed arm takes card 1 first). Resume after basal-smooth/metrics-smooth-mini.json exists: `Workflow({scriptPath: '/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/basal-ft2.js', resumeFromRunId: 'wf_3a035bd1-0fc', args: {max: true}})` - runs gate2-max, base-max, aggregate, verify2
- cv-jevstyle-train, run wf_99e2e52f-f0e: complete; its detached supervisor trains the folds (below). After every fold log ends EXIT:0: `Workflow({scriptPath: '/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/cv-jevstyle-eval.js'})`, then close ACC-DECIDE-53 through pm-tools

### Running detached (left running; the host stays up)

| Job | PID / PGID | Log | State at brace | Produces |
|---|---|---|---|---|
| smoothed mini training, card 1 | 1788199 | tmp/workflows/decision-models/basal-smooth/logs/train-mini-smooth.log | step 350/1807 at 17:33Z, 2.72 examples/s, ETA about 19:56Z | basal-smooth/train-mini-smooth.json, adapters-mini-smooth/ |
| smoothed mini scoring chain, card 1 | 1952549 | basal-smooth/logs/score-smooth-mini.log | waits for the training EXIT line, then runs run_score_smooth_mini.sh; ETA about 20:50Z | /home/lab/models/basal-3.0-mini-hallu-smooth, predictions, basal-smooth/metrics-smooth-mini.json |
| jevstyle CV supervisor, card 2 | 980670 | tmp/workflows/decision-models/cv-jevstyle/logs/train-fold-<k>.log | fold 3 step 360/397 at 17:29Z; fold 4 ETA about 19:10Z | runs/cv/jevstyle-fold-<k> |

Cold-restart commands (only if a job is found dead without its EXIT line):

- training: `cd /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/basal-smooth && setsid nohup bash -c "./run_train_mini_smooth.sh >> logs/train-mini-smooth.log 2>&1; echo EXIT:\$? >> logs/train-mini-smooth.log" &` - train_basal.py resumes from the newest 250-step save in adapters-mini-smooth
- scoring: `cd <same dir> && setsid nohup bash -c "./chain_score_after_train.sh > logs/score-smooth-mini.log 2>&1; echo EXIT:\$? >> logs/score-smooth-mini.log" &` - idempotent, the hallu client resumes
- CV folds: the relaunch recipe is in tmp/workflows/decision-models/cv-jevstyle-train.js (lane script lane-2.sh; folds resume from their checkpoints)

Stopped session watchers (not needed; read the logs directly): by7yk0r3z (CV fold EXIT watcher), bxcuzunc4 (smoothed metrics watcher).

### Tree difference from the stops

- none: `git status --porcelain` identical before and after; tmp/ is git-ignored, so the workflow outputs do not show there

### Valid results on disk

- basal-ft/metrics-ft-mini.json (sharp basal-3.0-mini, 16,000-row subsample, 14,450 rows used): test accuracy 0.8366, lift +9.02 points over base 0.7465, raw ECE 0.0743, Brier 0.2475, NLL 0.405, cal temperature 1.477, fitted ECE 0.0375; JevBench 0.779 (-2.60 points against bf16 0.8052). Amended E03-H16 bar met; verdict not yet recorded (waits for verify2)
- basal-ft/gate2-mini.json: E03-H17 gate passed (max diff 0.0241, argmax 100/100); verdict not yet recorded
- basal-smooth/prior-2b.json: 2B pairs, both "sharp better" under the E03-H18 rule
- basal-smooth/effect-table.md: built 14:23Z; the basal sharp row still shows pending until compare-mini refreshes it
- cv-jevstyle folds 1 and 2: EXIT:0

### Pending recordings and decisions

- After verify2: E03-H16 and E03-H17 verdicts, recipe and SOTA rows (task #81)
- After verify-smooth: E03-H18 verdict and the E01-H5 paired reading through hypothesis-tools; report the full effect table (task #84)
- Owner offer, unanswered: equal-data control, jevstyle 2B trained on the same 14,450 rows on card 2
- Open tasks #60, #73, #78, #79, #80, #82, #83; journal entry through the journal plugin; any commit needs the Star Colonel's approval

### FIRST ACTION for the next session

1. Run `~/.claude/skills/brace/scripts/brace-horizon`; check the GPU bookings and re-book cards 1 and 2
2. Read the EXIT lines of basal-smooth/logs/train-mini-smooth.log, basal-smooth/logs/score-smooth-mini.log and cv-jevstyle/logs/train-fold-3.log and train-fold-4.log; confirm basal-smooth/metrics-smooth-mini.json exists
3. Resume basal-smooth (command above), then basal-ft2 with args {max: true}, then launch cv-jevstyle-eval.js
