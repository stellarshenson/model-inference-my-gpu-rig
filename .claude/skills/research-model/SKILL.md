---
name: research-model
description: "Use when the Star Colonel calls /research-model, or asks to research or benchmark a model on this workstation, find its fastest setup, test a new engine, release, card, driver or build for a known model, test another model of a known family, or measure a missing result of a recipe. Also when such a campaign must continue, or be closed and cleaned up. Not for a question that a finished recipe already answers: use the my-gpu skill."
---

# Research a model

One call runs one campaign for one model, from request to clean-up. The [benchmarking plan](references/benchmarking-plan.md) holds the stages and the measurement rules. Read it completely before the first stage. Other paths in this file start at the project root.

## The request

Instructions of the Star Colonel: $ARGUMENTS

1. Take from them: model, purposes, speed targets, cards, wanted results, limits and days
2. Read the documents that "Start with what is known" names
3. Fill each missing value with the default of stage 1
4. Ask once, all questions together, only what stage 1 cannot decide, for example a missing model name
5. Write `brief.md`, mark each default in it, and send it. Download and run nothing before that
6. If the instructions order an immediate start, start now without waiting. Otherwise wait for the approval

## Start with what is known

Search the recipes and the experiment documents for the model and its family: `git grep -il "<family>" -- docs/recipes docs/experiments`.

| Case | Stages | Hypothesis document | Recipe |
|---|---|---|---|
| Family without its own document | 1 to 11 | create `docs/experiments/<model>-experiments.md` | create |
| Another model of a known family | 1, 2, stage 12 with the row of this event, then 11 | continue the document of the family | create, one file per model |
| Same model with a new card, engine, driver or build | as above | continue | update |
| Same model with a new purpose or a missing result | 1, 2, the stages of that result in "Results of a campaign", then 11 | continue | update |
| Only a question about a known model | none, use the `my-gpu` skill | - | - |

- "Continue" means a new batch `E<n>` in the same file. The file keeps its name. Each new entry names its model
- Start from the earlier verdicts. Test a refuted option again only when the reason of the refutation changed
- The last clean-up removed the local weights. Get them again with stage 5

## The seven steps

The plan stages run in number order.

| Step | Work | Plan stages |
|---|---|---|
| 1. Research | brief, rig, engines, builds, published speeds | 1, 2, 3 |
| 2. Hypotheses | register each option with prediction and acceptance bar | 1, then before each run of 6 to 10 |
| 3. Cards | calculate which cards hold a build, get builds, screen engines | 4, 5, 6 |
| 4. Agents | find the best setup for one agent and for several agents | 6, 7, 8 |
| 5. Answer length | find the fastest answer length of each winner | 7 |
| 6. Recipe | check quality and coding work, name winners, write records | 9, 10, 11 |
| 7. Close | see "The close" | 11 |

## Where the output goes

[Project structure](../../../README.md#project-structure) in the README names the folder and the file names of every product, and the commands that create and remove it. Read it before you create a file, folder or environment. The plan section "Where the files are" says at which stage each product is created, updated and removed.

- Write hypotheses, results and verdicts with the skill `datascience:hypothesis`
- Everything temporary goes into `tmp/workflows/<campaign>/`, raw results into its folder `results/`; only the agent benchmark kit is in `tmp/agent-bench/`
- Write each result that must stay into a kept document at once. Then the clean-up only removes files

## How the work runs

- The rules of `.claude/CLAUDE.md` apply
- Run the stages as dynamic workflows of at most 10 agents, with scripts and checkpoints in `tmp/workflows/<campaign>/`
- Start no Claude Code session in another folder
- Web research is allowed, because `/research-model` orders it
- Run one server at a time on each card
- If the survey of stage 3 is not finished, a reading is only a screen. It names no winner
- Use an existing environment first. Only a version conflict gets a new `.venv-<name>`. Write each new environment, `vendor/` and `build/` folder into `created.md` of the campaign at once
- Before the runs are finished, the numbers of an environment made by hand are a smoke test and do not enter the recipe. Make the extra and the Make target first
- At the close, with all runs finished, these numbers stay if the check "Environment made by hand" of the plan passes
- Never bypass the GPU booking

## The close

Follow the ten steps of the close in stage 11. The order: records → place check → one approval for the removal list → archive and removal → place check again → `/export-as-skill` → journal → ask for the commit.

```bash
python3 .claude/skills/research-model/scripts/check_places.py <campaign> <model>            # place check and removal list
python3 .claude/skills/research-model/scripts/check_places.py <campaign> <model> --closed   # after the removal
```

- When the hypothesis document has the name of another model, add `--family-doc <file>`
- If the Star Colonel orders "clean everything", start the close. The list still needs his answer. Without it, remove nothing and do not export
- Every product of the list has path, size and command, not only the model builds
- Files of the close go into the campaign folder, which is removed last
- If the check with `--closed` fails, do not export

## Approvals of the Star Colonel

Ask each time:

- The brief, with the licences and services that stage 1 names
- The removal list of the close, one answer for the whole list
- Commit and push
- Copy of a skill to the shared skill folder, which `/export-as-skill` does not do

## Finished when

Every answer must be yes.

1. Does the recipe fill every row of "Results of a campaign", or give the reason?
2. Did an independent agent trace every new number to a file in `results/` or a log, before the removal?
3. Do the recipe index and the cross-model document have the numbers of the recipe?
4. Does `check_places.py` with `--closed` exit 0?
5. Does its line "products that no recipe names" show no product of this campaign?
6. Are the cards free? `src/scripts/gpu_holders.sh` shows no process of this campaign
7. Does the `my-gpu` skill have the recipe? The check is in step 8 of the close
8. Is the journal entry written, and did you ask for the commit?

## Common mistakes

| Thought | True |
|---|---|
| "'Just get going' is the order to start the download" | The brief is sent first |
| "I start with one engine, because only this repository is named" | Before the end of the survey this is a screen without a winner |
| "I measure in the hand-made environment and mark the result as provisional" | It is a smoke test and stays out of the recipe |
| "I take 'clean everything' as the approval" | He has not seen the paths and sizes |
| "The trash can be restored" | A move to the trash needs the approval too |
| "The export runs after the clean-up" | It runs after `check_places.py --closed` exits 0 |

## Files of this skill

- `references/benchmarking-plan.md` - the stages, measurement rules, file places and fault table
- `scripts/check_places.py` - the place check and the removal list. It changes nothing
- `docs/explainer.html` - a page for people, not needed by an agent
<!-- improved 2026-12-25 | new skill, 1346w / 124L | quality 48/48 assertions with the skill, 37/48 without, 1 scorer (n=2/cell, paper decisions, uncalibrated); after the last rule change 28/28 in 2 of 4 situations | trigger n/a (not run) | on claude-opus-5-6 | via improve-skill and superpowers:writing-skills -->
