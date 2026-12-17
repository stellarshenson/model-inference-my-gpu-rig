---
name: recipe-template
description: "Use when writing a new model recipe or shared recipe in docs/recipes, or checking the recipe format: the model-recipe and shared-recipe templates with their headings, the Pick table, and the name and description frontmatter that every recipe opens with."
---

# Recipe templates

Two templates. A model recipe lives in `models/`, one file per model. A shared recipe lives in `shared/`, one file per topic that serves several models; a model recipe links to it instead of repeating it. Copy the headings in the order given and replace every placeholder.

Every recipe opens with the frontmatter block shown in its template: `name` is the file stem, and `description` is one double-quoted "Use when ..." sentence, written from the recipe's first paragraph and Pick table, that names the workloads, the model's names and short forms, and the winning engine and card.

## Model recipe - use for every file in `models/`

One file per model, named after the model slug. The recipe is the state of the art for that model on this rig, per model and not a global ranking: it holds that model's best measured setup per workload and every other setup measured here, each with its numbers and a status.

```markdown
---
name: <model slug, the file stem>
description: "Use when <the workloads and asks this recipe answers, the model's names and short forms as they appear in the file, the winning setup's engine and card>"
---

# <Model> on this rig

<One or two sentences: what the model is (total and active parameters, license) and the best measured setup per workload with its number. Last changed: <date>.>

## Pick

| Workload | Setup | Measured here | Target or bar | Section |
|---|---|---|---|---|
| One user | <setup> | <tok/s mean at 512 tokens> | <bar> | <n> |
| Many users / peak | <setup> | peak aggregate <tok/s> at level <n>, half-rate point level <n> | <bar> | <n> |

## Model

- Checkpoints and builds - repository, revision, files, size, local path, NAS path
- License
- Published quality - source, conditions, numbers (context, not measured here)

## Setup <n> - <engine and version>, <build>, <cards>

Status: winner for <workload> | recorded | not recommended - <reason>

### Serve

<verbatim command and environment, copied from the evidence>

### Measured

<date, table, source report or CSV, hypothesis id>. Every speed row carries the 512-token saturation ladder (levels 1, 2, 4, 8, 16, 32, three rounds, temperature 0, 0 failed) with the peak aggregate mean, the level where it occurs and the half-rate point. A setup without the ladder has an incomplete speed measurement. Every speed measurement runs at the model's maximum supported context that loads (for Qwen 4 35B-A3B and DeepSeek V4.1 Flash, 1,048,576 tokens, the trained model maximum), never a smaller setup default such as 32,768: the load ladder tries 1,048,576 first, then the engine's memory tunings at the same context (for vLLM: --max-num-seqs, KV dtype, CUDA-graph bounds, --enforce-eager, --cpu-offload-gb), then the fallback contexts 786,432 (768k), 655,360 (640k), 524,288, 262,144 and 131,072 in order, with 768k and 640k accepted fallback targets, recording every attempt (context, tuning flags, outcome, exact error) so what works and what fails is visible, runs the full 512-token saturation ladder and the rest of the suite at the largest working context, and records the context with every reading; a lower context than 1,048,576 is a fallback result, not the maximum-context result.

### Traps

- <trap and its fix>

## Tested, no gain

| Lever | Result | Hypothesis | Verdict |
|---|---|---|---|

## Under test

| Hypothesis | Lever | Control setup | Bar |
|---|---|---|---|

## Not measured or blocked

| Setup | Reason | Hypothesis |
|---|---|---|

## Sources

- <reports, ledger entries, CSVs>
```

## Shared recipe - use for every file in `shared/`

One file per part that serves several models. It holds the steps that do not change per model, and names the model recipes that use it.

```markdown
---
name: <topic slug, the file stem>
description: "Use when <the asks this recipe answers, its tools and engines, the model recipes that use it>"
---

# <Topic> (shared)

<One or two sentences: what it does and which model recipes use it.>

## Use when

## Steps

## Verify

## Traps

## Sources
```
