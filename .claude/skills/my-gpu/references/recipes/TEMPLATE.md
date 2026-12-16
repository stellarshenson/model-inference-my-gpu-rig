---
name: recipe-template
description: "Use when writing a new model recipe or shared recipe in docs/recipes, or checking the recipe format: the model-recipe and shared-recipe templates with their headings, the Pick table, and the name and description frontmatter that every recipe opens with."
---

# Recipe templates

Two templates. A model recipe lives in `models/`, one file per model. A shared recipe lives in `shared/`, one file per topic that serves several models; a model recipe links to it instead of repeating it. Copy the headings in the order given and replace every placeholder.

Every recipe opens with the frontmatter block shown in its template: `name` is the file stem, and `description` is one double-quoted "Use when ..." sentence, written from the recipe's first paragraph and Pick table, that names the workloads, the model's names and short forms, and the winning engine and card.

## Model recipe - use for every file in `models/`

One file per model, named after the model slug. It holds the model's best measured setup per workload and every other setup measured here, each with its numbers and a status.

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

## Model

- Checkpoints and builds - repository, revision, files, size, local path, NAS path
- License
- Published quality - source, conditions, numbers (context, not measured here)

## Setup <n> - <engine and version>, <build>, <cards>

Status: winner for <workload> | recorded | not recommended - <reason>

### Serve

<verbatim command and environment, copied from the evidence>

### Measured

<date, table, source report or CSV, hypothesis id>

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
