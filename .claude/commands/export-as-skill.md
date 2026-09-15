---
description: Scan this project's canonical research docs and export the current findings as the my-gpu skill - regenerates recipe sections from whatever the docs contain today, preserves hand-written quirks, writes the skill locally (.claude/skills/my-gpu, checkpointable in git) and syncs the copy to ~/.claude/skills/my-gpu. Repeatable - run after each research round.
argument-hint: (none)
---

# Export as Skill

Scan the project's canonical docs and export their current findings into the `my-gpu` skill. Generic by design: the command names no findings - every recipe, number, and verdict comes from scanning the docs at run time, so the export always reflects the project's present state.

## Sources (discover, do not assume)

- Glob `docs/**/*.md` and identify the canonical docs by their secondary-title markers: `**Canonical SOTA Document**` (the design/recipes doc) and `**Canonical Experiments Document**` (the hypothesis log)
- Include any build/toolchain recipe docs the SOTA doc links (e.g. a build-recipe md); skip drafts and non-canonical files

## Targets

- `.claude/skills/my-gpu/SKILL.md` + `.claude/skills/my-gpu/references/` - **local, authoritative copy**, lives in the repo so the skill is checkpointed with the research that produced it
- `~/.claude/skills/my-gpu/` - global copy, synced verbatim from local after every export

## SKILL.md structure

Two content classes, one file:

- **Banner (hand-written, preserve)** - the banner rule and the banner template block directly under the H1 (markdown lines printed outside a fence: block-letter title rows and the ONLINE status words in backquotes so they render colored, lab-user check that turns `Star Colonel` into `Soldier` for other users); copy both verbatim on every export, including a create-from-scratch run
- **Quirks (hand-written, preserve)** - the operational GPU/CUDA baseline; not findings, so the skill MUST always carry these sections, including on a create-from-scratch run:
  - **GPU selection** - `CUDA_DEVICE_ORDER=PCI_BUS_ID` + `CUDA_VISIBLE_DEVICES` set *before* `import torch` (CUDA default order ≠ nvidia-smi); verify the real card by name/capability/memory, confirm with a real op, not `is_available()`
  - **torch wheels for new architectures** - which CUDA build a new arch needs, the compatibility fallback card, `UV_TORCH_BACKEND=auto`
  - **CUDA-assert subprocess isolation** - a device-side assert poisons the whole CUDA context; per-model subprocesses, `CUDA_LAUNCH_BLOCKING=1` for real tracebacks
  - **Custom-architecture crashes** - `trust_remote_code` models with custom kernels: disable fast paths via config, drop the model if it still crashes
  - **ModernBERT compile hang** - `reference_compile=False`; hang, not crash
  - **HF Hub stalls and downloads** - `HF_HUB_OFFLINE=1` once cached, filename/shard checking, orphaned-download lock cleanup
  - **Debugging hangs** - raw file logging (never pipe through grep/tail), step markers with flush, CPU-repro limits
  - **Model-loading quirks** - pooling per family (mean vs CLS), reranker sigmoid, NLI 3-label `id2label`, `token_type_ids` trap

  Diff these against new findings each run and update a quirk only when a recorded verdict contradicts it, citing the round
- **Recipes (research-derived, regenerate every run)** - one section per model class the SOTA doc covers; derive the class list from the doc, do not hardcode it. Each recipe bullet carries its number (throughput, speedup, env var, flag) - a recipe without its number is a rumor. Every recipe MUST ship its **operating points**: the optimal batch size / concurrency per card and regime, the throughput at that point, and the window boundaries where the win appears and disappears (batch frontier, slot-scaling curve, saturation point) - a recipe that names the method but not where to run it is half a recipe
- **Benchmark tables (research-derived, regenerate every run)** - carry the SOTA doc's Performance-section tables into a Benchmarks section of the skill (verbatim or condensed to the decision-driving columns, with each table's model/batch/card caption); the recipes distill, the tables let the reader compare configurations the recipes did not pick
- **Workstation context** - refresh the hardware inventory from the SOTA doc's Setup section; never leave stale card names
- **References** - one line per `references/` file: what it is, when to open it

## Steps

1. Discover and read the canonical docs; read the existing local skill (fall back to the global copy if no local one exists yet); read the `caveman` skill (style authority for SKILL.md)
2. Regenerate the recipe sections from the SOTA doc's pipeline/conclusions; carry exact numbers; mirror the doc's own regime boundaries (do not invent groupings)
3. Diff quirks against the experiments log's verdicts; update only on contradiction
4. Rewrite the frontmatter `description` - third person, "what + Use when", literal triggers for both quirks and recipes, < 1024 chars
5. Write the skill locally: `.claude/skills/my-gpu/SKILL.md`; copy the canonical docs verbatim into `.claude/skills/my-gpu/references/` (overwrite)
6. Sync local → global: replace `~/.claude/skills/my-gpu/` with the local copy
7. Update the project `README.md` skill section if the skill's scope changed
8. Validate: SKILL.md < 500 lines, every number traceable to a source doc, no fact duplicated between sections (cross-link instead)

## Style

SKILL.md is read by the AI only, never by a human, so it carries instructions, not explanation.

- **`caveman` skill, level full** - drop articles, filler and hedging; fragments allowed; one fact per bullet with the bold label first as the lookup key; numbers, units, flags, env vars, code, API names and error strings verbatim; no invented abbreviations, no arrows, no decorative tables
- **Section overview** - at most one line under a heading, only when it states a rule the bullets depend on
- **Code blocks** - only where the exact incantation matters (env vars, flags, config snippets), unchanged
- **Banner exempt** - the banner is the one human-facing text in the skill; copy it verbatim, never compress it
- **References exempt** - the verbatim copies in `references/` keep their own style; compression applies to SKILL.md only

## Rules

- The command stays findings-free - if editing it to mention a specific research result feels necessary, the content belongs in the docs, not here; the quirks manifest above is the exception by design (operational baseline, not findings)
- Never delete a quirks fact the research did not contradict
- References are verbatim copies, not summaries - SKILL.md carries the distilled recipe, references carry the evidence
- After export, `/improve-skill` on the local skill dir is the maintenance path (lean + eval loop); this command owns content, that command owns form
- No git operations - checkpointing the exported skill is the user's call
