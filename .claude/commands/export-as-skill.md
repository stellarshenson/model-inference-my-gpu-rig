---
description: Scan this project's canonical research docs and export the current findings as the my-gpu skill - regenerates the model chooser from whatever the docs contain today, preserves hand-written quirks and the bin/ finder, copies docs/recipes/ exactly, writes the benchmark tables to references/benchmarks.md, regenerates references/index.json, writes the skill locally (.claude/skills/my-gpu, checkpointable in git) and syncs the copy to ~/.claude/skills/my-gpu. Repeatable - run after each research round.
argument-hint: (none)
---

# Export as Skill

Scan the project's canonical docs and export their current findings into the `my-gpu` skill. Generic by design: the command names no findings - every recipe, number, and verdict comes from scanning the docs at run time, so the export always reflects the project's present state.

## Sources (discover, do not assume)

- Glob `docs/**/*.md` and identify the canonical docs by their secondary-title markers: `**Canonical SOTA Document**` (the design/recipes doc, which gathers per-model SOTA side by side) and `**Canonical Experiments Document**` (the hypothesis log)
- Include `docs/recipes/` - `README.md`, `TEMPLATE.md`, one file per model under `models/` and the shared parts under `shared/` - as the source of the skill's recipe references; skip drafts and non-canonical files

## Targets

- `.claude/skills/my-gpu/SKILL.md` + `.claude/skills/my-gpu/references/` + `.claude/skills/my-gpu/bin/` - **local, authoritative copy**, lives in the repo so the skill is checkpointed with the research that produced it
- `~/.claude/skills/my-gpu/` - global copy, synced verbatim from local after every export
- `/home/lab/workspace/@volumes/shared/kolomolo-skills/skills/my-gpu` - shared kolomolo-skills copy; **not an export target**: updated only as a separate step the Star Colonel approves each time, by copying the local skill folder over it after the PII scan in step 5 passes (client and employer names, AWS account, organization and policy ids, literal ARN strings, private IPv4 host addresses and e-mail addresses)
- **`bin/` (hand-written, preserve)** - `bin/my-gpu-skill` is the finder CLI: `index` writes `references/index.json` from the frontmatter of every `.md` file in the skill folder, `find <words>` ranks those files; copy it as it is on every export, like the banner and the quirks, and never regenerate or delete it

## SKILL.md structure

Two content classes, in SKILL.md and `references/benchmarks.md`:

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
- **Choose a model (research-derived, regenerate every run)** - one section derived from the SOTA doc's chooser and per-model SOTA; derive the list from `docs/recipes/models/`, do not hardcode it. SOTA is per model: state that rule in the section, and declare no single global winner. First one route line per job label exactly as the SOTA doc's chooser writes it (never renamed, never merged with another job label), naming the candidate models for that job and each model's own SOTA setup and exact number on this rig, with any comparison or caveat the row gives; the speech and decision chooser rows keep the labels of the existing voice and decision chooser sections. Then one line per model recipe: the model, its SOTA workloads, its per-model winning setup, the exact measured numbers and the recipe file under `references/recipes/models/` to open - a line without its number is a rumor
- **Finder (fixed text)** - a short section that tells the reader to run `python3 bin/my-gpu-skill find <words>` from the skill folder (through `python3`, because a copy on a share that keeps no execute bit cannot run the file directly) and to read only the hit (its path and matching lines), not whole references; state that every relative path in SKILL.md starts at the folder that holds SKILL.md
- **Benchmark tables (research-derived, regenerate every run)** - carry the SOTA doc's Performance-section tables into `references/benchmarks.md`, not into SKILL.md (verbatim or condensed to the decision-driving columns, with per-model captions naming the model or family each table belongs to and its batch and card settings - SOTA is per model, not one global ranking); the page opens with `name` and `description` frontmatter, an H1 and a one-line overview, and past 100 lines a table of contents linking one `##` heading per table; the recipes distill, the tables let the reader compare configurations the recipes did not pick
- **Workstation context** - refresh the hardware inventory from the SOTA doc's Setup section; never leave stale card names
- **References** - one line per `references/` file and per `bin/` command, `references/benchmarks.md`, `references/index.json` and `bin/my-gpu-skill` included: what it is, when to open or run it

## Steps

1. Discover and read the canonical docs; read the existing local skill (fall back to the global copy if no local one exists yet); read the `caveman` skill (style authority for SKILL.md)
2. Regenerate the "Choose a model" section from the SOTA doc's chooser; state that SOTA is per model and declare no global winner; one route line per job label as written (the speech and decision rows keep the existing voice and decision section labels), naming the candidate models and each model's own SOTA setup and exact number, then one line and link per model recipe with that model's SOTA workloads, per-model winning setup and exact numbers; carry exact numbers
3. Diff quirks against the experiments log's verdicts; update only on contradiction
4. Rewrite the frontmatter `description` - third person, "what + Use when", literal triggers for quirks, recipes and finding a recipe, a benchmark or a model for a purpose, < 1024 chars
5. Redact PII: before writing any reference, scan every file that becomes part of the skill - docs/recipes/, docs/quantized-inference-sota.md, the canonical experiment ledgers copied into references/experiments/, SKILL.md and references/ - for client and employer names, AWS account, organization and policy ids, literal arn:aws strings, private IPv4 host addresses and e-mail addresses. Replace a hit in the source doc with neutral wording that keeps the technical fact (for example an outside graph-engine process, a workstation address, the first or second AWS account, an execution role), leaving loops such as 127.0.0.1 and 0.0.0.0, version and kernel strings and library symbols alone. Re-scan the local skill after writing; any hit stops the export and the shared-copy sync.
6. Write the skill locally: `.claude/skills/my-gpu/SKILL.md` and `.claude/skills/my-gpu/references/benchmarks.md`; make `.claude/skills/my-gpu/references/recipes/` an exact copy of `docs/recipes/` (`README.md`, `TEMPLATE.md`, `models/`, `shared/`), skipping `.ipynb_checkpoints`, moving files there that `docs/recipes/` lacks to the trash with `trash-put` (a `.ipynb_checkpoints` folder included); copy the canonical docs verbatim into `.claude/skills/my-gpu/references/` (overwrite); paper digests from `references/papers/` are not copied into the skill; leave `bin/` as it is
7. Regenerate the index: from the skill folder run `python3 bin/my-gpu-skill index`, which rewrites `references/index.json` from the files written above; never edit the index by hand
8. Sync local → global: replace `~/.claude/skills/my-gpu/` with the local copy
9. Update the project `README.md` skill section if the skill's scope changed
10. Validate: SKILL.md < 500 lines, every number traceable to a source doc, no fact duplicated between sections (cross-link instead), `python3 bin/my-gpu-skill index --check` exits 0 in the local and the global copy, and the PII scan of the local and the global skill reports no hit

## Style

SKILL.md is read by the AI only, never by a human, so it carries instructions, not explanation.

- **`caveman` skill, level full** - drop articles, filler and hedging; fragments allowed; one fact per bullet with the bold label first as the lookup key; numbers, units, flags, env vars, code, API names and error strings verbatim; no invented abbreviations, no arrows, no decorative tables
- **Section overview** - at most one line under a heading, only when it states a rule the bullets depend on
- **Code blocks** - only where the exact incantation matters (env vars, flags, config snippets), unchanged
- **Banner exempt** - the banner is the one human-facing text in the skill; copy it verbatim, never compress it
- **References exempt** - the verbatim copies in `references/` and `references/benchmarks.md` keep their own style; compression applies to SKILL.md only

## Rules

- Recipes - a recipe is the state of the art for one model on this rig, per model and not a global ranking; one file per model in `docs/recipes/models/` in the format of `docs/recipes/TEMPLATE.md`; an experiment names the recipe setup it tries to beat as the control; `docs/quantized-inference-sota.md` gathers each model's state of the art side by side to help route a job, declares no single global champion, and is not one global ranking; edit recipes only in `docs/recipes/`, never in this skill, which carries the exact copy
- The command stays findings-free - if editing it to mention a specific research result feels necessary, the content belongs in the docs, not here; the quirks manifest above is the exception by design (operational baseline, not findings)
- Never delete a quirks fact the research did not contradict
- A second export in a row changes no file - a section or page whose sources did not change since the last export stays byte-identical
- References are verbatim copies, not summaries - SKILL.md carries the chooser, references carry the recipes and the evidence
- PII stays out of the skill - client and employer names, AWS account, organization and policy ids, literal ARN strings, private IPv4 host addresses and e-mail addresses are removed from the canonical docs and the skill on every export; the scan runs before sync and stops the export on any hit; loopback addresses, version and kernel strings and library symbols are benign
- After export, `/improve-skill` on the local skill dir is the maintenance path (lean + eval loop); this command owns content, that command owns form
- No git operations - checkpointing the exported skill is the user's call
