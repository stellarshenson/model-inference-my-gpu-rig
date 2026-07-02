---
description: Export this project's quantized-inference research into the global my-gpu skill - regenerates the recipe sections (decoders, encoders, NLI entailers) from the canonical SOTA + experiments docs, preserves the skill's hand-written GPU/CUDA quirks, refreshes references/ copies. Repeatable - run after each research round.
argument-hint: (none)
---

# Export as Skill

Distill the current state of this project's research into the global `my-gpu` skill. Repeatable: each run re-reads the canonical docs and regenerates the research-derived sections; hand-written quirks sections survive untouched unless a newer finding contradicts them.

## Sources (this project, read every run)

- `docs/quantized-inference-sota.md` - canonical SOTA design: shipped recipes per regime
- `docs/experiments/quantized-inference-experiments.md` - canonical experiments log: every hypothesis with verdict
- `docs/llamacpp-build-recipe.md` - pip-CUDA + conda-gcc toolchain recipe (skip if absent)

## Target (global skill)

- `~/.claude/skills/my-gpu/SKILL.md` - merged skill body
- `~/.claude/skills/my-gpu/references/quantized-inference-sota.md` - verbatim copy, refreshed every run
- `~/.claude/skills/my-gpu/references/quantized-inference-experiments.md` - verbatim copy, refreshed every run

## SKILL.md structure (regenerate marked sections, keep the rest)

Two content classes, one file:

- **Quirks (hand-written, preserve)** - GPU selection / device ordering, torch wheels for new architectures, CUDA-assert subprocess isolation, custom-arch crashes, ModernBERT compile hang, HF Hub stalls, debugging hangs, model-loading quirks (pooling, rerankers, NLI 3-label)
- **Recipes (research-derived, regenerate from SOTA doc)** - one section per model class:
  - **Language models (decoders)** - serving stack choice (vLLM NVFP4/fp8/int4, llama.cpp Q4_K_M, llama-server slots + KV q8_0), bs=1 vs batched regime, 72B capacity, speculation verdict, WSL env gates
  - **Encoders (embeddings)** - compile + dynamic-activation quant by card and size (MXFP8 / int8-dynamic / fp8-dynamic), batch window, fidelity gates, eager trap
  - **Entailers (NLI cross-encoders)** - architecture-bound verdict (attention-heavy models get no quant win - E09), shipping recipe, 3-label handling
- **Workstation context** - refresh the GPU inventory from the SOTA doc's Setup section; never leave stale card names
- **References** - one line per `references/` file: what it is, when to open it

## Steps

1. Read the three source docs, the existing `~/.claude/skills/my-gpu/SKILL.md`, and the `technical-documentation` skill (style authority)
2. Regenerate the recipe sections from the SOTA doc's Pipeline/Conclusions; carry exact numbers (tok/s, speedups, env vars) - a recipe without its number is a rumor
3. Diff quirks sections against new findings; update only on contradiction, note the round that contradicted
4. Rewrite the frontmatter `description` - third person, "what + Use when", literal triggers for both quirks (CUDA assert, device ordering, download stall) and recipes (quantized inference, vLLM, llama.cpp, encoder throughput), < 1024 chars
5. `mkdir -p ~/.claude/skills/my-gpu/references`; copy both canonical docs verbatim (overwrite)
6. Validate: SKILL.md < 500 lines, every number traceable to a source doc, no duplicated fact between sections (cross-link instead)

## Style

- `technical-documentation` skill throughout: 1-2 overview sentences per section, then one-fact bullets, bold labels, numbers inline, no trailing full stop on bullets
- Keep code blocks only where the exact incantation matters (env vars, flags, config snippets)

## Rules

- Never delete a quirks fact the research did not contradict - leanness comes from the recipes side
- References are verbatim copies, not summaries - the SKILL.md carries the distilled recipe, the reference carries the evidence
- After export, `/improve-skill ~/.claude/skills/my-gpu` is the maintenance path (lean + eval loop); this command owns content, that command owns form
- No git operations
