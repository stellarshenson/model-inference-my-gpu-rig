# gpu-benchmark - project instructions

## Repository layout and environments

[Project structure](../README.md#project-structure) in README.md is the one reference for folders: what belongs in each one, how files are named, what creates it and what removes it. Read it before you create or remove a file, folder or environment. A new top-level folder in git needs a row there; `tests/test_project_layout.py` checks it.

- Local model weights live only in the project's `models/` directory, never in the home directory
- Python environments are created only by Make targets at the project root. No environment is made by hand, and no venv lives outside the project
- Temporary files live only in a subfolder of `tmp/` in the project root, never in `/tmp`, the home directory or a folder beside the sources
- Experiment notebooks live in `notebooks/<category>/`, never directly under `notebooks/`

## Model downloads and NAS access

The NAS archive exists so we do not download the same model from the internet twice. Check `/mnt/nas-shared/models/<org>--<name>/` and its sidecar first. If the revision is there, copy it to the project's models/ directory and serve from the local copy; do not download it. Download only a checkpoint the archive lacks. Archive only the one best build of a campaign, at its close.

Never access the NAS over SSH. Every read and every write goes through the shared volume `/mnt/nas-shared`.

## Model build retention

Keep on disk only the model builds the current work uses. A finished campaign keeps its numbers in the recipes, reports and ledgers, not its weights: delete the local build when the campaign closes, and re-acquire it when a new arm needs it.

A winning SOTA build is archived to the NAS before its local copy is deleted; the NAS copy is the long-term store and the local NVMe copy only the working set. While the NAS is unavailable, a build that must survive stays local until the archive completes.

When disk is tight, clean regenerable caches and old scratch first, and ask the Star Colonel which builds to keep before any model-scale deletion; never let space pressure make that choice.

## No Claude Code sessions in other folders

Do not start Claude Code sessions outside the current session: no `claude`, `claude -p` or launcher run (`.claude/skills/my-gpu/scripts/claude-*.sh` included) from a subfolder, `tmp/` or a scratch folder. Every such run leaves a session folder under `~/.claude/projects/<encoded folder>/` that the Star Colonel has to remove by hand.

- **Delegate inside this session** - run multi-step or long work as a dynamic workflow (the `Workflow` tool) or as `Agent` subagents; both stay tied to this session
- **A test that needs a real Claude Code client** (for example checking a local-model launcher) - ask first, name the folder it will run in, and delete its `~/.claude/projects/<encoded folder>/` afterwards

## Recipes

- A campaign for a model runs through the skill `/research-model`; its plan is `.claude/skills/research-model/references/benchmarking-plan.md`
- A recipe is the state of the art for one model on this workstation: the best setup measured here for each workload, and every other setup measured here with its numbers and a status (winner, recorded, not recommended). A publisher's number from other hardware is context, never the state of the art
- Every speed measurement runs at the model's maximum supported context that loads (for Qwen 4 35B-A3B and DeepSeek V4.1 Flash, 1,048,576 tokens, the trained model maximum), never a smaller setup default such as 32,768: the load ladder tries 1,048,576 first, then the engine's memory tunings at the same context (for vLLM: --max-num-seqs, KV dtype, CUDA-graph bounds, --enforce-eager, --cpu-offload-gb), then the fallback contexts 786,432 (768k), 655,360 (640k), 524,288, 262,144 and 131,072 in order, with 768k and 640k accepted fallback targets, recording every attempt (context, tuning flags, outcome, exact error) so what works and what fails is visible, and includes the full 512-token saturation ladder (levels 1, 2, 4, 8, 16, 32 lanes, three rounds, temperature 0, 0 failed) and the rest of the suite at the largest working context and reports the peak aggregate throughput, its level and the half-rate point; a lower context than 1,048,576 is a fallback result, not the maximum-context result, and the context is recorded with every reading; a single-stream-only measurement is incomplete
- One file per model in `docs/recipes/models/`, every file in the format of `docs/recipes/TEMPLATE.md`; the parts that serve every model (toolchain, llama.cpp build, Claude Code launcher, speculative decoding) live in `docs/recipes/shared/`
- Experiments run against the current recipe: each hypothesis names the recipe setup it tries to beat, that setup is the control, and its result updates the recipe - a win replaces the winner, a loss goes under "Tested, no gain"
- One hypothesis document per model family: `docs/experiments/<model>-experiments.md`, named for the first model of the family, carries the probing ladder and the hypotheses of every campaign of the family. A later campaign continues it with a new batch, and each new entry names its model; `docs/experiments/quantized-inference-experiments.md` remains the legacy cross-model log E01-E32.
- `docs/quantized-inference-sota.md` is the one cross-model document: SOTA is per model - each recipe holds that model's SOTA and the cross-model doc gathers per-model SOTA side by side; it still helps choose a model for a job on this rig, keeps the benchmarks and the performance results with every number copied from the recipes, and the rules that hold across models
- Edit recipes only in `docs/recipes/`; the my-gpu skill gets exact copies through `/export-as-skill`
