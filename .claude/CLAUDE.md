# gpu-benchmark - project instructions

## Repository layout and environments

The copier data-science layout is kept: `src/gpu_inference/`, `tests/`, `notebooks/`, `data/raw/`, `data/interim/`, `data/processed/`, `data/external/`, `models/`, `docs/`, `reports/`, `references/`, `tmp/`, `logs/`, `configs/`, `build/`, `vendor/`.

- Local model weights live only in the project's `models/` directory, copied from `/mnt/nas-shared/models/`, never in the home directory
- Python environments are uv environments created by Make targets at the project root: `.venv` by `make create_environment`, `.venv-train` by `make train_environment` and `.venv-serve` by `make serve_environment`; the ML environments are built from the pyproject extras `train` and `serve` through `uv sync`, and `requirements/train.txt` and `requirements/serve.txt` hold the exact recorded freezes; no venv lives outside the project
- Campaign scripts and checkpoints live under `tmp/workflows/<name>/` and logs under `logs/`
- Experiment notebooks are grouped by category under `notebooks/<category>/`, never directly under `notebooks/`; `notebooks/README.md` indexes them; current categories are `quantized-inference`, `agentic-codegen` and `skill-search`

## Model downloads and NAS access

The NAS archive exists so we do not download the same model from the internet twice. Check `/mnt/nas-shared/models/<org>--<name>/` and its sidecar first. If the revision is there, copy it to the project's models/ directory and serve from the local copy; do not download it. Download only a checkpoint the archive lacks, and archive it to the NAS afterwards.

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

- A recipe is the state of the art for one model on this workstation: the best setup measured here for each workload, and every other setup measured here with its numbers and a status (winner, recorded, not recommended). A publisher's number from other hardware is context, never the state of the art
- One file per model in `docs/recipes/models/`, every file in the format of `docs/recipes/TEMPLATE.md`; the parts that serve every model (toolchain, llama.cpp build, Claude Code launcher, speculative decoding) live in `docs/recipes/shared/`
- Experiments run against the current recipe: each hypothesis names the recipe setup it tries to beat, that setup is the control, and its result updates the recipe - a win replaces the winner, a loss goes under "Tested, no gain"
- One hypothesis document per model: `docs/experiments/<model>-experiments.md`, named for the model, carries that model's probing ladder and hypotheses; `docs/experiments/quantized-inference-experiments.md` remains the legacy cross-model log E01-E31.
- `docs/quantized-inference-sota.md` is the one cross-model document: it helps choose a model for a job on this rig, keeps the benchmarks and the performance results with every number copied from the recipes, and the rules that hold across models
- Edit recipes only in `docs/recipes/`; the my-gpu skill gets exact copies through `/export-as-skill`
