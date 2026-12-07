# stellars-tech-workbench-gpu-inference

Hypothesis-driven research workbench for making quantized transformer inference truly faster on the lab's workstation GPUs - RTX PRO 4000 Blackwell (24 GB, sm_120), RTX PRO 6000 Blackwell Max-Q (96 GB, sm_120), RTX 5000 Ada (32 GB, sm_89). 145 hypotheses across 31 rounds, every one with a pre-registered prediction and a recorded verdict.

## Findings in one paragraph

Quantization is never faster eager - `torch.compile` fusion is the precondition, and the win is regime-dependent. Encoders: compile + dynamic-activation quant (MXFP8 record 771k tok/s on the PRO 6000; int8-dynamic the fidelity-conservative pick). Decoders: serve with vLLM (NVFP4 record 12,528 tok/s b128) or llama.cpp Q4_K_M (bs=1 and 72B interactive winner), never HF transformers. llama-server is the small-endpoint tool (70-78% of engine throughput, KV q8_0 nearly free); vLLM out-serves it ~8x at high concurrency. Draft-model speculative decoding lost in every regime tested; the one confirmed speculation win is the trained-head route (vLLM EAGLE-3, 2.11x). Full design: [docs/quantized-inference-sota.md](docs/quantized-inference-sota.md); full evidence: [docs/experiments/quantized-inference-experiments.md](docs/experiments/quantized-inference-experiments.md).

## Layout

Copier-data-science structure, with the benchmark harness under `src/`:

- `src/gpu_inference/` - installable package; `config.py` exposes project paths (`PROJ_ROOT`, `DATA_DIR`, `MODELS_DIR`, ...)
- `src/scripts/` - the benchmark harness: `qbench_*.py` workers, one regime each (`qbench_worker` encoders, `qbench_decoder`, `qbench_vllm`, `qbench_llamaserver` concurrent HTTP load, `qbench_sage` quantized attention, `qbench_trt`, `qbench_alt` gemlite/bnb/torchao-MX, `qbench_accuracy` retrieval guardrail), the `run_matrix.py` orchestrator (one subprocess per config, GPU pinned by UUID), and the per-hypothesis `run_*.sh` drivers (E23+)
- `docs/` - canonical SOTA design doc, canonical experiments log (append-only), `recipes/` (one recipe per model in `models/`, the shared parts in `shared/`, each in the format of `recipes/TEMPLATE.md`)
- `configs/` - matrix config lists (JSON), one per round
- `reports/results/` - measured JSON, one file per config; `logs/` - run logs
- `notebooks/` - motivating benchmark and analysis notebooks
- `references/` - papers behind the E22 speculation round, plus saved source documents
- `tmp/` - per-round scratch (AOTI artifacts, TRT calibration, int4 kernel builds), gitignored
- `data/{raw,interim,processed,external}/`, `reports/figures/`, `tests/` - CDDS scaffold (`data/` gitignored)
- `models/`, `vendor/` - local weights and source clones (gitignored)

Build tooling is standard copier-data-science - `pyproject.toml` (installable `gpu_inference` package), `Makefile` (`make install`, `make test`, `make lint`), `.copier-answers.yml` for `copier update`. Most non-ephemeral research folders carry their own `README.md`; `data/` follows the CDDS `.gitkeep` convention.

## Running

Run from the project root. Each worker is standalone: set `CUDA_DEVICE_ORDER=PCI_BUS_ID` + `CUDA_VISIBLE_DEVICES=<idx>`, then `python src/scripts/qbench_<regime>.py --out reports/results/<name>.json`. `python src/scripts/run_matrix.py --configs configs/<round>.json` drives per-GPU config lists in subprocess isolation; the `src/scripts/run_*.sh` drivers reproduce individual hypotheses. The serving stacks (vLLM, llama.cpp, TensorRT) need the pip-CUDA + conda-gcc toolchain described in [docs/recipes/shared/llamacpp-build.md](docs/recipes/shared/llamacpp-build.md) - the host has no system compiler.

## Skill export

The findings ship as the `my-gpu` Claude Code skill. `/export-as-skill` (`.claude/commands/export-as-skill.md`) scans the canonical docs and regenerates the skill from whatever they contain - it is findings-free and repeatable after every research round. The skill is written locally to `.claude/skills/my-gpu/` (checkpointed with the research that produced it) and synced to `~/.claude/skills/my-gpu/`; the canonical docs are copied verbatim into its `references/`, and `references/recipes/` is an exact copy of `docs/recipes/`. Its `scripts/` holds the launchers that run Claude Code on a locally served model (`claude-qwen38.sh`, shared recipe [docs/recipes/shared/claude-code-launcher.md](docs/recipes/shared/claude-code-launcher.md)).
