# stellars-tech-workbench-gpu-inference

Hypothesis-driven research workbench for making quantized transformer inference truly faster on the lab's workstation GPUs - RTX PRO 4000 Blackwell (24 GB, sm_120), RTX PRO 6000 Blackwell Max-Q (96 GB, sm_120), RTX 5000 Ada (32 GB, sm_89). 105 hypotheses across 29 rounds, every one with a pre-registered prediction and a recorded verdict.

## Findings in one paragraph

Quantization is never faster eager - `torch.compile` fusion is the precondition, and the win is regime-dependent. Encoders: compile + dynamic-activation quant (MXFP8 record 771k tok/s on the PRO 6000; int8-dynamic the fidelity-conservative pick). Decoders: serve with vLLM (NVFP4 record 12,528 tok/s b128) or llama.cpp Q4_K_M (bs=1 and 72B interactive winner), never HF transformers. llama-server is the small-endpoint tool (70-78% of engine throughput, KV q8_0 nearly free); vLLM out-serves it ~8x at high concurrency. Draft-model speculative decoding lost in every regime tested; the one confirmed speculation win is the trained-head route (vLLM EAGLE-3, 2.11x). Full design: [docs/quantized-inference-sota.md](docs/quantized-inference-sota.md); full evidence: [docs/experiments/quantized-inference-experiments.md](docs/experiments/quantized-inference-experiments.md).

## Layout

- `docs/` - canonical SOTA design doc, canonical experiments log (append-only), literature insights, llama.cpp build recipe
- `qbench_*.py` - benchmark workers, one regime each: `qbench_worker` (encoders), `qbench_decoder`, `qbench_vllm`, `qbench_llamaserver` (concurrent HTTP load), `qbench_sage` (quantized attention), `qbench_trt`, `qbench_alt` (gemlite/bnb/torchao-MX), `qbench_accuracy` (retrieval guardrail)
- `run_matrix.py` + `configs/` - orchestrator, one subprocess per config, GPU pinned by UUID
- `run_e*.sh`, `run_h*.sh` - per-hypothesis run scripts for the later rounds (E23+)
- `results/` - measured JSON, one file per config; `logs/` - run logs
- `notebooks/` - motivating benchmark and analysis notebooks
- `e26/`, `e27/`, `e28/` - per-round scratch: AOTI artifacts, TRT calibration, int4 kernel builds
- `references/` - papers behind the E22 speculation round
- `data/` - saved source documents (web captures)
- `models/`, `vendor/` - local weights and source clones (gitignored)

Every non-ephemeral folder carries its own `README.md` index.

## Running

Each worker is standalone: set `CUDA_DEVICE_ORDER=PCI_BUS_ID` + `CUDA_VISIBLE_DEVICES=<idx>`, run the worker with `--out results/<name>.json`. `run_matrix.py` drives per-GPU config lists in parallel. The serving stacks (vLLM, llama.cpp, TensorRT) need the pip-CUDA + conda-gcc toolchain described in [docs/recipes/r9-llamacpp-build-recipe.md](docs/recipes/r9-llamacpp-build-recipe.md) - the host has no system compiler.

## Skill export

The findings ship as the `my-gpu` Claude Code skill. `/export-as-skill` (`.claude/commands/export-as-skill.md`) scans the canonical docs and regenerates the skill from whatever they contain - it is findings-free and repeatable after every research round. The skill is written locally to `.claude/skills/my-gpu/` (checkpointed with the research that produced it) and synced to `~/.claude/skills/my-gpu/`; the canonical docs are copied verbatim into its `references/`.
