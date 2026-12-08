# model-inference-my-gpu-rig

The measured best setup for serving transformer models on one WSL2 workstation with three Blackwell cards, recorded as one recipe per model.

## The rig

- Three cards, pinned with `CUDA_DEVICE_ORDER=PCI_BUS_ID` so CUDA indices match nvidia-smi
- RTX PRO 4000 Blackwell - 24 GB, sm_120, nvidia-smi index 0
- RTX PRO 6000 Blackwell Max-Q - 96 GB, sm_120, nvidia-smi index 1
- RTX PRO 5000 72GB Blackwell - 72 GB, sm_120, nvidia-smi index 2, drives the Windows display
- The PRO 5000 replaced the RTX 5000 Ada (32 GB, sm_89) on 2026-10-16; the rig has held only Blackwell cards since then, and older recipes keep their RTX 5000 Ada measurements
- Host - Threadripper PRO 7975WX, 503 GiB RAM, driver 621.14, WSL2
- One GPU experiment runs at a time, gated on CUDA free memory read from `cudaMemGetInfo` in a fresh process; nvidia-smi free memory is untrusted under WSL2 and never gates a run
- Model weights are archived on the NAS share `/mnt/nas-shared/models/` and served from host RAM or local NVMe, never from the share

## Headline results

One row per model recipe. The job, the setup and the number are copied from that recipe's Pick table, which is the source.

| Model | Job it wins | Winning setup | Measured here | Recipe |
|---|---|---|---|---|
| DeepSeek V4.1 Flash-1017 | Single user and multi-agent | NInfer 2026-12-03.2, WaveCut Coder IQ2_XXS, DSpark 5 drafts, one PRO 6000 | 114.05 tok/s mean at 512 tokens | [recipe](docs/recipes/models/deepseek-v41-flash-1017.md) |
| Qwen3.8-Flash-Next | Single user, chat and Claude Code | Strata v0.1.44.1, IQ3_S GGUF, one PRO 6000 | 187.1 tok/s decode | [recipe](docs/recipes/models/qwen38-flash-next.md) |
| gpt-oss-120b | Single user, 96 GB card | llama.cpp MXFP4, one PRO 6000 | 242.19 tok/s bs=1 | [recipe](docs/recipes/models/gpt-oss-120b.md) |
| NVIDIA-Nemotron-3.5-Transcribe-30B-A4B | Speech transcription | Transformers bf16, PRO 5000 | 4.19x real time | [recipe](docs/recipes/models/nemotron-35-transcribe-30b-a4b.md) |
| mmBERT-base | Encoder throughput | torchao int8-dynamic + sdpa + compile, PRO 6000 | 748,662 tok/s, 2.86x eager bf16; MXFP8 record 771,349 tok/s | [recipe](docs/recipes/models/mmbert-base.md) |
| bge-m3 | Embedding throughput | torchao fp8-dynamic + sdpa + compile, PRO 6000 | 386,240 tok/s, 1.33x compiled bf16 | [recipe](docs/recipes/models/bge-m3.md) |
| XLM-R base | fp8/int8 crossover probe | torchao fp8-dynamic + sdpa + compile, PRO 6000 | 1,234,927 tok/s, 1.18x int8-dynamic | [recipe](docs/recipes/models/xlm-roberta-base.md) |
| mDeBERTa-v3-base-mnli-xnli | NLI and entailment | torch bf16 + compile, PRO 6000 | 549,606 tok/s | [recipe](docs/recipes/models/mdeberta-v3-base-mnli-xnli.md) |
| Qwen2.5-0.5B-Instruct | Single user, raw single stream | llama.cpp Q4_K_M, PRO 4000 | 584.27 tok/s | [recipe](docs/recipes/models/qwen25-05b-instruct.md) |
| Qwen2.5-7B-Instruct | Single user and multi-agent | vLLM GPTQ-Int4, PRO 6000 | 224.36 tok/s bs=1; 9,355.40 tok/s at batch 128 | [recipe](docs/recipes/models/qwen25-7b-instruct.md) |
| Qwen2.5-72B-Instruct | Single user and multi-agent at batch 32+ | llama.cpp Q4_K_M, one PRO 6000; vLLM FP8-dynamic PP-2 for batching | 28.5 tok/s bs=1; 831.8 tok/s at batch 64 | [recipe](docs/recipes/models/qwen25-72b-instruct.md) |
| Qwen3-8B | Multi-agent, high concurrency | vLLM NVFP4, PRO 6000 | 12,528 tok/s at batch 128 | [recipe](docs/recipes/models/qwen3-8b.md) |
| Qwen3-30B-A3B | Single user and multi-agent | llama.cpp Q4_K_M, one PRO 6000; vLLM FP8 for batching | 282.98 tok/s; 9,433 tok/s at batch 128 | [recipe](docs/recipes/models/qwen3-30b-a3b.md) |
| Mistral-Large-Instruct-2407 | Single user, beyond 96 GB | llama.cpp Q6_K, layer split `-ts 82/18`, PRO 6000 + PRO 4000 | 11.2 tok/s bs=1 | [recipe](docs/recipes/models/mistral-large-instruct-2407.md) |

## Using the repository

- For a model, open its file under `docs/recipes/models/` and read the Pick table first; it names the winning setup per workload and the number measured here
- Every other setup measured for that model is in the same file with its numbers and a status: winner, recorded, or not recommended
- The `my-gpu` Claude Code skill at `.claude/skills/my-gpu/SKILL.md` selects the recipe from the required model and job: the reader states the model and the job, the chooser routes the job to a model, and the model's line names the winning setup and the measured number
- The skill carries exact copies of every recipe under `references/recipes/`, so it works outside this repository
- [docs/recipes/README.md](docs/recipes/README.md) is the recipe index

## Method

- Every hypothesis is pre-registered with its prediction and acceptance bar before the first trial
- Every hypothesis gets a recorded verdict
- The verdict is recorded before the recipe changes; a win replaces the winner, a loss goes under "Tested, no gain"
- One hypothesis document per model under `docs/experiments/`, named `<model>-experiments.md`
- A new model follows the probing ladder in [docs/model-benchmarking-plan.md](docs/model-benchmarking-plan.md): fit arithmetic and checkpoint shortlist, load gate and exact-answer probes, one decisive reading, levers in order of measured value, the saturation sweep, quality, then agentic tests
- Every number is traced to a CSV, a checkpoint or a numbered report under `reports/research/`
- 150 hypotheses are registered across 32 rounds, E01-E32
- [docs/experiments/quantized-inference-experiments.md](docs/experiments/quantized-inference-experiments.md) is the legacy cross-model log and holds E01-E31

## Layout

- `docs/recipes/models/` - one recipe per model, 14 files, every one in the format of `docs/recipes/TEMPLATE.md`
- `docs/recipes/shared/` - the parts that serve several models: toolchain env, llama.cpp build, Claude Code launcher, speculative decoding
- `docs/recipes/README.md` - the recipe index and the old-id map r0-r15
- [docs/quantized-inference-sota.md](docs/quantized-inference-sota.md) - the cross-model document: the chooser, the rules by regime, the mechanism and the performance tables
- `docs/experiments/` - per-model hypothesis documents and the legacy cross-model log
- `reports/research/` - numbered campaign reports
- `reports/results/` - measured JSON, one file per config
- `src/scripts/` - the benchmark harness: `bench_saturation.py`, the `qbench_*.py` workers, `run_matrix.py`, `qbench_openai_stream.py`, `qbench_codegen.py`
- `logs/` - run logs
- `configs/` - matrix config lists, one per round
- `.claude/skills/my-gpu/` - the exported skill

## Current study

- Qwen 4 35B-A3B is the next candidate for local serving, and the FP8 study has started on one RTX PRO 6000
- The checkpoint is Qwen4-35B-A3B at revision `c93e56b8`, 56.8B total parameters with 3B active per token
- 8 of 256 experts are active per token
- The official FP8 artifact `Qwen4-35B-A3B-FP8` is 60.2 GB
- The registered serve is vLLM 0.36.0 nightly on one RTX PRO 6000, with fp8 KV, MTP 3 and a 32,768-token window
- Five hypotheses were registered on 2026-12-08: load, single stream, saturation, quality, agentic
- No result is recorded yet
- The document is [docs/experiments/qwen4-35b-a3b-experiments.md](docs/experiments/qwen4-35b-a3b-experiments.md)

## Skill export

- `/export-as-skill` scans the canonical docs and regenerates the `my-gpu` skill from their current content
- The skill is written to `.claude/skills/my-gpu/` and synced to `~/.claude/skills/my-gpu/`
- `references/recipes/` in the skill is an exact copy of `docs/recipes/`

Licensed under the MIT licence - see [LICENSE](LICENSE).
