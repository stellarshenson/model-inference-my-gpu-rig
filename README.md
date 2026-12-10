![Language models and coders, decision models, media models and voice models](.images_model_inference_my_gpu_rig/model_inference_my_gpu_rig.svg)

# model-inference-my-gpu-rig

The measured best setup for serving transformer models on one WSL2 workstation with three Blackwell cards, recorded as one recipe per model.

## The rig

- Three cards, pinned with `CUDA_DEVICE_ORDER=PCI_BUS_ID` so CUDA indices match nvidia-smi
- RTX PRO 4000 Blackwell - 24 GB, sm_120, nvidia-smi index 0, drives the display
- RTX PRO 6000 Blackwell Max-Q - 96 GB, sm_120, nvidia-smi index 1
- RTX PRO 5000 72GB Blackwell - 72 GB, sm_120, nvidia-smi index 2
- Host - Threadripper PRO 7975WX, 503 GiB RAM, driver 621.14, WSL2
- One GPU experiment runs at a time, gated on CUDA free memory read from `cudaMemGetInfo` in a fresh process; nvidia-smi free memory is untrusted under WSL2 and never gates a run
- Model weights are archived on the NAS share `/mnt/nas-shared/models/` and served from host RAM or local NVMe, never from the share

## Headline results

One row per model, grouped by type. The job, the setup and every measured number are copied from the model's recipe Pick table or the track document, which the Recipe or Source column names.

### Language models and coders

**Promoted** - DeepSeek V4.1 Flash-1017 is the served model, best on this rig for agentic work: 114.05 tok/s mean at 512 tokens for one user, and 45.3 / 28.80 tok/s per request at 4 / 8 users with 291.9 tok/s mean aggregate at 32; Qwen 4 35B-A3B is the fastest 512-token single stream and the highest aggregate at 32 lanes on the 512-token saturation protocol among the builds measured here: the FP8 carrier at 269.92 tok/s mean at 512 tokens and 3047.4 mean aggregate at 32 lanes, against the Q4_K_M carrier's 187.6, which keeps the agentic rate at 5 of 8.

| Model | Job it wins | Winning setup | Measured here | Recipe |
|---|---|---|---|---|
| DeepSeek V4.1 Flash-1017 | Single user and multi-agent | NInfer 2026-12-03.2, WaveCut Coder IQ2_XXS, DSpark 5 drafts, one PRO 6000 | 114.05 tok/s mean at 512 tokens | [recipe](docs/recipes/models/deepseek-v41-flash-1017.md) |
| Qwen 4 35B-A3B | Single-stream 512-token speed and many-user aggregate | vLLM pip nightly (0.35.0rc1.dev528+gfce098680), FP8 with MTP 3, one PRO 6000, per-process booking-shim forwarder | 269.92 tok/s mean at 512 tokens (rounds 264.54 / 272.24 / 272.98; control repeat 263.47), 253.15 at 128; 60/60 fixed set; 2.37x the served DeepSeek Coder 114.05; saturation ladder 3047.4 aggregate at 32 and 96.7 per request, half-rate 16 lanes. Q4_K_M keeps the agentic rate: 187.6 at 512, 5 of 8 at 32,768 context | [recipe](docs/recipes/models/qwen4-35b-a3b.md) |
| Qwen3.8-Flash-Next | Single user, chat and Claude Code | Strata v0.1.44.1, IQ3_S GGUF, one PRO 6000 | 187.1 tok/s decode | [recipe](docs/recipes/models/qwen38-flash-next.md) |
| gpt-oss-120b | Single user, 96 GB card | llama.cpp MXFP4, one PRO 6000 | 242.19 tok/s bs=1 | [recipe](docs/recipes/models/gpt-oss-120b.md) |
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

### Decision models

**Promoted** - Jev-Style 2B v4 is the primary decision model: one forward pass returns calibrated probabilities for typed `noul`, `choice` and `score` questions. On the 231 JevBench public items it measures accuracy 0.7489, ECE 0.0799, p50 12.45 ms and 38.27 decisions per second at batch 64 in 8,069 MiB, and the full set also serves on the 24 GB display card at p50 16.5 ms. The fine-tuned jevstyle-sharp is the binary claim-support specialist: held-out test accuracy 0.8561, ECE 0.0443, 15.30 points over its base with no unseen-source drop.

| Model | Job it wins | Winning setup | Measured here | Recipe |
|---|---|---|---|---|
| Jev-Style 2B v4 | Typed decisions (noul, choice, score), general | jev-style 0.6.3, bundled torch runtime, bf16, one PRO 5000 72 GB | JevBench 231: accuracy 0.7489, ECE 0.0799, p50 12.45 ms, 38.27 decisions/s at batch 64, 8,069 MiB; 231/231 at p50 16.5 ms on the 24 GB card | [recipe](docs/recipes/models/jev-style-2b-decision-v4.md) |
| jevstyle-sharp | Binary claim support (hallucination detection) | Jev-Style 2B v4 fine-tune, jev-style 0.6.3, bf16, one PRO 5000 72 GB | Held-out test 17,969 rows: accuracy 0.8561, ECE 0.0443 (0.0060 fitted), +15.30 points over base, no unseen-source drop; JevBench 0.5281 | [recipe](docs/recipes/models/jev-style-2b-hallucination-finetune.md) |

### Media models

**Promoted** - FLUX 3 Klein for outpainting (decision record, no per-model bench score) and SeedVR2 for upscaling (decision record, no local run); photo animation and image-to-video have no promoted model yet, each candidate stays marked untested.

| Model | Job | Setup | Evidence on this rig | Source |
|---|---|---|---|---|
| FLUX 3 Klein 5.6B plus the ausboss Outpaint LoRA | Extend a portrait photo to a 4:3 frame | Outpaint the two 371-pixel side panels and composite the original photo back bit-identically; 20.47 GB download; FLUX Kommunity License v1.0, gated | No local measurement; selected by the 2026-10-25 decision record and named by the production pipeline; the LoRA card reports 1 wrong result in 20 | [experiments](docs/experiments/vision-video-experiments.md) |
| SeedVR2 3B fp16 | Restore detail at 2048x1536 | One sampling step with colour correction lab and the original photo composited back; 7.29 GB download; Apache-2.0 | No local measurement; chosen by the 2026-10-25 decision record over HYPIR, VOSR 2.0, CCSR, HAT and SwinIR; the production pipeline names no upscaler | [experiments](docs/experiments/vision-video-experiments.md) |
| LivePortrait | Animate subtle idle motion from one portrait photo | ComfyUI-AdvancedLivePortrait with implicit-keypoint warping and 512x512 paste-back; 0.53 GB; MIT weights | Untested on this rig; rank 1 in a scored assessment at 84/100 against FantasyPortrait 64 and FlashPortrait 57 | [experiments](docs/experiments/vision-video-experiments.md) |
| MiniMax H3 | Make a short image-to-video clip | Three-field prompt with the positive-only guider at cfg 1.0; LTX-2.5 is the alternative arm; licence and download size not recorded in the source set | No local quality measurement; research synthesis, the ranked test plan unrun; one local render 11-23 minutes | [experiments](docs/experiments/vision-video-experiments.md) |

### Voice models

**Promoted** - Underdog Bark 3.0 Clean for streaming dictation (design decision with measured latency), NVIDIA Nemotron 3.5 Transcribe 30B-A4B for batch transcription (measured real-time factor), and Fish Audio S2 Pro for text to speech (single-listener by-ear decision with measured acoustic figures), with Ming-3.0-TTS 0.5B as the MIT control.

| Model | Job | Setup | Measured here | Source |
|---|---|---|---|---|
| Underdog Bark 3.0 Clean | Streaming dictation | int8 ONNX on the CPU at 4 threads; CC BY 4.0 on the pinned revision | 0.620-0.893 s per 5.86 s fixture against 11.795-13.119 s for Whisper large-v3-turbo int8; 0.1% wrong draft words in 99 real-time runs | [experiments](docs/experiments/speech-experiments.md) |
| NVIDIA Nemotron 3.5 Transcribe 30B-A4B | Batch transcription | bf16 through Transformers 5.23.0.dev0 on the RTX PRO 5000; OpenMDW 1.1, the Hub tag says other | 4.19x real time (3,747 s of audio in 895 s), 62.4 GiB peak, second-pass mean WER 0.020 | [recipe](docs/recipes/models/nemotron-35-transcribe-30b-a4b.md), [experiments](docs/experiments/speech-experiments.md) |
| Fish Audio S2 Pro | Text to speech | One fixed voice request per sentence; 11 GB and gated; Fish Audio Research License for research and non-commercial use | Chosen by ear from an 18-render trial; WER 0.0-0.4%, own-voice ECAPA similarity 0.782, real-time factor 2.55, peak 18.4 GiB | [experiments](docs/experiments/speech-experiments.md) |
| Ming-3.0-TTS 0.5B | Text to speech, MIT control | MIT, 0.5B parameters | WER 0.019 and 0.009, ECAPA similarity 0.773 and 0.757, 3.0 GiB peak, real-time factor 1.81-1.97 uncontended | [experiments](docs/experiments/speech-experiments.md) |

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

- `docs/recipes/models/` - one recipe per model, 18 files, every one in the format of `docs/recipes/TEMPLATE.md`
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

## Skill export

- `/export-as-skill` scans the canonical docs and regenerates the `my-gpu` skill from their current content
- The skill is written to `.claude/skills/my-gpu/` and synced to `~/.claude/skills/my-gpu/`
- `references/recipes/` in the skill is an exact copy of `docs/recipes/`

Licensed under the MIT licence - see [LICENSE](LICENSE).
