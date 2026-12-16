---
name: my-gpu
description: GPU and CUDA quirks plus benchmarked fast-inference recipes for the three-GPU WSL2 workstation (RTX PRO 4000/5000/6000 Blackwell). Carries the measured model chooser, SOTA performance tables and exact recipe copies for language, decision, media and voice models: DeepSeek V4.1 Flash-1017 and Flash-1214, Qwen 4 35B-A3B, GLM-5.3-Flash, Jev-Style 2B v4 typed decisions (noul/choice/score), calibration refits and hallucination fine-tuning, FLUX 3 Klein, SeedVR2, Nemotron 3.5 Transcribe, Fish Audio S2 Pro. Use when choosing a model, decision model or serving stack on this rig, reading a measured benchmark, quantizing or checking quantized quality, serving MoE or > 96 GB models, serving typed decisions, CPU hallucination checks or hallucination fine-tuning, running Claude Code or an agent harness on a local model, serving media or voice models, or debugging CUDA device ordering, Blackwell torch wheels, device-side asserts, ModernBERT compile hangs, HF Hub stalls, WSL2 VRAM, NAS storage, hangs and flaky downloads.
---

# GPU / CUDA / Fast Inference

**Banner rule** - every invocation of this skill (`/my-gpu`, automatic load, repeat load in same session): first reply text = banner, before any other text; only tool call allowed before it = lab user check below. Banner = lines of block below printed as plain markdown, NOT inside fence, so backquoted spans render colored; keep every backquote, every trailing `\` (hard line break) and every blank line. Lab user check: `echo $JUPYTERHUB_USER`. Prints `konrad.jelen`: banner as written. Any other user: every `Star Colonel` in banner becomes `Soldier` (OS user `lab` is shared by every lab container, not identity).

````markdown
`▛▀▖▌ ▌ ▀▛▘▌ ▌▛▀▘ ▛▀▖▞▀▖▌ ▌▛▀▘▛▀▖ ▞▀▖▛▀▘ ▛▀▖▌  ▞▀▖▞▀▖▌ ▌▌ ▌▛▀▘▌  ▌`\
`▙▄▘▝▞   ▌ ▙▄▌▙▄  ▙▄▘▌ ▌▌▖▌▙▄ ▙▄▘ ▌ ▌▙▄  ▙▄▘▌  ▙▄▌▌  ▙▞ ▌▖▌▙▄ ▌  ▌`\
`▌ ▌ ▌   ▌ ▌ ▌▌   ▌  ▌ ▌▙▚▌▌  ▌▚  ▌ ▌▌   ▌ ▌▌  ▌ ▌▌ ▖▌▝▖▙▚▌▌  ▌  ▌`\
`▀▀  ▘   ▘ ▘ ▘▀▀▘ ▘  ▝▀ ▘ ▘▀▀▘▘ ▘ ▝▀ ▘   ▀▀ ▀▀▘▘ ▘▝▀ ▘ ▘▘ ▘▀▀▘▀▀▘▀▀▘`\
... I HAVE THE TOKENS!\
══════════════════════════════════════════════════════════════════════\
The Star Colonel's command rig - the finest silicon of the Clan

REACTOR ....... `ONLINE ` 503 GB of host RAM stoked and humming\
SENSORS ....... `ONLINE ` three cards locked on PCI_BUS_ID\
WEAPONS ....... `ONLINE ` NVFP4 kernels armed, 262,144 tokens loaded\
HEAT .......... WARNING card throttles at 91 C, Star Colonel never does

[P6] RTX PRO 6000 Blackwell 96 GB - assault class - eats a 180B MoE whole\
[P4] RTX PRO 4000 Blackwell 24 GB - scout class - light, fast, holds the display line\
[P5] RTX PRO 5000 Blackwell 72 GB - heavy class - the reserve line\

ALL SYSTEMS NOMINAL. Awaiting orders, Star Colonel.\
══════════════════════════════════════════════════════════════════════
````

## GPU selection

CUDA default device order not `nvidia-smi` order; `CUDA_VISIBLE_DEVICES=2` can select wrong card.

- **Align order** - `CUDA_DEVICE_ORDER=PCI_BUS_ID`, CUDA indices then match `nvidia-smi`
- **Set before torch import** - both env vars before `import torch` (or module importing it)
- **llama.cpp too** - enumerates GPUs fastest-first; pin with same env var
- **Verify real card** - `torch.cuda.get_device_name(0)` + `get_device_capability(0)` + `total_memory`; never trust index alone
- **Confirm it runs** - new architectures: `torch.cuda.is_available()` not enough; run real op: `x=torch.randn(2048,2048,device="cuda"); (x@x).sum(); torch.cuda.synchronize()`

```python
import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"   # now matches nvidia-smi index 1
import torch
```

## torch wheel for new architectures

- **Blackwell (sm_120)** - torch built for CUDA 12.8+ (`cu128`/`cu129`/`cu130`); older wheels lack `sm_120` kernels, fail at first kernel launch
- **Ada (sm_89)** - works on `cu124`+; compatibility fallback if Blackwell wheel troublesome
- **uv picks wheel** - `UV_TORCH_BACKEND=auto uv pip install torch` (or `--torch-backend=auto`) selects CUDA build from driver
- **Disk full during uv install corrupts venv silently** - dist-info survives without files (`__version__` missing, "unknown location" imports); fix per package: `uv pip install --reinstall <pkg>`

## CUDA device-side assert poisons whole process

Most important rule for multi-model runs.

- CUDA assert (`index out of bounds`, device-side assert) **corrupts CUDA context** - every later GPU op in process fails, unrelated ones too
- Per-model `try/except` does **not** recover - context dead
- **Isolate each model in own subprocess** - one crash/hang cannot kill rest; parent collects results from disk
- `CUDA_LAUNCH_BLOCKING=1` - errors synchronous, traceback points at real line

```python
# orchestrator: one subprocess per model, results written to disk
subprocess.run([sys.executable, "-m", "pkg.score_one", model_name],
               env={**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                    "CUDA_VISIBLE_DEVICES": "1", "HF_HUB_OFFLINE": "1"},
               capture_output=True, text=True)
```

## Custom-architecture models crash on new torch

`trust_remote_code` models (e.g. gte "new" architecture) carry custom CUDA kernels (unpadding / memory-efficient attention); can throw device-side assert on new torch / Blackwell.

- **First disable fast path** via config flags, then `from_pretrained(config=cfg)`: `unpad_inputs = False`, `use_memory_efficient_attention = False`, or `attn_implementation="eager"`
- **Still crashes: drop model** - deep custom-kernel bug not worth fight; pick standard-architecture equivalent (XLM-R based, no custom code)

## ModernBERT (e.g. mmBERT) hangs, not crashes

Default `reference_compile=True` triggers `torch.compile` that **hangs / takes minutes** on first forward - looks like deadlock.

- Set `config.reference_compile = False`
- Add `attn_implementation="eager"` if flash/sdpa misbehaves (encoder recipe: `sdpa` + own `torch.compile` is fast path)

## HuggingFace Hub stalls and downloads

Hub = usual cause of "model load hangs", separate from CUDA.

- **Unauthenticated metadata (HEAD) requests can hang** even with weights cached - stall at tokenizer/config resolution, not GPU
- **`HF_HUB_OFFLINE=1`** once weights cached - skips Hub checks, loads from cache in seconds
- **Weight filenames vary** - check first: `HfApi().list_repo_files(repo)`; sharded GGUF repos split unpredictably (72B q4_k_m came as 12 parts, not 2) - never guess shard count
- **Background downloads: real background mechanism, not shell `&`** - `&` jobs orphan, leave stale `*.lock` / `*.incomplete` files blocking every retry
- **Stuck download** - kill orphans, then `find ~/.cache/huggingface -name '*.lock' -delete` and `-name '*.incomplete' -delete`, restart clean

## Model weights - NAS archive, RAM or SSD only for inference

Weights live on NAS share `/mnt/nas-shared/models/`; copy leaves share only for inference, only as far as engine needs.

- **Archive layout** - `/mnt/nas-shared/models/<org>--<name>/`, files under real names (flat, no Hugging Face cache tree: share refuses symlinks and hard links) + markdown sidecar `<org>--<name>.md` beside folder (source, revision, size, contents, sampling defaults, serving recipe)
- **Local copy** - the local copy of a model lives in the gpu-benchmark project's `models/` directory, `/home/lab/workspace/learning/projects/gpu-benchmark/models/`
- **After download** - copy snapshot to NAS, write sidecar, remove local copy unless model served
- **Never read share during inference** - NFS v3 soft mount; returned I/O errors under sustained writes, read at 3-4 MB/s after large copy; anything engine reads at load or decode time comes from RAM or local SSD
- **Under 256 GB: commit to RAM** - whole model into host memory (read from share straight into engine, or stage under tmpfs path when engine memory-maps files); no SSD copy
- **Above 256 GB: RAM only as stated decision** - host has 503 GB, larger model can still go to RAM, but only when Star Colonel approved that placement for that model; never by default
- **SSD only when engine must memory-map from disk** - model not fitting RAM, or engine mapping weight files every decode step (vLLM memory-maps Qwen3.8's 47.68 GiB embedding table): real copy on NVMe under `~/.cache/huggingface/hub/models--<org>--<name>`, listed in `~/.cache/huggingface/NVME_PINNED`
- **No `HF_HUB_CACHE` on NAS** - cache stays local; share is archive, not cache
- **Verify write with uncached read** - `dd if=<file> of=/dev/null bs=64M count=8` before trusting read-back check; writes run 400-700 MB/s, but 49.9 GB file once failed to close under soft mount

## Debugging hangs and crashes

- **Never pipe diagnostic output through `grep`/`tail`** - block buffering loses output when process dies; write raw to file (`> log 2>&1`), grep file after
- **Print marker before each step** with `flush=True`; last marker before silence names failing step
- **CPU reproduces only non-CUDA bugs** - CUDA-only kernel bugs never reproduce on CPU; test on actual GPU in subprocess

## Model-loading quirks (bi-encoders / cross-encoders)

- **e5 family** - needs `query: ` / `passage: ` prefixes + **mean pooling**; bge dense uses **CLS** pooling
- **Cross-encoder rerankers** (bge-reranker, mmarco-mMiniLM) - `AutoModelForSequenceClassification`, 1 logit, `sigmoid` for relevance score
- **NLI cross-encoders** (mDeBERTa-mnli-xnli) - 3-label; read `model.config.id2label` for entailment index, then softmax
- Pass only `input_ids` + `attention_mask` if model chokes on `token_type_ids`

## Choose a language model

**Promoted** - DeepSeek V4.1 Flash-1017 is the served model; Qwen 4 35B-A3B is the fastest 512-token single stream and the highest aggregate at 32 lanes on the 512-token saturation protocol among the builds measured here.

- **Input and chooser** - the reader states the required model and the job first; routing maps job to model, and the model's line names the winning setup and the measured number
- **Recipe** - open only for the exact launch line; it is the source of every number

- **Claude Code on a local model** - Qwen3.8-Flash-Next on Strata is the one measured launcher: Claude Code 2.1.301, 4 turns, 26.6 s; `scripts/claude-qwen38.sh` is the only launcher script; DeepSeek V4.1 is the served pick, but Claude Code on NInfer is not measured
- **Agent harness** - DeepSeek V4.1 Flash-1017; WaveCut IQ1_M 1.75, DSpark 3 drafts, 262,144 context, one lane, 8 of 8 runs, median 386 s
- **Many users, steady per-request speed** - Qwen 4 35B-A3B FP8; DeepSeek V4.1 general build; dense 7B: Qwen2.5-7B-Instruct, Qwen3-8B, Qwen3-30B-A3B
- **Verbatim-copy output** - Qwen2.5-7B-Instruct target, Qwen2.5-0.5B Q8_0 draft
- **MoE on one card** - gpt-oss-120b
- **72B and beyond one card** - Qwen2.5-72B-Instruct, Mistral-Large-Instruct-2407
- **Encoder throughput** - mmBERT-base, 748,662 tok/s; name the model for other encoders, embeddings or NLI

- **DeepSeek V4.1 Flash-1017** (763B MoE, 16B active) - one user: NInfer 2026-12-03.2, WaveCut Coder IQ2_XXS, DSpark 5 drafts, 8 lanes, PRO 6000, 114.05 tok/s mean at 512 tokens; many users: the general build, WaveCut IQ1_M 1.75, no drafter, 32 lanes, 36.2 / 26.7 tok/s per request at 4 / 8, 2.0 s mean first-token wait at 8, 270.7 mean aggregate at 32, while the expert-pruned Coder artifact measures 45.3 / 28.80 and 291.9 and its publisher recommends the unpruned releases for general use; agent harness: WaveCut IQ1_M 1.75, DSpark 3 drafts, 262,144 context, one lane, 8 of 8 runs, median 386 s - [recipe](references/recipes/models/deepseek-v41-flash-1017.md)
- **DeepSeek V4.1 Flash-1214** (763B MoE) - single user, DeepSeek V4.1: NInfer-all 2026-12-15.1, WaveCut 1214 IQ2_XXS cut here to the 1017 Coder expert list (192 of 384 routed experts a layer), every expert on PRO 6000, 1214 DSpark 5 drafts with `--draft-experts 0`, 8 lanes, 117.40 tok/s mean at 512, 57/60 fixed set; +2.9% over 1017 Coder 114.05, engines differ; many users: same cut, no drafter, 32 lanes, 45.95 / 28.93 tok/s per request at 4 / 8, 278.9 mean aggregate at 32, 1017 Coder 291.9 remains higher at 32 (-4.5%, verifier `sha256sum -c` at 99.9% CPU ran beside about last two level-16 rounds and all three level-32 rounds); full build (all 384 routed experts a layer, experts in host memory), DSpark 3 drafts: 74.77 fresh, 98.60 after 4,8 warm-up; agent harness, 262,144 context, one lane, DSpark 5 drafts: full build 8 of 8, median 701.5 s, stays 1214 harness winner; cut 8 of 8, median 881.5 s, +25.7%, agent generated 496,983 tokens against 289,391 while decoding 110.9 against 74.1 tok/s per token; no gain: `--draft-confidence 0.35` -8.7%, `--expert-dma-share 1` +1.5% warm, -11.4% fresh, outside `A4_base.py` process at 102 to 112% CPU beside every `--expert-dma-share 1` phase, absent at start of control warm 512-token run - [recipe](references/recipes/models/deepseek-v41-flash-1214.md)
- **Qwen3.8-Flash-Next** (180B hybrid MoE) - no routed job, DeepSeek V4.1 wins both agentic jobs; one user: Strata v0.1.44.1, IQ3_S, PRO 6000, 187.1 tok/s decode and 0.20 s first token; agent harness: FreeToken nightly e0886ccfb, NVFP4, reward 1, 1,283 s - [recipe](references/recipes/models/qwen38-flash-next.md)
- **Qwen 4 35B-A3B** (56.8B MoE, 3B active) - one user: vLLM pip nightly `0.35.0rc1.dev528+gfce098680`, FP8 with MTP 3, one RTX PRO 6000, under the per-process booking-shim forwarder, 269.92 tok/s mean at 512 tokens (control repeat 263.47) and 253.15 mean at 128, 60/60 fixed set, 2.37x the served DeepSeek Coder's 114.05; many users: same carrier, saturation ladder 261.1 / 448.6 / 817.5 / 1444.0 / 2089.5 / 3047.4 mean aggregate at 1 / 2 / 4 / 8 / 16 / 32 lanes, 96.7 per request at 32, half-rate 16 lanes (E01-H14); agentic: llama.cpp b12977, Q4_K_M GGUF with the Q8_0 MTP draft at 3 drafts, 32,768-token context, 187.6 tok/s mean at 512 (197.5 maximum) and 162.4 at 128, 193.3 aggregate at 32 on its one-slot launch, 5 of 8 agentic runs - [recipe](references/recipes/models/qwen4-35b-a3b.md)
- **GLM-5.3-Flash** (321B MoE, 16.7-18B active) - bar challenger, won no job: Setup 1, ExLlamaV3 1.6.2 + TabbyAPI main 63860e6, EXL3 3.05 bpw, gpu_split [80, 50] and draft_gpu_split [0, 8], MTP 3 drafts, the PRO 6000 + PRO 5000 pair, 81.40 tok/s mean at 512 (81.17 / 81.73 / 81.29) and 80.12 at 128, 60/60 fixed set; the highest kept configuration, 1.40x below the served DeepSeek V4.1 Coder's 114.05 and 3.32x below Qwen 4's 269.92, did not replace the served model - [recipe](references/recipes/models/glm-53-flash.md)
- **gpt-oss-120b** (120B MoE, 5.1B active) - one user: llama.cpp MXFP4, PRO 6000, 242.19 tok/s bs=1 and 387.12 aggregate at p8; 24 GB card: `--n-cpu-moe 24`, PRO 4000, 32.35 tok/s - [recipe](references/recipes/models/gpt-oss-120b.md)
- **mmBERT-base** (150M encoder) - throughput: int8-dynamic + sdpa + compile, PRO 6000, 748,662 tok/s, 2.86x eager bf16; record: MXFP8, 771,349; s1024: bf16 + flex_attention, 701,553; warmup-free: AOTI `.pt2`, 746,872; bs=1: 1.00 ms - [recipe](references/recipes/models/mmbert-base.md)
- **bge-m3** (560M encoder) - throughput: fp8-dynamic + sdpa + compile, PRO 6000, 386,240 tok/s, 1.33x compiled bf16 - [recipe](references/recipes/models/bge-m3.md)
- **XLM-R base** (278M encoder) - crossover probe: fp8-dynamic + sdpa + compile, PRO 6000, 1,234,927 tok/s, 1.307x bf16 - [recipe](references/recipes/models/xlm-roberta-base.md)
- **mDeBERTa-v3-base-mnli-xnli** (280M NLI) - batched pairs: bf16 + compile, PRO 6000, 549,606 tok/s, int8 parity 548,620 - [recipe](references/recipes/models/mdeberta-v3-base-mnli-xnli.md)
- **Qwen2.5-0.5B-Instruct** (630M) - single stream: llama.cpp Q4_K_M, PRO 4000, 584.27 tok/s; high concurrency: vLLM fp8, 20,124.63 at b64; copy draft: Q8_0 on the 7B target, 1.72x - [recipe](references/recipes/models/qwen25-05b-instruct.md)
- **Qwen2.5-7B-Instruct** (7.6B) - single user: vLLM GPTQ-Int4, PRO 6000, 224.36 tok/s bs=1 and 9,355.40 at b128; small team: llama-server, 1,140.15 at p32; copy work: 1.723x - [recipe](references/recipes/models/qwen25-7b-instruct.md)
- **Qwen2.5-72B-Instruct** (73B) - one user: llama.cpp Q4_K_M, PRO 6000, 28.5 tok/s bs=1; high concurrency: vLLM FP8-dynamic PP-2, 831.8 at b64 - [recipe](references/recipes/models/qwen25-72b-instruct.md)
- **Qwen3-8B** (8B) - high concurrency: vLLM NVFP4, PRO 6000, 12,528 at b128 and 183.3 bs=1; trained head: EAGLE-3 k=6, 184.0 mean, 2.11x - [recipe](references/recipes/models/qwen3-8b.md)
- **Qwen3-30B-A3B** (30.5B MoE, 3.3B active) - one user: llama.cpp Q4_K_M, PRO 6000, 282.98 tok/s, 4.60x dense 32B; high concurrency: vLLM FP8, 9,433 at b128 - [recipe](references/recipes/models/qwen3-30b-a3b.md)
- **Mistral-Large-Instruct-2407** (123B dense) - beyond one card: llama.cpp Q6_K, `-ts 82/18`, PRO 6000 + PRO 4000, 11.2 tok/s bs=1 - [recipe](references/recipes/models/mistral-large-instruct-2407.md)

## Choose a decision model

**Promoted** - Jev-Style 2B v4 is the primary: typed noul/choice/score answered with calibrated probabilities in one forward pass, 12.45 ms p50 and 38.27 decisions/s at batch 64, 8,069 MiB, and the 24 GB card proven at 16.5 ms p50 with 13.74 GiB headroom; accuracy 0.7489 and ECE 0.0799 on the 231 JevBench items, the lowest accuracy of the measured arms. Accuracy-first alternatives: basal-3.0-max-FP8 (0.8268/0.0521, 21,569 MiB load delta against the 1,470 MiB idle baseline, about 575 MiB (0.56 GiB) free against the 24 GB card's measured 22,144 MiB free with the display resident, projected not measured, 34.6 ms), the real NVFP4 W4A4 basal build (13,767 MiB delta, accuracy 0.8182) as the 24 GB accuracy-first option, and AutoTrust Decider Pro Vision 27B v1.1 (0.8615/0.0405, 93,511 MiB, p50 154.38 ms, the 96 GB card only).

- **General typed decisions, fastest and fine-tunable** - Jev-Style 2B v4, jev-style 0.6.3 with its bundled torch runtime, bf16, one PRO 5000; JevBench 231: accuracy 0.7489, ECE 0.0799, Brier 0.2989, NLL 0.4989, p50 12.45 ms, 38.27 decisions/s at batch 64; the same 231 items serve on the 24 GB card at p50 16.5 ms; one card 8,069 MiB - [recipe](references/recipes/models/jev-style-2b-decision-v4.md)
- **Accuracy first on one card** - basal-3.0-max-FP8 11B, basal-engine 3.0.3, llamagraph.fp8, `--llama-graph on --orders 1`; accuracy 0.8268, ECE 0.0521, Brier 0.2287, NLL 0.4063, p50 34.6 ms, 10.34 decisions/s at 64, 23,039 MiB measured on the 72 GB card (21,569 MiB above the 1,470 MiB idle baseline); not served on the 24 GB card, where the measured 22,144 MiB free with the display resident leaves about 575 MiB (0.56 GiB) free - projected, not measured; the real NVFP4 W4A4 build (13,767 MiB delta, accuracy 0.8182) is the 24 GB accuracy-first option; `basal-finetune` refuses the two-way basal-3.0 family and FP8 checkpoints, and no published text states RLCD - [experiments](references/experiments/decision-models-experiments.md#model-choice-2026-12-10)
- **Highest accuracy, 96 GB card only** - AutoTrust Decider Pro Vision 27B v1.1, vLLM 0.35 dev with the jev-decision LoRA and serve_decide.py; accuracy 0.8615, ECE 0.0405, Brier 0.1670, NLL 0.2817, p50 154.38 ms, 13.86 decisions/s at 64, 93,511 MiB - [experiments](references/experiments/decision-models-experiments.md#model-choice-2026-12-10)
- **Batch throughput, 96 GB card only** - decider-35b-a3b NVFP4, vLLM with FlashInfer SM120; accuracy 0.8182, ECE 0.0661, p50 29.04 ms, 86.62 decisions/s at 64, 87,671 MiB - [experiments](references/experiments/decision-models-experiments.md#model-choice-2026-12-10)
- **Ultrafast 2B runners-up** - decider-2b (0.7792 accuracy, ECE 0.0841, NLL 2.2576 overconfident errors, p50 12.76 ms, 34.20 decisions/s, 13,399 MiB) and basal-3.0-mini-FP8 (0.8009, ECE 0.0740, p50 16.9 ms, 20.83 decisions/s, 11,923 MiB) - [experiments](references/experiments/decision-models-experiments.md#model-choice-2026-12-10)
- **Hallucination detection specialist** - jevstyle-sharp fine-tuned on the groundrails corpora; all five arms are 2B and fit the 24 GB card (proof on the Jev-Style 2B v4 build): 0.8561 test accuracy, ECE 0.0443 raw and 0.0060 with one cal temperature, no unseen-source drop, coverage 0.85 at a 10 percent error budget; decider-sharp is better calibrated (ECE 0.0036) but drops 12.27 points on unseen sources; every specialist costs 15.15 to 42.42 JevBench points, so never use one for general choice or score routing; quantized, every 8-bit arm stays within 0.1169 accuracy points (decider FP8 native p50 18.90 ms) and jevstyle NF4 holds at 0.2560 points while decider NF4 and AWQ lose 2.1537 and 3.0052; basal-3.0-mini arm: full-data combine build (`models/basal-3.0-mini-hallu-full-combine`), merged bf16, `basal-serve --no-calibration`, test accuracy 0.851244, highest of every basal arm, still below jevstyle-sharp and decider-sharp; accepted 2026-12-14, E03-H30 Refuted on the JevBench floor (0.757576 against 0.7692), so not for general decision routing - [recipe](references/recipes/models/jev-style-2b-hallucination-finetune.md)
- **Hallucination checks, CPU only, smallest working build** - jevstyle-sharp, 186 decoder linears PTQ int4 written as Q4_0, Q2_K token embedding, text-only GGUF 952,180,992 B (`models/jevstyle-sharp-gguf/jevstyle-sharp-ptq-int4-emb-Q2_K.gguf`), ik_llama.cpp 84f7631a block scorer (flash attention on, causal attention off), 32 threads, `--rtr`; 17,969 test rows: accuracy 0.851188, raw ECE 0.046452, 0 failures; p50 453.56 ms, p90 902.63 ms on the 2,000-row latency sample, busy host; float32 torch CPU p50 1,277.36 ms; no width below int4 keeps the 0.836085 floor (PTQ int2 0.580834, QAT int2 0.770215, QAT 1.25-bit 0.733764); QAT int4 0.848684 below PTQ int4 0.853025; ONNX Runtime 1.32.0 p50 1,375.79 ms; vLLM CPU x86 int4 kernel single-threaded for M > 1 - [recipe](references/recipes/models/jev-style-2b-hallucination-finetune.md) Setups 6 to 9
- **Calibration and thresholds** - fit one temperature per question type on held-out rows disjoint from test and training and keep it only if ECE falls; noul above 0.7 reads yes and below 0.3 no, a choice top probability below 0.67 is wrong at least one time in three, score confidence below 0.5 goes to a person, high-stakes p > 0.93; pick risk-budget thresholds on a cal split with the one-sided 95 percent Clopper-Pearson bound; the base models reach no 1 or 5 percent target, so claim support needs the fine-tuned specialist; RLCD is unpublished and the Brier-primary approximation did not lower ECE - [recipe](references/recipes/models/jev-style-2b-decision-v4.md), [specialist recipe](references/recipes/models/jev-style-2b-hallucination-finetune.md)

## Choose a media model

**Promoted** - FLUX 3 Klein for outpainting (selected) and SeedVR2 for upscaling (chosen); photo animation and image-to-video have no promoted model yet, each candidate stays marked untested.

- **Image outpainting and extension** - FLUX 3 Klein 5.6B plus ausboss Outpaint LoRA, FLUX Kommunity License v1.0 gated; 20.47 GB download, about 45-55 GB bf16 at 1704x1278 (estimate); selected: bench-selected production extender, no per-model bench score - [experiments](references/experiments/vision-video-experiments.md)
- **Upscaling and restoration** - SeedVR2 3B fp16, Apache-2.0; 7.29 GB download, about 12-18 GB VRAM at 2048x1536 (estimate); candidate: decision record only, no local run, the production pipeline names no upscaler - [experiments](references/experiments/vision-video-experiments.md)
- **Photo animation** - LivePortrait via ComfyUI-AdvancedLivePortrait, MIT weights; 0.53 GB download, about 4 GB VRAM expected; untested: rank 1 in a scored assessment, no Blackwell frame, the plan unrun - [experiments](references/experiments/vision-video-experiments.md)
- **Image-to-video** - MiniMax H3, licence and download size not recorded in the source set; one local render 11-23 min; untested: research synthesis, the ranked test plan unrun, LTX-2.5 the alternative arm - [experiments](references/experiments/vision-video-experiments.md)

## Choose a voice model

**Promoted** - Underdog Bark 3.0 Clean for streaming dictation, NVIDIA Nemotron 3.5 Transcribe 30B-A4B for batch transcription, and Fish Audio S2 Pro for text to speech, with Ming-3.0-TTS 0.5B as the MIT control.

- **Streaming dictation** - Underdog Bark 3.0 Clean, int8 ONNX on the CPU at 4 threads, CC BY 4.0 on the pinned revision; kept by the 2026-11-23 design decision with 0.620-0.893 s per 5.86 s fixture against 11.795-13.119 s for Whisper large-v3-turbo int8 and 0.1% wrong draft words - [experiments](references/experiments/speech-experiments.md)
- **Batch transcription** - NVIDIA Nemotron 3.5 Transcribe 30B-A4B, bf16 through Transformers 5.23.0.dev0 on the PRO 5000, OpenMDW 1.1 (the Hub tag says other); measured 4.19x real time (3,747 s of audio in 895 s), 62.4 GiB peak, second-pass mean WER 0.020 - [recipe](references/recipes/models/nemotron-35-transcribe-30b-a4b.md), [experiments](references/experiments/speech-experiments.md)
- **Text to speech** - Fish Audio S2 Pro, 11 GB and gated, Fish Audio Research License for research and non-commercial use; chosen by ear from the 18-render trial, WER 0.0-0.4%, own-voice ECAPA similarity 0.782, real-time factor 2.55, 18.4 GiB peak - [experiments](references/experiments/speech-experiments.md)
- **Text to speech, MIT control** - Ming-3.0-TTS 0.5B, MIT; kept with WER 0.019 and 0.009, ECAPA similarity 0.773 and 0.757, 3.0 GiB peak, real-time factor 1.81-1.97 uncontended - [experiments](references/experiments/speech-experiments.md)

## Benchmarks

Tables carried from the SOTA doc's Performance section; the recipes distill, these compare configurations the recipes did not pick.

mmBERT-150M, b32 s256, one RTX PRO 6000, tokens/s; the shipped recipe against baselines (recipes mmBERT-base Setups 1-3 and 8; hypotheses E01-H1, E01-H5, E02-H7, E05-H16, E02-H8, E06-H21, E19-H72, E02-H9).

| configuration | tokens/s | vs eager bf16 | vs compiled bf16 | fidelity |
|---|---|---|---|---|
| fp32 eager (floor) | 96,971 | 0.37x | - | 1.0000 |
| bf16 eager (reference) | 261,642 | 1.00x | - | 1.0000 |
| int8-dynamic eager | 19,459 | 0.07x | - | 0.9980 |
| bf16 + compile | 558,043 | 2.13x | 1.00x | 1.0000 |
| bf16 + sdpa + compile | 645,187 | 2.47x | 1.16x | 1.0000 |
| int8-dynamic + compile | 673,197 | 2.57x | 1.21x | 0.9980 |
| int8-dynamic + sdpa + compile | 748,662 | 2.86x | 1.34x | 0.9980 |
| **MXFP8-dynamic + sdpa + compile** | **771,349** | **2.95x** | **1.38x** | 0.9696 |
| NVFP4-dynamic + sdpa + compile | 453,302 | 1.73x | 0.81x | 0.8907 |
| fp8-dynamic + compile | 335,806 | 1.28x | 0.60x | 0.9994 |

Decoder cross-stack, bs=1 decode / batched aggregate, tokens/s; Qwen2.5-0.5B on the RTX PRO 4000, Qwen2.5-7B on the RTX PRO 4000 and PRO 6000, Qwen2.5-72B on the PRO 6000 (recipes Qwen2.5-0.5B, Qwen2.5-7B, Qwen2.5-72B).

| stack + method | 0.5B (PRO 4000) | 7B (PRO 4000) | 7B (PRO 6000) | 72B (PRO 6000) |
|---|---|---|---|---|
| HF bf16 + compile | 95.1 / - | - | - | does not fit |
| vLLM bf16 | 373.30 / 11,789.49 (b64) | 41.28 / 1,167.36 (b32) | - | does not fit |
| vLLM fp8 | 453.31 / 20,124.63 | 71.93 / 2,109.31 | - | 19.2 / 275 (b16, fp8-dyn ckpt) |
| vLLM GPTQ-int4 | 469.83 / 18,451.62 | 115.74 / 2,786.16 | - | 17.9 / 255 (int8 ckpt) |
| vLLM AWQ-int4 | **494.85** / 18,847.86 | - | - | - |
| llama.cpp Q4_K_M | 584.27 / - | 110.12 / - | 212.85 / 3,316.53 (B32) | - |
| llama.cpp F16 | 375.75 / - | 40.97 / - | 93.63 / 1,191.52 (B16) | does not fit |

Qwen 4 35B-A3B FP8 vLLM carrier, saturation at 512 completion tokens, one RTX PRO 6000, three rounds per level, 189 requests, 0 failed (report 30, E01-H14).

| level | aggregate tok/s mean | aggregate tok/s max | per-request tok/s mean | per-request / level 1 | source |
|---:|---:|---:|---:|---:|---|
| 1 | 261.1 | 262.0 | 261.1 | 1.000 | report 30, E01-H14 |
| 2 | 448.6 | 460.5 | 224.3 | 0.859 | report 30, E01-H14 |
| 4 | 817.5 | 832.2 | 204.5 | 0.783 | report 30, E01-H14 |
| 8 | 1,444.0 | 1,523.0 | 180.8 | 0.692 | report 30, E01-H14 |
| 16 | 2,089.5 | 2,208.7 | 131.9 | 0.505 | report 30, E01-H14 |
| 32 | 3,047.4 | 3,079.2 | 96.7 | 0.370 | report 30, E01-H14 |

Qwen 4 35B-A3B Q4_K_M GGUF on llama.cpp b12977 with the Q8_0 MTP draft at 3 drafts, one-slot launch, saturation at 512 tokens, one RTX PRO 6000, three rounds per level, 189 requests, 0 failed (report 30, E01-H3).

| level | aggregate tok/s mean | aggregate tok/s max | per-request tok/s mean | TTFT mean s | source |
|---:|---:|---:|---:|---:|---|
| 1 | 202.9 | 209.7 | 202.9 | 0.183 | report 30, E01-H3 |
| 2 | 211.7 | 217.7 | 158.9 | 1.289 | report 30, E01-H3 |
| 4 | 214.4 | 217.1 | 111.3 | 3.699 | report 30, E01-H3 |
| 8 | 205.3 | 206.9 | 69.5 | 8.877 | report 30, E01-H3 |
| 16 | 199.3 | 204.6 | 41.7 | 19.459 | report 30, E01-H3 |
| 32 | 193.3 | 195.5 | 24.1 | 41.463 | report 30, E01-H3 |

GLM-5.3-Flash campaign, 512 and 128 completion-token means, RTX PRO 6000 + PRO 5000 pair unless marked; quality is the fixed 60-item set (matrix C0, E01-H6).

| setup, cards | 512 tok/s mean | 128 tok/s mean | quality | source |
|---|---:|---:|---|---|
| EXL3 3.05 bpw, MTP 3, gpu_split [80, 50], pair - carrier | 81.40 (81.17 / 81.73 / 81.29) | 80.12 | 60/60 | matrix C0, E01-H6 |
| EXL3 3.05 bpw, MTP 3, tuning-block reading, pair | 79.67 (79.70 / 80.49 / 78.83) | 72.04 | 60/60 (reused from E01-H4) | E01-H6 |
| EXL3 2.05 bpw, MTP, gpu_split [54, 34], pair | 75.94 (74.85 / 76.58 / 76.40) | 65.94 | 60/60 | E01-H11 |
| EXL3 2.05 bpw, MTP, one PRO 6000 | 77.20 (77.52 / 75.93 / 78.16) | 68.21 | not run | E01-H16 |
| EXL3 3.05 bpw, dynamic draft, pair | 81.47 (82.24 / 81.04 / 81.13) | 78.27 | not re-measured | E01-H12 |
| EXL3 3.05 bpw, 2 drafts, pair | 78.12 | 74.65 | not re-measured | E01-H7 |
| EXL3 3.05 bpw, 4 drafts, pair | 74.19 | 78.18 | not re-measured | E01-H13 |
| EXL3 3.05 bpw, gpu_split [88, 44], pair | 78.74 | 74.52 | not re-measured | E01-H8 |
| EXL3 3.05 bpw, no drafter, pair | 46.63 | 50.67 | not re-measured | E01-H14 |
| Maya-L IQ3_S, Project Maya MTP, pair | 60.73 (52.91 / 65.22 / 64.07) | 68.27 | 59/60 | E01-H3 |
| Maya-L IQ3_S, Project Maya DFlash2, pair | 40.60 (35.86 / 43.86 / 42.09) | 46.12 | not run | E01-H17 |

DeepSeek V4.1 Flash-1017, single stream and aggregate, 128 / 256 / 512 completion tokens, one RTX PRO 6000 unless marked; max / mean tok/s (E31, 2026-12-03 to 2026-12-05).

| stack, cards, split | build | single stream 128 | single stream 256 | single stream 512 | aggregate at 32, 256 tokens | aggregate at 32, 512 tokens | half-rate (c, tokens) | VRAM MiB | source |
|---|---|---|---|---|---|---|---|---|---|
| llama.cpp, PRO 6000, `--n-cpu-moe 30` | UD-Q4_K_XL (MXFP4 experts) | 13.23 decode-only, 1 request | 16.2 / 13.8 | - | 54.7 / 54.1 | - | - | 79,621 | report 05, 2026-12-03 |
| llama.cpp, PRO 6000, `--n-cpu-moe 20` | 2.25 | 26.8 / 23.1; `-t 16` 30.51 / 25.53 | 27.8 / 27.3 | 27.4 / 25.3 | 109.8 / 109.0 | 83.1 / 82.6 | (4, 256), (2, 512) | 80,775 | reports 08, 09 (2026-12-03), 19 (512, 2026-12-04) |
| llama.cpp, PRO 6000, `--n-cpu-moe 15` | 2.00 | 32.1 / 27.3; `-t 16` 31.7 / 26.5 | 32.0 / 30.6 | 33.2 / 32.7 | 115.9 / 115.1 | 101.7 / 99.1 | (4, 256), (4, 512) | 90,146 | report 10, 2026-12-04 |
| llama.cpp v1.1.1 (b12977), PRO 6000, `--n-cpu-moe 20` | 2.25 | 27.40 / 23.09 | - | 28.0 / 26.8 | - | 92.2 / 91.1 | (4, 512) | 80,776 | E31-H118, 2026-12-05 |
| llama.cpp v1.1.1 (b12977), PRO 6000, `--n-cpu-moe 15` | 2.00 | 34.19 / 23.85 (cold first round 3.56) | - | 33.5 / 33.0 | - | 97.0 / 95.1 (rerun with no external loops) | (2, 512) | 90,130 | E31-H118, 2026-12-05 |
| ik_llama.cpp 4c44dea7 (build 5380), PRO 6000, experts of layers 0-14 on the CPU, 32 slots | 2.00 | 4.62 / 4.05 | - | - | - | - | - | 97,400 (110,376 requested) | E31-H119, 2026-12-05 |
| ik_llama.cpp 4c44dea7 (build 5380), PRO 6000, experts of layers 0-19 on the CPU, 32 slots | 2.25 | 4.21 / 3.67; layers 0-20 12.93 / 11.32 | - | - | - | - | - | 97,420; layers 0-20 97,428 (100,380 / 96,910 requested) | E31-H119, 2026-12-05 |
| llama.cpp, PRO 6000 + PRO 5000, `-ts 96,72 --n-cpu-moe 6 -t 16` | 2.25 | 40.87 / 35.02 | 43.2 / 41.7 | 39.3 / 35.7 | 179.1 / 159.4 | 141.4 / 140.6 | (2, 256), (4, 512) | 69,596 + 70,395 | reports 18, 19, 2026-12-04 |
| Strata 0.2.13, PRO 6000 | 2.25 | 35.9 / 29.25 | 55.3 / 50.8 | 62.3 / 54.0 | 51.5 / 45.5 | 67.7 / 66.7 | (4, 256), (4, 512) | 96,246 | reports 11, 19, 2026-12-04 |
| Strata 0.2.13, PRO 6000 | 2.00 | 73.5 / 54.0 | 67.1 / 59.6 | 61.4 / 59.2 | 68.6 / 64.0 | 70.7 / 70.4 | (2, 256), (4, 512) | 96,242 | report 20, 2026-12-04 |
| NInfer 2026-12-03.2 (5e19e3d5), PRO 6000, `--expert-residency host --expert-host-mib 109260`, 32 lanes, no drafter | WaveCut IQ1_M (IQ4_NL Engram) | 31.62 / 25.92 (cold first round 16.81) | - | 32.5 / 31.4 | - | 297.1 / 280.9 | (8, 512) | 71,634 | E31-H120, report 23, 2026-12-05 |
| NInfer + embedded DSpark drafter, PRO 6000, `--spec dspark --draft-tokens 3`, 8 lanes | WaveCut IQ1_M (IQ4_NL Engram) | 63.07 / 49.38 | - | 51.6 / 50.8 | - | 175.0 / 171.0 (24 of 189 requests failed, all at level 32, HTTP 429) | (1, 512) | 58,972 | E31-H120, report 23, 2026-12-05 |
| llama.cpp + DSpark drafter on the same card, `--n-cpu-moe 20` | 2.25 | 28.4 / 24.3 | 29.6 / 29.3 | 29.6 / 28.5 (dedicated run) | 68.8 / 68.5 | - | (2, 256) | 89,452 | report 22, 2026-12-04 |
| llama.cpp + DSpark drafter on the PRO 5000, `--n-cpu-moe 15` | 2.00 | 25.8 / 21.9 | 25.8 / 25.8 | 24.3 / 24.0 (dedicated run) | 89.9 / 89.4 | - | (2, 256) | 90,834 + 9,443 | report 21, 2026-12-04 |

DeepSeek V4.1 Flash-1017 maximum-performance results, 512 completion tokens, one RTX PRO 6000 unless marked, 2026-12-06; every value is from report 25 and is recorded with its recipe setup (workflow deepseek-v41-maxperf).

| stack, cards | build | single stream 512 | per-request at 4 / 8 | mean first-token wait at 8, s | aggregate at 32 max / mean | half-rate (level, tok/s) | setup | source |
|---|---|---|---:|---|---:|---|---|---|
| Strata 0.2.13, PRO 6000 + PRO 5000 | 2.00 ISTA IQ2_XXS | 67.20 | 34.8 / 19.8 | 31.8 | 52.2 / 50.8 | (4, 34.8) | T8 S-best queue (Setup 13) | T8, report 25 |
| NInfer + DSpark 3 drafts, 8 lanes, PRO 6000 | WaveCut IQ1_M 1.75 | 85.50 (screen) | not measured | not measured | not measured | not measured | Setup 15 | T12, report 25 |
| NInfer, no drafter, 32 lanes, PRO 6000 | WaveCut IQ1_M 1.75 | 60.63 (T16 screen; level-1 sweep 51.2) | 36.2 / 26.71 | 2.0 | 284.2 / 270.7 | (8, 26.71) | Setup 16 | N-multi175, report 25 |
| NInfer + DSpark 3 drafts, 8 lanes, PRO 6000 | 2.00 Unsloth DSpark | 76.73 (screen; sweep level 1 77.5) | 32.6 / 23.9 | 2.7 | 209.3 / 202.6 | (2, 38.8) | Setup 18 | T3, report 25 |
| NInfer + DSpark 5 drafts, 8 lanes, PRO 6000 | Coder IQ2_XXS | 114.05 | 44.49 / 27.68 | 0.451 | 230.3 / 229.9 | (2, 63.3) | Setup 20 | K1, report 25 |
| NInfer, no drafter, 32 lanes, PRO 6000 | Coder IQ2_XXS | 83.77 | 45.3 / 28.80 | 0.122 | 299.4 / 291.9 | (4, 45.3) | Setup 23 | K2, report 25 |
| NInfer, no drafter, 32 lanes, PRO 6000, many-user screen, graphs off | WaveCut IQ1_M 1.75 | 22.1 | 22.5 / 19.4 | 0.9 | level 8: 167.7 / 155.1 | not measured | Setup 17 | T14, report 25 |
| NInfer, no drafter, 32 lanes, PRO 6000, many-user screen, graphs on | WaveCut IQ1_M 1.75 | 60.63 | 38.1 / 27.9 | 0.8 | level 8: 234.5 / 223.0 | not measured | Setup 17 | T16, report 25 |
| llama.cpp c1d3746, PRO 6000 + PRO 5000 | 2.00 ISTA IQ2_XXS | 62.07 | 36.3 / 27.63 | 0.28 | 164.6 / 160.5 | (4, 40.3) | Setup 24 | T15, report 25 |
| llama.cpp c1d3746 + DSpark, PRO 6000 + PRO 5000 | 2.00 ISTA IQ2_XXS | 68.05 | 13.6 / 9.02 | 0.32 | 111.0 / 110.5 | (2, 39.1) | Setup 25 | T19, report 25 |

DeepSeek V4.1 Flash-1214, full WaveCut 1214 IQ2_XXS build and its local cut to the 1017 Coder expert list (192 of 384 a layer, every expert on the card), NInfer-all 2026-12-15.1, 1017 winner flags, 512 tokens, 2026-12-15 (E01-H1 to E01-H3, E02-H6 to E02-H11); 1017 rows above measured on NInfer 2026-12-03.2.

| stack, cards | single stream 512 | per-request at 4 / 8 | mean first-token wait at 8, s | aggregate at 32 max / mean | setup | hypothesis |
|---|---|---|---|---|---|---|
| NInfer-all + 1214 DSpark 5 drafts, 8 lanes, PRO 6000, host experts, CUDA graphs | 61.00 (sweep level 1 53.24) | 24.3 / 20.59 | 2.679 | 203.6 / 199.0 (24 of 96 at level 32 refused, HTTP 429) | Setup 1 | E01-H1 Refuted |
| NInfer-all + 1214 DSpark 5 drafts, 8 lanes, PRO 6000 + PRO 5000, `--tensor-parallel`, CUDA graphs off | 34.52 | not measured | not measured | not measured | Setup 2 | E01-H2 Refuted |
| NInfer-all, no drafter, 8 lanes (32 lanes refused), PRO 6000, host experts, CUDA graphs | 45.11 (sweep level 1 66.57) | 38.06 / 24.91 | 0.19 | 204.7 / 201.0 (24 of 96 at level 32 refused, HTTP 429) | Setup 3 | E01-H3 Blocked |
| NInfer-all + 1214 DSpark 5 drafts, 8 lanes, PRO 6000, cut build, every expert on the card | 117.40 | not measured | not measured | not measured | Setup 6 | E02-H6 Confirmed |
| The Setup 6 line with `--draft-confidence 0.35` | 107.22 | not measured | not measured | not measured | Setup 7 | E02-H7 Refuted |
| NInfer-all, no drafter, 32 lanes, PRO 6000, cut build, every expert on the card | 86.81 (sweep level 1 85.64) | 45.95 / 28.93 | 0.123 | 290.9 / 278.9 (0 of 96 at level 32 refused) | Setup 8 | E02-H8 Confirmed |
| NInfer-all + 1214 DSpark 3 drafts, 8 lanes, PRO 6000, host experts, CUDA graphs | 74.77 on a fresh server; 98.60 after a warm-up of 36 requests at 4 and 8 | not measured | not measured | not measured | Setup 9 | E02-H9 and E02-H10 Confirmed |
| The Setup 9 line with `--expert-dma-share 1` | 66.22 on a fresh server; 100.05 after the warm-up | not measured | not measured | not measured | Setup 10 | E02-H11 Refuted (null) |

DeepSeek V4.1 context-window trials, 2026-12-06; passkey at 50 percent depth, one request per configuration (report 26).

| configuration | context | request tokens | passkey | first-token wait | decode tok/s |
|---|---:|---:|---|---:|---:|
| Strata 0.2.13.1 (engine 0.1.59), ISTA 2.00, two cards, dspark on | 262,144 | 160,062 | correct | 87.5 s | 79.8 |
| Strata 0.2.13.1 (engine 0.1.59), ISTA 2.00, one card, dspark on | 262,144 | 160,062 | correct | 70.7 s | 89.7 |
| Strata 0.2.13.1 (engine 0.1.59), ISTA 2.00, two cards, dspark on | 524,288 | 320,052 | correct | 190.3 s | 72.8 |
| NInfer 2026-12-03.2, WaveCut IQ1_M 1.75, one card, bf16 KV | 524,288 | 320,052 | correct | 166.1 s | 98.7 |

DeepSeek V4.1 working comfort, 512 completion tokens; the ranking criterion the Star Colonel set on 2026-12-05: for one user the single-stream mean as close to 100 tok/s as possible, for many users per-request speed that holds as requests are added (mean tok/s unless marked).

| stack, cards | build | single stream 512 (share of 100 tok/s) | per-request at 4 / 8 | mean first-token wait at 8, s | aggregate max at 32 | source |
|---|---|---|---|---|---|---|
| hosted DeepSeek API `deepseek-flash`, reference only | DeepSeek's own | 162.6 (163%) | - | - | - | `logs/api-quick-2026-12-05.log`, 2026-12-05 |
| Strata 0.2.13, PRO 6000 | 2.00 | 59.2 (59%) | 36.6 / 23.4 | 25.8 | 70.7 | report 20, 2026-12-04 |
| Strata 0.2.13, PRO 6000 | 2.25 | 54.0 (54%) | 32.81 / 21.78 | 27.67 | 67.7 | report 19, 2026-12-04 |
| NInfer + DSpark drafter, PRO 6000, 8 lanes | WaveCut IQ1_M | 50.8 (51%) | 22.6 / 20.9 | 2.1 | 175.0 (24 of 189 failed, all at level 32) | report 23, `tmp/workflows/deepseek-v41-others/ninfer.md`, 2026-12-05 |
| llama.cpp c1d3746, PRO 6000 + PRO 5000 | 2.25 | 35.7 (36%) | 18.84 / 11.32 | 1.12 | 141.4 | report 19, 2026-12-04 |
| llama.cpp c1d3746, PRO 6000 | 2.00 | 32.7 (33%) | 17.0 / 9.4 | 0.4 | 101.7 | report 10, 2026-12-04 |
| NInfer, no drafter, PRO 6000, 32 lanes | WaveCut IQ1_M | 31.4 (31%) | 26.8 / 21.9 | 0.8 | 297.1 | report 23, `tmp/workflows/deepseek-v41-others/ninfer.md`, 2026-12-05 |
| llama.cpp c1d3746, PRO 6000 | 2.25 | 25.3 (25%) | 12.51 / 6.97 | 2.34 | 83.1 | report 19, 2026-12-04 |

DeepSeek V4.1 publisher quality per build, ISTA-DASLab model card read 2026-12-05, reasoning effort 50; publisher figures, not measured here (Unsloth disputes the 2.00 figures).

| variant | bpw | AIME25 | GPQA-D | LCB v6 | task average | recovery | card note |
|---|---|---|---|---|---|---|---|
| base (FP8 / FP4) | n/a | 100.00 | 90.91 | 89.71 | 93.54 | 100.0% | - |
| GSQ-RCO IQ1_M | 1.75 | 100.00 | 88.38 | 88.57 | 92.32 | 98.7% | smallest |
| GSQ-RCO IQ2_XXS | 2.00 | 100.00 | 90.91 | 89.71 | 93.54 | 100.0% | recommended; closest to the base model |
| GSQ-RCO IQ2_XS | 2.25 | 100.00 | 90.40 | 89.71 | 93.37 | 99.8% | - |

Decision models, 231 JevBench public items (72 original, 48 easy, 111 hard), one decision per item; accuracy, ECE, Brier and NLL from `decision_bench evaluate`, latency and VRAM from the run checkpoints (decision campaign, 2026-12-09 to 2026-12-10).

| model, card | accuracy | ECE | Brier | NLL | p50 ms | dps at 64 | VRAM MiB | source |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| AutoTrust Decider Pro Vision 27B v1.1, PRO 6000 96 GB | 0.8615 | 0.0405 | 0.1670 | 0.2817 | 154.38 | 13.86 | 93,511 | measure/results.md |
| basal-3.0-max-FP8, PRO 5000 72 GB (24 GB fit projected) | 0.8268 | 0.0521 | 0.2287 | 0.4063 | 34.6 | 10.34 | 23,039 | basal/results.md |
| decider-35b-a3b NVFP4, PRO 6000 96 GB | 0.8182 | 0.0661 | 0.2578 | 0.4620 | 29.04 | 86.62 | 87,671 | measure/results.md |
| basal-3.0-mini-FP8, PRO 5000 72 GB | 0.8009 | 0.0740 | 0.2595 | 0.4510 | 16.9 | 20.83 | 11,923 | basal/results.md |
| decider-2b, PRO 5000 72 GB | 0.7792 | 0.0841 | 0.3589 | 2.2576 | 12.76 | 34.20 | 13,399 | measure/results.md |
| **Jev-Style 2B v4, PRO 5000 72 GB (24 GB run p50 16.5 ms)** | 0.7489 | 0.0799 | 0.2989 | 0.4989 | 12.45 | 38.27 | 8,069 | measure/results.md |

Hallucination fine-tuned specialists, 2B arms on 120,000 groundrails rows, 17,969 held-out test rows; coverage is the cal-picked threshold applied to test (decision campaign, 2026-12-10).

| arm | test accuracy | ECE raw / fitted | coverage at 1 / 5 / 10 percent | JevBench accuracy / ECE | source |
|---|---:|---:|---|---:|---|
| jevstyle-sharp | 0.8561 | 0.0443 / 0.0060 | 0.1687 / 0.6054 / 0.8521 | 0.5281 / 0.1350 | hallu-eval/results.md |
| jevstyle-smooth | 0.8536 | 0.0365 / 0.0131 | 0.1180 / 0.5912 / 0.8492 | 0.5498 / 0.1832 | hallu-eval/results.md |
| decider-sharp | 0.8540 | 0.0036 / 0.0052 | 0.1429 / 0.5829 / 0.8506 | 0.6277 / 0.0964 | hallu-eval/results.md |
| decider-smooth | 0.8433 | 0.0191 / 0.0088 | none / 0.4053 / 0.8236 | 0.3550 / 0.5439 | hallu-eval/results.md |
| jevstyle-brier-primary | 0.8560 | 0.0449 / 0.0064 | 0.1250 / 0.5956 / 0.8369 | 0.5455 / 0.1335 | hallu-eval/results.md |

Basal-3.0 fine-tune, same 17,969 test rows, fitted ECE from one temperature on the 12,090 cal rows; sharp arm on seeded 16,000-row subsample (E03-H16, 2026-12-11), full-data combine on full 72,003-row pool, 64,879 rows kept, 8,110 steps, `--sort-within-step --compile` (E03-H30, 2026-12-14); max gated and base-scored, not trained.

| arm | test accuracy | ECE raw / fitted | Brier | NLL | JevBench accuracy / ECE | source |
|---|---:|---:|---:|---:|---:|---|
| basal-3.0-mini base | 0.7465 | 0.1601 / 0.0187 | 0.4046 | 0.7152 | 0.8052 / 0.0848 | basal-ft/results.md |
| basal-3.0-mini sharp | 0.8366 | 0.0743 / 0.0375 | 0.2475 | 0.4047 | 0.7792 / 0.0875 | basal-ft/results.md |
| basal-3.0-max base | 0.7638 | 0.1584 / 0.0255 | 0.3838 | 0.6807 | 0.8312 / 0.0533 | basal-ft/results.md |
| basal-3.0-mini full-data combine | 0.851244 | 0.077301 / 0.028703 | 0.229727 | 0.389162 | 0.757576 / 0.095167 | basal-full-data/score.json, compare-full.json |

Basal quantization round, both basal-3.0 sizes, same 231 JevBench public items, all 14 builds scored 231 of 231; RTX PRO 5000 72 GB (index 2), basal-serve 3.0.3 (source `basal-quant/results.md`, 2026-12-11). Drop is bf16 accuracy minus arm's, points (items), positive means arm worse; ECE rise is arm raw ECE minus bf16's. `sim-` arms hold 4-bit-valued weights in bf16 on bf16 kernels: quality only, no memory or speed claim. Real `nvfp4` is `--mode nvfp4` (torchao W4A4), not weight-only, not counted toward E02-H14.

| build | kind | accuracy | drop points (items) | raw ECE (rise) | Brier | NLL | p50 ms | dps at 64 | VRAM MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| max-bf16 | real | 0.8312 | reference | 0.0533 (reference) | 0.2324 | 0.4198 | 61.72 | 6.62 | 26,427 |
| max-fp8 | real | 0.8268 | +0.43 (+1) | 0.0521 (-0.0011) | 0.2287 | 0.4063 | 34.74 | 10.19 | 23,039 |
| max-nvfp4 | real W4A4 | 0.8182 | +1.30 (+3) | 0.0646 (+0.0114) | 0.2389 | 0.4205 | 29.06 | 11.21 | 15,237 |
| max-sim-rtn-int4 | simulated | 0.8355 | -0.43 (-1) | 0.0462 (-0.0071) | 0.2171 | 0.3935 | not claimed | not claimed | not claimed |
| max-sim-nvfp4 | simulated | 0.8052 | +2.60 (+6) | 0.0681 (+0.0148) | 0.2444 | 0.4260 | not claimed | not claimed | not claimed |
| max-sim-nf4 | simulated | 0.8312 | +0.00 (+0) | 0.0572 (+0.0040) | 0.2271 | 0.3993 | not claimed | not claimed | not claimed |
| max-sim-gptq-int4 | simulated | 0.8139 | +1.73 (+4) | 0.0613 (+0.0081) | 0.2388 | 0.4178 | not claimed | not claimed | not claimed |
| mini-bf16 | real | 0.8052 | reference | 0.0848 (reference) | 0.2599 | 0.4556 | 26.11 | 13.85 | 14,009 |
| mini-fp8 | real | 0.8009 | +0.43 (+1) | 0.0740 (-0.0108) | 0.2595 | 0.4510 | 18.22 | 20.64 | 11,923 |
| mini-nvfp4 | real W4A4 | 0.7922 | +1.30 (+3) | 0.0847 (-0.0001) | 0.2709 | 0.4685 | 20.53 | 20.76 | 10,791 |
| mini-sim-rtn-int4 | simulated | 0.4675 | +33.77 (+78) | 0.1298 (+0.0450) | 0.6651 | 1.2572 | not claimed | not claimed | not claimed |
| mini-sim-nvfp4 | simulated | 0.7965 | +0.87 (+2) | 0.0754 (-0.0094) | 0.2776 | 0.4801 | not claimed | not claimed | not claimed |
| mini-sim-nf4 | simulated | 0.7835 | +2.16 (+5) | 0.0766 (-0.0082) | 0.2673 | 0.4602 | not claimed | not claimed | not claimed |
| mini-sim-gptq-int4 | simulated | 0.7965 | +0.87 (+2) | 0.0587 (-0.0261) | 0.2622 | 0.4533 | not claimed | not claimed | not claimed |

Quantized specialists, 17,969 held-out test rows, drop in accuracy points against bf16; decider arms on the PRO 6000, jevstyle arms on the PRO 5000; decider-gptq and jevstyle-torchao-int8w8a8 ran with CUDA graphs off, so their p50 is not comparable (source `quant/results.md`, E02-H9 to E02-H12, 2026-12-10).

| arm | bits | accuracy | ECE raw / fitted | p50 ms | drop vs bf16 |
|---|---:|---:|---:|---:|---:|
| decider-fp8-native | 8 | 0.8528 | 0.0043 / 0.0061 | 18.90 | 0.1169 |
| decider-fp8-vllm | 8 | 0.8540 | 0.0037 / 0.0063 | 32.28 | 0.0000 |
| decider-torchao-int8w8a16 | 8 | 0.8538 | 0.0041 / 0.0059 | 23.58 | 0.0167 |
| decider-torchao-mxfp8 | 8 | 0.8535 | 0.0044 / 0.0057 | 27.99 | 0.0445 |
| jevstyle-torchao-int8w8a8 | 8 | 0.8551 | 0.0437 / 0.0052 | 787.87 | 0.0946 |
| decider-torchao-nvfp4 | 4 | 0.8489 | 0.0155 / 0.0147 | 76.82 | 0.5120 |
| decider-gptq | 4 | 0.8490 | 0.0172 / 0.0077 | 153.69 | 0.4953 |
| decider-nf4 | 4 | 0.8324 | 0.0323 / 0.0220 | 19.41 | 2.1537 |
| decider-awq | 4 | 0.8239 | 0.0407 / 0.0213 | 36.67 | 3.0052 |
| jevstyle-nf4 | 4 | 0.8535 | 0.0447 / 0.0057 | 22.27 | 0.2560 |
| jevstyle-torchao-nvfp4 | 4 | 0.8526 | 0.0456 / 0.0023 | 96.60 | 0.3450 |

Smallest working CPU build of jevstyle-sharp, E06, 2026-12-14 to 2026-12-15: weight arms are GPU simulations (torchao 0.18.0 fake quantization of the 186 decoder linears, int8 dynamic per-token activations, float32), 17,969 test rows, 0 failures; CPU rows are served builds on the Threadripper PRO 7975WX at 32 threads, single stream, p50/p90 over the 2,000-row latency sample, busy host; floors accuracy >= 0.836085 and raw ECE <= 0.064329, p50 bar 638.68 ms (sources `qat-cpu/score.json`, `qat-cpu/int1p25/score.json`, `smallest-cpu/ladder.json`, `accuracy.json`, `timing.json`).

| arm | runtime | accuracy | raw ECE | p50 ms | p90 ms | verdict |
|---|---|---:|---:|---:|---:|---|
| PTQ int4 linears | GPU simulation | 0.853025 | 0.045215 | - | - | passes (E06-H31 control) |
| PTQ int4 linears, Q2_K embedding | GPU simulation | 0.851522 | 0.046087 | - | - | passes, smallest rung (E06-H36 Confirmed) |
| QAT int4 | GPU simulation | 0.848684 | 0.043504 | - | - | below PTQ int4 (E06-H31 Refuted) |
| QAT int2 / PTQ int2 | GPU simulation | 0.770215 / 0.580834 | 0.051967 / 0.045177 | - | - | below floor (E06-H32 Refuted) |
| QAT 1.25-bit / PTQ 1.25-bit | GPU simulation | 0.733764 / 0.596583 | 0.034604 / 0.020398 | - | - | below floor (E06-H35 Refuted) |
| GGUF Q4_0 linears, Q2_K embedding, 952,180,992 B | ik_llama.cpp 84f7631a, `--rtr` | 0.851188 | 0.046452 | 453.56 | 902.63 | CPU winner (E06-H37 Confirmed) |
| same GGUF, AWS Lambda arm64 3,538 MB (~2 vCPU, Neoverse V1), 3 threads, rows 1-105 | ik_llama.cpp 84f7631a, `--rtr`, container image | 105/105 top-1 vs x86 | - | 6,075.7 | 26,636.6 | recorded: 22.81x x86 time per row (median), 0 failures, 0.504 USD per 1,000 checks (derived); 10,240 MB (6 vCPU, Neoverse N1) p50 6,636.3 ms rows 1-20 (E06-H38 Confirmed) |
| QAT int4 MatMulNBits, accuracy_level 4 | ONNX Runtime 1.32.0 | not run | - | 1,375.79 | 2,726.10 | above p50 bar (E06-H33 Refuted) |
| QAT int4 MatMulNBits, accuracy_level 0 | ONNX Runtime 1.32.0 | not run | - | 1,658.59 | 3,250.94 | above p50 bar (E06-H33 Refuted) |
| PTQ int4 W4A8 | vLLM CPU | not run | - | not timed | - | int4 kernel single-threaded, 1.64 s at M=64 against bf16 0.127 s (E06-H34 Refuted) |
| bf16, recipe Setup 5 | torch CPU float32 | 0.856419 | 0.044603 | 1,277.36 | 2,542.47 | CPU control, 17,969 rows |

Basal-3.0-mini training speed, E05: torch.compile plus within-step descending length sort at micro-batches of 2 measures 1.499306x examples/s on a fixed 200-step sample and 4.5574 examples/s end to end over 1,807 steps, projecting 28,472 s (7.91 h) for the 129,758-example full epoch; end-to-end accuracy 0.839167 and fitted Brier 0.230549 (recipe Setup 4).

## This workstation (context)

- **Cards** - PCI_BUS_ID 0 = RTX PRO 4000 24 GB (drives the Windows display), 1 = RTX PRO 6000 96 GB, 2 = RTX PRO 5000 72 GB; Threadripper PRO 7975WX, 503 GiB RAM, driver 621.14; no GPU P2P, capacity pooling only
- **WSL2 traps** - `nvidia-smi` free memory untrusted, read `cudaMemGetInfo` from a fresh process; PRO 6000 Max-Q 300 W limit, slowdown at 91 C, long runs slower hot
- **GPU booking shim** - `/etc/ld.so.preload` loads `/usr/local/libgpubooking/libgpubooking.so`; its `dlopen` intercept returns a fake libcuda handle and every CuTe-DSL kernel dies in `cuda_dialect_init_library_once` with `cudaErrorUnknown` (999). Per-process fix: LD_PRELOAD the 43-line dlopen forwarder `tmp/workflows/qwen4-vllm-fix/shim/libgpu-noshim.so`; never edit the preload file; no namespace mask (`unshare -m` EPERM, no `CAP_SYS_ADMIN`)

## References
- [references/quantized-inference-sota.md](references/quantized-inference-sota.md) - full cross-model design: chooser, rules by regime, mechanism, limits; the [Performance](references/quantized-inference-sota.md#performance) section carries every benchmark table; open for evidence or an unlisted regime
- [references/experiments/quantized-inference-experiments.md](references/experiments/quantized-inference-experiments.md) - canonical experiments log E01-E31, every hypothesis with prediction, result and verdict; open to check whether an idea was already tested
- [references/experiments/qwen4-35b-a3b-experiments.md](references/experiments/qwen4-35b-a3b-experiments.md) - Qwen 4 35B-A3B hypothesis ledger E01, every hypothesis with its lever, prediction, result and verdict; open to check a Qwen 4 claim
- [references/experiments/glm-53-flash-experiments.md](references/experiments/glm-53-flash-experiments.md) - GLM-5.3-Flash hypothesis ledger E01, every hypothesis with its lever, prediction, result and verdict; open to check a GLM-5.3-Flash claim
- [references/experiments/deepseek-v41-flash-1214-experiments.md](references/experiments/deepseek-v41-flash-1214-experiments.md) - DeepSeek V4.1 Flash-1214 hypothesis ledger: E01 the 1017 probing ladder re-run on the WaveCut 1214 IQ2_XXS NInfer artifact with the 1017 winner setups, E02 the faster-recipe arms (one-card cut build, 32 lanes, draft depth, warm cache, engine flags), E03 the coding harness on the cut build (E03-H12), verifier corrections as dated log lines; open to check a Flash-1214 claim
- [references/experiments/decision-models-experiments.md](references/experiments/decision-models-experiments.md) - decision-model hypothesis ledger E01 (shortlist, serving, fine-tuning), E02 (quantization), E03 (basal fine-tune, E03-H30 full-data run included), E04 (CPU path), E05 (basal training speed) and E06 (QAT bit widths, embedding ladder, CPU runtimes, AWS Lambda arm64) with the candidate survey, the measured comparison, the model choice and every verdict; open to check a decision-model claim, the hallucination fine-tune or a basal arm
- [references/experiments/vision-video-experiments.md](references/experiments/vision-video-experiments.md) - vision and video track E01, one hypothesis per adopted model and job with licence, size and evidence status; open for the vision or video models
- [references/experiments/speech-experiments.md](references/experiments/speech-experiments.md) - speech track E01, one hypothesis per adopted model and job with licence, number and evidence status; open for the voice models
- [references/recipes/README.md](references/recipes/README.md) - index of the 19 model recipes, 4 shared recipes, the template and the old r0-r15 id map; open to resolve an old id
- `[recipe] eagle3 head training and wiring.md` and `[paper digest] *.md` - EAGLE-3 head training for a target without a published head; one-page digests of the quantization and speculation literature
