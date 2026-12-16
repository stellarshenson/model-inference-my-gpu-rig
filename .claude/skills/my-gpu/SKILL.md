---
name: my-gpu
description: "GPU and CUDA quirks plus benchmarked fast-inference recipes for the three-GPU WSL2 workstation (RTX PRO 4000/5000/6000 Blackwell). Carries the measured model chooser, benchmark tables, recipe copies and a finder for language, decision, media and voice models: DeepSeek V4.1 Flash-1017 and Flash-1214, Qwen 4 35B-A3B, GLM-5.3-Flash, Jev-Style 2B v4 typed decisions (noul/choice/score), calibration refits and hallucination fine-tuning, FLUX 3 Klein, SeedVR2, Nemotron 3.5 Transcribe, Fish Audio S2 Pro. Use when finding a recipe, a benchmark or a model for a purpose, choosing a decision model or serving stack, quantizing or checking quantized quality, serving MoE or models above 96 GB, typed decisions, CPU hallucination checks or hallucination fine-tuning, running Claude Code or an agent harness on a local model, serving media or voice models, or debugging CUDA device ordering, Blackwell torch wheels, device-side asserts, ModernBERT compile hangs, HF Hub stalls, WSL2 VRAM, NAS storage, hangs and flaky downloads."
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

## Find a recipe, benchmark or ledger

Every relative path in this file starts at folder holding SKILL.md.

- **Search first** - from skill folder: `python3 bin/my-gpu-skill find <words>` (python3 because shared copy keeps no execute bit); words = model name, job or metric
- **Read only hit** - open top path at listed line numbers; never read whole `references/` file
- **No hit** - exit 1; retry with fewer or other words; chooser below links every model recipe

## Choose a language model

**Promoted** - DeepSeek V4.1 Flash-1017 is the served model; Qwen 4 35B-A3B is the fastest 512-token single stream and the highest aggregate at 32 lanes on the 512-token saturation protocol among the builds measured here.

- **Input and chooser** - the reader states the required model and the job first; routing maps job to model, and the model's line names the winning setup and the measured number
- **Recipe** - open only for the exact launch line; it is the source of every number

- **Agentic coding, one user (one coding agent, Claude Code included)** - DeepSeek V4.1 Flash-1017, WaveCut Coder IQ2_XXS, NInfer 2026-12-03.2, DSpark 5 drafts, one PRO 6000, 114.05 tok/s mean at 512; coding pick over faster Qwen 4 (269.92): DeepSeek V4.1 8 of 8 coding-harness runs (1017 IQ1_M, 1214 full and cut; 1017 Coder build no harness run) against Qwen 4's 5 of 8 (Q4_K_M, 32,768 context, not like for like; FP8 agentic rate unmeasured), public full-precision lead AA 32, LiveBench 81.11, no Qwen 4 figure; 1214 cut 117.40; Claude Code on NInfer not measured
- **Agentic coding, multi-agent harness** - DeepSeek V4.1 Flash-1017, WaveCut IQ1_M 1.75 bpw, NInfer 2026-12-03.2, Setup 15 at a 262,144-token context, one lane, DSpark 3 drafts, one PRO 6000; 8 of 8 runs passed with reward 1 and 6 of 6 verifier checks, median 386 s (E31-H145); Qwen3.8-Flash-Next FreeToken nightly e0886ccfb NVFP4 1 of 1, 1,283 s; both cover one task, no pass-rate lead measured
- **Multi-agent and multi-user serving, general builds** - DeepSeek V4.1 Flash-1017, WaveCut IQ1_M 1.75 bpw, NInfer 2026-12-03.2, 32 lanes, no drafter, one PRO 6000; 36.2 / 26.7 tok/s per request at 4 / 8 requests, 2.0 s mean first-token wait at 8, 284.2 maximum and 270.7 mean aggregate at 32; measured leader among the general builds, because the expert-pruned Coder artifact measures higher (45.3 / 28.8, 291.9 mean at 32) and its publisher recommends the unpruned release for general use
- **Single user, DeepSeek V4.1** - DeepSeek V4.1 Flash-1214, the WaveCut 1214 IQ2_XXS build cut here to the 1017 Coder expert list (192 of 384 routed experts a layer), NInfer-all 2026-12-15.1, every expert on one PRO 6000, 1214 DSpark 5 drafts, 8 lanes; 117.40 tok/s mean at 512 (120.00 maximum) and 100.58 mean at 128; 2.9 percent above the 1017 Coder build's 114.05 on NInfer 2026-12-03.2, so not attributable to the model alone; full 1214 build 74.77 at 512 fresh and 98.60 after warm-up at 3 drafts
- **Newer DeepSeek V4.1 release, many users and the full build (no further job won)** - DeepSeek V4.1 Flash-1214, NInfer-all 2026-12-15.1, one PRO 6000: cut build at 32 lanes without the drafter, 45.95 / 28.93 tok/s per request at 4 / 8 requests and 278.9 mean aggregate at 32 (290.9 maximum), against the 1017 Coder's 45.3 / 28.80 and 291.9, so the 1017 Coder remains higher at 32; full WaveCut 1214 IQ2_XXS build with experts in pinned host memory and 1214 DSpark 3 drafts: 74.77 tok/s at 512 fresh and 98.60 after warm-up, 57/60 fixed set (60/60 by value), 8 of 8 coding-harness runs, median 701.5 s
- **Single-stream 512-token speed and many-user aggregate** - Qwen 4 35B-A3B, Setup 1 vLLM pip nightly `0.35.0rc1.dev528+gfce098680`, Qwen4-35B-A3B-FP8 with MTP 3, one PRO 6000, under the per-process booking-shim forwarder; 269.92 tok/s mean at 512 (control repeat 263.47) and 253.15 mean at 128, 60/60 fixed set, faster than the served DeepSeek Coder's 114.05 at the same protocol, 2.37x; saturation ladder 261.1 / 448.6 / 817.5 / 1444.0 / 2089.5 / 3047.4 mean aggregate at 1 / 2 / 4 / 8 / 16 / 32 lanes, 96.7 per request at 32, half-rate 16 lanes; FP8 agentic rate unmeasured
- **Bar challenger from the pair (no job won)** - GLM-5.3-Flash, Setup 1 ExLlamaV3 1.6.2 + TabbyAPI main 63860e6, EXL3 3.05 bpw, gpu_split [80, 50] and draft_gpu_split [0, 8], MTP 3 drafts, PRO 6000 + PRO 5000 pair; 81.40 tok/s mean at 512 (81.17 / 81.73 / 81.29) and 80.12 at 128, 60/60 fixed set; 1.40x below the served DeepSeek V4.1 Coder's 114.05 and 3.32x below Qwen 4's 269.92, not the fastest single stream; did not replace the served model (E01-H6, matrix C0)
- **Multi-agent serving, high concurrency (dense 7B)** - Qwen2.5-7B-Instruct, vLLM 0.24.0 GPTQ-Int4, one PRO 6000; 9,355.40 tok/s at batch 128, 224.36 tok/s bs=1
- **Small-team endpoint, 8-32 slots** - Qwen2.5-7B-Instruct, llama-server 4fc4ec5, Q4_K_M, one PRO 6000; 1,140.15 tok/s at p32, 70-78% of engine aggregate
- **Verbatim-copy output (quote extraction, echo and reformat)** - Qwen2.5-7B-Instruct target with the Qwen2.5-0.5B Q8_0 draft, llama.cpp copy-work configuration, draft isolated on the second card; 1.723x single stream (393.5 tok/s against 228.4), acceptance 0.938, 1.213x at p8
- **120B MoE on one card** - gpt-oss-120b, llama.cpp 4fc4ec5, native MXFP4, RTX PRO 6000; 242.19 tok/s bs=1, 387.12 tok/s aggregate at p8, 63.3 per-stream median
- **120B MoE on the 24 GB card** - gpt-oss-120b, llama.cpp `--n-cpu-moe 24`, RTX PRO 4000; 32.35 tok/s bs=1, full offload 24.31
- **MoE batching, high concurrency** - Qwen3-30B-A3B (30.5B MoE, about 3.3B active), vLLM 0.24.0 FP8, one PRO 6000; 9,433 tok/s at batch 128; llama.cpp Q4_K_M 282.98 tok/s bs=1, 4.60x the dense 32B's 61.50
- **High-concurrency serving record** - Qwen3-8B, vLLM 0.24.0 NVFP4, one PRO 6000; 12,528 tok/s at batch 128, 183.3 tok/s bs=1
- **Trained-head speculation** - Qwen3-8B, vLLM 0.24.0 bf16 with the EAGLE-3 head, k=6, one PRO 6000; 184.0 tok/s mean (196.5 median), 2.11x the 87.1 no-spec baseline, acceptance length 2.64
- **72B-class, one user** - Qwen2.5-72B-Instruct, llama.cpp 4fc4ec5, Q4_K_M, one PRO 6000; 28.48 tok/s bs=1, 1.48x the fp8 checkpoint's 19.2
- **72B-class, high concurrency** - Qwen2.5-72B-Instruct, vLLM 0.24.0 FP8-dynamic, PP-2 `VLLM_PP_LAYER_PARTITION=64,16`, RTX PRO 6000 + PRO 4000; 831.8 tok/s at b64, 447.9 at b32, 275 tok/s at b16 on one card
- **Model larger than one card** - Mistral-Large-Instruct-2407 (123B dense), llama.cpp 4fc4ec5, GGUF Q6_K, layer split `-ts 82/18`, RTX PRO 6000 + PRO 4000; 11.24 / 11.17 tok/s over two runs at bs=1, stddev 0.06, pp512 about 493
- **Embeddings** - bge-m3 (560M encoder), torchao 0.17.0 fp8-dynamic + sdpa + compile, one PRO 6000; 386,240 tok/s, 1.33x compiled bf16, cosine 0.9931, retrieval R@1 0.738 / MRR 0.783
- **Encoder throughput, 150M** - mmBERT-base, torchao 0.17.0 int8-dynamic + sdpa + compile, one PRO 6000; 748,662 tok/s, 2.86x eager bf16, cosine 0.9980; record 771,349 tok/s with MXFP8
- **Encoder long sequences (s1024+)** - mmBERT-base, bf16 + flex_attention + compile, RTX PRO 6000; 701,553 tok/s at s1024 b32, 1.48x sdpa
- **Encoder without JIT warmup** - mmBERT-base, AOTInductor `.pt2` package, RTX PRO 6000; 746,872 tok/s mean over three fresh loads, first inference 0.12-0.20 s, cold load 9.76 s
- **Encoder single-batch latency** - mmBERT-base, torchao int8-dynamic + CUDA graphs, RTX PRO 6000; 1.00 ms per batch against bf16 default compile 3.98 ms
- **NLI and entailment** - mDeBERTa-v3-base-mnli-xnli (280M), torch 2.12.0 bf16 + compile, one PRO 6000; 549,606 tok/s, int8-dynamic parity at 548,620, fp8-dynamic 169,646
- **Encoder quant crossover probe** - XLM-R base (278M), torchao 0.17.0 fp8-dynamic + sdpa + compile, RTX PRO 6000; 1,234,927 tok/s, 1.307x bf16 and 1.180x int8-dynamic, cosine 0.99995
- **Tiny decoder, single stream** - Qwen2.5-0.5B-Instruct, llama.cpp 4fc4ec5, Q4_K_M, RTX PRO 4000; 584.27 tok/s tg128 (Q8_0 477.58, F16 375.75)

- **DeepSeek V4.1 Flash-1017** (763B MoE, 16B active) - one user: NInfer 2026-12-03.2, WaveCut Coder IQ2_XXS, DSpark 5 drafts, 8 lanes, PRO 6000, 114.05 tok/s mean at 512 tokens; many users: the general build, WaveCut IQ1_M 1.75, no drafter, 32 lanes, 36.2 / 26.7 tok/s per request at 4 / 8, 2.0 s mean first-token wait at 8, 270.7 mean aggregate at 32, while the expert-pruned Coder artifact measures 45.3 / 28.80 and 291.9 and its publisher recommends the unpruned releases for general use; agent harness: WaveCut IQ1_M 1.75, DSpark 3 drafts, 262,144 context, one lane, 8 of 8 runs, median 386 s - [recipe](references/recipes/models/deepseek-v41-flash-1017.md)
- **DeepSeek V4.1 Flash-1214** (763B MoE) - single user, DeepSeek V4.1: NInfer-all 2026-12-15.1, WaveCut 1214 IQ2_XXS cut here to the 1017 Coder expert list (192 of 384 routed experts a layer), every expert on PRO 6000, 1214 DSpark 5 drafts with `--draft-experts 0`, 8 lanes, 117.40 tok/s mean at 512, 57/60 fixed set; +2.9% over 1017 Coder 114.05, engines differ; many users: same cut, no drafter, 32 lanes, 45.95 / 28.93 tok/s per request at 4 / 8, 278.9 mean aggregate at 32, 1017 Coder 291.9 remains higher at 32 (-4.5%, verifier `sha256sum -c` at 99.9% CPU ran beside about last two level-16 rounds and all three level-32 rounds); full build (all 384 routed experts a layer, experts in host memory), DSpark 3 drafts: 74.77 fresh, 98.60 after 4,8 warm-up; agent harness, 262,144 context, one lane, DSpark 5 drafts: full build 8 of 8, median 701.5 s, stays 1214 harness winner; cut 8 of 8, median 881.5 s, +25.7%, agent generated 496,983 tokens against 289,391 while decoding 110.9 against 74.1 tok/s per token; no gain: `--draft-confidence 0.35` -8.7%, `--expert-dma-share 1` +1.5% warm, -11.4% fresh, outside `A4_base.py` process at 102 to 112% CPU beside every `--expert-dma-share 1` phase, absent at start of control warm 512-token run - [recipe](references/recipes/models/deepseek-v41-flash-1214.md)
- **Qwen3.8-Flash-Next** (180B hybrid MoE) - no routed job, DeepSeek V4.1 wins both agentic jobs; one user: Strata v0.1.44.1, IQ3_S, PRO 6000, 187.1 tok/s decode and 0.20 s first token; agent harness: FreeToken nightly e0886ccfb, NVFP4, reward 1, 1,283 s - [recipe](references/recipes/models/qwen38-flash-next.md)
- **Qwen 4 35B-A3B** (56.8B MoE, 3B active) - one user: vLLM pip nightly `0.35.0rc1.dev528+gfce098680`, FP8 with MTP 3, one RTX PRO 6000, under the per-process booking-shim forwarder, 269.92 tok/s mean at 512 tokens (control repeat 263.47) and 253.15 mean at 128, 60/60 fixed set, 2.37x the served DeepSeek Coder's 114.05; many users: same carrier, saturation ladder 261.1 / 448.6 / 817.5 / 1444.0 / 2089.5 / 3047.4 mean aggregate at 1 / 2 / 4 / 8 / 16 / 32 lanes, 96.7 per request at 32, half-rate 16 lanes (E01-H14); agentic: llama.cpp b12977, Q4_K_M GGUF with the Q8_0 MTP draft at 3 drafts, 32,768-token context, 187.6 tok/s mean at 512 (197.5 maximum) and 162.4 at 128, 193.3 aggregate at 32 on its one-slot launch, 5 of 8 agentic runs - [recipe](references/recipes/models/qwen4-35b-a3b.md)
- **GLM-5.3-Flash** (321B MoE, 16.7-18B active) - bar challenger, won no job: Setup 1, ExLlamaV3 1.6.2 + TabbyAPI main 63860e6, EXL3 3.05 bpw, gpu_split [80, 50] and draft_gpu_split [0, 8], MTP 3 drafts, the PRO 6000 + PRO 5000 pair, 81.40 tok/s mean at 512 (81.17 / 81.73 / 81.29) and 80.12 at 128, 60/60 fixed set; the highest kept configuration, 1.40x below the served DeepSeek V4.1 Coder's 114.05 and 3.32x below Qwen 4's 269.92 - [recipe](references/recipes/models/glm-53-flash.md)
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

**Promoted** - Jev-Style 2B v4 is the primary: typed noul/choice/score answered with calibrated probabilities in one forward pass, the 24 GB card proven with 13.74 GiB headroom, the lowest accuracy of the measured arms. Accuracy-first alternatives: basal-3.0-max-FP8, the real NVFP4 W4A4 basal build as the 24 GB accuracy-first option, and AutoTrust Decider Pro Vision 27B v1.1 on the 96 GB card only.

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

## This workstation (context)

- **Cards** - PCI_BUS_ID 0 = RTX PRO 4000 24 GB (drives the Windows display), 1 = RTX PRO 6000 96 GB, 2 = RTX PRO 5000 72 GB; Threadripper PRO 7975WX, 503 GiB RAM, driver 621.14; no GPU P2P, capacity pooling only
- **WSL2 traps** - `nvidia-smi` free memory untrusted, read `cudaMemGetInfo` from a fresh process; PRO 6000 Max-Q 300 W limit, slowdown at 91 C, long runs slower hot
- **GPU booking shim** - `/etc/ld.so.preload` loads `/usr/local/libgpubooking/libgpubooking.so`; its `dlopen` intercept returns a fake libcuda handle and every CuTe-DSL kernel dies in `cuda_dialect_init_library_once` with `cudaErrorUnknown` (999). Per-process fix: LD_PRELOAD the 43-line dlopen forwarder `tmp/workflows/qwen4-vllm-fix/shim/libgpu-noshim.so`; never edit the preload file; no namespace mask (`unshare -m` EPERM, no `CAP_SYS_ADMIN`)

## References
- [references/quantized-inference-sota.md](references/quantized-inference-sota.md) - full cross-model design: chooser, rules by regime, mechanism, limits; open for evidence or an unlisted regime
- [references/benchmarks.md](references/benchmarks.md) - every benchmark table carried from SOTA doc's Performance section, one `##` heading per table; open to compare configurations the recipes did not pick
- [references/experiments/quantized-inference-experiments.md](references/experiments/quantized-inference-experiments.md) - canonical experiments log E01-E31, every hypothesis with prediction, result and verdict; open to check whether an idea was already tested
- [references/experiments/qwen4-35b-a3b-experiments.md](references/experiments/qwen4-35b-a3b-experiments.md) - Qwen 4 35B-A3B hypothesis ledger E01, every hypothesis with its lever, prediction, result and verdict; open to check a Qwen 4 claim
- [references/experiments/glm-53-flash-experiments.md](references/experiments/glm-53-flash-experiments.md) - GLM-5.3-Flash hypothesis ledger E01, every hypothesis with its lever, prediction, result and verdict; open to check a GLM-5.3-Flash claim
- [references/experiments/deepseek-v41-flash-1214-experiments.md](references/experiments/deepseek-v41-flash-1214-experiments.md) - DeepSeek V4.1 Flash-1214 hypothesis ledger: E01 the 1017 probing ladder re-run on the WaveCut 1214 IQ2_XXS NInfer artifact with the 1017 winner setups, E02 the faster-recipe arms (one-card cut build, 32 lanes, draft depth, warm cache, engine flags), E03 the coding harness on the cut build (E03-H12), verifier corrections as dated log lines; open to check a Flash-1214 claim
- [references/experiments/decision-models-experiments.md](references/experiments/decision-models-experiments.md) - decision-model hypothesis ledger E01 (shortlist, serving, fine-tuning), E02 (quantization), E03 (basal fine-tune, E03-H30 full-data run included), E04 (CPU path), E05 (basal training speed) and E06 (QAT bit widths, embedding ladder, CPU runtimes, AWS Lambda arm64) with the candidate survey, the measured comparison, the model choice and every verdict; open to check a decision-model claim, the hallucination fine-tune or a basal arm
- [references/experiments/vision-video-experiments.md](references/experiments/vision-video-experiments.md) - vision and video track E01, one hypothesis per adopted model and job with licence, size and evidence status; open for the vision or video models
- [references/experiments/speech-experiments.md](references/experiments/speech-experiments.md) - speech track E01, one hypothesis per adopted model and job with licence, number and evidence status; open for the voice models
- [references/recipes/README.md](references/recipes/README.md) - index of the 19 model recipes, 4 shared recipes, the template and the old r0-r15 id map; open to resolve an old id
- [references/index.json](references/index.json) - kind, name, description and path of every `.md` file in skill folder; written by `python3 bin/my-gpu-skill index`, never by hand
- `bin/my-gpu-skill` - finder: `find <words>` ranks skill pages (SQLite FTS5, bm25), `--json` for machine output; `index` rewrites `references/index.json`; `index --check` exits 1 when index stale
- `[recipe] eagle3 head training and wiring.md` - EAGLE-3 head training for a target without a published head
<!-- improved 2026-12-16 | body 4049→3946w / 210→210L | quality 25/30 assertions, 1 blinded grader (n=2/cell, uncalibrated) | trigger n/a (invalid) | on claude-haiku-5-5 | via improve-skill -->
<!-- improved 2026-12-16 | body 3946→4940w / 210→229L | quality 20/20 assertions, 1 grader (n=2/cell, uncalibrated), answers on deepseek-flash[1m] | trigger 6/8 held-out on claude-haiku-5-5 | via adversarial-review r1 -->
