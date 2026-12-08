---
name: my-gpu
description: GPU/CUDA quirks and benchmarked fast-inference recipes for the lab's three-GPU WSL2 workstation (RTX PRO 4000/5000/6000 Blackwell). Quirks: CUDA device ordering, Blackwell torch wheels, CUDA-assert subprocess isolation, ModernBERT compile hangs, HF Hub download stalls, WSL2 VRAM and driver traps, NAS weight storage. Recipes with measured numbers cover DeepSeek V4.1, Qwen3.8-Flash-Next, gpt-oss-120b, Qwen2.5/3 decoders, Mistral-Large, mmBERT/bge-m3/XLM-R encoders, mDeBERTa NLI and Nemotron Transcribe, with vLLM and llama.cpp serving, speculation, Claude Code on a local model, 256k/512k context and quant rules. Use when speeding up GPU inference, choosing a model or serving stack on this rig, quantizing a model, checking a quantized build's quality, serving MoE or > 96 GB models, running Claude Code on a local model, or debugging CUDA asserts, model-load hangs, flaky downloads, weight storage or reasoning loops.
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
[P4] RTX PRO 4000 Blackwell 24 GB - scout class - light, fast, still bites\
[P5] RTX PRO 5000 Blackwell 72 GB - heavy class - also holds the display line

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

## Choose a model

- **Input and chooser** - the reader states the required model and the job first; routing maps job to model, and the model's line names the winning setup and the measured number
- **Recipe** - open only for the exact launch line; it is the source of every number

- **Claude Code on a local model** - Qwen3.8-Flash-Next on Strata is the one measured launcher: Claude Code 2.1.301, 4 turns, 26.6 s; `scripts/claude-qwen38.sh` is the only launcher script; DeepSeek V4.1 is the served pick, but Claude Code on NInfer is not measured
- **Agent harness** - DeepSeek V4.1 Flash-1017; WaveCut IQ1_M 1.75, DSpark 3 drafts, 262,144 context, one lane, 8 of 8 runs, median 386 s
- **Many users, steady per-request speed** - DeepSeek V4.1 general build; dense 7B: Qwen2.5-7B-Instruct, Qwen3-8B, Qwen3-30B-A3B
- **Verbatim-copy output** - Qwen2.5-7B-Instruct target, Qwen2.5-0.5B Q8_0 draft
- **MoE on one card** - gpt-oss-120b
- **72B and beyond one card** - Qwen2.5-72B-Instruct, Mistral-Large-Instruct-2407
- **Encoder throughput** - mmBERT-base, 748,662 tok/s; name the model for other encoders, embeddings, NLI or speech

- **DeepSeek V4.1 Flash-1017** (763B MoE, 16B active) - one user: NInfer 2026-12-03.2, WaveCut Coder IQ2_XXS, DSpark 5 drafts, 8 lanes, PRO 6000, 114.05 tok/s mean at 512 tokens; many users: same artifact, no drafter, 32 lanes, 45.3 / 28.80 tok/s per request at 4 / 8, 291.9 mean aggregate at 32; agent harness: WaveCut IQ1_M 1.75, DSpark 3 drafts, 262,144 context, one lane, 8 of 8 runs, median 386 s - [recipe](references/recipes/models/deepseek-v41-flash-1017.md)
- **Qwen3.8-Flash-Next** (180B hybrid MoE) - no routed job, DeepSeek V4.1 wins both agentic jobs; one user: Strata v0.1.44.1, IQ3_S, PRO 6000, 187.1 tok/s decode and 0.20 s first token; agent harness: FreeToken nightly e0886ccfb, NVFP4, reward 1, 1,283 s - [recipe](references/recipes/models/qwen38-flash-next.md)
- **gpt-oss-120b** (120B MoE, 5.1B active) - one user: llama.cpp MXFP4, PRO 6000, 242.19 tok/s bs=1 and 387.12 aggregate at p8; 24 GB card: `--n-cpu-moe 24`, PRO 4000, 32.35 tok/s - [recipe](references/recipes/models/gpt-oss-120b.md)
- **NVIDIA-Nemotron-3.5-Transcribe-30B-A4B** (30B MoE speech) - transcription: Transformers 5.23.0.dev0, bf16, PRO 5000, 4.19x real time, word-level timestamps from the same run - [recipe](references/recipes/models/nemotron-35-transcribe-30b-a4b.md)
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

## This workstation (context)

- **Cards** - PCI_BUS_ID 0 = RTX PRO 4000 24 GB, 1 = RTX PRO 6000 96 GB, 2 = RTX PRO 5000 72 GB; Threadripper PRO 7975WX, 503 GiB RAM, driver 621.14; no GPU P2P, capacity pooling only
- **WSL2 traps** - `nvidia-smi` free memory untrusted, read `cudaMemGetInfo` from a fresh process; PRO 6000 Max-Q 300 W limit, slowdown at 91 C, long runs slower hot

## References
- [references/quantized-inference-sota.md](references/quantized-inference-sota.md) - full cross-model design: chooser, rules by regime, mechanism, limits; the [Performance](references/quantized-inference-sota.md#performance) section carries every benchmark table; open for evidence or an unlisted regime
- [references/experiments/quantized-inference-experiments.md](references/experiments/quantized-inference-experiments.md) - canonical experiments log E01-E31, every hypothesis with prediction, result and verdict; open to check whether an idea was already tested
- [references/recipes/README.md](references/recipes/README.md) - index of the 14 model recipes, 4 shared recipes, the template and the old r0-r15 id map; open to resolve an old id
- `[recipe] eagle3 head training and wiring.md` and `[paper digest] *.md` - EAGLE-3 head training for a target without a published head; one-page digests of the quantization and speculation literature
