---
name: my-gpu
description: GPU/CUDA quirks and benchmarked fast-inference recipes for the lab's three-GPU WSL2 workstation (RTX PRO 4000/5000/6000 Blackwell). Quirks: CUDA device ordering, Blackwell torch wheels, CUDA-assert subprocess isolation, ModernBERT compile hangs, HF Hub download stalls, WSL2 VRAM and driver traps, NAS weight storage. Recipes with measured numbers cover DeepSeek V4.1 (NInfer Coder 114 tok/s single, 45.3/28.8 per request multi; IQ1_M 8/8 agent runs), Qwen3.8-Flash-Next (187 tok/s), gpt-oss-120b, Qwen2.5/3 decoders, Mistral-Large 123B, mmBERT/bge-m3/XLM-R encoders, mDeBERTa NLI and Nemotron Transcribe, with vLLM and llama.cpp serving, speculation, Claude Code on a local model, 256k/512k context and quant rules. Use when speeding up GPU inference, choosing a model or serving stack on this rig, quantizing a model, checking a quantized build's quality, serving MoE or > 96 GB models, running Claude Code on a local model, or debugging CUDA asserts, model-load hangs, flaky downloads, weight storage or reasoning loops.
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

Quirks + benchmarked recipes, E01-E31 quantized-inference study on this workstation. Quirks first (bite before any benchmark), model chooser and benchmark tables after. Evidence: [references/quantized-inference-sota.md](references/quantized-inference-sota.md) (design), [references/experiments/quantized-inference-experiments.md](references/experiments/quantized-inference-experiments.md) (every hypothesis + verdict).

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

One line per model recipe under `references/recipes/models/`; every number copied from that recipe, which is the source. Shared parts in `references/recipes/shared/`.

- **DeepSeek V4.1 Flash-1017** (763B MoE, 16B active) - single user, also the served pick for one-user Claude Code: NInfer 2026-12-03.2, WaveCut Coder IQ2_XXS (expert-pruned), one PRO 6000, DSpark 5 drafts, 8 lanes, 114.05 tok/s mean at 512 tokens (115.43 maximum, 109.67 mean at 128), 114% of the 100 tok/s target (K1); Claude Code on NInfer not measured; many users: same Coder artifact, no drafter, 32 lanes, 45.3 / 28.80 tok/s per request at 4 / 8, 0.12 s mean first-token wait at 8, 291.9 mean aggregate at 32 (K2); publisher recommends unpruned releases for general use; general builds: WaveCut IQ1_M 1.75 85.50 single (DSpark 3 drafts, T12) and 36.2 / 26.7 per request, 2.0 s wait, 270.7 mean aggregate at 32 (no drafter, 32 lanes, N-multi175), converted ISTA 2.00 on NInfer 76.73, Strata 0.2.13 59.2 one card and 67.2 two cards; multi-agent harness: IQ1_M 1.75 on Setup 15 (262,144 context, one lane, DSpark 3 drafts, routed experts in host RAM) passed 8/8 runs of jupyterlab-hello-anim under the DeepSeek Harness 0.1.5-rc.1, each reward 1 and 6/6 verifier checks, median 386 s per run; hosted arm dropped, observed gap 0 pp or less, true gap up to about 31 pp not excluded, Confirmed on a ceiling result (E31-H145, report 29); one task, harder tasks unmeasured - [recipe](references/recipes/models/deepseek-v41-flash-1017.md)
- **Qwen3.8-Flash-Next** (180B hybrid MoE) - wins no chooser job; DeepSeek V4.1 named for both agentic jobs; recipe picks among Qwen setups: one user: Strata v0.1.44.1, IQ3_S GGUF, one PRO 6000, 187.1 tok/s decode over 100-token outputs and 0.20 s first token, Claude Code 2.1.301 launcher task in 4 turns and 26.6 s; agent harness: FreeToken nightly e0886ccfb, NVFP4, one PRO 6000, passed 1/1 E30-H112 trial on same task as DeepSeek 8/8 (reward 1, 94 steps, 1,283 s, 118,727-token context peak, 98.4% of prompt tokens cached); vLLM MTP 3 setup scored 0 on same trial; NVFP4 checkpoint absent from NVMe cache and NAS, 126.0 GiB re-download not ordered - [recipe](references/recipes/models/qwen38-flash-next.md)
- **gpt-oss-120b** (120B MoE, 5.1B active) - one user: llama.cpp MXFP4, PRO 6000, 242.19 tok/s bs=1 and 387.12 tok/s aggregate at p8; 24 GB card: `--n-cpu-moe 24`, PRO 4000, 32.35 tok/s - [recipe](references/recipes/models/gpt-oss-120b.md)
- **NVIDIA-Nemotron-3.5-Transcribe-30B-A4B** (30B MoE speech) - transcription: Transformers 5.23.0.dev0 bf16, PRO 5000, 4.19x real time (3,747 s of audio in 895 s), word-level timestamps from the same run - [recipe](references/recipes/models/nemotron-35-transcribe-30b-a4b.md)
- **mmBERT-base** (150M encoder) - throughput: int8-dynamic + sdpa + compile, PRO 6000, 748,662 tok/s (2.86x eager bf16, cosine 0.9980); record: MXFP8 771,349 tok/s; long sequences: bf16 + flex_attention, 701,553 tok/s at s1024; warmup-free: AOTI `.pt2`, 746,872 tok/s; bs=1 latency: 1.00 ms - [recipe](references/recipes/models/mmbert-base.md)
- **bge-m3** (560M encoder) - throughput: fp8-dynamic + sdpa + compile, PRO 6000, 386,240 tok/s (1.33x compiled bf16, cosine 0.9931) - [recipe](references/recipes/models/bge-m3.md)
- **XLM-R base** (278M encoder) - fp8/int8 crossover probe: fp8-dynamic + sdpa + compile, PRO 6000, 1,234,927 tok/s (1.307x bf16, 1.18x int8-dynamic) - [recipe](references/recipes/models/xlm-roberta-base.md)
- **mDeBERTa-v3-base-mnli-xnli** (280M NLI) - batched pairs: bf16 + compile, PRO 6000, 549,606 tok/s; int8-dynamic parity 548,620; fp8-dynamic 0.31x - [recipe](references/recipes/models/mdeberta-v3-base-mnli-xnli.md)
- **Qwen2.5-0.5B-Instruct** (630M) - single stream: llama.cpp Q4_K_M, PRO 4000, 584.27 tok/s; high concurrency: vLLM fp8, 20,124.63 tok/s at batch 64; the Q8_0 draft for verbatim-copy speculation at 1.72x - [recipe](references/recipes/models/qwen25-05b-instruct.md)
- **Qwen2.5-7B-Instruct** (7.6B) - single user: vLLM GPTQ-Int4, PRO 6000, 224.36 tok/s bs=1 and 9,355.40 tok/s at batch 128; small-team endpoint: llama-server, 1,140.15 tok/s at p32; verbatim-copy output: 1.723x - [recipe](references/recipes/models/qwen25-7b-instruct.md)
- **Qwen2.5-72B-Instruct** (73B) - one user: llama.cpp Q4_K_M, PRO 6000, 28.48 tok/s bs=1; high concurrency: vLLM FP8-dynamic PP-2, 831.8 tok/s at b64 and 447.9 at b32 - [recipe](references/recipes/models/qwen25-72b-instruct.md)
- **Qwen3-8B** (8B) - high-concurrency record: vLLM NVFP4, PRO 6000, 12,528 tok/s at batch 128 and 183.3 tok/s bs=1; trained head: EAGLE-3 k=6, 184.0 tok/s mean, 2.11x the no-spec baseline - [recipe](references/recipes/models/qwen3-8b.md)
- **Qwen3-30B-A3B** (30.5B MoE, 3.3B active) - single user: llama.cpp Q4_K_M, PRO 6000, 282.98 tok/s (4.60x dense 32B); high concurrency: vLLM FP8, 9,433 tok/s at batch 128 - [recipe](references/recipes/models/qwen3-30b-a3b.md)
- **Mistral-Large-Instruct-2407** (123B dense) - beyond one card: llama.cpp Q6_K layer split `-ts 82/18`, PRO 6000 + PRO 4000, 11.24 tok/s bs=1 - [recipe](references/recipes/models/mistral-large-instruct-2407.md)

Shared recipes: [toolchain env](references/recipes/shared/toolchain-env.md) before any vLLM launch on this host; [llama.cpp CUDA build](references/recipes/shared/llamacpp-build.md) for the source build; [Claude Code launcher](references/recipes/shared/claude-code-launcher.md) one script per local model; [speculative decoding](references/recipes/shared/speculative-decoding.md) the two configurations that pay and the closure of every other case.

### Rules by regime

- **Encoder, up to about 280M** - int8-dynamic + sdpa + `torch.compile` with fixed shapes; never eager, because eager int8-dynamic is 0.07x bf16; size the batch into b8-b64, peak b32 ([mmBERT-base](references/recipes/models/mmbert-base.md), [bge-m3](references/recipes/models/bge-m3.md))
- **Encoder, from about 280M up** - fp8-dynamic + compile; the crossover sits below 280M, where fp8/int8 is 1.18x at a 278M same-architecture probe ([XLM-R base](references/recipes/models/xlm-roberta-base.md), [bge-m3](references/recipes/models/bge-m3.md))
- **Encoder, PRO 6000 record** - MXFP8-dynamic + sdpa + compile; NVFP4 leads on the PRO 4000 instead, and any fp4 runway needs a task-accuracy gate because cosine falls to 0.89-0.91 ([mmBERT-base](references/recipes/models/mmbert-base.md))
- **Encoder, s1024 and longer** - bf16 + flex_attention + compile at 1.48x sdpa; quantization does not stack on the flex path ([mmBERT-base](references/recipes/models/mmbert-base.md))
- **Encoder, bs=1 latency and warmup-free deployment** - int8-dynamic + CUDA graphs for latency; the AOTI `.pt2` package for a warmup-free shipping artifact ([mmBERT-base](references/recipes/models/mmbert-base.md))
- **Decoder serving** - vLLM with an NVFP4 checkpoint where one exists, else fp8 for batched throughput, and AWQ/GPTQ-int4 for bs=1 latency; never HF transformers ([Qwen3-8B](references/recipes/models/qwen3-8b.md), [Qwen2.5-7B-Instruct](references/recipes/models/qwen25-7b-instruct.md), [Qwen2.5-0.5B-Instruct](references/recipes/models/qwen25-05b-instruct.md))
- **Decoder single stream** - llama.cpp Q4_K_M; it matches vLLM int4 at 7B within 5% and starts instantly ([Qwen2.5-7B-Instruct](references/recipes/models/qwen25-7b-instruct.md))
- **Small-team endpoint** - llama-server `--parallel 8-32` with q8_0 KV halves the KV for 4-6% throughput; the Q4_K_M curve has a local dip at exactly B8 (626.53 against Q8_0's 790.37), so use Q8_0 there or size slots to 16; switch to vLLM when aggregate throughput dominates ([Qwen2.5-7B-Instruct](references/recipes/models/qwen25-7b-instruct.md))
- **Shared-prefix serving** - keep vLLM prefix caching on, and never measure a cached workload against a cold baseline ([Qwen2.5-7B-Instruct](references/recipes/models/qwen25-7b-instruct.md))
- **MoE** - decode bills only the active experts; keep GPU spill at or below about 90% VRAM, because oversubscription hits a silent VMM-thrash cliff; never split a MoE across two cards for speed; on sm_120 a vLLM MoE FP8 path needs `VLLM_USE_DEEP_GEMM=0` and `VLLM_MOE_USE_DEEP_GEMM=0`, because DeepGEMM raises "Unknown SF transformation" ([gpt-oss-120b](references/recipes/models/gpt-oss-120b.md), [Qwen3-30B-A3B](references/recipes/models/qwen3-30b-a3b.md))
- **Hybrid MoE, 180B at the 262,144-token window** - one 96 GB card, with vLLM 0.31.0, Strata or FreeToken; each option's handling of the 47.68 GiB embedding table and its numbers are in the recipe ([Qwen3.8-Flash-Next](references/recipes/models/qwen38-flash-next.md))
- **Very large models (72B-class)** - quantization is the capacity enabler; llama.cpp for interaction, vLLM for serving ([Qwen2.5-72B-Instruct](references/recipes/models/qwen25-72b-instruct.md))
- **Beyond 96 GB** - pool the cards for capacity only: layer split for a GGUF larger than one card, uneven PP-2 for high-concurrency serving, DP replication near-lossless at 0.98x the matched sum; no P2P under WSL2 means no TP, EP or dual-card MoE for speed ([Mistral-Large-Instruct-2407](references/recipes/models/mistral-large-instruct-2407.md), [Qwen2.5-72B-Instruct](references/recipes/models/qwen25-72b-instruct.md))
- **Speculative decoding** - pays only with a trained per-target head or on output that copies long verbatim spans; generic drafts on prose are structurally closed ([Speculative decoding (shared)](references/recipes/shared/speculative-decoding.md))
- **Claude Code on a local model** - any server that answers the Anthropic Messages API needs only the launcher script, one per local model ([Claude Code launcher (shared)](references/recipes/shared/claude-code-launcher.md))
- **Decoder in plain torch or HF** - batching only; every eager quant path and every alternative torch kernel loses on decode ([Qwen2.5-0.5B-Instruct](references/recipes/models/qwen25-05b-instruct.md))
- **Ada card or no quant available** - bf16 + sdpa + compile; quantization adds nothing on sm_89 ([mmBERT-base](references/recipes/models/mmbert-base.md))
- **Memory-constrained** - weight-only quant cuts weights-resident bytes to about 0.73x and does not raise throughput; use it only when memory is the binding constraint ([bge-m3](references/recipes/models/bge-m3.md))

## Benchmarks

Configuration space behind the recipes; compare options the recipes did not pick. Every table copied from the SOTA doc's Performance section, which names the recipe and hypotheses.

Encoder, mmBERT-150M, b32 s256, PRO 6000, tokens/s; recipe [mmBERT-base](references/recipes/models/mmbert-base.md), Setups 1-3 and 8:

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

Card dependence of the block-scaled formats (same harness, int8-dynamic = 1.0): PRO 6000 - MXFP8 1.19x, NVFP4 0.70x; PRO 4000 - NVFP4 1.43x, MXFP8 1.14x. NVFP4's Triton scale path starves the 188-SM card at this model size but leads on the small card; its cosine (0.89) is below the 0.99 admissibility gate, so it ships only with a task-accuracy waiver. Batch frontier (compiled, int8-dynamic divided by compiled bf16): b4 0.30x, b8 0.99x, b16 1.09x, b32 1.21x, b64 1.18x, b128 1.05x - the quant win is a window, peaking at b32.

Decoder cross-stack, bs=1 decode / batched aggregate, tok/s; recipes [Qwen2.5-0.5B-Instruct](references/recipes/models/qwen25-05b-instruct.md), [Qwen2.5-7B-Instruct](references/recipes/models/qwen25-7b-instruct.md) and [Qwen2.5-72B-Instruct](references/recipes/models/qwen25-72b-instruct.md), every cell the recipe's measured value:

| stack + method | 0.5B (PRO 4000) | 7B (PRO 4000) | 7B (PRO 6000) | 72B (PRO 6000) |
|---|---|---|---|---|
| HF bf16 + compile | 95.1 / - | - | - | does not fit |
| vLLM bf16 | 373.30 / 11,789.49 (b64) | 41.28 / 1,167.36 (b32) | - | does not fit |
| vLLM fp8 | 453.31 / 20,124.63 | 71.93 / 2,109.31 | - | 19.2 / 275 (b16, fp8-dyn ckpt) |
| vLLM GPTQ-int4 | 469.83 / 18,451.62 | 115.74 / 2,786.16 | - | 17.9 / 255 (int8 ckpt) |
| vLLM AWQ-int4 | **494.85** / 18,847.86 | - | - | - |
| llama.cpp Q4_K_M | 584.27 / - | 110.12 / - | 212.85 / 3,316.53 (B32) | - |
| llama.cpp F16 | 375.75 / - | 40.97 / - | 93.63 / 1,191.52 (B16) | does not fit |

Serving layer, 7B-class, PRO 6000: vLLM NVFP4 Qwen3-8B 12,528 tok/s at b128 (study best) > vLLM GPTQ-int4 9,355 > llama-server slots 1,140 gen tok/s at p32. llama-server's slot scaling is monotone (p8 496, p16 831, p32 1,140) and q8_0 KV quant costs only 4-6%; measured against `llama-batched-bench` it delivers 70-78% of engine throughput once prompt tokens are counted (client-side gen-only rates undercount the server's real work). At 72B: p8 slots reach 56 tok/s aggregate (8.8 per stream) from a 28.2 tok/s single stream.

DeepSeek V4.1 Flash-1017 maximum performance, 2026-12-06, max / mean tok/s; 763B MoE, 16B active; every value from [DeepSeek V4.1 Flash-1017](references/recipes/models/deepseek-v41-flash-1017.md) Setups 13-25 and report 25:

| stack, cards | build | single stream 512 | per-request at 4 / 8 | mean first-token wait at 8, s | aggregate at 32 max / mean | setup |
|---|---|---|---|---|---|---|
| Strata 0.2.13, PRO 6000 + PRO 5000 | 2.00 ISTA IQ2_XXS | 67.20 | 34.8 / 19.8 | 31.8 | 52.2 / 50.8 | T8 S-best queue (Setup 13) |
| NInfer + DSpark 3 drafts, 8 lanes, PRO 6000 | WaveCut IQ1_M 1.75 | 85.50 (screen) | not measured | not measured | not measured | Setup 15 |
| NInfer, no drafter, 32 lanes, PRO 6000 | WaveCut IQ1_M 1.75 | 60.63 (screen; level-1 sweep 51.2) | 36.2 / 26.71 | 2.0 | 284.2 / 270.7 | Setup 16 |
| NInfer + DSpark 3 drafts, 8 lanes, PRO 6000 | 2.00 Unsloth DSpark | 76.73 (screen; sweep level 1 77.5) | 32.6 / 23.9 | 2.7 | 209.3 / 202.6 | Setup 18 |
| NInfer + DSpark 5 drafts, 8 lanes, PRO 6000 | Coder IQ2_XXS | 114.05 | 44.49 / 27.68 | 0.451 | 230.3 / 229.9 | Setup 20 |
| NInfer, no drafter, 32 lanes, PRO 6000 | Coder IQ2_XXS | 83.77 | 45.3 / 28.80 | 0.122 | 299.4 / 291.9 | Setup 23 |
| NInfer, no drafter, 32 lanes, PRO 6000, many-user screen, graphs off | WaveCut IQ1_M 1.75 | 22.1 | 22.5 / 19.4 | 0.9 | level 8: 167.7 / 155.1 | Setup 17 |
| NInfer, no drafter, 32 lanes, PRO 6000, many-user screen, graphs on | WaveCut IQ1_M 1.75 | 60.63 | 38.1 / 27.9 | 0.8 | level 8: 234.5 / 223.0 | Setup 17 |
| llama.cpp c1d3746, PRO 6000 + PRO 5000 | 2.00 ISTA IQ2_XXS | 62.07 | 36.3 / 27.63 | 0.28 | 164.6 / 160.5 | Setup 24 |
| llama.cpp c1d3746 + DSpark, PRO 6000 + PRO 5000 | 2.00 ISTA IQ2_XXS | 68.05 | 13.6 / 9.02 | 0.32 | 111.0 / 110.5 | Setup 25 |

At 256 completion tokens the three winner configurations measure K1 111.84 tok/s mean (rows 91.74 / 121.81 / 121.97), T12 80.61 (44.70 / 98.12 / 99.02) and T8 60.97 (56.79 / 62.97 / 63.14), three rounds on 2026-12-07; the recipe records the same numbers beside its 128 and 512 readings.

Context windows, 2026-12-06; report 26 and the `tmp/workflows/context-tests/` records C1r, C3r, C4r and C5b carry every number:

| configuration | context | request tokens | passkey | first-token wait | decode tok/s |
|---|---:|---:|---|---:|---:|
| Strata 0.2.13.1 (engine 0.1.59), ISTA 2.00, two cards, dspark on | 262,144 | 160,062 | correct | 87.5 s | 79.8 |
| Strata 0.2.13.1 (engine 0.1.59), ISTA 2.00, one card, dspark on | 262,144 | 160,062 | correct | 70.7 s | 89.7 |
| Strata 0.2.13.1 (engine 0.1.59), ISTA 2.00, two cards, dspark on | 524,288 | 320,052 | correct | 190.3 s | 72.8 |
| NInfer 2026-12-03.2, WaveCut IQ1_M 1.75, one card, bf16 KV | 524,288 | 320,052 | correct | 166.1 s | 98.7 |

- Two cards fit both sizes with all 15,744 experts in VRAM; one card fits 256k with 10,101 of 15,744 experts in VRAM and 5,643 on the CPU lane; the three Strata loads were ready in 65.2-65.3 s and the NInfer bf16 load in 45.1 s
- NInfer refuses `--kv-dtype int8` for DeepSeek-V4.1 at startup (bf16 only: the release keeps its attention caches in FP8/FP4 codes); the bf16 retry C5b loaded and retrieved the key
- Strata's engine 0.1.59 ignores `--kv` for DeepSeek: the started lines carry no `--kv` and the launcher state JSONs no `kv` argument, so C4's 512k fit must not be credited to `q4_0`
- The first-pass probes used `max_tokens` 32 and returned empty answers; the retry at 1024 returned every key, one request per configuration, with no repeats
- Every launched trial ran with outside load above the 2-core gate (5.0-7.2 outside cores of 64), and C4's passkey request averaged 21.5 and peaked at 56.2 outside cores; the first-token waits are lower bounds under that contention (report 26:14,137)

DeepSeek V4.1 Flash-1017 serving, max / mean tok/s; 763B MoE, 16B active; every row from [DeepSeek V4.1 Flash-1017](references/recipes/models/deepseek-v41-flash-1017.md), Setups 1 to 11; source column names the evidence report:

| stack, cards, split | build | single stream 512 | aggregate at 32, 256 | aggregate at 32, 512 | half-rate (c, tokens) | VRAM MiB | source |
|---|---|---|---|---|---|---|---|
| llama.cpp, PRO 6000, `--n-cpu-moe 30` | UD-Q4_K_XL (MXFP4 experts) | - | 54.7 / 54.1 | - | - | 79,621 | report 05, 2026-12-03 |
| llama.cpp, PRO 6000, `--n-cpu-moe 20` | 2.25 | 27.4 / 25.3 | 109.8 / 109.0 | 83.1 / 82.6 | (4, 256), (2, 512) | 80,775 | reports 08, 09 (2026-12-03), 19 (512, 2026-12-04) |
| llama.cpp, PRO 6000, `--n-cpu-moe 15` | 2.00 | 33.2 / 32.7 | 115.9 / 115.1 | 101.7 / 99.1 | (4, 256), (4, 512) | 90,146 | report 10, 2026-12-04 |
| llama.cpp v1.1.1 (b12977), PRO 6000, `--n-cpu-moe 20` | 2.25 | 28.0 / 26.8 | - | 92.2 / 91.1 | (4, 512) | 80,776 | E31-H118, 2026-12-05 |
| llama.cpp v1.1.1 (b12977), PRO 6000, `--n-cpu-moe 15` | 2.00 | 33.5 / 33.0 | - | 97.0 / 95.1 (rerun with no external loops) | (2, 512) | 90,130 | E31-H118, 2026-12-05 |
| ik_llama.cpp 4c44dea7 (build 5380), PRO 6000, experts of layers 0-14 on the CPU, 32 slots | 2.00 | - | - | - | - | 97,400 (110,376 requested) | E31-H119, 2026-12-05 |
| ik_llama.cpp 4c44dea7 (build 5380), PRO 6000, experts of layers 0-19 on the CPU, 32 slots | 2.25 | - | - | - | - | 97,420; layers 0-20 97,428 (100,380 / 96,910 requested) | E31-H119, 2026-12-05 |
| llama.cpp, PRO 6000 + PRO 5000, `-ts 96,72 --n-cpu-moe 6 -t 16` | 2.25 | 39.3 / 35.7 | 179.1 / 159.4 | 141.4 / 140.6 | (2, 256), (4, 512) | 69,596 + 70,395 | reports 18, 19, 2026-12-04 |
| Strata 0.2.13, PRO 6000 | 2.25 | 62.3 / 54.0 | 51.5 / 45.5 | 67.7 / 66.7 | (4, 256), (4, 512) | 96,246 | reports 11, 19, 2026-12-04 |
| Strata 0.2.13, PRO 6000 | 2.00 | 61.4 / 59.2 | 68.6 / 64.0 | 70.7 / 70.4 | (2, 256), (4, 512) | 96,242 | report 20, 2026-12-04 |
| NInfer 2026-12-03.2 (5e19e3d5), PRO 6000, `--expert-residency host --expert-host-mib 109260`, 32 lanes, no drafter | WaveCut IQ1_M (IQ4_NL Engram) | 32.5 / 31.4 | - | 297.1 / 280.9 | (8, 512) | 71,634 | E31-H120, report 23, 2026-12-05 |
| NInfer + embedded DSpark drafter, PRO 6000, `--spec dspark --draft-tokens 3`, 8 lanes | WaveCut IQ1_M (IQ4_NL Engram) | 51.6 / 50.8 | - | 175.0 / 171.0 (24 of 189 requests failed, all at level 32, HTTP 429) | (1, 512) | 58,972 | E31-H120, report 23, 2026-12-05 |
| llama.cpp + DSpark drafter on the same card, `--n-cpu-moe 20` | 2.25 | 29.6 / 28.5 (dedicated run) | 68.8 / 68.5 | - | (2, 256) | 89,452 | report 22, 2026-12-04 |
| llama.cpp + DSpark drafter on the PRO 5000, `--n-cpu-moe 15` | 2.00 | 24.3 / 24.0 (dedicated run) | 89.9 / 89.4 | - | (2, 256) | 90,834 + 9,443 | report 21, 2026-12-04 |

DeepSeek V4.1 working comfort, mean tok/s unless marked; ranking criterion set on 2026-12-05 - one user reads the single-stream mean at 512 tokens toward the 100 tok/s target, multi-user the per-request mean at 4 / 8, the first-token wait at 8 and the aggregate maximum at 32, all at 512 tokens; every served build answers 60/60 on the fixed 60-item set against the hosted 60/60 (report 27), so bit width alone never rules a build out; recipe [DeepSeek V4.1 Flash-1017](references/recipes/models/deepseek-v41-flash-1017.md), Setups 1 to 25:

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

DeepSeek V4.1 publisher quality per build, from the ISTA-DASLab model card (read 2026-12-05, reasoning effort 50, harness not stated, not measured here); recipe [DeepSeek V4.1 Flash-1017](references/recipes/models/deepseek-v41-flash-1017.md), Model - Published quality:

| variant | bpw | AIME25 | GPQA-D | LCB v6 | task average | recovery | card note |
|---|---|---|---|---|---|---|---|
| base (FP8 / FP4) | n/a | 100.00 | 90.91 | 89.71 | 93.54 | 100.0% | - |
| GSQ-RCO IQ1_M | 1.75 | 100.00 | 88.38 | 88.57 | 92.32 | 98.7% | smallest |
| GSQ-RCO IQ2_XXS | 2.00 | 100.00 | 90.91 | 89.71 | 93.54 | 100.0% | recommended; closest to the base model |
| GSQ-RCO IQ2_XS | 2.25 | 100.00 | 90.40 | 89.71 | 93.37 | 99.8% | - |

Unsloth disputes the IQ2_XXS figures (AIME25 about 95.2, task average 83.68); the NInfer rows used WaveCut's repack, not ISTA's GGUF file, so whether the IQ1_M figures carry over is unchecked.

DeepSeek V4.1 Flash leads Qwen3.8-Flash-Next on the public full-precision averages - AA Intelligence Index v5.0.2 32 against 28, with GLM-5.3 tying at 32, and LiveBench Overall 81.11 against 76.19 (E31-H143, `reports/research/public-benchmarks/model-choice-2026-12-06.md`, 2026-12-06). On the fixed 60-item set the served DeepSeek builds and Qwen each answer 60/60 (report 28), so the set shows no quality lead in either direction, and the reference's 100 percent ceiling cannot resolve drops under about 5 points. Tie rule (Star Colonel, 2026-12-07): a tie on the fixed local set is broken by the public full-precision lead, so DeepSeek V4.1 Flash stays the served model (ACC-DSV-27 closed on it).

## This workstation (context)

Three GPUs, PCI_BUS_ID order: idx 0 = RTX PRO 4000 Blackwell (24 GB, sm_120), idx 1 = RTX PRO 6000 Blackwell Max-Q (96 GB, sm_120), idx 2 = RTX PRO 5000 72GB Blackwell (72 GB, sm_120, drives Windows display, ~0.9 GB used idle; replaced RTX 5000 Ada sm_89 32 GB by 2026-10-16 - Ada rows in recipes measured on old card). Host: Threadripper PRO 7975WX 32 cores, 503 GiB RAM. Blackwell needs `cu128`+ torch wheels; sm_120 5th-gen tensor cores first-class for NVFP4/MXFP8. No GPU P2P between cards (WSL2 - NCCL falls back to host SHM), multi-GPU = capacity pooling only. Host: Docker-on-WSL2, no system compiler - TensorRT-LLM deadlocks in MPI_Init, MLC-LLM wheels broken; vLLM/llama.cpp/SGLang work. Host driver 621.14 (the 2026-12-03 measurements ran under 616.92; report 12); on 596.72 prefix-cache hits on Mamba-state model returned garbage (DEF-ENV-11). WSL2 `nvidia-smi` memory.used mixes host-side reservation with allocations held outside this distro: card reading 76.8 GiB free still allocated 92 GiB (E30-H106) - trust `cudaMemGetInfo` from fresh process; launch ~90 GiB load only when card reads under 1 GiB used (WDDM evicts co-tenant instead of refusing, engine then fails staging check). PRO 6000 Max-Q hits 300 W limit at 82-87 C, software thermal slowdown at 91 C under an hour of decode - long-run throughput not comparable with cool card.

## References

- [references/quantized-inference-sota.md](references/quantized-inference-sota.md) - full cross-model design: chooser, rules by regime, mechanism, performance tables, limits, FAQ; open when a recipe needs evidence or an unlisted regime comes up
- [references/experiments/quantized-inference-experiments.md](references/experiments/quantized-inference-experiments.md) - canonical experiments log E01-E31, each hypothesis with prediction, result and verdict; open to check whether an idea was already tested
- [references/recipes/README.md](references/recipes/README.md) - index of the 14 model recipes, the 4 shared recipes, the template and the old r0-r15 id map; open to find a recipe by model or resolve an old id
- [scripts/](scripts/) - launcher scripts for Claude Code on a local model, one per model (`claude-qwen38.sh`, built from the Claude Code launcher recipe); new model: fill the shared template
- `[recipe] eagle3 head training and wiring.md` - train and wire an EAGLE-3 speculator head for a new target model; open when the target has no published head
- `[paper digest] *.md` - one-page digests of quantization and speculation literature behind the hypotheses (AWQ, GPTQ, NVFP4, MX formats, EAGLE-1/2/3, Medusa, speculative sampling, SageAttention, TorchInductor, FreeToken MoE serving); open for the theory behind a recipe
