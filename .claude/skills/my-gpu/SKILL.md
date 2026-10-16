---
name: my-gpu
description: GPU/CUDA quirks and benchmarked fast-inference recipes for the lab's multi-GPU WSL2 workstation (RTX PRO 4000/5000/6000 Blackwell): GPU device ordering, Blackwell torch wheels, CUDA-assert subprocess isolation, ModernBERT compile hangs, HF Hub download stalls, WSL2 VRAM and driver traps, plus proven recipes for decoders (vLLM NVFP4/fp8/int4, llama.cpp Q4, llama-server, prefix caching), MoE serving (gpt-oss-120b one-card, expert offload, Qwen3.8-Flash-Next 180B at 262k context on Strata, FreeToken or vLLM), dual-card capacity pooling (no P2P under WSL2), speculative decoding (EAGLE-3, MTP), encoders (torch.compile + MXFP8/int8-dynamic, flex_attention, AOTI .pt2) and NLI entailers. Use when running or speeding up transformer inference on GPU, quantizing a model, choosing a serving stack, serving MoE or > 96 GB models, running Claude Code on a local model, selecting among multiple GPUs, or debugging CUDA device-side asserts, model-load hangs, flaky downloads, weight storage, or reasoning loops in agent replies.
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

Quirks + benchmarked recipes, 112-hypothesis / 30-round quantized-inference study on this workstation. Quirks first (bite before any benchmark), recipes per model class after. Evidence: [references/quantized-inference-sota.md](references/quantized-inference-sota.md) (design), [references/experiments/quantized-inference-experiments.md](references/experiments/quantized-inference-experiments.md) (every hypothesis + verdict).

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

## Recipe - language models (decoders)

Serve, never HF transformers - vLLM bf16 alone 4x best compiled HF decode path; fused low-bit kernels torch lacks on sm_120 live in serving stacks (E28 proved at source level: correct hand-built Marlin still loses outside engine). Batching first-order (30x), quant second-order (1.2-2.8x) - they stack.

- **Serving throughput** - vLLM + NVFP4 checkpoint where one exists: 12,528 tok/s b128 (Qwen3-8B, PRO 6000, 1.34x GPTQ-int4); WSL: set `VLLM_WSL2_ENABLE_PIN_MEMORY=1` or NVFP4 fails with "UVA is not available"
- **No NVFP4 checkpoint** - vLLM fp8 on the fly (`quantization="fp8"`, +71-81% batched) or AWQ/GPTQ-int4 (bs=1 +26-33% at 0.5B, 2.8x at 7B)
- **Single-stream / local** - llama.cpp Q4_K_M: 7B 213 tok/s PRO 6000 (2.27x fp16); bs=1 decode stack-agnostic (vLLM 224 ≈ llama.cpp 213-226) - pick stack for ops, quant for bytes
- **Small-team endpoint** - `llama-server --parallel 8-32 -fa 1 --cache-type-k q8_0 --cache-type-v q8_0`: 70-78% of engine throughput (count total tokens, not gen-only), KV q8 costs 4-6% for half KV; slot scaling monotone on PRO 6000 at 7B (p8 496, p16 831, p32 1,140 gen tok/s); 24 GB PRO 4000 serves 16 users at 37 tok/s each (505 aggregate); vLLM ~8x slots at high concurrency
- **Shared-prefix serving** - keep vLLM automatic prefix caching on (default): 4.26x wall-clock, 12.5x lower TTFT at hit-fraction 0.925 (E26-H92); never benchmark cached workload against cold baseline
- **fp8 KV cache capacity-only** - `kv_cache_dtype="fp8"` = 1.99x KV room, only +1.2-3.0% throughput, garbled every sample on fp8-dynamic 72B checkpoint (E26-H91) - context-length lever with per-checkpoint quality gate
- **72B on 96 GB card** - interactive: llama.cpp Q4_K_M 28.5 tok/s bs=1 (beats vLLM fp8 19.2 - 4-bit moves fewer bytes); serving: vLLM FP8-dynamic 275 tok/s b16, or llama-server p8 slots 56 tok/s aggregate (8.8 per stream); fp16 does not fit - quant is capacity enabler
- **Speculative decoding - law** - pays in exactly two cases: trained head (vLLM EAGLE-3: 2.11x prose bs=1, E25-H86) or verbatim-copy output (generic 0.5B draft, gate p-min 0, draft isolated on second card: 1.55-1.72x single-stream / 1.21x p8, E29-H105; ngram 3.7-5x single-stream but collapses under batching). Prose with generic drafts structurally closed: best stacked 0.61x, full gate x length x sampling frontier tops at 0.54x, CPU-side fixes flat (E29-H102/103/104)
- **Toolchain on bare WSL host** - one persistent conda-forge env `~/.cache/conda/envs/cudabuild` (CUDA 13.2 pinned to vLLM 0.31.0 venv runtime 13.2.75, gcc 13; pyinc dir `~/.cache/pyinc`; `~/.conda` and `~/venvs` lost in container rebuild, `~/.cache` survived) exported as `CUDA_HOME`, headers via `CPATH`, libraries via `LIBRARY_PATH`; pip CUDA tree fails FlashInfer link (no `lib64`, no unversioned `libcudart.so`) and pairs mismatched nvcc and headers (E30); recipes [r0](references/recipes/r0-toolchain-env.md) (vLLM JIT) and [r9](references/recipes/r9-llamacpp-build-recipe.md) (llama.cpp build) - trap: broad `CPATH` breaks conda-gcc glibc, use narrow pyinc symlink dir; first start of NVFP4 MoE pays ~6 min FlashInfer fused-MoE JIT, cached after

## Recipe - MoE decoders

Decode bills only active experts: 30B-A3B decodes 4.6x dense 32B at matched file bytes (~2.15x routed-expert scatter tax); batching-first law transfers unchanged (MoE b128/b1 52.7x ≈ dense 51.9x). MoE = capacity-class winner (E24).

- **120B on one 96 GB card** - gpt-oss-120b native MXFP4, 60.6 GB resident: 242 tok/s bs=1 (8.5x dense 72B), 387 aggregate p8 (llama.cpp); vLLM serves class via MARLIN mxfp4 path on sm_120 (248.5 bs=1, 8,232 b64)
- **sm_120 vLLM MoE fp8 env** - `VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0`; DeepGEMM raises "Unknown SF transformation" on this arch
- **24 GB card, expert spill** - llama.cpp `--n-cpu-moe`: full offload 24.3 tok/s, best point 32.4 at ncmoe=24 (21.9 GB resident); GPU spill ≤ ~90% VRAM - oversubscription hits VMM-thrash cliff (0.36 tok/s, E24-H83)
- **Never dual-card MoE** - TP-2 and EP-2 both ~0.5x single 96 GB card; EP-2 0.961x plain TP-2 (E24-H85)
- **180B hybrid MoE, Star Colonel's recommendation: FreeToken (Qwen3.8-Flash-Next NVFP4)** - FreeToken nightly commit e0886ccfb, support merged upstream, no patch; `--moe-strategy offload --moe-cache-auto --kv-reserve-tokens 262144 --ple-backend disk`: all 24,576 routed experts in GPU cache, n-gram table read from checkpoint files, KV 363,712 tokens (1.39 full-window requests); bs=1 decode 87.2 tok/s, first token 1.23-2.08 s, 8.7% below vLLM MTP 3 (95.5 same session) - no speculative decoding for this model (issue #421); DeepSeek Harness agent trial reward 1 at up to 118,727 tokens context, same trial on vLLM MTP 3 reward 0, one trial per engine (E30-H110/H111/H112); recipe [r11](references/recipes/r11-qwen38-flash-next-freetoken.md)
- **FreeToken operating window and traps** - `--moe-strategy fused` refused for NVFP4 experts; serving 121 s after launch, first request after start 114 s; 63.3 GiB expert banks also held in host RAM; agent trial decode median 86.2 tok/s below 50,000 tokens context, 48.2 at 50,000-100,000, 57.4 above 100,000, 98.4% of prompt tokens from radix cache; `/metrics` 404 - readiness `/health`, counters `/v1/stats`; `--tool-call-parser auto` selects `qwen3_coder`, `--reasoning-parser auto` selects `qwen3`; free card only; not measured: outputs past 4,096 tokens, long-prompt prefill, `--ple-backend pinned`, concurrency above 1
- **180B hybrid MoE, vLLM option (Qwen3.8-Flash-Next NVFP4, fastest bs=1), current** - vLLM 0.31.0, no patch: merged PR 54371 keeps 47.68 GiB n-gram table in pinned host RAM (`--engram-config '{"cpu_offload": true}'`, needs `VLLM_WSL2_ENABLE_PIN_MEMORY=1`); MTP 3 + utilization 0.95: 79.45 GiB weights, KV 298,985 tokens (1.14 full-window), one smoke run bs=1 101.6 tok/s, first token 0.32 s (not benchmark); first start 884 s (weights 349 s, FlashInfer JIT ~6 min); offline needs `--revision 7b719225242aacd3dbd3f9407468c2ee9a9d2594` plus `"revision"` inside `--speculative-config` (hash download writes no `refs/main`, `LocalEntryNotFoundError`); `VLLM_PLE_MMAP*` gone; launcher `tmp/qwen38/serve_vllm_v031.sh`; recipe [r10](references/recipes/r10-qwen38-flash-next-vllm.md)
- **180B hybrid MoE, vLLM option, E30 measurements** - vLLM nightly 0.28.1rc1.dev284 + PR 54129 (closed unmerged 2026-09-26; `VLLM_PLE_MMAP=1 VLLM_PLE_MMAP_READAHEAD=8192`) read 47.68 GiB n-gram embedding table from NVMe; MTP speculation (3 draft tokens, `--gpu-memory-utilization 0.95`): 79.43 GiB resident, KV for 293,317 tokens (1.12 full-window requests), bs=1 decode 89.3 tok/s median (1.34x the 66.5 without MTP), first token 0.23-0.25 s (E30-H107/108/109); recipe [r10](references/recipes/r10-qwen38-flash-next-vllm.md)
- **Qwen3.8 vLLM operating window** - MTP acceptance by draft position 0.66-0.79 / 0.43-0.57 / 0.23-0.41 at temperature 0; without MTP 16,384-token output averages 47.5 tok/s (~46 from token 5k on); 9,170-token prompt prefills 7.97 s cold, 2.20 s prefix-cached; agent workloads with 60-100k tokens context decode 52-86 tok/s, acceptance down to 0.34-0.40, replies there lose track of tool results or loop - vLLM agent trials on driver 616.92: 0 passes in 3 (FreeToken trial passed, E30-H112)
- **Qwen3.8 traps** - keep checkpoint sampling (temperature 1.0, top_p 0.95, top_k 20; greedy never leaves reasoning block); host driver 616.92 or later (596.72 corrupted cached Mamba states on prefix hits, DEF-ENV-11); one card only (pipeline parallelism raises `NotImplementedError` with `ple_layer_ids`); free card only (co-tenant VRAM evicted, then staging check fails at 0.0 GiB free); MTP needs utilization 0.95 (0.93 fails at startup); on old nightly path verify every PR 54129 hunk applied (silent reject allocates table densely, dies with 95.37 GiB OOM)
- **Claude Code on local model - one launcher script per model** - Strata and vLLM 0.31.0 serve Anthropic Messages API (`/v1/messages`) by default, no proxy; launcher `scripts/claude-<model>.sh` sets connection variables, ends `exec claude "$@"` (all args pass through), starts no server; general recipe [r12](references/recipes/r12-claude-code-local-model.md) holds template with placeholders; Qwen3.8 instance [scripts/claude-qwen38.sh](scripts/claude-qwen38.sh), full text also in r10 and r13 heredoc blocks (rebuild with them); run `~/.claude/skills/my-gpu/scripts/claude-qwen38.sh [claude args]`; values by rule: `ANTHROPIC_BASE_URL` = server root, not `/v1` (default Strata `http://127.0.0.1:8012`, `QWEN38_BASE_URL=http://127.0.0.1:8011` for vLLM); `ANTHROPIC_AUTH_TOKEN` dummy + unset `ANTHROPIC_API_KEY CLAUDE_CODE_OAUTH_TOKEN` (else claude sends own credentials to local endpoint); every alias (`ANTHROPIC_MODEL`, `ANTHROPIC_DEFAULT_{OPUS,SONNET,HAIKU}_MODEL`, `CLAUDE_CODE_SUBAGENT_MODEL`) = served name + `[1m]` (`qwen38-flash-next[1m]`; claude strips suffix before request, verified by capture; vLLM rejects other names); `CLAUDE_CODE_AUTO_COMPACT_WINDOW` = server context - 32,768 (`229376`; Claude Code compacts at min of setting and model max window, `[1m]` lifts 200,000 assumption); `CLAUDE_CODE_EFFORT_LEVEL` = highest effort chat template accepts (`xhigh`; Qwen3.8 template accepts `xhigh`/`medium`/`low` only, `max`/`high` raise "Unexpected reasoning effort" on vLLM, Strata maps both to `xhigh`); on Strata: fib task 4 turns 26.6 s, one-word reply 7.8 s; full `~/.claude` setup adds 63-73k input tokens per request; nested launch from inside Claude Code needs `env -u CLAUDECODE -u CLAUDE_CODE_SESSION_ID -u CLAUDE_CODE_MESSAGING_SOCKET ...` (list in r12); agent quality not re-tested; recipe [r12](references/recipes/r12-claude-code-local-model.md)
- **180B hybrid MoE, Strata option, serving Claude Code (fastest bs=1)** - Strata v0.1.44.1 (github.com/Niko1221/Strata, commit 296b59d2), 3.5-bit GGUF IQ3_S, PRO 6000 alone: install `./setup.sh --yes --family qwen --model IQ3_S --gpu 1 --port 8012 --context 262144 --data-dir /home/lab/.cache/strata-data --no-start`, serve `tmp/strata/run-iq3_s.sh`; all 24,576 experts in VRAM (46.84 GiB), MTP draft `--spec 4`, int8 KV for 262,144 tokens, 58,456 MiB used; bench.sh medians (temperature 0): decode 187.1 tok/s, first token 0.20 s, fresh 16K prompt read 5,871.5 tok/s, agent-session decode 180.9 tok/s; serving 155 s after launch; default target of r12 launcher (any model name accepted): fib task 4 turns 26.6 s; plain launcher run first 73,006-token prompt read 17.1 s; port 8012 because native, not Docker; setup downloads without HF token (single `urllib` connection, ~23 MB/s); WSL "pins only about 1 GB" warning wrong here (46.84 GiB arena pinned); IQ3_S quality against NVFP4 not measured; recipe [r13](references/recipes/r13-qwen38-flash-next-strata.md)

## Recipe - beyond one card (capacity pooling)

WSL2 has no GPU P2P - NCCL stages through host SHM (busbw 25.8 GB/s, 74 us latency floor). Pool two Blackwell cards for capacity, never speed (E23/E24).

- **GGUF > 96 GB** - llama.cpp `--split-mode layer -ts 82/18`: Mistral-Large 123B Q6_K (100.6 GB) at 11.2 tok/s bs=1, ceiling pooled ~120 GB (E23-H77); llama-bench wants `-ts 82/18` (slash) - commas mean separate sweep configs
- **High-concurrency 72B** - vLLM PP-2 with `VLLM_PP_LAYER_PARTITION="64,16"`: 448 tok/s b32 / 832 b64 vs 275 solo record; b16 slower than solo (227.9) - stay single-card below b32 (E23-H78)
- **Replication only lossless speed mode** - DP-2 (one server per card) = 0.98x matched solo sum, +31% over big card alone (E23-H76)
- **Speed parallelism dead** - TP-2 0.5-0.6x solo, EP-2 0.96x TP-2; SHM latency floor is wall, not bandwidth (E23-H74/75)
- **Dual-card vLLM env (WSL2)** - `NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0` + `/dev/shm` ≥ 4G, on top of pin-memory flag

## Recipe - encoders (embeddings)

Quant never faster eager (int8-dynamic 0.07x bf16); `torch.compile` fuses dequant into GEMM, flips it. Fixed input shapes mandatory - dynamic batch/seq recompiles, erases win.

- **Always** - `torch.compile` + `attn_implementation="sdpa"` on bf16: ~2.1-2.5x eager, every card, no accuracy cost; single highest-value change
- **bf16 bonus** - plain `mode="max-autotune"` adds +8.2% on bf16 (old sm_120 blocklist stale, E25-H89); keep off quant paths - no gain, TRITON backend gate breaks MXFP8
- **PRO 6000 record** - + torchao MXFP8 (`MXDynamicActivationMXWeightConfig`): 771k tok/s mmBERT b32 s256 (+19% over int8-dyn), cosine 0.970
- **Fidelity-conservative / PRO 4000** - + int8-dynamic (`Int8DynamicActivationInt8WeightConfig`): 748k on P6, cosine 0.998
- **Operating point** - quant win is batch window, not constant: int8-dyn ÷ compiled bf16 runs b4 0.30x, b8 0.99x, b16 1.09x, b32 1.21x, b64 1.18x, b128 1.05x - size batch into b8-b64, peak b32; window invariant across models and cards (E25-H90: bge/P6 peak b32, mmBERT/P4 peak b16)
- **≥ ~280M params** - fp8-dynamic beats int8-dynamic from ~280M up (1.18x at 278M probe, E27-H98; 1.33x compiled bf16 at 560M, lowest VRAM)
- **Long sequences (s1024+)** - bf16 + flex_attention + compile: 701,553 tok/s = 1.48x sdpa (E26-H95); quant does not stack on flex (int8 0.951x) - ship pure bf16
- **bs=1 latency** - int8-dynamic + `compile(mode="reduce-overhead")`: 1.0 ms vs 3.98 ms bf16
- **Ada (sm_89)** - quant adds 0%; stop at bf16 + sdpa + compile (fp16 +18% there, free)
- **Card-dependence** - NVFP4 1.43x int8-dyn on PRO 4000 but 0.70x on PRO 6000; fp4 breaks fidelity floor (cosine 0.89) - task-check before shipping; MXFP4 hard-gated to B200/B300
- **No-warmup serving** - AOTInductor `.pt2` package (`torch.export` + `aoti_compile_and_package`): 746,872 tok/s, zero JIT warmup, 9.8 s cold load (E26-H94) - displaces TRT fp16 engine (672k); TRT int8 QDQ fidelity kill (cosine 0.764, E27-H96)
- **Traps** - eager quant (always), int8-weight-only + compile (0.03x), SageAttention below multi-k contexts or behind masked/sliding-window models, MXFP8 on XLM-R-style encoders (needs `to_mx` contiguity shim, gains only +1.46% over fp8-dynamic - E27-H97)

## Recipe - entailers (NLI cross-encoders)

Architecture beats size: mDeBERTa disentangled attention attention-heavy, linear-layer quant has nothing to accelerate (E09: int8-dynamic 1.00x, fp8-dynamic 0.31x bf16).

- **Ship** - bf16 + sdpa + `torch.compile`; skip quant on DeBERTa-family entailers entirely
- **Ada** - fp16 instead of bf16 (+18%)
- **Batch pairs** - NLI is throughput workload; size batch to card, fixed shapes for compile
- **3-label handling** - `id2label` for entailment index, softmax over 3 logits (see model-loading quirks)
- **Quantize only for memory** - weight-only int8 cuts weights to ~0.73x at throughput parity; never for speed

## Benchmarks (SOTA tables)

Measured configuration space behind recipes - compare options recipes did not pick.

Encoder, mmBERT-150M, b32 s256, PRO 6000, tokens/s:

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

Decoder cross-stack, bs=1 decode / batched aggregate, tok/s:

| stack + method | 0.5B (PRO 4000) | 7B (PRO 4000) | 7B (PRO 6000) | 72B (PRO 6000) |
|---|---|---|---|---|
| HF bf16 + compile | 95 / - | - | - | does not fit |
| vLLM bf16 | 373 / 11,790 (b64) | 41 / 1,167 (b32) | - | does not fit |
| vLLM fp8 | 453 / 20,125 | 72 / 2,109 | - | 19.2 / 275 (b16, fp8-dyn ckpt) |
| vLLM GPTQ-int4 | 470 / 18,452 | 116 / 2,786 | - | 17.9 / 255 (int8 ckpt) |
| vLLM AWQ-int4 | **495** / 18,848 | - | - | - |
| llama.cpp Q4_K_M | 584 / - | 110 / - | 213 / 3,317 (B32) | - |
| llama.cpp F16 | 376 / - | 41 / - | 94 / 1,192 (B16) | does not fit |

Serving layer on engines (7B-class, PRO 6000): vLLM NVFP4 12,528 tok/s b128 > vLLM GPTQ-int4 9,355 > llama-server 1,140 gen tok/s p32.

Capacity class (PRO 6000): gpt-oss-120b MoE MXFP4 242 bs=1 / 387 p8 > Qwen3.8-Flash-Next 180B NVFP4 at 262k window: vLLM 89.3 bs=1 with MTP / 66.5 without, FreeToken 87.2 without speculation > dense 72B Q4_K_M 28.5 bs=1 / fp8 275 b16 > 123B Q6_K dual-card layer split 11.2 bs=1; dual-card 72B PP-2 832 tok/s at b64.

## This workstation (context)

Three GPUs, PCI_BUS_ID order: idx 0 = RTX PRO 4000 Blackwell (24 GB, sm_120), idx 1 = RTX PRO 6000 Blackwell Max-Q (96 GB, sm_120), idx 2 = RTX PRO 5000 72GB Blackwell (72 GB, sm_120, drives Windows display, ~0.9 GB used idle; replaced RTX 5000 Ada sm_89 32 GB by 2026-10-16 - Ada rows in recipes measured on old card). Host: Threadripper PRO 7975WX 32 cores. Blackwell needs `cu128`+ torch wheels; sm_120 5th-gen tensor cores first-class for NVFP4/MXFP8. No GPU P2P between cards (WSL2 - NCCL falls back to host SHM), multi-GPU = capacity pooling only. Host: Docker-on-WSL2, no system compiler - TensorRT-LLM deadlocks in MPI_Init, MLC-LLM wheels broken; vLLM/llama.cpp/SGLang work. Host driver 616.92 since 2026-09-14; on 596.72 prefix-cache hits on Mamba-state model returned garbage (DEF-ENV-11). WSL2 `nvidia-smi` memory.used mixes host-side reservation with allocations held outside this distro: card reading 76.8 GiB free still allocated 92 GiB (E30-H106) - trust `cudaMemGetInfo` from fresh process; launch ~90 GiB load only when card reads under 1 GiB used (WDDM evicts co-tenant instead of refusing, engine then fails staging check). PRO 6000 Max-Q hits 300 W limit at 82-87 C, software thermal slowdown at 91 C under an hour of decode - long-run throughput not comparable with cool card.

## References

- [references/quantized-inference-sota.md](references/quantized-inference-sota.md) - full SOTA design: per-regime pipeline, mechanism (roofline math), performance tables, toolchain FAQ; open when recipe needs evidence or unlisted regime comes up
- [references/experiments/quantized-inference-experiments.md](references/experiments/quantized-inference-experiments.md) - canonical experiments log, 112 hypotheses / 30 rounds, each with prediction, result, verdict; open to check whether idea already tested (speculation, SageAttention, BitBLAS, MLC, exllamav3, GPTQModel, ik_llama.cpp, TP/PP/EP, MoE offload, Qwen3.8-Flash-Next load gate, footprint and FreeToken engine all have recorded verdicts)
- [references/recipes/](references/recipes/README.md) - r0-r13 standalone copy-paste recipes for winning configurations (verbatim incantations, operating points, portability notes); open when deploying recipe, not choosing - r0 toolchain env, r1-r3 encoders, r4-r5 decoder serving, r6 MoE, r7 dual-card, r8 speculation, r9 llama.cpp source build, r10 Qwen3.8-Flash-Next on vLLM at 262k context, r11 same model on FreeToken (recommended), r12 Claude Code against a local model, r13 same model on Strata serving Claude Code (fastest)
- [scripts/](scripts/) - launcher scripts for Claude Code on a local model, one per model (`claude-qwen38.sh`, built from r13/r10 block); new model: fill r12 template
- `[recipe] eagle3 head training and wiring.md` - train and wire EAGLE-3 speculator head for new target model; open when target has no published head
- `[paper digest] *.md` - one-page digests of quantization / speculation literature behind hypotheses (AWQ, GPTQ, NVFP4, MX formats, EAGLE-1/2/3, Medusa, speculative sampling, SageAttention, TorchInductor, FreeToken MoE serving); open for theory behind recipe
