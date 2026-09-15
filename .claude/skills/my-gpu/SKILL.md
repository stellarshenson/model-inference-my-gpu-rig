---
name: my-gpu
description: GPU/CUDA quirks and benchmarked fast-inference recipes for the lab's multi-GPU WSL2 workstation (RTX PRO 4000/6000 Blackwell sm_120, RTX 5000 Ada sm_89): GPU device ordering, Blackwell torch wheels, CUDA-assert subprocess isolation, ModernBERT compile hangs, HF Hub download stalls, WSL2 VRAM and driver traps, plus proven recipes for decoders (vLLM NVFP4/fp8/int4, llama.cpp Q4, llama-server, prefix caching), MoE serving (gpt-oss-120b one-card, expert offload, Qwen3.8-Flash-Next 180B at 262k context with its embedding table on NVMe), dual-card capacity pooling (no P2P under WSL2), speculative decoding (EAGLE-3, MTP), encoders (torch.compile + MXFP8/int8-dynamic, flex_attention, AOTI .pt2) and NLI entailers. Use when running or speeding up transformer inference on GPU, quantizing a model, choosing a serving stack, serving MoE or > 96 GB models, selecting among multiple GPUs, or debugging CUDA device-side asserts, model-load hangs, flaky downloads, weight storage, or reasoning loops in agent replies.
---

# GPU / CUDA / Fast Inference

Hard-won quirks plus benchmarked recipes from a 109-hypothesis, 30-round quantized-inference study on this workstation. Quirks first (they bite before any benchmark runs), recipes per model class after. Evidence: [references/quantized-inference-sota.md](references/quantized-inference-sota.md) (design), [references/experiments/quantized-inference-experiments.md](references/experiments/quantized-inference-experiments.md) (every hypothesis with verdict).

## GPU selection

CUDA's default device order is **not** `nvidia-smi`'s order, so `CUDA_VISIBLE_DEVICES=2` can select the wrong card.

- **Align the order** - set `CUDA_DEVICE_ORDER=PCI_BUS_ID` so CUDA indices match `nvidia-smi`
- **Set before importing torch** - both env vars must be set before `import torch` (or the module that imports it)
- **llama.cpp too** - it enumerates GPUs fastest-first; pin with the same env var
- **Verify the real card** - `torch.cuda.get_device_name(0)` + `get_device_capability(0)` + `total_memory`; do not trust the index alone
- **Confirm it actually runs** - on new architectures `torch.cuda.is_available()` is not enough; run a real op: `x=torch.randn(2048,2048,device="cuda"); (x@x).sum(); torch.cuda.synchronize()`

```python
import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"   # now matches nvidia-smi index 1
import torch
```

## torch wheel for new architectures

- **Blackwell (sm_120)** needs torch built for CUDA 12.8+ (`cu128`/`cu129`/`cu130`); older wheels lack `sm_120` kernels and fail at first kernel launch
- **Ada (sm_89)** works on `cu124`+ - the compatibility fallback if a Blackwell wheel is troublesome
- **Let uv pick the wheel** - `UV_TORCH_BACKEND=auto uv pip install torch` (or `--torch-backend=auto`) selects the right CUDA build from the driver
- **Disk-full during uv installs corrupts venvs silently** - dist-info survives without files (`__version__` missing, "unknown location" imports); fix per package with `uv pip install --reinstall <pkg>`

## A CUDA device-side assert poisons the whole process

The single most important rule for multi-model runs.

- A CUDA assert (`index out of bounds`, device-side assert) **corrupts the CUDA context** - every subsequent GPU op in that process fails, even unrelated ones
- A per-model `try/except` does **not** recover it - the context is dead
- **Isolate each model in its own subprocess** so one crash/hang can't take down the rest; the parent collects results from disk
- `CUDA_LAUNCH_BLOCKING=1` makes CUDA errors synchronous so the traceback points at the real line

```python
# orchestrator: one subprocess per model, results written to disk
subprocess.run([sys.executable, "-m", "pkg.score_one", model_name],
               env={**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                    "CUDA_VISIBLE_DEVICES": "1", "HF_HUB_OFFLINE": "1"},
               capture_output=True, text=True)
```

## Custom-architecture models can crash on new torch

Models shipped with `trust_remote_code` (e.g. the gte "new" architecture) carry custom CUDA kernels (unpadding / memory-efficient attention) that can throw a device-side assert on a new torch / Blackwell.

- **First try disabling the fast path** via config flags, then `from_pretrained(config=cfg)`: `unpad_inputs = False`, `use_memory_efficient_attention = False`, or `attn_implementation="eager"`
- **If it still crashes, drop the model** - a deep custom-kernel bug is not worth fighting; pick a standard-architecture equivalent (XLM-R based, no custom code)

## ModernBERT (e.g. mmBERT) hangs, it doesn't crash

ModernBERT defaults to `reference_compile=True`, which triggers a `torch.compile` that **hangs / takes minutes** on the first forward - looks like a deadlock.

- Set `config.reference_compile = False`
- Add `attn_implementation="eager"` if flash/sdpa misbehaves (but see encoder recipe - `sdpa` + your own `torch.compile` is the fast path)

## HuggingFace Hub stalls and downloads

The Hub is the usual cause of "model load hangs", separate from CUDA.

- **Unauthenticated metadata (HEAD) requests can hang** even when weights are cached - the load stalls at tokenizer/config resolution, not the GPU
- **Use `HF_HUB_OFFLINE=1`** once weights are cached - skips all Hub checks, loads from cache in seconds
- **Weight filenames vary** - check before downloading: `HfApi().list_repo_files(repo)`; sharded GGUF repos split unpredictably (a 72B q4_k_m came as 12 parts, not 2) - never guess the shard count
- **Background downloads: use the real background mechanism, not shell `&`** - `&` jobs get orphaned and leave stale `*.lock` / `*.incomplete` files that block every retry
- **On a stuck download** - kill the orphans, then `find ~/.cache/huggingface -name '*.lock' -delete` and `-name '*.incomplete' -delete`, then restart cleanly

## Model weights - NAS archive, RAM or SSD only for inference

Weights live on the NAS share under `/mnt/nas-shared/models/`; a copy leaves the share only for inference, and only as far as the engine needs it.

- **Archive layout** - `/mnt/nas-shared/models/<org>--<name>/` with the files under their real names (flat, no Hugging Face cache tree: the share refuses symlinks and hard links) and a markdown sidecar `<org>--<name>.md` beside the folder (source, revision, size, contents, sampling defaults, serving recipe)
- **After a download** - copy the snapshot to the NAS, write the sidecar, then remove the local copy unless the model is served
- **Never read the share during inference** - it is an NFS v3 soft mount that returned I/O errors under sustained writes and read at 3-4 MB/s after a large copy; anything an engine reads at load or decode time comes from RAM or local SSD
- **Under 256 GB: commit to RAM** - load the whole model into host memory (read it from the share straight into the engine, or stage it under a tmpfs path when the engine memory-maps files); no SSD copy
- **Above 256 GB: RAM only as a stated decision** - the host has 503 GB, so a larger model can still be committed to RAM, but only when the Star Colonel has approved that placement for that model; never by default
- **SSD only when the engine must memory-map from disk** - a model that does not fit in RAM, or one whose engine maps weight files on every decode step (vLLM memory-maps Qwen3.8's 47.68 GiB embedding table), gets a real copy on NVMe under `~/.cache/huggingface/hub/models--<org>--<name>`, listed in `~/.cache/huggingface/NVME_PINNED`
- **No `HF_HUB_CACHE` on the NAS** - the cache stays local; the share is an archive, not a cache
- **Verify a write with an uncached read** - `dd if=<file> of=/dev/null bs=64M count=8` before trusting a read-back check; writes run 400-700 MB/s, but a 49.9 GB file once failed to close under the soft mount

## Debugging hangs and crashes

- **Never pipe diagnostic output through `grep`/`tail`** - block-buffering loses the output when the process dies; write raw to a file (`> log 2>&1`) and grep the file afterwards
- **Print a marker before each step** with `flush=True`; the last marker before silence names the failing step
- **CPU reproduces only non-CUDA bugs** - CUDA-only kernel bugs will not reproduce on CPU; test on the actual GPU in a subprocess

## Model-loading quirks (bi-encoders / cross-encoders)

- **e5 family** needs `query: ` / `passage: ` prefixes and **mean pooling**; bge dense uses **CLS** pooling
- **Cross-encoder rerankers** (bge-reranker, mmarco-mMiniLM) are `AutoModelForSequenceClassification` with 1 logit → `sigmoid` for a relevance score
- **NLI cross-encoders** (mDeBERTa-mnli-xnli) are 3-label; read `model.config.id2label` to find the entailment index, then softmax
- Pass only `input_ids` + `attention_mask` if a model chokes on `token_type_ids`

## Recipe - language models (decoders)

Serve, never HF transformers - vLLM bf16 alone is 4x the best compiled HF decode path; the fused low-bit kernels torch lacks on sm_120 live in the serving stacks (E28 proved it at source level: a correct hand-built Marlin still loses outside an engine). Batching is first-order (30x), quant second-order (1.2-2.8x) - and they stack.

- **Serving throughput** - vLLM + NVFP4 checkpoint where one exists: 12,528 tok/s b128 (Qwen3-8B, PRO 6000, 1.34x GPTQ-int4); on WSL set `VLLM_WSL2_ENABLE_PIN_MEMORY=1` or NVFP4 fails with "UVA is not available"
- **No NVFP4 checkpoint** - vLLM fp8 on the fly (`quantization="fp8"`, +71-81% batched) or AWQ/GPTQ-int4 (bs=1 +26-33% at 0.5B, 2.8x at 7B)
- **Single-stream / local** - llama.cpp Q4_K_M: 7B 213 tok/s PRO 6000 (2.27x fp16); bs=1 decode is stack-agnostic (vLLM 224 ≈ llama.cpp 213-226) - pick the stack for ops, the quant for bytes
- **Small-team endpoint** - `llama-server --parallel 8-32 -fa 1 --cache-type-k q8_0 --cache-type-v q8_0`: 70-78% of engine throughput (count total tokens, not gen-only), KV q8 costs 4-6% for half the KV; slot scaling is monotone on the PRO 6000 at 7B (p8 496 → p16 831 → p32 1,140 gen tok/s); 24 GB PRO 4000 serves 16 users at 37 tok/s each (505 aggregate); vLLM is ~8x slots at high concurrency
- **Shared-prefix serving** - keep vLLM automatic prefix caching on (default): 4.26x wall-clock, 12.5x lower TTFT at hit-fraction 0.925 (E26-H92); never benchmark a cached workload against a cold baseline
- **fp8 KV cache is capacity-only** - `kv_cache_dtype="fp8"` = 1.99x KV room but just +1.2-3.0% throughput, and it garbled every sample on the fp8-dynamic 72B checkpoint (E26-H91) - context-length lever with a per-checkpoint quality gate
- **72B on the 96 GB card** - interactive: llama.cpp Q4_K_M 28.5 tok/s bs=1 (beats vLLM fp8 19.2 - 4-bit moves fewer bytes); serving: vLLM FP8-dynamic 275 tok/s b16, or llama-server p8 slots 56 tok/s aggregate (8.8 per stream); fp16 does not fit - quant is the capacity enabler
- **Speculative decoding - the law** - pays in exactly two cases: a trained head (vLLM EAGLE-3: 2.11x prose bs=1, E25-H86) or verbatim-copy output (generic 0.5B draft, gate p-min 0, draft isolated on the second card: 1.55-1.72x single-stream / 1.21x p8, E29-H105; ngram 3.7-5x single-stream but collapses under batching). On prose generic drafts are structurally closed: best stacked 0.61x, the full gate x length x sampling frontier tops at 0.54x, CPU-side fixes flat (E29-H102/103/104)
- **Toolchain on a bare WSL host** - one persistent conda-forge env `~/.conda/envs/cudabuild` (CUDA 13.0 pinned to the serving venv's runtime, gcc 13) exported as `CUDA_HOME`, headers through `CPATH`, libraries through `LIBRARY_PATH`; a pip CUDA tree fails the FlashInfer link (no `lib64`, no unversioned `libcudart.so`) and pairs mismatched nvcc and headers (E30); recipes [r0](references/recipes/r0-toolchain-env.md) (vLLM JIT) and [r9](references/recipes/r9-llamacpp-build-recipe.md) (llama.cpp build) - trap: broad `CPATH` breaks conda-gcc glibc, use the narrow pyinc symlink dir; the first start of an NVFP4 MoE pays a ~6 min FlashInfer fused-MoE JIT, cached afterwards

## Recipe - MoE decoders

Decode bills only active experts: a 30B-A3B decodes 4.6x a dense 32B at matched file bytes (~2.15x routed-expert scatter tax), and the batching-first law transfers unchanged (MoE b128/b1 52.7x ≈ dense 51.9x). MoE is the capacity-class winner (E24).

- **120B on one 96 GB card** - gpt-oss-120b native MXFP4, 60.6 GB resident: 242 tok/s bs=1 (8.5x a dense 72B), 387 aggregate p8 (llama.cpp); vLLM serves the class via the MARLIN mxfp4 path on sm_120 (248.5 bs=1, 8,232 b64)
- **sm_120 vLLM MoE fp8 env** - set `VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0`; DeepGEMM raises "Unknown SF transformation" on this arch
- **24 GB card, expert spill** - llama.cpp `--n-cpu-moe`: full offload 24.3 tok/s, best point 32.4 at ncmoe=24 (21.9 GB resident); keep GPU spill ≤ ~90% VRAM - oversubscription hits a VMM-thrash cliff (0.36 tok/s, E24-H83)
- **Never dual-card MoE** - TP-2 and EP-2 both land ~0.5x the single 96 GB card, and EP-2 is 0.961x plain TP-2 (E24-H85)
- **180B hybrid MoE at 262k context on one card (Qwen3.8-Flash-Next NVFP4)** - vLLM nightly 0.28.1rc1.dev284 + PR 54129 (`VLLM_PLE_MMAP=1 VLLM_PLE_MMAP_READAHEAD=8192`) reads the 47.68 GiB n-gram embedding table from NVMe; with MTP speculation (3 draft tokens, `--gpu-memory-utilization 0.95`) 79.43 GiB resident, KV for 293,317 tokens (1.12 full-window requests), bs=1 decode 89.3 tok/s median (1.34x the 66.5 without MTP), first token 0.23-0.25 s (E30-H107/108/109); recipe [r10](references/recipes/r10-qwen38-flash-next-vllm.md)
- **Qwen3.8 operating window** - MTP acceptance by draft position 0.66-0.79 / 0.43-0.57 / 0.23-0.41 at temperature 0; without MTP a 16,384-token output averages 47.5 tok/s (~46 from token 5k on); a 9,170-token prompt prefills in 7.97 s cold and 2.20 s prefix-cached; agent workloads with 60-100k tokens of context decode at 52-86 tok/s with acceptance down to 0.34-0.40, and replies there lose track of tool results or loop - the agentic codegen benchmark has no passing trial on driver 616.92 yet
- **Qwen3.8 traps** - keep the checkpoint's sampling (temperature 1.0, top_p 0.95, top_k 20; greedy never leaves the reasoning block); host driver 616.92 or later (596.72 corrupted cached Mamba states on prefix hits, DEF-ENV-11); one card only (pipeline parallelism raises `NotImplementedError` with `ple_layer_ids`); a free card only (a co-tenant's VRAM is evicted, then the staging check fails at 0.0 GiB free); MTP needs utilization 0.95 (0.93 fails at startup); verify every PR 54129 hunk applied (a silent reject allocates the table densely and dies with a 95.37 GiB OOM)

## Recipe - beyond one card (capacity pooling)

WSL2 has no GPU P2P - NCCL stages through host SHM (busbw 25.8 GB/s, 74 us latency floor). Pool the two Blackwell cards for capacity, never for speed (E23/E24).

- **GGUF > 96 GB** - llama.cpp `--split-mode layer -ts 82/18`: Mistral-Large 123B Q6_K (100.6 GB) at 11.2 tok/s bs=1, ceiling → pooled ~120 GB (E23-H77); llama-bench wants `-ts 82/18` (slash) - commas mean separate sweep configs
- **High-concurrency 72B** - vLLM PP-2 with `VLLM_PP_LAYER_PARTITION="64,16"`: 448 tok/s b32 / 832 b64 vs the 275 solo record; b16 is slower than solo (227.9) - stay single-card below b32 (E23-H78)
- **Replication is the only lossless speed mode** - DP-2 (one server per card) = 0.98x the matched solo sum, +31% over the big card alone (E23-H76)
- **Speed parallelism is dead** - TP-2 0.5-0.6x solo, EP-2 0.96x TP-2; the SHM latency floor is the wall, not bandwidth (E23-H74/75)
- **Dual-card vLLM env (WSL2)** - `NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0` plus `/dev/shm` ≥ 4G, on top of the pin-memory flag

## Recipe - encoders (embeddings)

Quantization is never faster eager (int8-dynamic 0.07x bf16); `torch.compile` fuses dequant into the GEMM and flips it. Fixed input shapes mandatory - dynamic batch/seq recompiles and erases the win.

- **Always** - `torch.compile` + `attn_implementation="sdpa"` on bf16: ~2.1-2.5x eager, every card, no accuracy cost; the single highest-value change
- **bf16 bonus** - plain `mode="max-autotune"` adds +8.2% on bf16 (the old sm_120 blocklist is stale, E25-H89); keep it off quant paths - no gain, and a TRITON backend gate breaks MXFP8
- **PRO 6000 record** - + torchao MXFP8 (`MXDynamicActivationMXWeightConfig`): 771k tok/s mmBERT b32 s256 (+19% over int8-dyn), cosine 0.970
- **Fidelity-conservative / PRO 4000** - + int8-dynamic (`Int8DynamicActivationInt8WeightConfig`): 748k on P6, cosine 0.998
- **Operating point** - the quant win is a batch window, not a constant: int8-dyn ÷ compiled bf16 runs b4 0.30x, b8 0.99x, b16 1.09x, b32 1.21x, b64 1.18x, b128 1.05x - size the batch into b8-b64, peak b32; the window is invariant across models and cards (E25-H90: bge/P6 peak b32, mmBERT/P4 peak b16)
- **≥ ~280M params** - fp8-dynamic beats int8-dynamic from ~280M up (1.18x at a 278M probe, E27-H98; 1.33x compiled bf16 at 560M, lowest VRAM)
- **Long sequences (s1024+)** - bf16 + flex_attention + compile: 701,553 tok/s = 1.48x sdpa (E26-H95); quant does not stack on flex (int8 0.951x) - ship it pure bf16
- **bs=1 latency** - int8-dynamic + `compile(mode="reduce-overhead")`: 1.0 ms vs 3.98 ms bf16
- **Ada (sm_89)** - quant adds 0%; stop at bf16 + sdpa + compile (fp16 is +18% there, free)
- **Card-dependence** - NVFP4 is 1.43x int8-dyn on the PRO 4000 but 0.70x on the PRO 6000; fp4 breaks the fidelity floor (cosine 0.89) - task-check before shipping; MXFP4 is hard-gated to B200/B300
- **No-warmup serving** - AOTInductor `.pt2` package (`torch.export` + `aoti_compile_and_package`): 746,872 tok/s with zero JIT warmup, 9.8 s cold load (E26-H94) - displaces the TRT fp16 engine (672k); TRT int8 QDQ is a fidelity kill (cosine 0.764, E27-H96)
- **Traps** - eager quant (always), int8-weight-only + compile (0.03x), SageAttention below multi-k contexts or behind masked/sliding-window models, MXFP8 on XLM-R-style encoders (needs a `to_mx` contiguity shim and gains only +1.46% over fp8-dynamic - E27-H97)

## Recipe - entailers (NLI cross-encoders)

Architecture beats size: mDeBERTa's disentangled attention is attention-heavy, so linear-layer quantization has nothing to accelerate (E09: int8-dynamic 1.00x, fp8-dynamic 0.31x bf16).

- **Ship** - bf16 + sdpa + `torch.compile`; skip quantization on DeBERTa-family entailers entirely
- **Ada** - fp16 instead of bf16 (+18%)
- **Batch the pairs** - NLI is a throughput workload; size the batch to the card, fixed shapes for compile
- **3-label handling** - `id2label` for the entailment index, softmax over 3 logits (see model-loading quirks)
- **Quantize only for memory** - weight-only int8 cuts weights to ~0.73x at throughput parity; never for speed

## Benchmarks (SOTA tables)

The measured configuration space behind the recipes - use these to compare options the recipes did not pick.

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

Serving layer on top of the engines (7B-class, PRO 6000): vLLM NVFP4 12,528 tok/s b128 > vLLM GPTQ-int4 9,355 > llama-server 1,140 gen tok/s p32.

Capacity class (PRO 6000): gpt-oss-120b MoE MXFP4 242 bs=1 / 387 p8 > Qwen3.8-Flash-Next 180B NVFP4 at the 262k window (embedding table on NVMe) 89.3 bs=1 with MTP / 66.5 without > dense 72B Q4_K_M 28.5 bs=1 / fp8 275 b16 > 123B Q6_K dual-card layer split 11.2 bs=1; dual-card 72B PP-2 832 tok/s at b64.

## This workstation (context)

Three GPUs, PCI_BUS_ID order: idx 0 = RTX PRO 4000 Blackwell (24 GB, sm_120), idx 1 = RTX PRO 6000 Blackwell Max-Q (96 GB, sm_120), idx 2 = RTX 5000 Ada (32 GB, sm_89). Blackwell cards need `cu128`+ torch wheels; sm_120's 5th-gen tensor cores are first-class for NVFP4/MXFP8. No GPU P2P between the cards (WSL2 - NCCL falls back to host SHM), so multi-GPU is capacity pooling only. Host is Docker-on-WSL2 with no system compiler - TensorRT-LLM deadlocks in MPI_Init here, MLC-LLM wheels are broken; vLLM/llama.cpp/SGLang work. Host driver 616.92 since 2026-09-14; on 596.72 prefix-cache hits on a Mamba-state model returned garbage (DEF-ENV-11). Under WSL2 `nvidia-smi` memory.used mixes a host-side reservation with allocations held outside this distro: a card reading 76.8 GiB free still allocated 92 GiB (E30-H106), so trust `cudaMemGetInfo` from a fresh process, and launch a ~90 GiB load only when the card reads under 1 GiB used, because WDDM evicts a co-tenant instead of refusing and the engine then fails its staging check. The PRO 6000 Max-Q reaches its 300 W limit at 82-87 C and hit a software thermal slowdown at 91 C under an hour of decode, so long-run throughput is not comparable with a cool card.

## References

- [references/quantized-inference-sota.md](references/quantized-inference-sota.md) - the full SOTA design: per-regime pipeline, mechanism (roofline math), performance tables, toolchain FAQ; open when a recipe needs its evidence or an unlisted regime comes up
- [references/experiments/quantized-inference-experiments.md](references/experiments/quantized-inference-experiments.md) - the canonical experiments log, 109 hypotheses / 30 rounds, each with prediction, result, verdict; open to check whether an idea was already tested (speculation, SageAttention, BitBLAS, MLC, exllamav3, GPTQModel, ik_llama.cpp, TP/PP/EP, MoE offload, the Qwen3.8-Flash-Next load gate and footprint all have recorded verdicts)
- [references/recipes/](references/recipes/README.md) - r0-r10 standalone copy-paste recipes for the winning configurations (verbatim incantations, operating points, portability notes); open when actually deploying a recipe rather than choosing one - r0 toolchain env, r1-r3 encoders, r4-r5 decoder serving, r6 MoE, r7 dual-card, r8 speculation, r9 llama.cpp source build, r10 Qwen3.8-Flash-Next on one card at 262k context
- `[recipe] eagle3 head training and wiring.md` - how to train and wire an EAGLE-3 speculator head for a new target model; open when a target has no published head
- `[paper digest] *.md` - one-page digests of the quantization / speculation literature behind the hypotheses (AWQ, GPTQ, NVFP4, MX formats, EAGLE-1/2/3, Medusa, speculative sampling, SageAttention, TorchInductor); open for the theory behind a recipe
