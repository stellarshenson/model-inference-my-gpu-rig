---
name: my-gpu
description: GPU/CUDA quirks and benchmarked fast-inference recipes for the lab's multi-GPU workstation (RTX PRO 4000/6000 Blackwell sm_120, RTX 5000 Ada sm_89) - GPU device ordering, Blackwell torch wheels, CUDA-assert subprocess isolation, ModernBERT compile hangs, HF Hub download stalls, plus proven recipes for decoders (vLLM NVFP4/fp8/int4, llama.cpp Q4, llama-server), encoders (torch.compile + MXFP8/int8-dynamic), and NLI entailers. Use when running or speeding up transformer inference on GPU, quantizing a model, choosing a serving stack, selecting among multiple GPUs, or debugging CUDA device-side asserts, model-load hangs, or flaky downloads.
---

# GPU / CUDA / Fast Inference

Hard-won quirks plus benchmarked recipes from a 73-hypothesis quantized-inference study on this workstation. Quirks first (they bite before any benchmark runs), recipes per model class after. Evidence: [references/quantized-inference-sota.md](references/quantized-inference-sota.md) (design), [references/quantized-inference-experiments.md](references/quantized-inference-experiments.md) (every hypothesis with verdict).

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

Serve, never HF transformers - vLLM bf16 alone is 4x the best compiled HF decode path; the fused low-bit kernels torch lacks on sm_120 live in the serving stacks. Batching is first-order (30x), quant second-order (1.2-2.8x) - and they stack.

- **Serving throughput** - vLLM + NVFP4 checkpoint where one exists: 12,528 tok/s b128 (Qwen3-8B, PRO 6000, 1.34x GPTQ-int4); on WSL set `VLLM_WSL2_ENABLE_PIN_MEMORY=1` or NVFP4 fails with "UVA is not available"
- **No NVFP4 checkpoint** - vLLM fp8 on the fly (`quantization="fp8"`, +71-81% batched) or AWQ/GPTQ-int4 (bs=1 +26-33% at 0.5B, 2.8x at 7B)
- **Single-stream / local** - llama.cpp Q4_K_M: 7B 213 tok/s PRO 6000 (2.27x fp16); bs=1 decode is stack-agnostic (vLLM 224 ≈ llama.cpp 213-226) - pick the stack for ops, the quant for bytes
- **Small-team endpoint** - `llama-server --parallel 8-32 -fa 1 --cache-type-k q8_0 --cache-type-v q8_0`: 70-78% of engine throughput (count total tokens, not gen-only), KV q8 costs 4-6% for half the KV; slot scaling is monotone on the PRO 6000 at 7B (p8 496 → p16 831 → p32 1,140 gen tok/s); 24 GB PRO 4000 serves 16 users at 37 tok/s each (505 aggregate); vLLM is ~8x slots at high concurrency
- **72B on the 96 GB card** - interactive: llama.cpp Q4_K_M 28.5 tok/s bs=1 (beats vLLM fp8 19.2 - 4-bit moves fewer bytes); serving: vLLM FP8-dynamic 275 tok/s b16, or llama-server p8 slots 56 tok/s aggregate (8.8 per stream); fp16 does not fit - quant is the capacity enabler
- **Speculative decoding: don't** - refuted in all five regimes tested (0.5B draft 0.25-0.49x, ngram prose 1.01x, +batching 0.24x, 72B slow-target 0.98x); needs trained MTP/EAGLE heads, never a smaller GGUF; never combine a draft with `--parallel`
- **Toolchain on a bare WSL host** - pip CUDA-13 wheels + conda-forge gcc 13 power llama.cpp builds and vLLM/FlashInfer/Triton JIT; recipe in the SOTA reference (FAQ) - key trap: broad `CPATH` breaks conda-gcc glibc, use a narrow symlink dir

## Recipe - encoders (embeddings)

Quantization is never faster eager (int8-dynamic 0.07x bf16); `torch.compile` fuses dequant into the GEMM and flips it. Fixed input shapes mandatory - dynamic batch/seq recompiles and erases the win.

- **Always** - `torch.compile` + `attn_implementation="sdpa"` on bf16: ~2.1-2.5x eager, every card, no accuracy cost; the single highest-value change
- **PRO 6000 record** - + torchao MXFP8 (`MXDynamicActivationMXWeightConfig`): 771k tok/s mmBERT b32 s256 (+19% over int8-dyn), cosine 0.970
- **Fidelity-conservative / PRO 4000** - + int8-dynamic (`Int8DynamicActivationInt8WeightConfig`): 748k on P6, cosine 0.998
- **Operating point** - the quant win is a batch window, not a constant: int8-dyn ÷ compiled bf16 runs b4 0.30x, b8 0.99x, b16 1.09x, b32 1.21x, b64 1.18x, b128 1.05x - size the batch into b8-b64, peak b32; a 150M model saturates the PRO 6000 at b32, larger batches only narrow the edge
- **≥ 560M params** - fp8-dynamic beats int8-dynamic (+33% over compiled bf16, lowest VRAM)
- **bs=1 latency** - int8-dynamic + `compile(mode="reduce-overhead")`: 1.0 ms vs 3.98 ms bf16
- **Ada (sm_89)** - quant adds 0%; stop at bf16 + sdpa + compile (fp16 is +18% there, free)
- **Card-dependence** - NVFP4 is 1.43x int8-dyn on the PRO 4000 but 0.70x on the PRO 6000; fp4 breaks the fidelity floor (cosine 0.89) - task-check before shipping; MXFP4 is hard-gated to B200/B300
- **No-warmup serving** - TensorRT 11 fp16 engine: 672k tok/s, builds in 22 s (strongly typed - export ONNX in fp16)
- **Traps** - eager quant (always), int8-weight-only + compile (0.03x), max-autotune on sm_120 (InductorError), SageAttention below multi-k contexts or behind masked/sliding-window models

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

## This workstation (context)

Three GPUs, PCI_BUS_ID order: idx 0 = RTX PRO 4000 Blackwell (24 GB, sm_120), idx 1 = RTX PRO 6000 Blackwell Max-Q (96 GB, sm_120), idx 2 = RTX 5000 Ada (32 GB, sm_89). Blackwell cards need `cu128`+ torch wheels; sm_120's 5th-gen tensor cores are first-class for NVFP4/MXFP8. Host is Docker-on-WSL2 with no system compiler - TensorRT-LLM deadlocks in MPI_Init here, MLC-LLM wheels are broken; vLLM/llama.cpp/SGLang work.

## References

- [references/quantized-inference-sota.md](references/quantized-inference-sota.md) - the full SOTA design: per-regime pipeline, mechanism (roofline math), performance tables, toolchain FAQ; open when a recipe needs its evidence or an unlisted regime comes up
- [references/quantized-inference-experiments.md](references/quantized-inference-experiments.md) - the canonical experiments log, 73 hypotheses / 22 rounds, each with prediction, result, verdict; open to check whether an idea was already tested (speculation, SageAttention, BitBLAS, MLC, exllamav3, GPTQModel, ik_llama.cpp all have recorded verdicts)
