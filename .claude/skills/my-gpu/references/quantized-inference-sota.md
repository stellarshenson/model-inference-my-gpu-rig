# Making Quantized Inference Faster - Final Design (Ada + Blackwell)

**Canonical SOTA Document**

## Abstract

Two recipes, by workload. **Encoders**: the fastest faithful path is `torch.compile` plus dynamic-activation quantization - naive quantization regresses (eager int8-dynamic 0.07x bf16) because the un-fused quant/scale kernels cost more than the low-precision matmul saves; compile fuses dequant into the GEMM and the same method reaches 2.57x eager bf16, 2.86x with sdpa stacked (748k tok/s, mmBERT-150M). On the PRO 6000 the block-scaled MXFP8 format goes further still - 771k tok/s (+19% over int8-dynamic, cosine 0.970) - because sm_120's 5th-gen tensor cores are first-class for exactly the NVFP4/MXFP8 family. **Decoders**: stay out of HF transformers entirely - the fused low-bit decode kernels torch lacks on sm_120 exist in the serving stacks. vLLM serves every quant format on consumer Blackwell (NVFP4 12,528 tok/s at b128 - the study's best serving number; AWQ/GPTQ-int4 bs=1 +26-33% at 0.5B and 2.8x bf16 at 7B; fp8 +71-81% batched), and llama.cpp realizes the full bandwidth ordering (7B decode Q4_K_M 2.27-2.69x fp16, 3,317 tok/s aggregate at B32). At capacity limits quantization is the enabler, not an optimization: the 96 GB PRO 6000 runs Qwen2.5-72B only quantized - llama.cpp Q4_K_M 28.5 tok/s interactive, vLLM fp8 19.2 bs=1 / 275 b16. Two negative results are as load-bearing as the wins: off-the-shelf speculative decoding lost in every regime tested (fast target, ngram, batched, even a 24x-ratio 72B target), and quantized attention (SageAttention) only breaks even at multi-k contexts. The sm_120 "int4 wall" was a torch-ecosystem gap, not hardware - llama.cpp, vLLM, TensorRT and even Triton (gemlite) all run int4 here; only torchao/MSLK CUTLASS paths lack kernels. int8/fp8 held cosine ≥ 0.993 and retrieval R@1/MRR vs bf16; fp4 is the first format to break that floor (0.89-0.91) and needs a task gate. Evidence: [`experiments/quantized-inference-experiments.md`](experiments/quantized-inference-experiments.md) (73 hypotheses, 22 rounds), grounded in [`quantized-inference-insights.md`](quantized-inference-insights.md).

## Problem

Quantization is marketed as "faster and smaller," but on small encoders at typical batch/sequence it is usually slower than bf16. The task is to find the configuration that makes it truly faster, and to know when it cannot.

- **Blind baseline** - drop in FP8 or int8, run eager, expect a speedup; observed 0.07-0.66x bf16
- **Missing signal** - quantization only accelerates a compute-bound GEMM; a 150M encoder at b32 s256 is memory-bound, so the low-precision matmul saving is swamped by quant/scale kernel traffic and launch overhead
- **Property required** - the design must fuse the dequant/scale into the matmul (remove the extra kernels) and match the quant method to the regime (throughput vs latency vs memory)

## Solution

The lift: never run quantization eager, and pick the method by regime.

- **I/O contract** - encoder + method + `torch.compile` (fixed input shape) in → tokens/s, ms/batch, peak VRAM, and an embedding-fidelity cosine out; the fidelity gate (≥ 0.99 vs bf16) decides admissibility before speed
- **One-line interpretation** - speedup × = method tokens/s ÷ bf16-eager tokens/s at the same shape; the reference is bf16 eager (the practical default), the floor is fp32 (2.1-2.7x below bf16)
- **Reproducibility** - fixed shapes are mandatory; dynamic batch/seq triggers recompilation and erases the gain
- **Headline** - int8-dynamic + compile: 2.28-2.57x eager bf16 on all three GPUs, +13-21% over already-compiled bf16 on Blackwell, at cosine ≥ 0.998

## Pipeline - which recipe for which regime

- **Encoder throughput, ≤ ~300M params** - int8-dynamic (torchao `Int8DynamicActivationInt8WeightConfig`) + sdpa + `torch.compile`; 2.86x eager bf16 (748k tok/s), best faithful config; int8-dynamic + compile alone is 2.57x if sdpa is unavailable
- **Encoder throughput, PRO 6000 (record)** - MXFP8-dynamic (torchao `MXDynamicActivationMXWeightConfig`, prototype) + sdpa + compile: 771k tok/s, +19% over int8-dynamic at cosine 0.970; card-dependent - on the PRO 4000 NVFP4 leads instead (1.43x int8-dyn) but at cosine 0.89, so gate fp4 on a task-accuracy check
- **Operating point** - the quant win is a batch window ~8-64, peaking at b32 (1.21x compiled bf16); below b8 even compiled quant loses, above b64 the GPU saturates
- **Encoder throughput, ≥ ~560M params** - fp8-dynamic (`Float8DynamicActivationFloat8WeightConfig`) + compile; 1.33x compiled bf16 and lowest VRAM once the GEMM is large enough to reach the fp8 roofline
- **Encoder latency, bs=1** - int8-dynamic + `compile(mode="reduce-overhead")` (CUDA graphs); 1.0 ms vs 3.98 ms bf16
- **Encoder without torch / no warmup** - TensorRT 11 fp16 engine (strongly typed, export ONNX in fp16): 672k tok/s, +11% over compiled bf16, builds in 22 s, zero compile-warmup at serve time
- **Decoder serving (team default)** - vLLM: an NVFP4 checkpoint where one exists (Qwen3-8B-NVFP4: 12,528 tok/s b128, 1.34x GPTQ-int4 - W4A4 halves batched compute vs Marlin's W4A16; on WSL set `VLLM_WSL2_ENABLE_PIN_MEMORY=1`), else fp8 (`quantization="fp8"`, no checkpoint needed) for batched throughput (+71-81% over bf16), AWQ/GPTQ-int4 checkpoints for bs=1 latency (+26-33% at 0.5B, 2.8x at 7B); embeddings too (bge-m3 fp8 +39%). Needs the CUDA toolchain env wiring on this host (see FAQ)
- **Decoder single-stream / local tools** - llama.cpp Q4_K_M: 7B decode 213 tok/s PRO 6000 / 110 PRO 4000 (2.3-2.7x fp16); build per [`llamacpp-build-recipe.md`](llamacpp-build-recipe.md)
- **Small-team endpoint (llama-server)** - `--parallel 8-32` slots + `--cache-type-k q8_0 --cache-type-v q8_0` (half the KV for 4-6% throughput): 70-78% of engine aggregate on a total-token basis, monotone to p32 (1,140 gen tok/s, 7B PRO 6000); the 24 GB PRO 4000 serves 16 users at reading speed (505 gen tok/s). Switch to vLLM when aggregate throughput dominates - continuous batching is ~8x slots at high concurrency
- **Very large models (72B-class)** - interactive: llama.cpp Q4_K_M, 28.5 tok/s bs=1 (1.48x the fp8 checkpoint - single-stream decode is pure weight bandwidth, 4-bit moves ~1.75x fewer bytes); serving: vLLM FP8-dynamic or GPTQ-Int8, 19.2 / 17.9 tok/s bs=1, 275 / 255 tok/s at batch-16; fp16 does not fit - quant is the capacity enabler
- **Do not reach for** - off-the-shelf speculative decoding: refuted in every regime here (0.5B draft on 7B: 0.25-0.49x; ngram on prose: 1.01x; with batching: 0.24x aggregate; 72B slow target: 0.98x) - the published wins require trained-per-target draft heads (EAGLE/MTP/DSpark), not a smaller GGUF
- **Decoder in plain torch/HF** - if the serving stacks are unavailable: batching + compiled prefill only; every torch quant path loses on decode here (eager 0.24-0.62x, gemlite Triton int4 runs but 3x slower, CUTLASS int4/static-cache blocked)
- **No quant available / Ada card** - bf16 + sdpa + compile; 2.47x eager bf16, since quant adds nothing over compiled bf16 on sm_89
- **Memory-constrained** - weight-only (int8/fp8) cuts weights-resident bytes to ~0.73x, but does not raise throughput - use only when memory, not speed, is the binding constraint

## Mechanism

Quantization pays off only when the low-precision GEMM saving exceeds the added quant/scale traffic. torchao's roofline break-even:

$$t_{bf16\_act} + t_{bf16\_gemm} \; > \; t_{quant\_act} + t_{fp8\_gemm}$$

The quantized activation moves fewer bytes than the bf16 read, and the low-precision tensor core runs at roughly twice bf16 peak:

$$\text{bytes}_{quant} = M K \cdot 1.5 \; < \; \text{bytes}_{bf16} = M K \cdot 2, \qquad t_{fp8\_gemm} \approx \tfrac{1}{2}\, t_{bf16\_gemm}$$

For a small GEMM both terms on the right are dominated by fixed kernel-launch and scale-reduction cost, so the inequality fails and quantization loses. The observed speedup rises with problem size MKN toward the roofline:

$$\text{speedup}(M,K,N) \longrightarrow 2\times \quad \text{as } MKN \to \infty, \qquad \text{speedup} < 1 \ \text{at small } MKN$$

`torch.compile` (Inductor) changes the left-to-right accounting by fusing the quantize/dequantize/scale into the GEMM prologue and epilogue, removing the separate kernels and their memory round-trips - which is why the identical int8-dynamic path is 0.07x eager and 2.57x compiled. Why not FP8 alone: on a 150M encoder the FP8 GEMM never reaches its 2x roofline (MKN too small) and the per-tensor/per-row scale reduction is a large fraction of the tiny matmul, so eager FP8 is 0.54x and even compiled fp8-dynamic is 0.60x compiled bf16 - it only wins at 560M.

## Performance

Shipped recipe vs baselines, mmBERT-150M, b32 s256, PRO 6000, tokens/s.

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

Card dependence of the block-scaled formats (same harness, int8-dyn = 1.0): PRO 6000 - MXFP8 1.19x, NVFP4 0.70x; PRO 4000 - NVFP4 1.43x, MXFP8 1.14x. NVFP4's Triton scale path starves the 188-SM card at this model size but leads on the small card; its cosine (0.89) is below the 0.99 admissibility gate, so it ships only with a task-accuracy waiver.

Batch-frontier (compiled, int8-dynamic ÷ compiled bf16): b4 0.30x, b8 0.99x, b16 1.09x, b32 1.21x, b64 1.18x, b128 1.05x - the quant win is a window, peaking at b32.

Decoder (Qwen2.5-0.5B, bs=1, eager, PRO 4000): bf16 decode 50.2 tok/s vs prefill 10,081 tok/s (~200x asymmetry); every eager quant method is slower for decode (int8-weight-only 31.1, fp8-weight-only 24.7, fp8-dynamic 12.2, int8-dynamic timeout); batching lifts decode to 793 tok/s at bs16 (15.8x). Static-cache + compiled decode did not rescue it: int8w/fp8w raise InductorError and int8-dynamic requires batch > 16.

Decoder cross-stack (bs=1 decode / batched aggregate, tok/s):

| stack + method | 0.5B (PRO 4000) | 7B (PRO 4000) | 7B (PRO 6000) | 72B (PRO 6000) |
|---|---|---|---|---|
| HF bf16 + compile | 95 / - | - | - | does not fit |
| vLLM bf16 | 373 / 11,790 (b64) | 41 / 1,167 (b32) | - | does not fit |
| vLLM fp8 | 453 / 20,125 | 72 / 2,109 | - | 19.2 / 275 (b16, fp8-dyn ckpt) |
| vLLM GPTQ-int4 | 470 / 18,452 | 116 / 2,786 | - | 17.9 / 255 (int8 ckpt) |
| vLLM AWQ-int4 | **495** / 18,848 | - | - | - |
| llama.cpp Q4_K_M | 584 / - | 110 / - | 213 / 3,317 (B32) | - |
| llama.cpp F16 | 376 / - | 41 / - | 94 / 1,192 (B16) | does not fit |

llama.cpp wins raw single-stream (584 at 0.5B, no engine, instant start); vLLM matches it at 7B (116 vs 110, and 224 vs 213-226 on the PRO 6000 - bs=1 decode is stack-agnostic) and adds continuous batching, OpenAI API and the 72B capacity path. Batching is first-order (30x), quant second-order (1.2-2.8x) - and they stack.

Serving-layer numbers (7B-class, PRO 6000): vLLM NVFP4 Qwen3-8B 12,528 tok/s at b128 (study best) > vLLM GPTQ-int4 9,355 > llama-server slots 1,140 gen tok/s at p32. llama-server's slot scaling is monotone (p8 496 → p16 831 → p32 1,140) and q8_0 KV quant costs only 4-6%; measured against `llama-batched-bench` it delivers 70-78% of engine throughput once prompt tokens are counted (client-side gen-only rates undercount the server's real work). At 72B: p8 slots reach 56 tok/s aggregate (8.8 per stream) from a 28.2 tok/s single stream.

Speculative decoding (llama-server, natural essay prompts): every configuration lost or tied - 0.5B draft on 7B target 0.25x (ungated) / 0.49x (DSpark-style `--spec-draft-p-min 0.75` gate - the gate doubles speculation throughput but cannot fix the launch-bound draft); ngram self-speculation 1.01x on prose; draft + `--parallel 8` collapses to 0.24x aggregate; and on the 72B target (24x draft:target speed ratio, the papers' favorable regime) still 0.98x - the acceptance rate, not the speed ratio, becomes the binding constraint. The technique needs trained-per-target heads (EAGLE-3/MTP), which llama.cpp exposes (`--spec-type draft-eagle3|draft-mtp`) but no Qwen2.5-compatible head checkpoint existed to test.

Task accuracy (retrieval, 80 docs, Recall@1 / MRR / top-1 agreement vs bf16): quantization preserves quality. bge-m3 - bf16 0.713/0.768, int8-dynamic 0.725/0.782 (agree 0.938), fp8-dynamic 0.738/0.783 (agree 0.863), int8-weight 0.725/0.780 (agree 0.988). mmBERT (mean-pooled, weak retriever) - bf16 0.237/0.354, quant R@1 0.225-0.250 with lower ranking agreement (0.71-0.85) due to its compressed embedding geometry.

Larger model (bge-m3 560M, PRO 6000): fp8-dynamic + compile 386,240 (1.33x compiled bf16) beats int8-dynamic + compile 337,019 (1.16x).

## Setup

- **Hardware** - RTX PRO 4000 Blackwell (sm_120, 24 GB), RTX PRO 6000 Blackwell (sm_120, 96 GB), RTX 5000 Ada (sm_89, 32 GB)
- **Software** - torch 2.12+cu130, transformers 5.0, torchao 0.17 (incl. `torchao.prototype.mx_formats` for MXFP8/NVFP4); alternative stacks: vLLM 0.24 (own venv, torch 2.11+cu130), llama.cpp master `4fc4ec5` (source build, CUDA 13.3), TensorRT 11.1 (pip, cu13), gemlite 0.5.1, bitsandbytes 0.49, sageattention 1.0.6, gptqmodel 7.1.0, exllamav3 0.0.43, ik_llama.cpp (source), SGLang 0.5.14; `HF_HUB_OFFLINE=1`, `reference_compile=False` on ModernBERT
- **Models** - encoders mmBERT-base (~150M), bge-m3 (~560M); decoders Qwen2.5-0.5B/7B-Instruct (bf16, GPTQ-Int4, AWQ, GGUF Q4_K_M/Q8_0/F16, EXL3 4.0bpw), Qwen3-8B (NVFP4), Qwen2.5-72B (GPTQ-Int8, FP8-dynamic, GGUF Q4_K_M); workload the Dario Amodei essay, real tokens tiled to fixed shape; serving tests use natural essay-continuation prompts

## Methods of measurement

- **Timing** - CUDA events (pure GPU), 8 warmup iters (absorb compile + cuDNN autotune), 30 timed passes averaged; wall-clock captured separately to isolate host overhead
- **Isolation** - one subprocess per config, GPU pinned by UUID; a crash or CUDA assert cannot poison other configs
- **Fidelity** - cosine of mean-pooled, L2-normed embeddings vs the bf16 model on a fixed 8-chunk probe; admissibility gate ≥ 0.99
- **Speedup** - ratio of tokens/s at identical (model, GPU, batch, seq)

## Throughput and footprint

- **Peak throughput** - PRO 6000 int8-dynamic+compile 673k tok/s; PRO 4000 230k; RTX 5000 Ada 116k (all mmBERT-150M b32 s256)
- **Footprint** - weight-only and dynamic quant cut weights-resident memory to ~0.73x bf16 (only Linear layers quantize); fp8-dynamic gave the lowest peak VRAM on bge-m3 (978 vs 1,243 MiB bf16)
- **Latency** - bs=1: int8-dynamic + CUDA graphs 1.0 ms vs bf16 3.98 ms

## Limitations

- **Architecture-bound quant gain** - on Ada (sm_89) int8-dynamic equals compiled bf16 (+0%); the compute-win is Blackwell-only
- **Size threshold for fp8** - fp8-dynamic loses below ~560M; the exact crossover is unmeasured (150M-560M gap)
- **Attention is not quantized** - long sequences shift time into bf16 SDPA, capping the quant speedup (Amdahl); the gains here are at s256
- **Fixed shapes required** - dynamic batch/seq recompiles and erases the win
- **Intrinsic vs measured** - the b32 saturation of the PRO 6000 is a property of a 150M model on a large GPU, not of quantization
- **Decoder quant unrealized in torch on sm_120** - torchao's fused low-bit decode paths stay blocked (int8w+compile errors, CUTLASS/MSLK int4 has no sm_120 kernels, gemlite Triton int4 runs but 3x slower); the win is realized only through llama.cpp / vLLM engines
- **max-autotune unavailable** - raises InductorError on sm_120; only default compile mode was usable
- **Bare-host JIT friction** - vLLM (FlashInfer) and Triton-compile paths JIT sm_120 kernels at startup and need nvcc + g++ + curand + Python.h wired via env vars on this toolchain-less WSL host; llama.cpp needs them only at build time
- **Ada numbers contended** - a foreign workload occupied the RTX 5000 Ada throughout E12-E16; its llama.cpp figures are lower bounds and vLLM was not run there
- **TRT int8 untested** - TRT 11 removed implicit quantization; an int8 engine needs a modelopt QDQ ONNX (calibration), left as the open encoder challenger
- **fp4 fidelity is below the floor** - NVFP4 encoders land at cosine 0.89-0.91 (every int8/fp8 method held ≥ 0.993); MXFP8 sits between (0.970); both need a task-accuracy pass before production
- **Block-scaled wins are card-dependent** - MXFP8 leads on the PRO 6000, NVFP4 on the PRO 4000; do not transfer the recipe between cards without re-measuring
- **MXFP4 is hard-gated to datacenter Blackwell** - torchao raises "only supported for B200/B300"; NVFP4/MXFP8 are the consumer-Blackwell formats
- **Model coverage of MXFP8 is incomplete** - torchao's `to_mx` asserts contiguity on XLM-R-style encoders (bge-m3); mmBERT-class models work

## FAQ

- **Why not FP8 everywhere?** - on a small encoder the FP8 GEMM never reaches its 2x roofline and scale overhead dominates; 0.54x eager, 0.60x compiled bf16 on 150M
- **Why not weight-only quant for speed?** - it keeps the matmul in bf16, so throughput is parity at best; int8-weight-only + compile collapses to 0.03x on sm_120
- **Why not int4 in torch?** - torchao's int4 needs MSLK, whose CUTLASS kernels are Sm90/SM100-only (0 SM120 files → "cutlass cannot initialize"); gemlite's Triton int4 *runs* on sm_120 but loses 3x to bf16. int4 on this hardware means llama.cpp (Q4_K_M) or vLLM (GPTQ/AWQ Marlin-family kernels) - both confirmed working and faster
- **Why not skip compile and just quantize?** - eager quant regresses on every card (0.07-0.85x); compile is the precondition, not an add-on
- **Why not bigger batches?** - the 150M model already saturates the PRO 6000 at b32; larger batch narrows the quant edge
- **Why not transformers FineGrainedFP8?** - it is un-fused eager (0.54x) and fails Inductor lowering under compile (InductorError); torchao is the compilable path
- **Why not quantize decoders in HF for faster decode?** - eager weight-only still dequantizes (no bandwidth win) and torch's fused paths are blocked on sm_120; use vLLM or llama.cpp, where the same idea works (int4 2.3-2.8x fp16 at 7B). HF transformers is not a serving stack here - vLLM bf16 alone is 4x its best compiled decode
- **Why not max-autotune?** - it raises InductorError (SubprocException) on sm_120 for both bf16 and quantized models; default compile mode is the working path
- **What env wiring does vLLM need on this host?** - FlashInfer JIT-compiles sm_120f kernels at engine start: set `CUDA_HOME` to the pip cu13 toolkit venv, add conda g++ 13 via `NVCC_PREPEND_FLAGS='-ccbin …/g++'` and `CC`/`CXX`, install `nvidia-curand` into the toolkit venv, install `python3.12-dev` (apt) and expose the multiarch `pyconfig.h` via a narrow `CPATH` (symlinked dir; a broad `/usr/include/x86_64-linux-gnu` CPATH breaks conda-gcc's glibc). First engine init pays ~60 s JIT, cached thereafter
- **vLLM or llama.cpp?** - llama.cpp for single-stream latency, instant start, tiny footprint, no Python; vLLM for concurrent serving (continuous batching, OpenAI API), on-the-fly fp8, embeddings, and the 72B capacity path; at 7B their int4 single-stream speeds are equal (116 vs 110 tok/s, 224 vs 213-226 on the PRO 6000)
- **Why not speculative decoding?** - tested five ways on this hardware (0.5B draft ± confidence gate, ngram, under batching, 72B slow target): every configuration lost or tied (0.24-1.01x). Small standalone drafts are launch-bound, and where the speed ratio is finally right (72B) the generic draft's acceptance rate fails instead; the published 2x+ wins need trained-per-target MTP/EAGLE heads
- **Why not SGLang, TensorRT-LLM, or MLC-LLM instead of vLLM?** - SGLang serves NVFP4 on sm_120 but at 0.70x vLLM bs=1 (default config) behind the most fragile dependency web of the study; TensorRT-LLM installs (2.5 GB wheel) but its import deadlocks in MPI_Init under Docker/WSL2 - unusable here; MLC-LLM's wheel chain is broken out of the box (pypi stubs, `libtvm.so` missing from the real wheels, cu128-only). vLLM is the serving default on this class of machine by elimination as much as by merit
- **What about quantizing attention (SageAttention)?** - runs on sm_120 (v1, Triton) but only helps at multi-k-token contexts; at s256 it is 16-25% slower and it silently ignores attention masks, so it is wrong for sliding-window models (mmBERT cosine 0.86). Full-attention models at s1024+: break-even

## Implementation

- **Worker** - [`qbench_worker.py`](../qbench_worker.py): builds model per method, applies `torch.compile`, times with CUDA events, computes the fidelity fingerprint
- **Orchestrator** - [`run_matrix.py`](../run_matrix.py): per-GPU config lists, subprocess isolation, per-config timeout
- **Alternative stacks** - [`qbench_alt.py`](../qbench_alt.py) (gemlite/bnb), [`qbench_vllm.py`](../qbench_vllm.py) (vLLM decode/embed), [`qbench_trt.py`](../qbench_trt.py) + [`export_mmbert_onnx.py`](../export_mmbert_onnx.py) (TensorRT); llama.cpp via `llama-bench`/`llama-batched-bench` from the source build
- **Build recipe** - [`llamacpp-build-recipe.md`](llamacpp-build-recipe.md): pip CUDA 13 + conda gcc 13 toolchain for a host with no system compiler; the same toolkit venv powers vLLM's FlashInfer JIT
- **Analysis** - [`02-kj-quantized-inference-experiments.ipynb`](../02-kj-quantized-inference-experiments.ipynb): loads results, fidelity guardrail, per-lever tables and charts
- **Evidence** - [`experiments/quantized-inference-experiments.md`](experiments/quantized-inference-experiments.md) (48 hypotheses, 16 rounds); grounding [`quantized-inference-insights.md`](quantized-inference-insights.md)

## Conclusions

- The single highest-value change is `torch.compile` on the bf16 model: ~2x on every GPU, no accuracy cost, no quantization needed
- To go further on Blackwell encoders, add dynamic-activation quantization + sdpa under compile: int8-dynamic + sdpa + compile ≤ 300M (2.86x eager bf16, 748k tok/s), fp8-dynamic ≥ 560M (1.33x compiled bf16); size the batch into the b8-b64 window (peak b32)
- On Ada, stop at bf16 + sdpa + compile - quantization adds nothing to throughput there
- For bs=1 encoder latency, int8-dynamic + CUDA graphs (1.0 ms, 4x bf16); for warmup-free serving, a TRT fp16 engine (+11% over compiled bf16)
- For decoders, serve with vLLM (fp8 for throughput, AWQ/GPTQ-int4 for latency) or llama.cpp (Q4_K_M single-stream, `--parallel` for batch); never HF transformers - the int4/fp8 decode win is real on sm_120 (2.3-2.8x at 7B), it just lives in the serving engines, not in torch
- Quantization is the capacity enabler at the top end: 72B serves interactively on the 96 GB card only as fp8/int8
- Quantization is never a throughput win eager, and weight-only in torch is never a throughput win at all - the decode bandwidth win requires persistent-engine fused kernels (llama.cpp/vLLM)

## Bibliography

<span id="ref1">ref1</span> - torchao inference workflow + roofline: [github.com/pytorch/ao/blob/main/docs/source/workflows/inference.md](https://github.com/pytorch/ao/blob/main/docs/source/workflows/inference.md)
<span id="ref2">ref2</span> - PyTorch blog, accelerating LLM inference: [pytorch.org/blog/accelerating-llm-inference](https://pytorch.org/blog/accelerating-llm-inference/)
<span id="ref3">ref3</span> - HF Transformers torchao integration: [huggingface.co/docs/transformers/main/en/quantization/torchao](https://huggingface.co/docs/transformers/main/en/quantization/torchao)
<span id="ref6">ref6</span> - vLLM #28234, dynamic FP8 slower than bf16 on RTX 5090 sm_120: [github.com/vllm-project/vllm/issues/28234](https://github.com/vllm-project/vllm/issues/28234)
