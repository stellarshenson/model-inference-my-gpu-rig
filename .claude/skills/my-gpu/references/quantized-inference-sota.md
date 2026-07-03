# Making Quantized Inference Faster - Final Design (Ada + Blackwell)

**Canonical SOTA Document**

## Abstract

Two recipes, by workload. **Encoders**: the fastest faithful path is `torch.compile` plus dynamic-activation quantization - naive quantization regresses (eager int8-dynamic 0.07x bf16) because the un-fused quant/scale kernels cost more than the low-precision matmul saves; compile fuses dequant into the GEMM and the same method reaches 2.57x eager bf16, 2.86x with sdpa stacked (748k tok/s, mmBERT-150M). On the PRO 6000 the block-scaled MXFP8 format goes further still - 771k tok/s (+19% over int8-dynamic, cosine 0.970) - because sm_120's 5th-gen tensor cores are first-class for exactly the NVFP4/MXFP8 family. At long sequences flex_attention takes over (s1024 bf16 701k tok/s, 1.48x sdpa - quant does not stack there), and AOTInductor packages the compiled encoder into a `.pt2` that serves warmup-free at 747k tok/s, displacing the TRT fp16 engine. **Decoders**: stay out of HF transformers entirely - the fused low-bit decode kernels torch lacks on sm_120 exist in the serving stacks (confirmed at source level in E28: a hand-built Marlin runs correctly on sm_120 yet loses to bf16 outside an engine - the "engine-only law"). vLLM serves every quant format on consumer Blackwell (NVFP4 12,528 tok/s at b128 - the study's best serving number; AWQ/GPTQ-int4 bs=1 +26-33% at 0.5B and 2.8x bf16 at 7B; fp8 +71-81% batched), and llama.cpp realizes the full bandwidth ordering (7B decode Q4_K_M 2.27-2.69x fp16, 3,317 tok/s aggregate at B32). **MoE is the capacity-class winner**: gpt-oss-120b (native MXFP4) runs one-card on the 96 GB at 242 tok/s bs=1 - 8.5x a dense 72B - and spills experts to host RAM on the 24 GB card at 24-32 tok/s (keep spill ≤ ~90% VRAM). At capacity limits quantization is the enabler, not an optimization: the 96 GB PRO 6000 runs Qwen2.5-72B only quantized - llama.cpp Q4_K_M 28.5 tok/s interactive, vLLM fp8 19.2 bs=1 / 275 b16. The two Blackwell cards pool for capacity but never for speed: WSL2 has no GPU P2P (NCCL falls back to host SHM), so TP-2, EP-2 and dual-card MoE all lose to the single big card - yet uneven layer split serves a 100.6 GB 123B Q6_K at 11.2 tok/s (ceiling → pooled ~120 GB) and uneven PP-2 lifts high-concurrency 72B serving to 832 tok/s aggregate at b64 (3x the solo record). The speculation file is closed with a law: speculative decoding pays only with a trained head (EAGLE-3, 2.11x on prose) or verbatim-copy output (generic draft 1.5-1.7x single-stream, 1.2x at p8); on prose every generic-draft configuration lost (0.24-0.61x) and the loss is structural - CUDA graphs already engage on the draft, host-side scheduling is flat, and the entire gate x length x sampling calibration frontier tops out at 0.54x. Quantized attention (SageAttention) only breaks even at multi-k contexts. int8/fp8 held cosine ≥ 0.993 and retrieval R@1/MRR vs bf16; fp4 is the first format to break that floor (0.89-0.91) and needs a task gate. Evidence: [`experiments/quantized-inference-experiments.md`](experiments/quantized-inference-experiments.md) (105 hypotheses, 29 rounds), grounded in [`quantized-inference-insights.md`](quantized-inference-insights.md).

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
- **Operating point** - the quant win is a batch window ~8-64, peaking at b32 (1.21x compiled bf16); below b8 even compiled quant loses, above b64 the GPU saturates; the window is invariant across models and cards (E25-H90: bge/P6 peak b32, mmBERT/P4 peak b16 - both inside it)
- **Encoder throughput, ≥ ~280M params** - fp8-dynamic (`Float8DynamicActivationFloat8WeightConfig`) + compile; the fp8-over-int8 crossover sits below 280M (fp8/int8 = 1.18x at a 278M same-architecture probe, E27-H98), and at 560M fp8-dynamic is 1.33x compiled bf16 with the lowest VRAM
- **Encoder long sequences (s1024+)** - bf16 + flex_attention + compile: 701,553 tok/s = 1.48x sdpa at s1024 (2.20x the recorded anchor); quantization does not stack on the flex path (int8 0.951x) - ship it pure bf16 (E26-H95)
- **Encoder latency, bs=1** - int8-dynamic + `compile(mode="reduce-overhead")` (CUDA graphs); 1.0 ms vs 3.98 ms bf16
- **Encoder without warmup / deployment artifact** - AOTInductor `.pt2` package (`torch.export` + `aoti_compile_and_package` of the int8-dynamic encoder): 746,872 tok/s with zero JIT warmup, 9.8 s cold load (E26-H94) - displaces the TRT fp16 engine (672k) as the no-warmup ship; TRT int8 QDQ is a fidelity kill (735k tok/s but cosine 0.764, E27-H96)
- **Decoder serving (team default)** - vLLM: an NVFP4 checkpoint where one exists (Qwen3-8B-NVFP4: 12,528 tok/s b128, 1.34x GPTQ-int4 - W4A4 halves batched compute vs Marlin's W4A16; on WSL set `VLLM_WSL2_ENABLE_PIN_MEMORY=1`), else fp8 (`quantization="fp8"`, no checkpoint needed) for batched throughput (+71-81% over bf16), AWQ/GPTQ-int4 checkpoints for bs=1 latency (+26-33% at 0.5B, 2.8x at 7B); embeddings too (bge-m3 fp8 +39%). Needs the CUDA toolchain env wiring on this host (see FAQ)
- **Decoder single-stream / local tools** - llama.cpp Q4_K_M: 7B decode 213 tok/s PRO 6000 / 110 PRO 4000 (2.3-2.7x fp16); build per [`llamacpp-build-recipe.md`](llamacpp-build-recipe.md)
- **Small-team endpoint (llama-server)** - `--parallel 8-32` slots + `--cache-type-k q8_0 --cache-type-v q8_0` (half the KV for 4-6% throughput): 70-78% of engine aggregate on a total-token basis, monotone to p32 (1,140 gen tok/s, 7B PRO 6000); the 24 GB PRO 4000 serves 16 users at reading speed (505 gen tok/s). Switch to vLLM when aggregate throughput dominates - continuous batching is ~8x slots at high concurrency
- **Shared-prefix serving** - keep vLLM's automatic prefix caching on (default): 4.26x wall-clock and 12.5x lower TTFT at hit-fraction 0.925 on a shared-system-prompt workload (E26-H92); benchmark rule - never measure a cached workload against a cold baseline
- **MoE, 120B-class on one card** - gpt-oss-120b native MXFP4 is resident in 60.6 GB on the PRO 6000: 242 tok/s bs=1 (8.5x a dense 72B at matched capacity class), 387 aggregate at p8; vLLM serves the same class via the MARLIN mxfp4 path on sm_120 (248.5 bs=1, 8,232 b64) - decode bills only active experts (~4.6x dense at matched bytes, with a ~2.15x routed-expert scatter tax; E24)
- **MoE on the 24 GB card** - llama.cpp `--n-cpu-moe`: full expert offload 24.3 tok/s, best point 32.4 at ncmoe=24 (21.9 GB resident); keep GPU spill ≤ ~90% VRAM - oversubscription hits a VMM-thrash cliff (E24-H83)
- **Very large models (72B-class)** - interactive: llama.cpp Q4_K_M, 28.5 tok/s bs=1 (1.48x the fp8 checkpoint - single-stream decode is pure weight bandwidth, 4-bit moves ~1.75x fewer bytes); serving: vLLM FP8-dynamic or GPTQ-Int8, 19.2 / 17.9 tok/s bs=1, 275 / 255 tok/s at batch-16; fp16 does not fit - quant is the capacity enabler
- **Beyond 96 GB - pool the cards for capacity, never speed** - a > 96 GB GGUF serves via llama.cpp `--split-mode layer -ts 82/18` (123B Q6_K at 11.2 tok/s bs=1, E23-H77); high-concurrency 72B serving via uneven vLLM PP-2 (`VLLM_PP_LAYER_PARTITION=64,16`): 448 tok/s b32 / 832 b64 vs 275 solo - but b16 and below stays single-card (E23-H78). Speed parallelism is dead on this host: no P2P under WSL2, TP-2 = 0.5-0.6x solo, EP-2 = 0.96x TP-2, dual-card MoE ~0.5x solo (E23-H74/75, E24-H85); DP replication is the only near-lossless two-card mode (0.98x the matched sum, E23-H76)
- **Speculative decoding - the law** - pays in exactly two cases: a trained-per-target head (vLLM EAGLE-3: 2.11x on prose bs=1, E25-H86) or verbatim-copy output (generic 0.5B draft with loose gate p-min 0 + draft isolated on the second card: 1.55-1.72x single-stream, 1.21x at p8, E29-H105; model-free ngram 3.7-5x single-stream but collapses under batching, E25-H87). On prose with a generic draft it is structurally closed: best stacked 0.61x, calibration frontier tops at 0.54x, CPU-side fixes flat (E29-H102/103/104)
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

MoE and dual-card (E23/E24): gpt-oss-120b MXFP4 on the PRO 6000 - 60.6 GB resident, 242 tok/s bs=1, 387 at p8 (llama.cpp); vLLM MARLIN mxfp4 248.5 bs=1 / 8,232 b64. Active-param law: Qwen3-30B-A3B decodes 4.60x a dense 32B at matched file bytes (283 vs 61.5 tok/s) - decode bills active experts, taxed ~2.15x by routed-expert scatter; the batching-first law transfers unchanged (MoE b128/b1 = 52.7x ≈ dense 51.9x). On the 24 GB card, expert spill: full offload 24.3 tok/s, ncmoe=24 32.4 (spill ≤ ~90% VRAM; below that a VMM-thrash cliff, 0.36 tok/s). Dual-card: no P2P under WSL2 (NCCL SHM, busbw 25.8 GB/s, 74 us latency floor → ~45 tok/s TP-2 comm ceiling); TP-2 0.51-0.63x solo, EP-2 0.961x TP-2, dual-card MoE ~0.5x solo - but capacity pooling works: 123B Q6_K (100.6 GB) at 11.2 tok/s bs=1 via layer split, and uneven PP-2 (64,16) lifts 72B serving to 447.9 b32 / 831.8 b64 vs the 275 solo record (b16 227.9 - slower at matched concurrency; the win is pure KV headroom).

Speculative decoding - the closed file (E17/E22/E25/E29): generic 0.5B draft on a 7B prose target lost every way tested - 0.25x ungated, 0.49x gated (`--spec-draft-p-min 0.75`), 0.24x under `--parallel 8`, 0.98x on a 24x-ratio 72B target; the E29 closure proved the loss structural: CUDA graphs already engage on the draft (disabling them costs the spec path another 36.5%), host-side scheduling knobs are flat (-0.7%), and the full 32-point gate x length x sampling frontier tops out at 0.536x no-spec at (p-min 0, n-max 4, greedy) - short drafts and greedy alignment always win, but the draft forward cost dominates regardless. The two working exceptions: a trained head - vLLM EAGLE-3 2.11x on prose bs=1 (184.0 vs 87.1, acceptance length 2.64) - and copy-heavy output, where the same generic draft reaches 1.55-1.72x single-stream on verbatim-copy work (isolated on the second card, loose gate, long drafts n16-n32 at acceptance 0.94-0.97) and holds 1.21x at p8; ngram self-speculation hits 3.7-5x single-stream on verbatim work but collapses to 0.73x under b64 batching. Mixed copy workloads land at parity (0.98x) - the win exists only where output copies long spans.

Task accuracy (retrieval, 80 docs, Recall@1 / MRR / top-1 agreement vs bf16): quantization preserves quality. bge-m3 - bf16 0.713/0.768, int8-dynamic 0.725/0.782 (agree 0.938), fp8-dynamic 0.738/0.783 (agree 0.863), int8-weight 0.725/0.780 (agree 0.988). mmBERT (mean-pooled, weak retriever) - bf16 0.237/0.354, quant R@1 0.225-0.250 with lower ranking agreement (0.71-0.85) due to its compressed embedding geometry.

Larger model (bge-m3 560M, PRO 6000): fp8-dynamic + compile 386,240 (1.33x compiled bf16) beats int8-dynamic + compile 337,019 (1.16x).

## Setup

- **Hardware** - RTX PRO 4000 Blackwell (sm_120, 24 GB), RTX PRO 6000 Blackwell (sm_120, 96 GB), RTX 5000 Ada (sm_89, 32 GB)
- **Software** - torch 2.12+cu130, transformers 5.0, torchao 0.17 (incl. `torchao.prototype.mx_formats` for MXFP8/NVFP4); alternative stacks: vLLM 0.24 (own venv, torch 2.11+cu130), llama.cpp master `4fc4ec5` (source build, CUDA 13.3), TensorRT 11.1 (pip, cu13), gemlite 0.5.1, bitsandbytes 0.49, sageattention 1.0.6, gptqmodel 7.1.0, exllamav3 0.0.43, ik_llama.cpp (source), SGLang 0.5.14; `HF_HUB_OFFLINE=1`, `reference_compile=False` on ModernBERT
- **Models** - encoders mmBERT-base (~150M), bge-m3 (~560M), XLM-R-278M (crossover probe); decoders Qwen2.5-0.5B/7B-Instruct (bf16, GPTQ-Int4, AWQ, GGUF Q4_K_M/Q8_0/F16, EXL3 4.0bpw), Qwen3-8B (NVFP4 + EAGLE-3 head), Qwen2.5-72B (GPTQ-Int8, FP8-dynamic, GGUF Q4_K_M); MoE gpt-oss-120b (native MXFP4), Qwen3-30B-A3B (FP8, Q4_K_M); capacity ceiling Mistral-Large-2407 123B (GGUF Q6_K, 100.6 GB); workload the Dario Amodei essay, real tokens tiled to fixed shape; serving tests use natural essay-continuation prompts, speculation closure adds verbatim-copy and JSON-extraction templates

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
- **Size threshold for fp8** - fp8-dynamic loses at 150M and wins from ~280M up (fp8/int8 = 1.18x at a 278M same-architecture probe, cosine ≥ 0.9999); the exact crossover sits somewhere in 150-280M
- **Attention is not quantized** - long sequences shift time into bf16 SDPA, capping the quant speedup (Amdahl); the gains here are at s256
- **Fixed shapes required** - dynamic batch/seq recompiles and erases the win
- **Intrinsic vs measured** - the b32 saturation of the PRO 6000 is a property of a 150M model on a large GPU, not of quantization
- **Decoder quant unrealized in torch on sm_120** - torchao's fused low-bit decode paths stay blocked (int8w+compile errors, CUTLASS/MSLK int4 has no sm_120 kernels, gemlite Triton int4 runs but 3x slower); the win is realized only through llama.cpp / vLLM engines
- **max-autotune blocklist is stale, gates are not** - plain `mode="max-autotune"` now compiles on sm_120 and pays +8.2% on bf16 (E25-H89); but backend gating is harmful (a TRITON-only gate breaks MXFP8 with NoValidChoicesError) and autotune buys nothing on the quant paths - use it for bf16 only, ungated
- **Bare-host JIT friction** - vLLM (FlashInfer) and Triton-compile paths JIT sm_120 kernels at startup and need nvcc + g++ + curand + Python.h wired via env vars on this toolchain-less WSL host; llama.cpp needs them only at build time
- **Ada numbers contended** - a foreign workload occupied the RTX 5000 Ada throughout E12-E16; its llama.cpp figures are lower bounds and vLLM was not run there
- **TRT int8 measured and killed** - the modelopt int8 QDQ engine reaches 735k tok/s (+7.7% over the fp16 engine) but lands at cosine 0.764, far below the 0.99 gate (E27-H96); the engine route ships fp16 or not at all - and the AOTI `.pt2` now beats it anyway
- **fp8 KV cache is capacity-only and checkpoint-intolerant** - `kv_cache_dtype="fp8"` buys 1.99x KV capacity but only +1.2-3.0% throughput, and on the fp8-dynamic 72B checkpoint every sampled output garbled (E26-H91); treat it as a context-length lever with a mandatory per-checkpoint quality check
- **No GPU P2P under WSL2** - NCCL stages through host SHM (25.8 GB/s, 74 us floor), killing all speed parallelism across the two Blackwell cards (TP, EP, dual-card MoE); only capacity pooling (layer split, uneven PP) and DP replication survive
- **fp4 fidelity is below the floor** - NVFP4 encoders land at cosine 0.89-0.91 (every int8/fp8 method held ≥ 0.993); MXFP8 sits between (0.970); both need a task-accuracy pass before production
- **Block-scaled wins are card-dependent** - MXFP8 leads on the PRO 6000, NVFP4 on the PRO 4000; do not transfer the recipe between cards without re-measuring
- **MXFP4 is hard-gated to datacenter Blackwell** - torchao raises "only supported for B200/B300"; NVFP4/MXFP8 are the consumer-Blackwell formats
- **MXFP8 on XLM-R-style encoders needs a shim, and is not worth it** - a one-line contiguity shim on torchao's `to_mx` unblocks bge-m3 (423k tok/s at cosine 0.9957) but gains only +1.46% over plain fp8-dynamic (E27-H97); ship fp8-dynamic there

## FAQ

- **Why not FP8 everywhere?** - on a small encoder the FP8 GEMM never reaches its 2x roofline and scale overhead dominates; 0.54x eager, 0.60x compiled bf16 on 150M
- **Why not weight-only quant for speed?** - it keeps the matmul in bf16, so throughput is parity at best; int8-weight-only + compile collapses to 0.03x on sm_120
- **Why not int4 in torch?** - torchao's int4 needs MSLK, whose CUTLASS kernels are Sm90/SM100-only (0 SM120 files → "cutlass cannot initialize"); gemlite's Triton int4 *runs* on sm_120 but loses 3x to bf16. int4 on this hardware means llama.cpp (Q4_K_M) or vLLM (GPTQ/AWQ Marlin-family kernels) - both confirmed working and faster
- **Why not skip compile and just quantize?** - eager quant regresses on every card (0.07-0.85x); compile is the precondition, not an add-on
- **Why not bigger batches?** - the 150M model already saturates the PRO 6000 at b32; larger batch narrows the quant edge
- **Why not transformers FineGrainedFP8?** - it is un-fused eager (0.54x) and fails Inductor lowering under compile (InductorError); torchao is the compilable path
- **Why not quantize decoders in HF for faster decode?** - eager weight-only still dequantizes (no bandwidth win) and torch's fused paths are blocked on sm_120; use vLLM or llama.cpp, where the same idea works (int4 2.3-2.8x fp16 at 7B). HF transformers is not a serving stack here - vLLM bf16 alone is 4x its best compiled decode
- **Why not max-autotune?** - the old InductorError blocklist is stale: plain max-autotune works and pays +8.2% on bf16 (E25-H89); it stays off the quant paths (no gain, and backend gates break MXFP8), so the recipe is bf16 → max-autotune, quant → default mode
- **What env wiring does vLLM need on this host?** - FlashInfer JIT-compiles sm_120f kernels at engine start: set `CUDA_HOME` to the pip cu13 toolkit venv, add conda g++ 13 via `NVCC_PREPEND_FLAGS='-ccbin …/g++'` and `CC`/`CXX`, install `nvidia-curand` into the toolkit venv, install `python3.12-dev` (apt) and expose the multiarch `pyconfig.h` via a narrow `CPATH` (symlinked dir; a broad `/usr/include/x86_64-linux-gnu` CPATH breaks conda-gcc's glibc). First engine init pays ~60 s JIT, cached thereafter
- **vLLM or llama.cpp?** - llama.cpp for single-stream latency, instant start, tiny footprint, no Python; vLLM for concurrent serving (continuous batching, OpenAI API), on-the-fly fp8, embeddings, and the 72B capacity path; at 7B their int4 single-stream speeds are equal (116 vs 110 tok/s, 224 vs 213-226 on the PRO 6000)
- **Why not speculative decoding?** - because on prose it is structurally closed, and E29 proved why: it is not a CPU problem (CUDA graphs already engage on the draft; scheduling knobs flat) and not a tuning problem (the whole 32-point calibration frontier tops out at 0.54x) - the generic draft's forward cost dominates its acceptance economics. Use it in exactly two cases: a trained head (vLLM EAGLE-3, 2.11x on prose) or verbatim-copy output (generic draft 1.55-1.72x single-stream / 1.21x p8; ngram 3.7-5x single-stream but never under batching)
- **When do two cards beat one?** - only for capacity: layer split hosts > 96 GB GGUFs (123B Q6_K at 11.2 tok/s), uneven PP-2 triples high-concurrency 72B serving (832 tok/s b64), DP replication is near-lossless (0.98x matched sum). Never for speed: WSL2 has no P2P, so TP-2 runs at 0.5-0.6x the solo card, EP-2 at 0.96x TP-2, and dual-card MoE at ~0.5x solo - the SHM latency floor (~74 us) is the wall, not bandwidth
- **Why not SGLang, TensorRT-LLM, or MLC-LLM instead of vLLM?** - SGLang serves NVFP4 on sm_120 but at 0.70x vLLM bs=1 (default config) behind the most fragile dependency web of the study; TensorRT-LLM installs (2.5 GB wheel) but its import deadlocks in MPI_Init under Docker/WSL2 - unusable here; MLC-LLM's wheel chain is broken out of the box (pypi stubs, `libtvm.so` missing from the real wheels, cu128-only). vLLM is the serving default on this class of machine by elimination as much as by merit
- **What about quantizing attention (SageAttention)?** - runs on sm_120 (v1, Triton) but only helps at multi-k-token contexts; at s256 it is 16-25% slower and it silently ignores attention masks, so it is wrong for sliding-window models (mmBERT cosine 0.86). Full-attention models at s1024+: break-even

## Implementation

- **Worker** - [`qbench_worker.py`](../qbench_worker.py): builds model per method, applies `torch.compile`, times with CUDA events, computes the fidelity fingerprint
- **Orchestrator** - [`run_matrix.py`](../run_matrix.py): per-GPU config lists, subprocess isolation, per-config timeout
- **Alternative stacks** - [`qbench_alt.py`](../qbench_alt.py) (gemlite/bnb), [`qbench_vllm.py`](../qbench_vllm.py) (vLLM decode/embed), [`qbench_trt.py`](../qbench_trt.py) + [`export_mmbert_onnx.py`](../export_mmbert_onnx.py) (TensorRT); llama.cpp via `llama-bench`/`llama-batched-bench` from the source build
- **Build recipe** - [`llamacpp-build-recipe.md`](llamacpp-build-recipe.md): pip CUDA 13 + conda gcc 13 toolchain for a host with no system compiler; the same toolkit venv powers vLLM's FlashInfer JIT
- **Analysis** - [`notebooks/02-kj-quantized-inference-experiments.ipynb`](../notebooks/02-kj-quantized-inference-experiments.ipynb): loads results, fidelity guardrail, per-lever tables and charts
- **Evidence** - [`experiments/quantized-inference-experiments.md`](experiments/quantized-inference-experiments.md) (105 hypotheses, 29 rounds); grounding [`quantized-inference-insights.md`](quantized-inference-insights.md)

## Conclusions

- The single highest-value change is `torch.compile` on the bf16 model: ~2x on every GPU, no accuracy cost, no quantization needed
- To go further on Blackwell encoders, add dynamic-activation quantization + sdpa under compile: int8-dynamic + sdpa + compile ≤ 280M (2.86x eager bf16, 748k tok/s), fp8-dynamic from ~280M up (1.18-1.33x); size the batch into the b8-b64 window (peak b32, window invariant across models and cards); at s1024+ switch to bf16 + flex_attention (1.48x sdpa, quant does not stack)
- On Ada, stop at bf16 + sdpa + compile - quantization adds nothing to throughput there
- For bs=1 encoder latency, int8-dynamic + CUDA graphs (1.0 ms, 4x bf16); for warmup-free serving, the AOTI `.pt2` package (747k tok/s, 9.8 s cold load) - the TRT engine route is displaced (fp16 slower, int8 a fidelity kill)
- For decoders, serve with vLLM (fp8 for throughput, AWQ/GPTQ-int4 for latency) or llama.cpp (Q4_K_M single-stream, `--parallel` for batch); never HF transformers - the int4/fp8 decode win is real on sm_120 (2.3-2.8x at 7B), it just lives in the serving engines, not in torch (E28 proved the law at source level: a correct hand-built Marlin still loses outside an engine)
- For the 120B capacity class prefer MoE: gpt-oss-120b MXFP4 one-card at 242 tok/s bs=1 is 8.5x a dense 72B; on 24 GB spill experts to host RAM but never past ~90% VRAM
- Quantization is the capacity enabler at the top end: 72B serves interactively on the 96 GB card only as fp8/int8; past 96 GB pool the cards - layer split for > 96 GB GGUFs (123B at 11.2 tok/s), uneven PP-2 for high-concurrency 72B (832 tok/s b64) - but never split for speed (no P2P under WSL2)
- Speculative decoding: trained head (EAGLE-3 2.11x) or verbatim-copy output (1.5-1.7x) only; generic drafts on prose are structurally closed (frontier max 0.54x)
- Keep vLLM prefix caching on for shared-prefix serving (4.26x wall-clock); fp8 KV is a capacity lever only, gated per-checkpoint
- Quantization is never a throughput win eager, and weight-only in torch is never a throughput win at all - the decode bandwidth win requires persistent-engine fused kernels (llama.cpp/vLLM)

## Appendix - Recipes

Verbatim, tested incantations for the winning configurations - take them and rebuild on your own rig. Numbers are from this workstation (PRO 6000 = 96 GB sm_120 unless noted); the portability bullets flag what is rig-specific. Two globals apply to every recipe: pin the GPU with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<nvidia-smi idx>` *before* importing torch or launching the engine, and on a host with no system compiler wire the JIT toolchain once (recipe R0).

### R0 - toolchain env (bare host, WSL2)

vLLM/FlashInfer and Triton JIT-compile kernels at engine start; llama.cpp needs a compiler only at build time. On a host with no system CUDA/gcc, export this block before any vLLM launch (paths per [`llamacpp-build-recipe.md`](llamacpp-build-recipe.md), which builds the toolkit venv and conda env):

```bash
export CUDA_HOME=~/venvs/cuda13/lib/python3.12/site-packages/nvidia/cu13   # pip CUDA-13 wheels
export CC=/opt/conda/envs/cudabuild/bin/gcc CXX=/opt/conda/envs/cudabuild/bin/g++
export NVCC_PREPEND_FLAGS='-ccbin /opt/conda/envs/cudabuild/bin/g++'
export CPATH=~/venvs/pyinc          # narrow symlink dir with pyconfig.h - a broad CPATH breaks conda-gcc
export VLLM_WSL2_ENABLE_PIN_MEMORY=1   # WSL2 only; without it NVFP4 fails ("UVA is not available")
```

- **Portability** - a normal Linux box with system CUDA + gcc needs none of this; keep only the pin-memory flag on WSL2

### R1 - encoder throughput: compile + dynamic-activation quant (771k tok/s)

The core encoder recipe: quantization is never faster eager - `torch.compile` is the precondition. int8-dynamic is the fidelity-safe default (cosine 0.998); MXFP8 is the sm_120 record (+19%, cosine 0.970).

```python
import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import torch
from transformers import AutoModel, AutoConfig

cfg = AutoConfig.from_pretrained(name)
if hasattr(cfg, "reference_compile"):
    cfg.reference_compile = False            # ModernBERT: without this the first forward hangs
model = AutoModel.from_pretrained(name, config=cfg, torch_dtype=torch.bfloat16,
                                  attn_implementation="sdpa").cuda().eval()

from torchao.quantization import quantize_, Int8DynamicActivationInt8WeightConfig
quantize_(model, Int8DynamicActivationInt8WeightConfig())        # safe default, cosine 0.998
# record on sm_120 instead:  from torchao.prototype.mx_formats import MXDynamicActivationMXWeightConfig
#                            quantize_(model, MXDynamicActivationMXWeightConfig())
model = torch.compile(model)                 # default mode; NOT max-autotune on quant paths
```

- **Fixed shapes mandatory** - pad every batch to one (batch, seq); dynamic shapes recompile and erase the win
- **Operating point** - batch window b8-b64, peak b32 (1.21x compiled bf16); below b8 quant loses even compiled
- **Model size picks the format** - int8-dynamic below ~280M, fp8-dynamic (`Float8DynamicActivationFloat8WeightConfig`) from ~280M up
- **bf16-only variant** - no quant, `torch.compile(model, mode="max-autotune")`: +8.2% over default compile; autotune only pays on bf16
- **bs=1 latency variant** - `torch.compile(model, mode="reduce-overhead")` on the int8-dynamic model: 1.0 ms vs 3.98 ms bf16
- **Portability** - the quant-over-compiled-bf16 edge is Blackwell-only; on Ada stop after `torch.compile` + sdpa (still ~2.5x eager)

### R2 - encoder long sequences: flex_attention (1.48x sdpa at s1024)

At s1024+ attention dominates and block-sparse sliding-window flex_attention beats sdpa; ship it pure bf16 - quant does not stack. The working pattern (full worker: `e26/flex_worker.py`): register a forward that mirrors the model's sdpa attention but calls `compile_friendly_flex_attention`, pre-create the `create_block_mask` per (batch, seq) *outside* the compiled region and stash it on the module - `create_block_mask` must never run under `torch.compile`. 701,553 tok/s vs 474k sdpa at s1024 b32 (mmBERT, PRO 6000).

### R3 - encoder without warmup: AOTI .pt2 package (747k tok/s, zero JIT)

Export the compiled quantized encoder once, ship the artifact; serving processes load it in ~10 s with no compile warmup.

```python
# package once (wrap the model so export sees a tensor, not a ModelOutput dataclass)
ep = torch.export.export(wrapped_model, (input_ids, attention_mask))   # fixed b32 s256
path = torch._inductor.aoti_compile_and_package(ep, package_path="encoder_int8dyn_b32s256.pt2")

# serve anywhere (same torch major, same GPU arch)
model = torch._inductor.aoti_load_package("encoder_int8dyn_b32s256.pt2")
```

- **Numbers** - 746,872 tok/s (= JIT-compiled throughput), cold load 9.8 s, artifact ~483 MB
- **Portability** - the .pt2 is arch-specific (sm_120 here); re-package per GPU architecture and per fixed shape

### R4 - decoder serving: vLLM quant ladder (12,528 tok/s b128)

Serve, never HF transformers. Pick the quant by what exists for your model, in this order:

```python
from vllm import LLM
llm = LLM(model="Qwen/Qwen3-8B-NVFP4", ...)                      # 1. NVFP4 checkpoint: 12,528 tok/s b128
llm = LLM(model=name, quantization="fp8", ...)                   # 2. no checkpoint needed: +71-81% batched
llm = LLM(model="Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4", ...)       # 3. int4 ckpt: best bs=1 latency (2.8x bf16 at 7B)
```

- **Keep prefix caching on** (default): 4.26x wall-clock, 12.5x lower TTFT on shared-prefix workloads
- **fp8 KV** (`kv_cache_dtype="fp8"`) - only for context length (1.99x KV room, +1-3% speed); quality-gate per checkpoint - it garbled a fp8-dynamic 72B here
- **MoE fp8 on sm_120** - add `VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0` (DeepGEMM raises "Unknown SF transformation")
- **Operating point** - continuous batching pays from ~b16; at bs=1 vLLM ≈ llama.cpp (224 vs 213-226 at 7B) - concurrency is the reason to run vLLM
- **72B on 96 GB** - `RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic` at `gpu_memory_utilization=0.92`: 19.2 bs=1 / 275 b16

### R5 - decoder local / small endpoint: llama.cpp (28.5 tok/s 72B interactive)

Q4_K_M is the interactive winner at every size - 4-bit moves the fewest bytes and single-stream decode is pure weight bandwidth. Build per [`llamacpp-build-recipe.md`](llamacpp-build-recipe.md).

```bash
B=vendor/llama.cpp/build/bin
# single stream (7B: 213 tok/s P6; 72B: 28.5 tok/s - beats vLLM fp8's 19.2)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $B/llama-cli -m model-q4_k_m.gguf -ngl 99 -fa on

# small-team endpoint: slots + quantized KV (70-78% of engine throughput)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $B/llama-server -m model-q4_k_m.gguf \
  -ngl 99 -fa on --parallel 16 --ctx-size 32768 \
  --cache-type-k q8_0 --cache-type-v q8_0 --host 0.0.0.0 --port 8080
```

- **Operating point** - slot scaling is monotone (7B P6: p8 496 → p16 831 → p32 1,140 gen tok/s); a 24 GB card serves 16 users at reading speed (505 aggregate); `--ctx-size` divides across slots
- **KV q8_0** - halves KV memory for 4-6% throughput; needs a `GGML_CUDA_FA_ALL_QUANTS=ON` build
- **Q4 batch dip** - Q4_K_M has a local dip at exactly B8 (627 vs Q8_0's 790); serving ~8 streams, use Q8_0 or size slots to 16
- **Switch to vLLM** when aggregate throughput dominates - continuous batching is ~8x slots at high concurrency

### R6 - MoE: the 120B capacity class (242 tok/s bs=1 on one 96 GB card)

Decode bills only active experts - gpt-oss-120b (5.1B active, native MXFP4) decodes 8.5x a dense 72B on the same card.

```bash
# one 96 GB card, fully resident (60.6 GB): 242 tok/s bs=1, 387 aggregate p8
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $B/llama-server \
  -m gpt-oss-120b-mxfp4-00001-of-00003.gguf -ngl 99 -fa on --parallel 8 --ctx-size 16384

# 24 GB card - spill experts to host RAM: full offload 24.3 tok/s, best 32.4 at ncmoe=24
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 $B/llama-bench \
  -m gpt-oss-120b-mxfp4-00001-of-00003.gguf -ngl 99 --n-cpu-moe 24 -fa 1 -p 512 -n 128
```

- **The ≤ 90% rule** - tune `--n-cpu-moe` so GPU residency stays ≤ ~90% VRAM; oversubscribing hits a VMM-thrash cliff (0.36 tok/s)
- **vLLM path** - serves the same class via MARLIN mxfp4 on sm_120 (248.5 bs=1, 8,232 b64); needs R0 env + the DeepGEMM disables
- **Never split MoE across two cards** - TP-2 and EP-2 both land ~0.5x the single card here (no P2P)

### R7 - beyond one card: capacity pooling (123B on 96+24 GB)

Without GPU P2P (any WSL2 box; check `nvidia-smi topo -m`), pool cards for capacity only - the SHM latency floor kills TP/EP.

```bash
# GGUF bigger than your biggest card: uneven layer split (100.6 GB Q6_K → 11.2 tok/s bs=1)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,0 $B/llama-bench \
  -m mistral-large-q6_k-00001-of-00003.gguf -ngl 999 --split-mode layer -ts 82/18 -fa 1 -p 512 -n 128
# llama-bench wants -ts 82/18 (slash); commas mean separate sweep configs. Size the ratio to VRAM.

# high-concurrency 72B: uneven pipeline parallelism (448 b32 / 832 b64 vs 275 solo)
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,0     # big card = stage 0
export VLLM_PP_LAYER_PARTITION=64,16                             # 80 layers split by VRAM ratio
export NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0              # WSL2 dual-card NCCL
# + R0 env; then: LLM(model=..., pipeline_parallel_size=2, gpu_memory_utilization=0.92)
```

- **PP-2 is a concurrency lever** - b16 is *slower* than solo (227.9 vs 275); deploy it only for b32+ serving
- **Replication** - two independent servers (one per card) + client-side routing is the only near-lossless two-card speed mode (0.98x the matched sum)
- **Portability** - with real P2P (NVLink / datacenter PCIe) re-measure TP before writing it off; the no-speed law is a no-P2P result

### R8 - speculative decoding: the two cases that pay

Skip generic drafts on prose - structurally closed (best 0.61x; the whole gate x length x sampling frontier tops at 0.54x). These two configurations win:

```python
# (a) trained head - vLLM EAGLE-3: 2.11x on prose bs=1 (Qwen3-8B, acceptance length 2.64)
llm = LLM(model="Qwen/Qwen3-8B", dtype="bfloat16",
          speculative_config={"method": "eagle3",
                              "model": "RedHatAI/Qwen3-8B-speculator.eagle3",
                              "num_speculative_tokens": 6})       # k=6 was the optimum (k=4/6/8 swept)
```

```bash
# (b) verbatim-copy workloads - generic 0.5B draft isolated on a second card: 1.72x single-stream
$B/llama-server -m qwen2.5-7b-instruct-q4_k_m.gguf -ngl 99 -fa on \
  -md qwen2.5-0.5b-instruct-q8_0.gguf -ngld 99 -dev CUDA1 -devd CUDA0 \
  --spec-type draft-simple --spec-draft-n-max 32 --spec-draft-p-min 0.0 \
  --parallel 1 --ctx-size 8192
```

- **When (b) applies** - only where output copies long verbatim spans (quote extraction, echo/reformat): 1.55x n16 / 1.72x n32 single-stream, 1.21x at p8 co-resident; mixed copy work is parity, prose is a loss - gate on workload
- **Copy-work settings invert the prose lore** - loose gate (p-min 0) + long drafts (n32) win because acceptance 0.94-0.97 amortizes the draft forward; greedy sampling on both sides always helps
- **EAGLE-3 head availability** - needs a published speculator per target (RedHatAI publishes several); no head → train one (see the eagle3 recipe in the project skill references) or fall back to (b)/no-spec

## Bibliography

<span id="ref1">ref1</span> - torchao inference workflow + roofline: [github.com/pytorch/ao/blob/main/docs/source/workflows/inference.md](https://github.com/pytorch/ao/blob/main/docs/source/workflows/inference.md)
<span id="ref2">ref2</span> - PyTorch blog, accelerating LLM inference: [pytorch.org/blog/accelerating-llm-inference](https://pytorch.org/blog/accelerating-llm-inference/)
<span id="ref3">ref3</span> - HF Transformers torchao integration: [huggingface.co/docs/transformers/main/en/quantization/torchao](https://huggingface.co/docs/transformers/main/en/quantization/torchao)
<span id="ref6">ref6</span> - vLLM #28234, dynamic FP8 slower than bf16 on RTX 5090 sm_120: [github.com/vllm-project/vllm/issues/28234](https://github.com/vllm-project/vllm/issues/28234)
